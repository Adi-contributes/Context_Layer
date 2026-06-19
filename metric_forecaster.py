"""
MetricForecaster — Standalone XGBoost forecaster for server telemetry metrics.

This module is the "oracle" in the EWS pipeline:
    Forecaster predicts future raw metric values
    → those forecasted metrics get fed into the existing digital twin
    → twin propagates them and outputs future crash risk at each horizon.

DESIGN PRINCIPLES:
    - Fully isolated: does NOT import digital_twin.py, shadow_replay.py, or
      any other project module.  It only produces forecast data.
    - Swappable: an LSTM, transformer, or foundation model (Chronos-2, MOIRAI-2)
      can replace XGBoost later with zero changes elsewhere.  Inputs and outputs
      are plain dicts / DataFrames.
    - Twin-compatible output: forecast() returns dicts keyed by metric_key that
      can be passed directly to ServerDigitalTwin.ingest_telemetry().

ARCHITECTURE:
    - One XGBRegressor per (metric, horizon) pair.
    - 9 forecastable metrics × 3 default horizons = 27 models per client.
      This is intentional and the training time is acceptable for MVP.
    - Features: lags, rolling mean/std, deltas, calendar (sin/cos encoded),
      cross-metric context.  All features are computed using data strictly at
      or before time t — no future leakage.

EXPECTED BEHAVIOR — HORIZON ACCURACY DEGRADATION:
    Direct multi-horizon framing means each model is trained to predict the
    raw metric value at t+horizon directly.  The 20-minute forecast will be
    sharp; the 24-hour (1440-minute) forecast will be fuzzier and tend to
    regress toward the historical mean.  This is inherent to the approach,
    not a bug.  A recursive or autoregressive strategy could be layered on
    later, but for MVP the direct approach is simpler and avoids error
    accumulation from chained predictions.

Dependencies:
    pip install xgboost scikit-learn
    (pandas and numpy are already present in the project)
"""

import os
import json
import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)

# =========================================================================
# CONSTANTS
# =========================================================================

# The 9 raw metric columns present in ews_telemetry_dataset.csv.
# These are the ONLY metrics the forecaster predicts.  Metrics like
# swap_used_pct, conn_pool_used_pct, gc_overhead_pct etc. are derived
# or injected by the twin downstream and are out of scope.
#
# NOTE: total_request and net_rx_bytes_per_second serve as proxies for
# incoming load.  The actual root drivers (traffic_surge, ddos_intensity)
# are not in the forecastable set — we forecast symptoms, not causes,
# for this MVP.
FORECASTABLE_METRICS = [
    "cpu_cores_utilization",
    "memory_utilization",
    "net_rx_bytes_per_second",
    "avg_db_resp_time",
    "error_rate",
    "total_request",
    "latency_percentile99",
    "error_count",
    "net_errors_per_second",
]

# Default forecast horizons in minutes
DEFAULT_HORIZONS = [20, 240, 1440]  # 20 min, 4 hr, 24 hr

# Lag steps (in minutes, since data is 1-min resolution)
LAG_STEPS = [1, 2, 3, 5, 10, 15, 30, 60]

# Rolling window sizes (in minutes)
ROLLING_WINDOWS = [5, 15, 30, 60]

# Conservative XGBoost hyperparameters for the MVP.
# Chosen for robustness on limited history rather than peak accuracy.
DEFAULT_XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "verbosity": 0,
    "random_state": 42,
}


# =========================================================================
# METRIC FORECASTER
# =========================================================================

class MetricForecaster:
    """
    Multi-horizon XGBoost forecaster for server telemetry metrics.

    Produces raw metric value forecasts at configurable horizons (default
    20 min / 4 hr / 24 hr).  Output dicts are keyed by metric_key and
    are directly compatible with ServerDigitalTwin.ingest_telemetry().

    Example usage:
        forecaster = MetricForecaster(horizons=[20, 240, 1440])
        forecaster.train(telemetry_df)
        forecasts = forecaster.forecast(recent_history_df)
        # forecasts[20] → dict passable to twin.ingest_telemetry()
    """

    def __init__(
        self,
        horizons: Optional[list[int]] = None,
        metrics: Optional[list[str]] = None,
        xgb_params: Optional[dict] = None,
        early_stopping_rounds: int = 20,
    ):
        """
        Args:
            horizons: Forecast horizons in minutes.  Default [20, 240, 1440].
            metrics: Metric columns to forecast.  Default FORECASTABLE_METRICS.
            xgb_params: XGBoost hyperparameters.  Merged over DEFAULT_XGB_PARAMS.
            early_stopping_rounds: Stop training if val loss doesn't improve
                                   for this many rounds.
        """
        self.horizons = horizons or list(DEFAULT_HORIZONS)
        self.metrics = metrics or list(FORECASTABLE_METRICS)
        self.early_stopping_rounds = early_stopping_rounds

        # Merge user-provided params over defaults
        self.xgb_params = dict(DEFAULT_XGB_PARAMS)
        if xgb_params:
            self.xgb_params.update(xgb_params)

        # Trained models: keyed by (metric, horizon)
        # 9 metrics × 3 horizons = 27 models per client — acceptable for MVP.
        self.models: dict[tuple[str, int], xgb.XGBRegressor] = {}

        # Training metadata (for evaluation and diagnostics)
        self._train_metadata: dict = {}

    # =================================================================
    # FEATURE ENGINEERING
    # =================================================================

    @staticmethod
    def engineer_features(
        df: pd.DataFrame,
        metrics: list[str],
        timestamp_col: str = "Timestamp",
    ) -> pd.DataFrame:
        """
        Compute all features from raw telemetry data.

        STRICT NO-FUTURE-LEAKAGE RULE:
            Every feature for row t is computed using ONLY data at time t
            or earlier.  Lag features look backward.  Rolling windows are
            backward-looking (.rolling() with default right-closed alignment).
            Cross-metric features use the SAME timestamp row (contemporaneous).
            No shifting, filling, or interpolation uses future data.

        Args:
            df: Raw telemetry DataFrame with a timestamp column and metric columns.
            metrics: List of metric column names to engineer features for.
            timestamp_col: Name of the timestamp column.

        Returns:
            DataFrame with original columns plus all engineered features.
            Rows with insufficient history for the longest lag/window are
            dropped (NaN rows at the beginning).
        """
        df = df.copy()

        # Ensure sorted by time and parse timestamps
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values(timestamp_col).reset_index(drop=True)

        # Collect all new feature columns in a dict, then concat once
        # to avoid DataFrame fragmentation PerformanceWarning.
        new_cols: dict[str, pd.Series] = {}

        # ----- Calendar features (from the timestamp itself, no leakage) -----
        ts = df[timestamp_col]
        new_cols["hour_of_day"] = ts.dt.hour
        new_cols["day_of_week"] = ts.dt.dayofweek
        # Sin/cos encoding for cyclical continuity
        new_cols["hour_sin"] = np.sin(2 * np.pi * new_cols["hour_of_day"] / 24)
        new_cols["hour_cos"] = np.cos(2 * np.pi * new_cols["hour_of_day"] / 24)
        new_cols["dow_sin"] = np.sin(2 * np.pi * new_cols["day_of_week"] / 7)
        new_cols["dow_cos"] = np.cos(2 * np.pi * new_cols["day_of_week"] / 7)

        for metric in metrics:
            if metric not in df.columns:
                logger.warning(f"Metric '{metric}' not found in DataFrame, skipping.")
                continue

            series = df[metric]

            # ----- Lag features (backward-looking, no leakage) -----
            for lag in LAG_STEPS:
                new_cols[f"{metric}_lag_{lag}"] = series.shift(lag)

            # ----- Rolling statistics (backward-looking windows) -----
            # pandas .rolling(N) with default closed='right' computes
            # over [t-N+1, t] -- strictly past-and-present, no future.
            for window in ROLLING_WINDOWS:
                roll = series.rolling(window=window, min_periods=1)
                new_cols[f"{metric}_rmean_{window}"] = roll.mean()
                new_cols[f"{metric}_rstd_{window}"] = roll.std().fillna(0)

            # ----- Delta features (rate of change) -----
            # 1st order: change from previous step
            new_cols[f"{metric}_delta_1"] = series.diff(1)
            # 2nd order: acceleration (change of the change)
            new_cols[f"{metric}_delta2_1"] = series.diff(1).diff(1)

        # ----- Cross-metric context -----
        # The current (time t) values of all other metrics are included
        # as features.  Since we use the same row, this is strictly
        # contemporaneous -- no future leakage.
        # These columns already exist in df as the raw metric columns.

        # Batch-join all engineered features at once
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        return df

    def _build_feature_columns(self) -> list[str]:
        """
        Return the list of feature column names used by the models.

        This is deterministic given self.metrics and is used to ensure
        consistent column ordering between train and predict.
        """
        feature_cols = []

        # Calendar features
        feature_cols.extend([
            "hour_of_day", "day_of_week",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        ])

        for metric in self.metrics:
            # Raw current value (cross-metric context for other targets)
            feature_cols.append(metric)

            # Lag features
            for lag in LAG_STEPS:
                feature_cols.append(f"{metric}_lag_{lag}")

            # Rolling statistics
            for window in ROLLING_WINDOWS:
                feature_cols.append(f"{metric}_rmean_{window}")
                feature_cols.append(f"{metric}_rstd_{window}")

            # Delta features
            feature_cols.append(f"{metric}_delta_1")
            feature_cols.append(f"{metric}_delta2_1")

        return feature_cols

    # =================================================================
    # TRAINING
    # =================================================================

    def train(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "Timestamp",
        val_fraction: float = 0.2,
        verbose: bool = True,
    ) -> dict:
        """
        Train XGBoost models for all (metric, horizon) combinations.

        Uses a chronological train/validation split — last `val_fraction`
        of the time-sorted data is held out.  No shuffling, no leakage.

        Args:
            df: Raw telemetry DataFrame (or path will be loaded externally).
            timestamp_col: Name of the timestamp column.
            val_fraction: Fraction of data to hold out for validation (chronological).
            verbose: If True, print training progress.

        Returns:
            Dict with training summary: per-model val metrics and timing.
        """
        if verbose:
            print(f"Training MetricForecaster: {len(self.metrics)} metrics × "
                  f"{len(self.horizons)} horizons = {len(self.metrics) * len(self.horizons)} models")
            print(f"Horizons (minutes): {self.horizons}")
            print(f"Data shape: {df.shape}")
            print()

        # Engineer features
        featured_df = self.engineer_features(df, self.metrics, timestamp_col)
        feature_cols = self._build_feature_columns()

        # Verify all feature columns exist
        missing = [c for c in feature_cols if c not in featured_df.columns]
        if missing:
            raise ValueError(f"Missing feature columns after engineering: {missing}")

        # Drop rows with NaN from lag/rolling features at the beginning
        # (these rows don't have enough history for the longest lag)
        max_lookback = max(max(LAG_STEPS), max(ROLLING_WINDOWS))
        featured_df = featured_df.iloc[max_lookback:].copy()

        # Chronological train/val split — no shuffling
        split_idx = int(len(featured_df) * (1 - val_fraction))
        train_df = featured_df.iloc[:split_idx]
        val_df = featured_df.iloc[split_idx:]

        if verbose:
            print(f"After feature engineering: {len(featured_df)} rows")
            print(f"Train: {len(train_df)} rows | Val: {len(val_df)} rows")
            print(f"Features per model: {len(feature_cols)}")
            print("-" * 70)

        results = {}

        for metric in self.metrics:
            for horizon in self.horizons:
                model_key = (metric, horizon)

                # ----- Create target: value at t + horizon -----
                # shift(-horizon) pulls the future value back to the current row.
                # This is the ONLY place we touch future data, and only for the
                # target variable (y), never for features (X).
                target_col = f"_target_{metric}_{horizon}"
                featured_df[target_col] = featured_df[metric].shift(-horizon)

                # Rebuild train/val with target (drop NaN targets at the end)
                train_with_target = featured_df.iloc[:split_idx].dropna(subset=[target_col])
                val_with_target = featured_df.iloc[split_idx:].dropna(subset=[target_col])

                if len(train_with_target) < 50 or len(val_with_target) < 10:
                    logger.warning(
                        f"Skipping {model_key}: insufficient data "
                        f"(train={len(train_with_target)}, val={len(val_with_target)})"
                    )
                    continue

                X_train = train_with_target[feature_cols]
                y_train = train_with_target[target_col]
                X_val = val_with_target[feature_cols]
                y_val = val_with_target[target_col]

                # ----- Train XGBRegressor -----
                model = xgb.XGBRegressor(
                    **self.xgb_params,
                    early_stopping_rounds=self.early_stopping_rounds,
                )
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )

                self.models[model_key] = model

                # ----- Evaluate on validation set -----
                y_pred = model.predict(X_val)
                mae = mean_absolute_error(y_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))

                # Persistence baseline: predict y(t) = current value at time t
                y_persistence = val_with_target[metric].values
                persistence_mae = mean_absolute_error(y_val, y_persistence)
                persistence_rmse = np.sqrt(mean_squared_error(y_val, y_persistence))

                result = {
                    "metric": metric,
                    "horizon": horizon,
                    "train_rows": len(X_train),
                    "val_rows": len(X_val),
                    "best_iteration": model.best_iteration,
                    "xgb_mae": round(mae, 6),
                    "xgb_rmse": round(rmse, 6),
                    "persistence_mae": round(persistence_mae, 6),
                    "persistence_rmse": round(persistence_rmse, 6),
                    "beats_persistence": mae < persistence_mae,
                    "mae_improvement_pct": round(
                        (1 - mae / persistence_mae) * 100, 2
                    ) if persistence_mae > 0 else None,
                }
                results[model_key] = result

                # Clean up temporary target column
                featured_df.drop(columns=[target_col], inplace=True)

                if verbose:
                    status = ">> BEATS" if result["beats_persistence"] else "!! LOSES TO"
                    print(
                        f"  {metric:>30s} @ {horizon:>5d}m | "
                        f"XGB MAE={mae:.6f}  Persist MAE={persistence_mae:.6f} | "
                        f"{status} persistence"
                        + (f" by {result['mae_improvement_pct']:+.1f}%"
                           if result['mae_improvement_pct'] is not None else "")
                    )

        if verbose:
            n_trained = len(self.models)
            n_beats = sum(1 for r in results.values() if r["beats_persistence"])
            print("-" * 70)
            print(f"Trained {n_trained} models. {n_beats}/{n_trained} beat persistence baseline.")
            n_loses = n_trained - n_beats
            if n_loses > 0:
                print(f"  WARNING: {n_loses} model(s) do NOT beat persistence.")

        self._train_metadata = {
            "n_models": len(self.models),
            "results": {f"{k[0]}@{k[1]}": v for k, v in results.items()},
        }

        return self._train_metadata

    # =================================================================
    # FORECASTING
    # =================================================================

    def forecast(
        self,
        recent_history: pd.DataFrame,
        timestamp_col: str = "Timestamp",
    ) -> dict[int, dict[str, float]]:
        """
        Produce multi-horizon forecasts from recent telemetry history.

        The input should contain enough recent history to compute all
        lag and rolling features (at least 60 rows / 60 minutes for
        1-minute resolution data).

        Returns:
            Dict keyed by horizon (minutes) → dict of {metric_key: predicted_value}.
            Each inner dict is directly passable to twin.ingest_telemetry().

            Example:
                {
                    20:   {"cpu_cores_utilization": 3.42, "memory_utilization": 72.1, ...},
                    240:  {"cpu_cores_utilization": 1.85, ...},
                    1440: {"cpu_cores_utilization": 0.91, ...},
                }

        NOTE ON HORIZON ACCURACY:
            The 20-min forecast will be sharp; the 24-hr forecast will
            be fuzzier and tend toward the mean.  See module docstring.
        """
        if not self.models:
            raise RuntimeError("No trained models. Call train() first.")

        # Engineer features on the recent history
        featured = self.engineer_features(recent_history, self.metrics, timestamp_col)
        feature_cols = self._build_feature_columns()

        # Use the LAST row (most recent observation) as the feature vector
        if len(featured) < max(max(LAG_STEPS), max(ROLLING_WINDOWS)) + 1:
            logger.warning(
                f"Input has only {len(recent_history)} rows; features from "
                f"early lags/windows may be based on partial history."
            )

        last_row = featured.iloc[[-1]][feature_cols]

        # Handle any NaN in features (fill with 0 — conservative fallback)
        if last_row.isnull().any(axis=1).iloc[0]:
            n_nan = last_row.isnull().sum().sum()
            logger.warning(f"Feature vector has {n_nan} NaN values; filling with 0.")
            last_row = last_row.fillna(0)

        forecasts: dict[int, dict[str, float]] = {}

        for horizon in self.horizons:
            horizon_forecast: dict[str, float] = {}

            for metric in self.metrics:
                model_key = (metric, horizon)
                model = self.models.get(model_key)

                if model is None:
                    # Fall back to current value if model wasn't trained
                    logger.warning(
                        f"No model for {model_key}; using current value as forecast."
                    )
                    current_val = featured[metric].iloc[-1]
                    horizon_forecast[metric] = float(current_val)
                    continue

                pred = model.predict(last_row)
                # Clamp to non-negative (raw metrics can't be negative)
                horizon_forecast[metric] = float(max(0.0, pred[0]))

            forecasts[horizon] = horizon_forecast

        return forecasts

    def forecast_with_confidence(
        self,
        recent_history: pd.DataFrame,
        timestamp_col: str = "Timestamp",
        lower_quantile: float = 0.1,
        upper_quantile: float = 0.9,
    ) -> dict[int, dict[str, dict[str, float]]]:
        """
        Produce multi-horizon forecasts with confidence intervals.

        Uses XGBoost's quantile regression to produce lower and upper
        bounds alongside the point forecast.

        Returns:
            Dict keyed by horizon → {metric: {"point": v, "lower": v, "upper": v}}.

        NOTE: This requires separate quantile models to be trained.
        If quantile models are not available, falls back to the point
        forecast with None for bounds.
        """
        # Get point forecasts
        point_forecasts = self.forecast(recent_history, timestamp_col)

        # Engineer features for quantile prediction
        featured = self.engineer_features(recent_history, self.metrics, timestamp_col)
        feature_cols = self._build_feature_columns()
        last_row = featured.iloc[[-1]][feature_cols].fillna(0)

        result: dict[int, dict[str, dict[str, float]]] = {}

        for horizon in self.horizons:
            horizon_result: dict[str, dict[str, float]] = {}

            for metric in self.metrics:
                point_val = point_forecasts[horizon][metric]

                # Check for quantile models
                lower_key = (metric, horizon, "lower")
                upper_key = (metric, horizon, "upper")

                lower_model = self.models.get(lower_key)
                upper_model = self.models.get(upper_key)

                if lower_model and upper_model:
                    lower_val = float(max(0.0, lower_model.predict(last_row)[0]))
                    upper_val = float(max(0.0, upper_model.predict(last_row)[0]))
                else:
                    lower_val = None
                    upper_val = None

                horizon_result[metric] = {
                    "point": point_val,
                    "lower": lower_val,
                    "upper": upper_val,
                }

            result[horizon] = horizon_result

        return result

    def train_quantile_models(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "Timestamp",
        val_fraction: float = 0.2,
        lower_quantile: float = 0.1,
        upper_quantile: float = 0.9,
        verbose: bool = True,
    ) -> None:
        """
        Train separate quantile models for confidence intervals.

        These are stored alongside point-forecast models with tuple keys
        like (metric, horizon, "lower") and (metric, horizon, "upper").
        """
        if verbose:
            print(f"Training quantile models (α={lower_quantile}, {upper_quantile})...")

        featured_df = self.engineer_features(df, self.metrics, timestamp_col)
        feature_cols = self._build_feature_columns()

        max_lookback = max(max(LAG_STEPS), max(ROLLING_WINDOWS))
        featured_df = featured_df.iloc[max_lookback:].copy()

        split_idx = int(len(featured_df) * (1 - val_fraction))

        for metric in self.metrics:
            for horizon in self.horizons:
                target_col = f"_target_{metric}_{horizon}"
                featured_df[target_col] = featured_df[metric].shift(-horizon)

                train_data = featured_df.iloc[:split_idx].dropna(subset=[target_col])
                val_data = featured_df.iloc[split_idx:].dropna(subset=[target_col])

                if len(train_data) < 50 or len(val_data) < 10:
                    continue

                X_train = train_data[feature_cols]
                y_train = train_data[target_col]
                X_val = val_data[feature_cols]
                y_val = val_data[target_col]

                for quantile, label in [
                    (lower_quantile, "lower"),
                    (upper_quantile, "upper"),
                ]:
                    q_params = dict(self.xgb_params)
                    q_params["objective"] = "reg:quantileerror"
                    q_params["quantile_alpha"] = quantile

                    model = xgb.XGBRegressor(
                        **q_params,
                        early_stopping_rounds=self.early_stopping_rounds,
                    )
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        verbose=False,
                    )
                    self.models[(metric, horizon, label)] = model

                featured_df.drop(columns=[target_col], inplace=True)

                if verbose:
                    print(f"  {metric:>30s} @ {horizon:>5d}m — quantile models trained")

        if verbose:
            print("Quantile model training complete.")

    # =================================================================
    # EVALUATION
    # =================================================================

    def evaluate(
        self,
        test_df: pd.DataFrame,
        timestamp_col: str = "Timestamp",
    ) -> pd.DataFrame:
        """
        Evaluate all trained models on a test set.

        For every (metric, horizon), computes:
          - XGBoost MAE and RMSE
          - Persistence baseline MAE and RMSE (predict y(t+h) = y(t))
          - Whether XGBoost beats persistence
          - Percentage improvement over persistence

        The persistence baseline is the single most important sanity
        check: if XGBoost can't beat "assume nothing changes," it adds
        no value for that metric/horizon.

        Args:
            test_df: Raw telemetry DataFrame (not seen during training).
            timestamp_col: Name of the timestamp column.

        Returns:
            DataFrame with one row per (metric, horizon) and columns for
            all error metrics plus the persistence comparison.
        """
        if not self.models:
            raise RuntimeError("No trained models. Call train() first.")

        featured_df = self.engineer_features(test_df, self.metrics, timestamp_col)
        feature_cols = self._build_feature_columns()

        max_lookback = max(max(LAG_STEPS), max(ROLLING_WINDOWS))
        featured_df = featured_df.iloc[max_lookback:].copy()

        rows = []

        for metric in self.metrics:
            for horizon in self.horizons:
                model_key = (metric, horizon)
                model = self.models.get(model_key)
                if model is None:
                    continue

                # Create target
                target_col = f"_target_{metric}_{horizon}"
                featured_df[target_col] = featured_df[metric].shift(-horizon)
                eval_df = featured_df.dropna(subset=[target_col])

                if len(eval_df) < 10:
                    logger.warning(f"Insufficient test data for {model_key}")
                    featured_df.drop(columns=[target_col], inplace=True)
                    continue

                X_test = eval_df[feature_cols]
                y_true = eval_df[target_col].values

                # XGBoost predictions
                y_pred = model.predict(X_test)

                # Persistence baseline: y_hat = current value at time t
                y_persistence = eval_df[metric].values

                # Compute metrics
                xgb_mae = mean_absolute_error(y_true, y_pred)
                xgb_rmse = np.sqrt(mean_squared_error(y_true, y_pred))

                persistence_mae = mean_absolute_error(y_true, y_persistence)
                persistence_rmse = np.sqrt(mean_squared_error(y_true, y_persistence))

                # MAPE (handle zero actuals gracefully)
                nonzero_mask = np.abs(y_true) > 1e-10
                if nonzero_mask.sum() > 0:
                    xgb_mape = np.mean(
                        np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask])
                               / y_true[nonzero_mask])
                    ) * 100
                else:
                    xgb_mape = None

                beats = xgb_mae < persistence_mae
                improvement_pct = (
                    round((1 - xgb_mae / persistence_mae) * 100, 2)
                    if persistence_mae > 0 else None
                )

                rows.append({
                    "metric": metric,
                    "horizon_min": horizon,
                    "xgb_mae": round(xgb_mae, 6),
                    "xgb_rmse": round(xgb_rmse, 6),
                    "xgb_mape": round(xgb_mape, 2) if xgb_mape is not None else None,
                    "persistence_mae": round(persistence_mae, 6),
                    "persistence_rmse": round(persistence_rmse, 6),
                    "beats_persistence": beats,
                    "mae_improvement_pct": improvement_pct,
                    "n_samples": len(eval_df),
                })

                featured_df.drop(columns=[target_col], inplace=True)

        result_df = pd.DataFrame(rows)

        # Surface models that LOSE to persistence — this is the most
        # important signal for the user to act on.
        losers = result_df[~result_df["beats_persistence"]]
        if len(losers) > 0:
            logger.warning(
                f"{len(losers)} model(s) do NOT beat persistence baseline. "
                f"These add no value over a naive 'no change' forecast:"
            )
            for _, row in losers.iterrows():
                logger.warning(
                    f"  {row['metric']} @ {row['horizon_min']}m: "
                    f"XGB MAE={row['xgb_mae']} vs Persist MAE={row['persistence_mae']}"
                )

        return result_df

    # =================================================================
    # FEATURE IMPORTANCE
    # =================================================================

    def get_feature_importance(
        self,
        metric: str,
        horizon: int,
        importance_type: str = "gain",
        top_n: int = 20,
    ) -> dict[str, float]:
        """
        Get sorted feature importances for a specific model.

        Args:
            metric: The metric name (e.g. "cpu_cores_utilization").
            horizon: The horizon in minutes (e.g. 20).
            importance_type: "gain", "weight", or "cover".
            top_n: Return only the top N features.

        Returns:
            Dict of {feature_name: importance_score}, sorted descending.
        """
        model_key = (metric, horizon)
        model = self.models.get(model_key)
        if model is None:
            raise KeyError(f"No trained model for {model_key}")

        booster = model.get_booster()
        importance = booster.get_score(importance_type=importance_type)

        # Map feature indices (f0, f1, ...) back to feature names
        feature_cols = self._build_feature_columns()
        named_importance = {}
        for feat_key, score in importance.items():
            # XGBoost may use 'f0', 'f1', ... or actual names
            if feat_key.startswith("f") and feat_key[1:].isdigit():
                idx = int(feat_key[1:])
                if idx < len(feature_cols):
                    named_importance[feature_cols[idx]] = score
            else:
                named_importance[feat_key] = score

        # Sort by importance descending
        sorted_importance = dict(
            sorted(named_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        )

        return sorted_importance

    # =================================================================
    # PERSISTENCE (SAVE / LOAD)
    # =================================================================

    def save(self, path: str) -> None:
        """
        Save all trained models and metadata to a directory.

        Creates a directory structure:
            path/
                metadata.json   — horizons, metrics, params, training info
                models/
                    cpu_cores_utilization_20.json
                    cpu_cores_utilization_240.json
                    ...

        All 27 models (9 metrics × 3 horizons) are saved individually
        using XGBoost's native JSON format for portability.
        """
        save_dir = Path(path)
        model_dir = save_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save each model
        model_manifest = {}
        for key, model in self.models.items():
            if len(key) == 2:
                metric, horizon = key
                filename = f"{metric}_{horizon}.json"
                manifest_key = f"{metric}@{horizon}"
            elif len(key) == 3:
                metric, horizon, quantile_label = key
                filename = f"{metric}_{horizon}_{quantile_label}.json"
                manifest_key = f"{metric}@{horizon}@{quantile_label}"
            else:
                continue

            model_path = model_dir / filename
            model.save_model(str(model_path))
            model_manifest[manifest_key] = filename

        # Save metadata
        metadata = {
            "horizons": self.horizons,
            "metrics": self.metrics,
            "xgb_params": self.xgb_params,
            "early_stopping_rounds": self.early_stopping_rounds,
            "model_manifest": model_manifest,
            "n_models": len(self.models),
            "train_metadata": self._train_metadata,
        }

        with open(save_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved {len(self.models)} models to {save_dir}")

    @classmethod
    def load(cls, path: str) -> "MetricForecaster":
        """
        Load a saved MetricForecaster from a directory.

        Args:
            path: Directory containing metadata.json and models/.

        Returns:
            A MetricForecaster instance with all models loaded and
            ready for forecast().
        """
        save_dir = Path(path)

        with open(save_dir / "metadata.json", "r") as f:
            metadata = json.load(f)

        forecaster = cls(
            horizons=metadata["horizons"],
            metrics=metadata["metrics"],
            xgb_params=metadata["xgb_params"],
            early_stopping_rounds=metadata.get("early_stopping_rounds", 20),
        )
        forecaster._train_metadata = metadata.get("train_metadata", {})

        model_dir = save_dir / "models"
        for manifest_key, filename in metadata["model_manifest"].items():
            parts = manifest_key.split("@")
            if len(parts) == 2:
                metric, horizon = parts[0], int(parts[1])
                key = (metric, horizon)
            elif len(parts) == 3:
                metric, horizon, label = parts[0], int(parts[1]), parts[2]
                key = (metric, horizon, label)
            else:
                continue

            model = xgb.XGBRegressor()
            model.load_model(str(model_dir / filename))
            forecaster.models[key] = model

        logger.info(f"Loaded {len(forecaster.models)} models from {save_dir}")
        return forecaster

    # =================================================================
    # DIAGNOSTICS
    # =================================================================

    def summary(self) -> str:
        """Return a human-readable summary of the forecaster state."""
        lines = [
            "MetricForecaster Summary",
            "=" * 50,
            f"  Metrics:  {len(self.metrics)}",
            f"  Horizons: {self.horizons} minutes",
            f"  Models:   {len(self.models)} trained",
            "",
        ]

        if self._train_metadata and "results" in self._train_metadata:
            lines.append("  Training Results:")
            lines.append(f"  {'Metric':>30s} {'Hz':>6s} {'XGB MAE':>10s} "
                         f"{'Pers MAE':>10s} {'Beats?':>7s} {'Impr%':>7s}")
            lines.append("  " + "-" * 74)

            for key, r in self._train_metadata["results"].items():
                beats = "YES" if r["beats_persistence"] else "NO"
                impr = f"{r['mae_improvement_pct']:+.1f}%" if r.get("mae_improvement_pct") is not None else "N/A"
                lines.append(
                    f"  {r['metric']:>30s} {r['horizon']:>5d}m "
                    f"{r['xgb_mae']:>10.6f} {r['persistence_mae']:>10.6f} "
                    f"{beats:>7s} {impr:>7s}"
                )

        return "\n".join(lines)


# =========================================================================
# CONVENIENCE: CLI entry point for quick testing
# =========================================================================

if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "ews_telemetry_dataset.csv"

    print(f"Loading telemetry from: {csv_path}")
    df = pd.read_csv(csv_path)

    forecaster = MetricForecaster()
    results = forecaster.train(df, verbose=True)

    print()
    print(forecaster.summary())

    print()
    print("Generating forecasts from last 120 minutes of data...")
    recent = df.tail(120)
    forecasts = forecaster.forecast(recent)

    for horizon, horizon_forecast in forecasts.items():
        print(f"\n  Horizon: {horizon} minutes")
        for metric, value in horizon_forecast.items():
            print(f"    {metric:>30s}: {value:.6f}")

    # Save / Load round-trip test
    save_path = "_test_forecaster_save"
    print(f"\nSave/Load round-trip test → {save_path}")
    forecaster.save(save_path)
    loaded = MetricForecaster.load(save_path)
    loaded_forecasts = loaded.forecast(recent)

    # Verify forecasts match
    match = True
    for h in forecaster.horizons:
        for m in forecaster.metrics:
            orig = forecasts[h][m]
            load = loaded_forecasts[h][m]
            if abs(orig - load) > 1e-6:
                print(f"  MISMATCH: {m}@{h}: {orig} vs {load}")
                match = False

    print(f"  Save/Load round-trip: {'✓ PASS' if match else '✗ FAIL'}")

    # Cleanup
    import shutil
    shutil.rmtree(save_path, ignore_errors=True)
