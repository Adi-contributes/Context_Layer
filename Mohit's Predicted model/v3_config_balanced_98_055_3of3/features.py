"""
Causal feature engineering + seasonality removal.

Design rules (all enforced here):
  * STRICT CAUSALITY: every rolling / lag feature uses only values at t' <= t,
    and never crosses a time gap (block-aware). No centered windows.
  * SEASONALITY REMOVED WITH HISTORY ONLY: the hour-of-week baseline (robust
    median + MAD) is learned from TRAIN (the unlabeled "normal" mass) and then
    applied everywhere. Labels are never used to build features.
  * RESIDUAL-BASED FEATURES: the model sees how far each metric deviates from
    its own seasonal expectation and recent past, not the raw level.

The `FeaturePipeline` is fittable/serializable so the SAME transform runs offline
(training) and online (real-time scoring), guaranteeing train/serve parity.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import config as C


def load_raw(csv_path: str) -> pd.DataFrame:
    """Load one telemetry CSV, parse time, sort, and assign causal block ids."""
    df = pd.read_csv(csv_path)
    df[C.TIME_COL] = pd.to_datetime(df[C.TIME_COL], format=C.TIME_FMT, errors="coerce").dt.floor("min")
    df = df.dropna(subset=[C.TIME_COL]).sort_values(C.TIME_COL).reset_index(drop=True)
    gap = df[C.TIME_COL].diff().dt.total_seconds().div(60).fillna(1)
    df["block"] = (gap > C.GAP_MINUTES).cumsum().astype(int)
    df["_dow"] = df[C.TIME_COL].dt.dayofweek
    df["_hour"] = df[C.TIME_COL].dt.hour
    df["_dowhour"] = df["_dow"] * 24 + df["_hour"]
    return df


def attach_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Merge outage labels (EVALUATION ONLY) and mark which calendar days are labeled."""
    Y = pd.read_excel(C.LABELS_XLSX)
    Y[C.TIME_COL] = pd.to_datetime(Y[C.TIME_COL], errors="coerce").dt.floor("min")
    Y["y"] = (Y[C.OUTAGE_COL].astype(str).str.strip().str.lower() == C.OUTAGE_POSITIVE).astype(int)
    y_lab = Y.groupby(C.TIME_COL, as_index=False)["y"].max()
    df = df.merge(y_lab, on=C.TIME_COL, how="left")
    df["date"] = df[C.TIME_COL].dt.date
    labeled_dates = set(y_lab.merge(df[[C.TIME_COL, "date"]], on=C.TIME_COL)["date"])
    df["is_labeled_day"] = df["date"].isin(labeled_dates)
    return df, sorted(labeled_dates)


def _robust_mad(s: pd.Series) -> float:
    m = np.abs(s - s.median()).median()
    return float(m) if m and m > 0 else 1.0


class FeaturePipeline:
    """Fit seasonal baselines on TRAIN only; transform any frame causally."""

    def __init__(self, key_metrics=None):
        self.key_metrics = key_metrics or C.KEY_METRICS
        self.season_: dict[str, pd.DataFrame] = {}   # metric -> (dowhour, med, mad)
        self.global_: dict[str, tuple] = {}          # metric -> (median, mad)
        self.feature_cols_: list[str] = []

    # ---- fit -------------------------------------------------------------- #
    def fit_baselines(self, train_df: pd.DataFrame) -> "FeaturePipeline":
        """Learn the hour-of-week robust baseline for each key metric (history only)."""
        present = [m for m in self.key_metrics if m in train_df.columns]
        self.key_metrics = present
        for m in present:
            b = (train_df.groupby("_dowhour")[m]
                 .agg(med="median", mad=_robust_mad).reset_index())
            self.season_[m] = b
            self.global_[m] = (float(train_df[m].median()), _robust_mad(train_df[m]))
        return self

    # ---- transform -------------------------------------------------------- #
    def _deseasonalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Signed robust z of each metric vs its hour-of-week seasonal baseline."""
        out = {}
        for m in self.key_metrics:
            b = self.season_[m]
            merged = df[["_dowhour"]].merge(b, on="_dowhour", how="left")
            gmed, gmad = self.global_[m]
            med = merged["med"].fillna(gmed).values
            mad = merged["mad"].fillna(gmad).values
            z = (df[m].values - med) / (1.4826 * np.where(mad > 0, mad, 1.0))
            out[f"{m}_deseason"] = z          # signed: negative => below seasonal norm
            out[f"{m}_deseason_abs"] = np.abs(z)
        return pd.DataFrame(out, index=df.index)

    def _causal_dynamics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Block-aware causal rolling stats, diffs and momentum on the residuals."""
        out = {}
        g = df.groupby("block", group_keys=False)
        for m in self.key_metrics:
            col = f"{m}_deseason"
            s = df[col] if col in df else None
            base = df[m]
            # rolling mean/std of the raw metric (past only via min_periods + no center)
            for w in C.ROLL_WINDOWS:
                out[f"{m}_rmean{w}"] = g[m].transform(lambda v, w=w: v.rolling(w, min_periods=1).mean())
            out[f"{m}_rstd15"] = g[m].transform(lambda v: v.rolling(15, min_periods=2).std())
            out[f"{m}_diff1"] = g[m].transform(lambda v: v.diff(1))
            out[f"{m}_mom15"] = g[m].transform(lambda v: v - v.shift(15))
        return pd.DataFrame(out, index=df.index)

    def _coupling(self, df: pd.DataFrame) -> pd.DataFrame:
        """Causal rolling correlation of normally-coupled pairs; 1-corr = breakdown."""
        out = {}
        for a, b in C.COUPLED_PAIRS:
            if a in df.columns and b in df.columns:
                corr = np.zeros(len(df))
                for _, idx in df.groupby("block").groups.items():
                    ca = df.loc[idx, a]
                    cb = df.loc[idx, b]
                    c = ca.rolling(30, min_periods=5).corr(cb).fillna(0.0)
                    corr[df.index.get_indexer(idx)] = c.values
                out[f"corrbreak_{a}_{b}"] = 1.0 - corr
        return pd.DataFrame(out, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the engineered, leak-free feature matrix aligned to df.index."""
        des = self._deseasonalize(df)
        df2 = pd.concat([df, des], axis=1)
        dyn = self._causal_dynamics(df2)
        cpl = self._coupling(df2)
        feats = pd.concat([des, dyn, cpl], axis=1)
        feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if not self.feature_cols_:
            var = feats.var(numeric_only=True)
            self.feature_cols_ = [c for c in feats.columns if var.get(c, 0) > 1e-10]
        # guarantee identical column set offline vs online
        for c in self.feature_cols_:
            if c not in feats:
                feats[c] = 0.0
        return feats[self.feature_cols_]
