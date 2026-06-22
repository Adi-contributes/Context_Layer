"""
LSTM Autoencoder — Unsupervised Anomaly Detector for Server Telemetry.

TRIAL MODE — Standalone file.  Does NOT import or modify any other project
module.  Run this file directly to train, evaluate, and inspect results:

    python lstm_autoencoder.py

ARCHITECTURE:
    Encoder:  LSTM layers compress a sliding window of multivariate telemetry
              into a fixed-size latent vector.
    Decoder:  LSTM layers reconstruct the original window from the latent
              vector.

    Normal data  → low reconstruction error
    Anomalous data → high reconstruction error

    Per-metric reconstruction error is preserved so you can see WHICH metric
    is behaving abnormally (root-cause attribution).

DATA CONTRACT:
    Input:  ews_telemetry_dataset.csv  (10 080 rows, 1-min resolution)
    Metrics used:  The same 9 forecastable metrics from metric_forecaster.py
    Labels used:   Outage_Flag column — used ONLY for evaluation, NEVER for
                   training.  The model is fully unsupervised.

DESIGN DECISIONS:
    - Window size = 30 minutes.  Long enough to capture ramp-up patterns,
      short enough to stay within the temporal footprint of the dataset.
    - Training set = rows where Outage_Flag == 0 (we only teach the model
      what "normal" looks like).  This is standard practice for reconstruction-
      based anomaly detection — it doesn't use the label for learning, only
      for filtering noise out of the training set.
    - Anomaly threshold = mean + 3*std of the training reconstruction errors.
      Conservative default; tunable.
    - Per-metric error output makes this directly compatible with the
      Digital Twin's stress-score ingestion format for future integration.
"""

import os
import json
import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger(__name__)

# =========================================================================
# CONSTANTS
# =========================================================================

METRICS = [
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

# Sliding window size in timesteps (each timestep = 1 minute)
WINDOW_SIZE = 30

# Model hyperparameters
HIDDEN_DIM = 64
LATENT_DIM = 32
NUM_LAYERS = 2
DROPOUT = 0.1

# Training hyperparameters
EPOCHS = 80
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
TRAIN_SPLIT = 0.8          # fraction of normal data used for training
ANOMALY_SIGMA = 3.0        # threshold = mean + ANOMALY_SIGMA * std

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================================
# DATASET
# =========================================================================

class TelemetryWindowDataset(Dataset):
    """
    Converts a (N, num_features) numpy array into overlapping sliding windows
    of shape (window_size, num_features).
    """

    def __init__(self, data: np.ndarray, window_size: int = WINDOW_SIZE):
        self.window_size = window_size
        self.data = data
        self.num_windows = len(data) - window_size + 1

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> torch.Tensor:
        window = self.data[idx : idx + self.window_size]
        return torch.tensor(window, dtype=torch.float32)


# =========================================================================
# MODEL
# =========================================================================

class LSTMEncoder(nn.Module):
    """Encodes a (window_size, num_features) sequence into a latent vector."""

    def __init__(self, num_features: int, hidden_dim: int, latent_dim: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_latent = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window_size, num_features)
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers, batch, hidden_dim) — take the last layer
        last_hidden = h_n[-1]  # (batch, hidden_dim)
        latent = self.fc_latent(last_hidden)  # (batch, latent_dim)
        return latent


class LSTMDecoder(nn.Module):
    """Decodes a latent vector back into a (window_size, num_features) sequence."""

    def __init__(self, num_features: int, hidden_dim: int, latent_dim: int,
                 num_layers: int, dropout: float, window_size: int):
        super().__init__()
        self.window_size = window_size
        self.fc_expand = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim, num_features)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: (batch, latent_dim)
        expanded = self.fc_expand(latent)  # (batch, hidden_dim)
        # Repeat across window_size to create decoder input
        decoder_input = expanded.unsqueeze(1).repeat(1, self.window_size, 1)
        # decoder_input: (batch, window_size, hidden_dim)
        decoded, _ = self.lstm(decoder_input)
        # decoded: (batch, window_size, hidden_dim)
        output = self.fc_out(decoded)  # (batch, window_size, num_features)
        return output


class LSTMAutoencoder(nn.Module):
    """
    Full LSTM Autoencoder.

    Input:  (batch, window_size, num_features)
    Output: (batch, window_size, num_features)  — the reconstruction

    The bottleneck latent vector forces the model to learn a compressed
    representation of "normal" multivariate temporal patterns.
    """

    def __init__(self, num_features: int = len(METRICS),
                 hidden_dim: int = HIDDEN_DIM,
                 latent_dim: int = LATENT_DIM,
                 num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT,
                 window_size: int = WINDOW_SIZE):
        super().__init__()
        self.encoder = LSTMEncoder(num_features, hidden_dim, latent_dim,
                                    num_layers, dropout)
        self.decoder = LSTMDecoder(num_features, hidden_dim, latent_dim,
                                    num_layers, dropout, window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction


# =========================================================================
# DATA LOADING & PREPROCESSING
# =========================================================================

def load_and_preprocess(
    csv_path: str = "datasets/ews_telemetry_dataset.csv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, RobustScaler]:
    """
    Load the telemetry CSV file and return scaled arrays.

    Returns:
        normal_data:  (N_normal, 9) scaled values for Outage_Flag == 0
        all_data:     (N_all, 9) scaled values for the full dataset
        outage_flags: (N_all,) binary labels (for evaluation ONLY)
        scaler:       fitted RobustScaler for inverse-transforming later
    """
    df = pd.read_csv(csv_path, parse_dates=["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    outage_flags = df["Outage_Flag"].values.astype(int)
    raw = df[METRICS].values.astype(np.float64)

    # ---- log1p transform ----
    # Several metrics have extreme skew with zero IQR:
    #   net_rx_bytes_per_second:  0 at 75th pctile, max 100M
    #   avg_db_resp_time:         0 at 75th pctile, max ~5000
    #   net_errors_per_second:    0 at 75th pctile, max 5000
    # RobustScaler alone can't fix this (IQR=0 → scale=1 → raw values
    # dominate the loss at ~34 billion).  log1p compresses the dynamic
    # range so all features contribute equally.
    log_transformed = np.log1p(raw)

    # ---- Scaling ----
    # After log1p, RobustScaler works correctly because features now
    # have meaningful IQR values.
    scaler = RobustScaler()
    scaled_all = scaler.fit_transform(log_transformed)

    # Normal data = everything EXCEPT outage rows
    normal_mask = outage_flags == 0
    scaled_normal = scaled_all[normal_mask]

    print(f"[DATA] Total rows: {len(df)}")
    print(f"[DATA] Normal rows (Outage_Flag=0): {normal_mask.sum()}")
    print(f"[DATA] Outage rows (Outage_Flag=1): {(~normal_mask).sum()}")
    print(f"[DATA] Features: {len(METRICS)}")

    return scaled_normal, scaled_all, outage_flags, scaler


# =========================================================================
# TRAINING
# =========================================================================

def train_model(
    model: LSTMAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
) -> Dict[str, List[float]]:
    """
    Train the autoencoder on normal data only.

    Returns a history dict with 'train_loss' and 'val_loss' per epoch.
    """
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    EARLY_STOP_PATIENCE = 15

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = batch.to(DEVICE)
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        avg_train = np.mean(train_losses)

        # --- Validate ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                reconstruction = model(batch)
                loss = criterion(reconstruction, batch)
                val_losses.append(loss.item())

        avg_val = np.mean(val_losses)
        scheduler.step(avg_val)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        # --- Early stopping ---
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  |  "
                  f"Train Loss: {avg_train:.6f}  |  "
                  f"Val Loss: {avg_val:.6f}  |  "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  Early stopping at epoch {epoch} "
                  f"(val loss didn't improve for {EARLY_STOP_PATIENCE} epochs)")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(DEVICE)

    return history


# =========================================================================
# ANOMALY SCORING
# =========================================================================

def compute_anomaly_scores(
    model: LSTMAutoencoder,
    data: np.ndarray,
    window_size: int = WINDOW_SIZE,
    batch_size: int = BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Score every window in `data`.

    Returns:
        total_scores:     (num_windows,) total reconstruction error per window
        per_metric_scores: (num_windows, num_features) error broken down by metric
    """
    model.eval()
    dataset = TelemetryWindowDataset(data, window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_total = []
    all_per_metric = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            reconstruction = model(batch)
            # Per-metric error: mean over the time axis per feature
            # (batch, window_size, num_features) → (batch, num_features)
            per_metric = (batch - reconstruction).pow(2).mean(dim=1)
            # Total error: sum across features
            total = per_metric.sum(dim=1)

            all_total.append(total.cpu().numpy())
            all_per_metric.append(per_metric.cpu().numpy())

    total_scores = np.concatenate(all_total)
    per_metric_scores = np.concatenate(all_per_metric)

    return total_scores, per_metric_scores


def compute_threshold(
    train_scores: np.ndarray,
    sigma: float = ANOMALY_SIGMA,
) -> float:
    """
    Compute the anomaly threshold from training set reconstruction errors.
    threshold = mean + sigma * std
    """
    mu = train_scores.mean()
    std = train_scores.std()
    threshold = mu + sigma * std
    print(f"\n[THRESHOLD] Mean train error: {mu:.6f}")
    print(f"[THRESHOLD] Std train error:  {std:.6f}")
    print(f"[THRESHOLD] Threshold ({sigma} sigma):  {threshold:.6f}")
    return threshold


# =========================================================================
# EVALUATION & VISUALIZATION (text-based, no matplotlib dependency)
# =========================================================================

def evaluate_on_full_dataset(
    model: LSTMAutoencoder,
    all_data: np.ndarray,
    outage_flags: np.ndarray,
    threshold: float,
    window_size: int = WINDOW_SIZE,
) -> pd.DataFrame:
    """
    Run anomaly detection on the full dataset and compare with Outage_Flag.

    For each window, the window is labeled "outage" if ANY row in the window
    has Outage_Flag == 1.

    Returns a DataFrame with scores and labels for analysis.
    """
    total_scores, per_metric_scores = compute_anomaly_scores(
        model, all_data, window_size
    )

    # Build window-level outage labels
    num_windows = len(total_scores)
    window_has_outage = np.zeros(num_windows, dtype=int)
    for i in range(num_windows):
        if outage_flags[i : i + window_size].any():
            window_has_outage[i] = 1

    # Build results DataFrame
    results = pd.DataFrame({
        "window_idx": range(num_windows),
        "total_error": total_scores,
        "is_anomaly": (total_scores > threshold).astype(int),
        "has_outage": window_has_outage,
    })

    # Add per-metric columns
    for j, metric in enumerate(METRICS):
        results[f"err_{metric}"] = per_metric_scores[:, j]

    return results


def print_evaluation_report(results: pd.DataFrame, threshold: float):
    """Print a human-readable evaluation report."""

    anomalies = results[results["is_anomaly"] == 1]
    outage_windows = results[results["has_outage"] == 1]

    print("\n" + "=" * 70)
    print("  ANOMALY DETECTION RESULTS")
    print("=" * 70)

    print(f"\n  Total windows scored:     {len(results)}")
    print(f"  Anomalies detected:       {len(anomalies)}")
    print(f"  Outage windows (ground):  {len(outage_windows)}")
    print(f"  Threshold used:           {threshold:.6f}")

    # --- Detection of known outages ---
    if len(outage_windows) > 0:
        detected_outages = outage_windows[outage_windows["is_anomaly"] == 1]
        recall = len(detected_outages) / len(outage_windows) * 100
        print(f"\n  Outage detection rate:    {len(detected_outages)}/{len(outage_windows)} "
              f"({recall:.1f}%)")

    # --- Top anomalies with per-metric breakdown ---
    err_cols = [c for c in results.columns if c.startswith("err_")]
    metric_names_short = [c.replace("err_", "") for c in err_cols]

    print(f"\n  {'─' * 66}")
    print(f"  TOP 10 ANOMALOUS WINDOWS (by total reconstruction error)")
    print(f"  {'─' * 66}")

    top = results.nlargest(10, "total_error")
    for _, row in top.iterrows():
        print(f"\n  Window {int(row['window_idx']):>5d}  |  "
              f"Total Error: {row['total_error']:.4f}  |  "
              f"Outage: {'YES' if row['has_outage'] else 'no '}")

        # Find top 3 contributing metrics
        metric_errors = {m: row[f"err_{m}"] for m in METRICS}
        sorted_metrics = sorted(metric_errors.items(), key=lambda x: -x[1])
        for rank, (metric, err) in enumerate(sorted_metrics[:3], 1):
            bar_len = min(int(err * 10), 40)
            bar = "█" * bar_len
            print(f"         #{rank}  {metric:<30s}  {err:>8.4f}  {bar}")

    # --- False positive estimate ---
    false_positives = anomalies[anomalies["has_outage"] == 0]
    if len(anomalies) > 0:
        precision = (len(anomalies) - len(false_positives)) / len(anomalies) * 100
        print(f"\n  Potential false positives: {len(false_positives)}")
        print(f"  Precision estimate:       {precision:.1f}%")
        print(f"  (Note: some 'false positives' may be real pre-failure anomalies")
        print(f"   that didn't quite reach outage. Investigate manually.)")

    print(f"\n{'=' * 70}\n")


# =========================================================================
# MAIN — Run the full trial pipeline
# =========================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n" + "=" * 70)
    print("  LSTM AUTOENCODER — TRIAL MODE")
    print("  Unsupervised Anomaly Detection on Server Telemetry")
    print("=" * 70 + "\n")

    # 1. Load data
    print("[STEP 1] Loading and preprocessing data...")
    scaled_normal, scaled_all, outage_flags, scaler = load_and_preprocess()

    # 2. Split normal data into train/val
    split_idx = int(len(scaled_normal) * TRAIN_SPLIT)
    train_data = scaled_normal[:split_idx]
    val_data = scaled_normal[split_idx:]

    train_dataset = TelemetryWindowDataset(train_data, WINDOW_SIZE)
    val_dataset = TelemetryWindowDataset(val_data, WINDOW_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"[STEP 1] Train windows: {len(train_dataset)}, "
          f"Val windows: {len(val_dataset)}")

    # 3. Build model
    print(f"\n[STEP 2] Building LSTM Autoencoder...")
    model = LSTMAutoencoder()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[STEP 2] Parameters: {num_params:,}")
    print(f"[STEP 2] Device: {DEVICE}")

    # 4. Train
    print(f"\n[STEP 3] Training on normal data only...\n")
    history = train_model(model, train_loader, val_loader)

    # 5. Compute threshold from training scores
    print(f"\n[STEP 4] Computing anomaly threshold from training data...")
    train_total_scores, _ = compute_anomaly_scores(model, train_data)
    threshold = compute_threshold(train_total_scores)

    # 6. Evaluate on full dataset
    print(f"\n[STEP 5] Evaluating on full dataset (including outage rows)...")
    results = evaluate_on_full_dataset(
        model, scaled_all, outage_flags, threshold
    )
    print_evaluation_report(results, threshold)

    # 7. Save model + threshold for later use
    save_dir = Path("models")
    save_dir.mkdir(exist_ok=True)

    save_path = save_dir / "lstm_autoencoder_trial.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "threshold": threshold,
        "scaler_center": scaler.center_,
        "scaler_scale": scaler.scale_,
        "metrics": METRICS,
        "window_size": WINDOW_SIZE,
        "hidden_dim": HIDDEN_DIM,
        "latent_dim": LATENT_DIM,
        "num_layers": NUM_LAYERS,
        "history": history,
    }, save_path)
    print(f"[SAVED] Model + threshold → {save_path}")

    # Also save results CSV for manual inspection
    results_path = save_dir / "anomaly_scores_trial.csv"
    results.to_csv(results_path, index=False)
    print(f"[SAVED] Anomaly scores → {results_path}")

    print("\n  Trial complete. Inspect the scores and connect to the")
    print("  Digital Twin when you're satisfied with the results.\n")
