"""
Central configuration for the Outage Triage System.

All paths, column groups, and hyper-parameters live here so the pipeline and the
real-time scoring service share a single source of truth.
"""
from __future__ import annotations
import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE = r"c:\Users\manish.bisht\Downloads\python\data visualization"
# Labeled service telemetry (the ONLY file that has matching outage labels).
TARGET_CSV = os.path.join(BASE, "aggregated_data_ap-spgw-routing-proxy_1_may_to_15_june.csv")
LABELS_XLSX = os.path.join(BASE, "master-data-outages-updated-5june 1.xlsx")
# Folder of peer-service telemetry (UNLABELED). Optional richer "normal".
PEER_CSV_DIR = os.path.join(BASE, "csv")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
ARTIFACT_DIR = os.path.join(HERE, "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
# Time / causality
# --------------------------------------------------------------------------- #
TIME_COL = "date_time"
TIME_FMT = "%d-%m-%Y %H:%M"
GAP_MINUTES = 1                  # > this => new "block" (rolling never crosses gaps)
ROLL_WINDOWS = (5, 15, 30)       # causal rolling windows (minutes)

# --------------------------------------------------------------------------- #
# Label parsing
# --------------------------------------------------------------------------- #
OUTAGE_COL = "outage"
OUTAGE_POSITIVE = "yes"

# --------------------------------------------------------------------------- #
# Metric groups
# --------------------------------------------------------------------------- #
# Metrics we deseasonalize + build residuals on (bad-when-high health signals
# plus volume signals whose DROP indicates silent/availability outages).
KEY_METRICS = [
    "totalRequest", "errorCount", "errorRate", "http_status_5xx",
    "http_status_200", "http_failed_transaction_rate", "client_total_transactions",
    "avgRespTime", "maxRespTime", "latencyPercentile95", "latencyPercentile99",
    "cpuCoresUtilization", "memoryUtilization", "latency_spread",
]
# One-step-ahead forecast targets for the forecast-residual detector.
FORECAST_TARGETS = [
    "latencyPercentile99", "errorRate", "cpuCoresUtilization",
    "totalRequest", "memoryUtilization", "http_status_5xx",
]
FORECAST_LAGS = (1, 2, 3, 5)
# Volume metric whose seasonal DROP defines "silence" (availability loss).
VOLUME_METRIC = "totalRequest"

# --------------------------------------------------------------------------- #
# Forecast layer (Holt-Winters multi-horizon early warning) — pushes recall by
# firing when the system stops tracking its own t+1..15 forecast envelope.
# --------------------------------------------------------------------------- #
FORECAST_SEASON = 1440           # daily seasonal period at 1-min cadence
FORECAST_HORIZONS = (1, 5, 10, 15)   # multi-step "hybrid window" forecast offsets
HW_ALPHA = 0.20                  # level smoothing
HW_BETA = 0.02                   # trend smoothing
HW_GAMMA = 0.10                  # seasonal smoothing

# Normally-coupled metric pairs; a correlation breakdown signals an outage.
COUPLED_PAIRS = [
    ("totalRequest", "cpuCoresUtilization"),
    ("totalRequest", "errorCount"),
    ("totalRequest", "avgRespTime"),
]

# --------------------------------------------------------------------------- #
# Ensemble / scoring
# --------------------------------------------------------------------------- #
SMOOTH_SPAN = 5                  # causal EWMA span for temporal smoothing
PERSISTENCE_K = 3                # consecutive alert-minutes required to "confirm"
LOF_PCA_DIMS = 15                # PCA dims for distance-based detectors (curse-of-dim fix)
PCA_VAR = 0.95                   # variance kept by the PCA reconstruction detector

# --------------------------------------------------------------------------- #
# Operational thresholds
# --------------------------------------------------------------------------- #
# Alert budget = fraction of minutes we are willing to alert on. Threshold is set
# from the NORMAL score distribution to hit this budget (NEVER from labels).
ALERT_BUDGET = 0.01              # 1% of minutes -> ~14 alerts/day at 1-min cadence
TOPK_PERCENTS = (0.5, 1.0, 2.0, 5.0, 10.0)
LEADTIME_LOOKBACK = 30           # minutes before onset to credit early warning
OUTAGE_WINDOW_GAP = 5            # minutes gap that separates two outage windows

# --------------------------------------------------------------------------- #
# Model 5 tuning experiment — match the V3 detector aggressiveness so the
# recall comparison is fair (same split, same budget, same contamination).
# --------------------------------------------------------------------------- #
IF_CONTAMINATION = 0.027         # V3 sets contamination ~ outage base rate (was "auto")
# fixed-split dates (their evaluation): train < TEST_START, test in [TEST_START, TEST_END)
FIXED_TRAIN_END = "2026-05-22"
FIXED_TEST_END = "2026-06-06"

