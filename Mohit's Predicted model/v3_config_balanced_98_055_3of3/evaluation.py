"""
Operational evaluation: the metrics that matter for outage triage.

  * Precision@K / Recall@K   - if on-call reviews the top-K% riskiest minutes,
                               how clean are they and how many outages are caught.
  * Mean Time To Detect      - minutes from each outage window's start until the
                               first confirmed alert inside it (operational SLA).
  * Recall within windows    - fraction of distinct outage windows that get at
                               least one alert (did we notice the incident at all).
  * PR-AUC                    - threshold-free ranking quality vs the 1.5% base rate.
  * Lead time                - minutes the risk crossed threshold BEFORE onset.

Validation = LEAVE-ONE-DAY-OUT over the labeled days. Detectors never train on
labels, so each labeled day is already fully out-of-fold; we therefore report
per-day (= per-fold) metrics and the macro average across folds, which is the
honest LODO estimate with zero temporal leakage.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C


def outage_windows(y: np.ndarray, times: np.ndarray, gap=C.OUTAGE_WINDOW_GAP):
    """Group consecutive positive minutes into (start_idx, end_idx) windows."""
    pos = np.where(y == 1)[0]
    if len(pos) == 0:
        return []
    windows = []
    start = prev = pos[0]
    for i in pos[1:]:
        if i - prev > gap:
            windows.append((start, prev))
            start = i
        prev = i
    windows.append((start, prev))
    return windows


def precision_recall_at_k(y: np.ndarray, risk: np.ndarray, k_pct: float):
    n = len(risk)
    m = max(1, int(n * k_pct / 100.0))
    idx = np.argsort(-risk)[:m]
    caught = int(y[idx].sum())
    P = int(y.sum())
    prec = caught / m
    rec = caught / P if P else np.nan
    base = y.mean()
    return dict(k_pct=k_pct, alerts=m, caught=caught, precision=prec,
                recall=rec, lift=(prec / base) if base else np.nan)


def mean_time_to_detect(y: np.ndarray, alert: np.ndarray, times: np.ndarray):
    """Avg minutes from window start to first alert within the window."""
    wins = outage_windows(y, times)
    if not wins:
        return np.nan, 0, 0
    ttds, detected = [], 0
    for (s, e) in wins:
        fired = np.where(alert[s:e + 1] == 1)[0]
        if len(fired):
            detected += 1
            mins = (times[s + fired[0]] - times[s]) / np.timedelta64(1, "m")
            ttds.append(float(mins))
    mttd = float(np.mean(ttds)) if ttds else np.nan
    return mttd, detected, len(wins)


def lead_time(y: np.ndarray, alert: np.ndarray, lookback=C.LEADTIME_LOOKBACK):
    """Minutes the alert fired BEFORE each window onset (0 if no pre-warning)."""
    wins = outage_windows(y, np.arange(len(y)))
    leads = []
    for (s, _e) in wins:
        lo = max(0, s - lookback)
        w = alert[lo:s]
        fired = np.where(w == 1)[0]
        leads.append((s - (lo + fired[0])) if len(fired) else 0)
    leads = np.array(leads) if leads else np.array([0])
    warned = int((leads > 0).sum())
    return dict(onsets=len(wins), warned=warned,
                median_lead=float(np.median(leads[leads > 0])) if warned else 0.0,
                max_lead=int(leads.max()) if len(leads) else 0)


def evaluate_day(y: np.ndarray, risk: np.ndarray, alert: np.ndarray, times: np.ndarray):
    base = y.mean()
    pr = average_precision_score(y, risk) if 0 < y.sum() < len(y) else np.nan
    roc = roc_auc_score(y, risk) if 0 < y.sum() < len(y) else np.nan
    mttd, det, nwin = mean_time_to_detect(y, alert, times)
    res = dict(minutes=len(y), positives=int(y.sum()), base_rate=base,
               pr_auc=pr, pr_lift=(pr / base) if base else np.nan, roc_auc=roc,
               windows=nwin, windows_detected=det,
               window_recall=(det / nwin) if nwin else np.nan, mttd_min=mttd)
    for kp in C.TOPK_PERCENTS:
        pk = precision_recall_at_k(y, risk, kp)
        res[f"prec@{kp}"] = pk["precision"]
        res[f"rec@{kp}"] = pk["recall"]
        res[f"lift@{kp}"] = pk["lift"]
    return res


def leave_one_day_out(scored: pd.DataFrame):
    """Per-day (fold) metrics + macro average. scored has columns:
       date, y, risk_score, alert_confirmed, date_time."""
    rows = []
    for d, g in scored.groupby("date"):
        y = g["y"].fillna(0).astype(int).values
        if y.sum() == 0:
            continue
        r = evaluate_day(y, g["risk_score"].values, g["alert_confirmed"].values,
                         g["date_time"].values)
        r["fold_day"] = str(d)
        rows.append(r)
    per_day = pd.DataFrame(rows)
    num = per_day.select_dtypes("number")
    macro = num.mean(numeric_only=True).to_dict()
    macro["fold_day"] = "MACRO_AVG"
    macro_df = pd.DataFrame([macro])
    return per_day, macro_df


def pooled_metrics(scored_labeled: pd.DataFrame):
    """Metrics over all labeled minutes pooled (single global view)."""
    y = scored_labeled["y"].fillna(0).astype(int).values
    risk = scored_labeled["risk_score"].values
    alert = scored_labeled["alert_confirmed"].values
    times = scored_labeled["date_time"].values
    out = evaluate_day(y, risk, alert, times)
    out["lead_time"] = lead_time(y, alert)
    return out
