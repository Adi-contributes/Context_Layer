# V3 EWS — Config B (Balanced) Outage Early-Warning System

A minute-resolution **Early Warning System (EWS)** that flags telemetry anomalies for a
single service (`ap-spgw-routing-proxy`) and is benchmarked against a colleague's "V3"
detector. This locked configuration ("Config B") trades aggressiveness for fewer false
positives while matching V3's recall, and adds an **evaluation-only lead-time layer** that
measures how early each outage is warned about — without changing any prediction.

---

## 1. Latest results

### Detection
```
CONFIG B (balanced): ceil=98 thr=0.55 3of3
  test_min=21600 outage_min=17 events=12
  alerts=1290 TP=11 FP=1279 FN=6
  minute_recall=0.647 window_recall=0.583 precision=0.0085
  vs V3 paper: recall 0.647, FP ~1950, prec ~0.004
```

### Lead time (nearest warning within 30-min lookback)
```
  lead avg=23.1 med=24.5 max=30 min=8 std=6.9
  MTTD=0.0m  EWR@5=0.667 EWR@10=0.583 EWR@15=0.583
```

| Metric | Value | Reading |
|--------|-------|---------|
| Minute recall | 0.647 | caught 11 of 17 outage minutes |
| Window recall | 0.583 | caught 7 of 12 distinct events |
| Precision | 0.0085 | most alerts false (base rate ~0.08%) |
| Avg lead time | 23.1 min | when warned, fires ~23 min before onset |
| EWR@5 / @10 / @15 | 0.667 / 0.583 / 0.583 | events warned ≥5/10/15 min early |

8 of 12 events get a genuine pre-onset warning; 4 had no alarm in the lookback. Same recall
as V3 with ~35% fewer false positives.

---

## 2. Pipeline at a glance

```
raw telemetry CSV ──► causal features ──► 3 detectors ──► weighted ensemble (0.60/0.10/0.30)
                                                              │
                                            normalize vs train (50th → ceiling pct)
                                                              │
                                            threshold > 0.55 ──► "hot" minutes
                                                              │
                                            3-of-3 persistence ──► CONFIRMED ALARM
                                                              │
                          ┌───────────────────────────────────┴─────────────────────────┐
                  compare to labels (recall/FP/prec)            lead-time analysis (eval only)
                                                                nearest alarm before onset
```

The detection half (down to "CONFIRMED ALARM") is **locked**. The lead-time half is
**evaluation-only**: it reads alarm timestamps but never alters them.

---

## 3. Files

| File | Role |
|------|------|
| [run.py](run.py) | Entry point. Features → 3 detectors → ensemble → alarms → lead-time → CSVs. |
| [config.py](config.py) | Single source of truth: paths, metric groups, split dates, thresholds, lookback. |
| [features.py](features.py) | `FeaturePipeline` — causal, leak-free features + seasonality removal. |
| [evaluation.py](evaluation.py) | Outage windows, precision/recall@K, MTTD, lead time, PR-AUC. |
| `outputs/overall_results.csv` | One-row summary of every headline metric. |
| `outputs/lead_time_results.csv` | Per-event start/end, first alarm, lead time, detected-before. |
| `outputs/all_alerts.csv` | Minute timeline: score, alarm, ground truth, time to next outage. |

---

## 4. Data + causal split

- **Source:** one labeled service CSV (1-min cadence) + outages `.xlsx`. Labels are used
  **only** for evaluation — never for training or thresholds.
- **Blocks:** any gap > 1 min starts a new block so rolling windows never cross gaps.
- **Split (fixed):** train `< 2026-05-22`, test `[2026-05-22, 2026-06-06)` = 21,600 minutes;
  17 outage minutes in 12 distinct events.

---

## 5. Feature engineering (causal, leak-free)

Primary metrics: `cpuCoresUtilization`, `memoryUtilization`, `avgRespTime`,
`latencyPercentile95`, `totalRequest`. Each feature uses only past values:

- **Residuals** — value minus 15-min rolling mean per block.
- **Ratios** — cpu/mem and latency/request residual ratios (coupling stress).
- **z30** — 30-min rolling z-score of `errorRate`, `errorCount`.
- **delta5** — 5-min difference of memory and request volume.
- **30-min windows** — 150-dim flattened raw window + 40 summary stats (mean, std, max, min,
  recent-5 mean, recent-vs-early shift, slope, jump count) per metric.

`FeaturePipeline` also learns an hour-of-week robust baseline (median + MAD) on train only.

---

## 6. The three detectors

| # | Detector | Input | Catches | Weight |
|---|----------|-------|---------|--------|
| A | IsolationForest (200 trees) | residuals + ratios + z + delta | point/contextual | **0.60** |
| B | MLP autoencoder (64-32-64) | flattened 30-min windows | unusual patterns | **0.10** |
| C | IsolationForest (200 trees) | 40 window summary stats | trend/shape | **0.30** |

Each raw score is normalized vs train (50th → ceiling pct), then blended:
```
ens = 0.60·nA + 0.10·nB + 0.30·nC
```
`contamination=0.027` (≈ base rate), `seed=42` keep it reproducible.

---

## 7. Threshold + persistence

1. Minute is **hot** if `ens > 0.55`.
2. **Confirmed alarm** needs 3 hot minutes in 3 (3-of-3) — kills isolated spikes.

```
THRESHOLD=0.55, PERSIST_K/N=3/3, CEIL=98, IF_CONTAMINATION=0.027, SEED=42
```

---

## 8. Lead-time evaluation (evaluation-only)

For each outage: take the **nearest** confirmed alarm within 30 min before onset
(`LEADTIME_LOOKBACK`), ignoring stale alarms. `lead = start − first_alarm`. Reports per-event
rows and overall stats (TP/FP/FN, recalls, precision, lead avg/med/max/min/std, MTTD,
EWR@5/10/15).

> Earlier this used the *earliest* global alarm, reusing one May-22 alert for all events and
> giving fake leads up to 20,000 min. Nearest-within-lookback makes it honest (8–30 min).

---

## 9. How to run

```powershell
pip install numpy pandas scikit-learn openpyxl
python run.py
```

Data paths and 30-min lookback live in [config.py](config.py). Lower `LEADTIME_LOOKBACK`
(10–15) for stricter credit.

---

## 10. Trade-off

High recall on a ~0.08% base rate means low precision and many FP minutes; 3-of-3 + 98th
ceiling already cut V3's FP ~35%. The lead-time layer shows catches are real and timely
(~23 min average warning).
