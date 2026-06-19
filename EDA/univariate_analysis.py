"""
STEP 1 — Single-metric threshold baseline for outage detection
================================================================

GOAL OF THIS SCRIPT
-------------------
Build the simplest possible honest model: "predict an outage when `error_rate`
crosses some threshold X." We tune X on the TRAIN rows only, then measure how
well it does on the TEST rows (which we never touched while tuning).

WHY START THIS SIMPLE
---------------------
This gives you a NUMBER you fully understand. Every fancier model (logistic
regression, XGBoost) has to BEAT this number to justify its complexity. If you
started with XGBoost you couldn't tell whether a good score was real skill or
luck — here, there's nothing to hide behind.

WHAT TO LOOK FOR IN THE OUTPUT
------------------------------
- We do NOT use "accuracy". With ~1.5% outages, always predicting "no" scores
  98.5% and is useless. We track PRECISION and RECALL instead (explained below).
- Watch the precision/recall tradeoff as the threshold changes. That tradeoff
  IS the model.
"""

from pathlib import Path
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------------
# 1. LOAD THE DATA
# ----------------------------------------------------------------------------
# Adjust this path to wherever your file actually lives. This matches the style
# you showed me (project_root / "datasets" / file).
base = Path(__file__).resolve().parent.parent
path = base / "datasets" / "Newest_data.xlsx"
df = pd.read_excel(path)

# Sort by time so any time-based logic (like the early-warning shift below) is
# correct. Always sort a timeseries before doing anything sequential to it.
df = df.sort_values("date_time").reset_index(drop=True)

# ----------------------------------------------------------------------------
# 2. DEFINE THE TARGET (the thing we're trying to predict)
# ----------------------------------------------------------------------------
# The `outage` column is text ("yes"/"no"). Models need numbers, so we convert
# it to 1 (outage) / 0 (no outage). This 0/1 column is our "label" or "target".
df["y"] = (df["outage"] == "yes").astype(int)

# --- EARLY-WARNING SWITCH -------------------------------------------------
# This is the most important conceptual knob in the whole script.
#
# LEAD_MINUTES = 0  -> "DETECTION": predict the outage at the SAME minute it
#                      happens. Easiest, but only tells you you're crashing NOW.
#
# LEAD_MINUTES = 10 -> "EARLY WARNING": label the 10 minutes BEFORE each outage
#                      as the thing to predict, so the model learns to fire
#                      AHEAD of time. This is what the project actually wants —
#                      but it only works if the signal rises before the crash.
#
# Start with 0 to get a clean baseline, then try 5, 10, 30 and watch what
# happens to recall. If recall collapses as you increase the lead time, it means
# error_rate spikes AT the outage, not before it (i.e. it's a detector, not a
# predictor) — a hugely important finding.
LEAD_MINUTES = 0

if LEAD_MINUTES > 0:
    # Shift the label backwards in time: mark the rows BEFORE an outage as
    # positive. `.rolling(...).max()` over a forward-looking window does this:
    # a row becomes 1 if an outage occurs within the next LEAD_MINUTES rows.
    # (This assumes rows are 1 per minute and evenly spaced, which we verified.)
    future_outage = (
        df["y"][::-1]                       # reverse so "future" becomes "past"
        .rolling(LEAD_MINUTES, min_periods=1)
        .max()[::-1]                        # reverse back
    )
    df["y"] = future_outage.astype(int)

# ----------------------------------------------------------------------------
# 3. CHOOSE THE SIGNAL
# ----------------------------------------------------------------------------
# We established through EDA that error_rate is the strongest single signal for
# these outages. We'll threshold on it. Try swapping in "error_rate_5min_max"
# (the rolling 5-min peak) to see if it does better — a good experiment.
SIGNAL = "avg_resp_time"

# ----------------------------------------------------------------------------
# 4. SPLIT INTO TRAIN AND TEST
# ----------------------------------------------------------------------------
# The dataset already has a `source` column telling us which rows are train vs
# test. We tune ONLY on train and report ONLY on test. This is the single most
# important discipline in modeling: never judge yourself on data you learned
# from, or you'll fool yourself into thinking you're better than you are.
train = df[df["source"] == "train"]
test  = df[df["source"] == "test"]

print(f"Train rows: {len(train)}  (outages: {train['y'].sum()})")
print(f"Test rows:  {len(test)}   (outages: {test['y'].sum()})")
print(f"Signal: {SIGNAL} | Lead time: {LEAD_MINUTES} min\n")

# ----------------------------------------------------------------------------
# 5. THE TWO METRICS THAT ACTUALLY MATTER (precision & recall)
# ----------------------------------------------------------------------------
# For a given threshold, a prediction is "outage" if signal >= threshold.
# Comparing predictions to truth gives four counts:
#   TP (true positive)  : predicted outage, really was an outage   <- good
#   FP (false positive) : predicted outage, but was NORMAL         <- false alarm
#   FN (false negative) : predicted normal, but WAS an outage      <- missed it
#   TN (true negative)  : predicted normal, really was normal      <- good
#
# RECALL    = TP / (TP + FN) = of all the REAL outages, what fraction did we catch?
#             (High recall = we miss few outages.)
# PRECISION = TP / (TP + FP) = of all our ALARMS, what fraction were real?
#             (High precision = few false alarms.)
#
# There's a tension: lowering the threshold catches more outages (recall up) but
# raises false alarms (precision down). That tradeoff is the heart of the problem.
def evaluate(signal_values, truth, threshold):
    pred = (signal_values >= threshold).astype(int)
    tp = int(((pred == 1) & (truth == 1)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # F1 is a single number balancing precision & recall — handy for picking a
    # "best" threshold automatically (it's their harmonic mean).
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return dict(threshold=threshold, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall, f1=f1)

# ----------------------------------------------------------------------------
# 6. TUNE THE THRESHOLD ON TRAIN ONLY
# ----------------------------------------------------------------------------
# We sweep many candidate thresholds across the range of the signal, evaluate
# each ON TRAIN, and pick the one with the best F1. We pick using TRAIN so the
# TEST result later is an honest estimate of unseen performance.
candidates = np.quantile(train[SIGNAL], np.linspace(0.80, 0.999, 50))
candidates = np.unique(candidates)  # drop duplicates (signal is mostly zero)

train_results = [evaluate(train[SIGNAL].values, train["y"].values, t)
                 for t in candidates]
best = max(train_results, key=lambda r: r["f1"])

print("Best threshold chosen on TRAIN:")
print(f"  threshold = {best['threshold']:.4f}")
print(f"  precision = {best['precision']:.3f} | recall = {best['recall']:.3f} "
      f"| F1 = {best['f1']:.3f}\n")

# ----------------------------------------------------------------------------
# 7. EVALUATE THAT THRESHOLD ON TEST — the honest number
# ----------------------------------------------------------------------------
# We take the threshold tuned on train and apply it ONCE to test. This is the
# result you report. NOTE: the test set has very few outages, so treat this as
# a noisy estimate, not gospel.
test_result = evaluate(test[SIGNAL].values, test["y"].values, best["threshold"])

print("Performance on TEST (the number that counts):")
print(f"  precision = {test_result['precision']:.3f}  "
      f"(of our alarms, this fraction were real outages)")
print(f"  recall    = {test_result['recall']:.3f}  "
      f"(of real outages, this fraction we caught)")
print(f"  F1        = {test_result['f1']:.3f}")
print(f"  caught {test_result['tp']} outages, missed {test_result['fn']}, "
      f"false alarms {test_result['fp']}\n")

# ----------------------------------------------------------------------------
# 8. THE BASELINE TO BEAT: predicting "never an outage"
# ----------------------------------------------------------------------------
# This is the trivial model. If your threshold can't clearly beat "always say
# no", the signal isn't usable on its own.
naive_recall = 0.0  # predicting "no" everywhere catches zero outages by definition
print("Trivial baseline ('never an outage'):")
print(f"  recall = {naive_recall:.3f} — catches no outages. Anything above this "
      f"is the threshold earning its keep.\n")

# ----------------------------------------------------------------------------
# 9. SHOW THE WHOLE TRADEOFF CURVE (so you SEE the precision/recall tension)
# ----------------------------------------------------------------------------
# Rather than trusting one threshold, print a table across thresholds (evaluated
# on TEST here purely to illustrate the curve — in real tuning you'd look at this
# on train). This makes the tradeoff concrete and visible.
print("Precision/recall tradeoff across thresholds (on TEST, for illustration):")
print(f"{'threshold':>10} {'precision':>10} {'recall':>8} {'F1':>6} "
      f"{'caught':>7} {'missed':>7} {'falarms':>8}")
for t in candidates:
    r = evaluate(test[SIGNAL].values, test["y"].values, t)
    print(f"{r['threshold']:>10.4f} {r['precision']:>10.3f} {r['recall']:>8.3f} "
          f"{r['f1']:>6.3f} {r['tp']:>7} {r['fn']:>7} {r['fp']:>8}")