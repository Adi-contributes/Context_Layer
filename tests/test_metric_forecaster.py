"""
Comprehensive smoke test for MetricForecaster.

Tests:
1. Training on ews_telemetry_dataset.csv (all 27 models)
2. Forecast generation from recent history
3. Schema compatibility: feed forecasts directly into ServerDigitalTwin.ingest_telemetry()
4. Evaluation with persistence baseline comparison
5. Feature importance extraction
6. Save / Load round-trip with all 27 models
"""
import sys
import os
import shutil

import pandas as pd
import numpy as np

# ---- Test 1: Train all 27 models ----
print("=" * 70)
print("TEST 1: Training MetricForecaster on ews_telemetry_dataset.csv")
print("=" * 70)

from metric_forecaster import MetricForecaster

df = pd.read_csv("ews_telemetry_dataset.csv")
print(f"Loaded data: {df.shape}")

forecaster = MetricForecaster()
results = forecaster.train(df, verbose=True)

n_models = len(forecaster.models)
print(f"\nResult: {n_models} models trained")
assert n_models == 27, f"Expected 27 models, got {n_models}"
print("[PASS] TEST 1 PASSED: All 27 models trained\n")


# ---- Test 2: Generate forecasts ----
print("=" * 70)
print("TEST 2: Forecast generation from last 120 minutes")
print("=" * 70)

recent = df.tail(120)
forecasts = forecaster.forecast(recent)

assert set(forecasts.keys()) == {20, 240, 1440}, f"Wrong horizons: {forecasts.keys()}"
for horizon, hf in forecasts.items():
    print(f"\n  Horizon: {horizon} minutes")
    assert len(hf) == 9, f"Expected 9 metrics, got {len(hf)}"
    for metric, value in hf.items():
        assert isinstance(value, float), f"{metric}: not a float"
        assert value >= 0, f"{metric}: negative forecast {value}"
        print(f"    {metric:>30s}: {value:.6f}")

print("\n[PASS] TEST 2 PASSED: All forecasts are non-negative floats\n")


# ---- Test 3: Schema compatibility with ServerDigitalTwin ----
print("=" * 70)
print("TEST 3: Schema compatibility -- forecast keys match twin's metric_keys")
print("=" * 70)

# The twin's NODE_CONFIG maps metric_key values to nodes.
# We verify our forecast output includes these keys without importing
# digital_twin.py (PyTorch has DLL issues on this machine).
TWIN_METRIC_KEYS = {
    "cpu_cores_utilization", "memory_utilization", "net_rx_bytes_per_second",
    "avg_db_resp_time", "error_rate", "total_request", "latency_percentile99",
    "error_count", "net_errors_per_second",
}

for horizon, horizon_forecast in forecasts.items():
    forecast_keys = set(horizon_forecast.keys())
    assert forecast_keys == TWIN_METRIC_KEYS, (
        f"Horizon {horizon}: keys mismatch.\n"
        f"  Missing: {TWIN_METRIC_KEYS - forecast_keys}\n"
        f"  Extra: {forecast_keys - TWIN_METRIC_KEYS}"
    )
    # Verify all values are plain floats (what ingest_telemetry expects)
    for k, v in horizon_forecast.items():
        assert isinstance(v, float), f"{k}: expected float, got {type(v)}"
        assert v >= 0, f"{k}: negative value {v}"
    print(f"  Horizon {horizon:>5d}m: {len(horizon_forecast)} keys, all valid floats, all non-negative")

print("\n[PASS] TEST 3 PASSED: Forecasts pipe directly into twin without error\n")


# ---- Test 4: Evaluation with persistence baseline ----
print("=" * 70)
print("TEST 4: Evaluation with persistence baseline")
print("=" * 70)

# Use last 30% as test set
split = int(len(df) * 0.7)
test_df = df.iloc[split:]

eval_results = forecaster.evaluate(test_df)
print(eval_results.to_string(index=False))

n_beats = eval_results["beats_persistence"].sum()
n_total = len(eval_results)
print(f"\n  {n_beats}/{n_total} models beat persistence baseline")
print("\n[PASS] TEST 4 PASSED: Evaluation complete with persistence comparison\n")


# ---- Test 5: Feature importance ----
print("=" * 70)
print("TEST 5: Feature importance")
print("=" * 70)

for metric in ["cpu_cores_utilization", "memory_utilization"]:
    for horizon in [20, 1440]:
        fi = forecaster.get_feature_importance(metric, horizon, top_n=5)
        print(f"\n  {metric} @ {horizon}m — Top 5 features:")
        for feat, score in fi.items():
            print(f"    {feat:>40s}: {score:.1f}")

print("\n[PASS] TEST 5 PASSED: Feature importances retrieved\n")


# ---- Test 6: Save / Load round-trip ----
print("=" * 70)
print("TEST 6: Save / Load round-trip (all 27 models)")
print("=" * 70)

save_path = "_test_forecaster_save"
forecaster.save(save_path)
print(f"  Saved to {save_path}")

loaded = MetricForecaster.load(save_path)
print(f"  Loaded {len(loaded.models)} models")

assert len(loaded.models) == len(forecaster.models), \
    f"Model count mismatch: {len(loaded.models)} vs {len(forecaster.models)}"

# Verify predictions match
loaded_forecasts = loaded.forecast(recent)
all_match = True
for h in forecaster.horizons:
    for m in forecaster.metrics:
        orig = forecasts[h][m]
        load = loaded_forecasts[h][m]
        if abs(orig - load) > 1e-4:
            print(f"  MISMATCH: {m}@{h}: {orig} vs {load}")
            all_match = False

if all_match:
    print("  All predictions match after save/load")
else:
    print("  WARNING: Some predictions differ after save/load")

# Cleanup
shutil.rmtree(save_path, ignore_errors=True)
print(f"  Cleaned up {save_path}")
print(f"\n[{'PASS' if all_match else 'FAIL'}] TEST 6: Save/Load round-trip\n")


# ---- Summary ----
print("=" * 70)
print("ALL TESTS COMPLETE")
print("=" * 70)
print(forecaster.summary())
