import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

"""
Validate the Shadow Replay backpropagation using controlled scenarios.

We test 3 things:
  1. FALSE POSITIVE correction — Twin predicts crash, but server was fine.
     Weights along the active path should DECREASE.
  2. FALSE NEGATIVE correction — Twin says healthy, but server crashed.
     Weights along the relevant path should INCREASE.
  3. CONVERGENCE — After enough epochs, loss should approach zero.
"""

from digital_twin import ServerDigitalTwin
from shadow_replay import ShadowReplay


def print_separator(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# =====================================================================
# TEST 1: FALSE POSITIVE CORRECTION
# The Twin sees high CPU + high memory and predicts a crash,
# but the server never actually crashed (maybe it was just a busy hour).
# The weights should be pulled DOWN so the Twin stops over-reacting.
# =====================================================================
print_separator("TEST 1: False Positive Correction")

twin1 = ServerDigitalTwin()
replay1 = ShadowReplay(twin1, learning_rate=0.01)

# Scenario: Elevated but survivable load — server did NOT crash
false_positive_data = [
    {
        "telemetry": {
            "cpu_util_pct":         78.0,
            "mem_used_pct":         88.0,
            "net_bw_pct":           50.0,
            "db_query_latency_ms":  150.0,
            "swap_used_pct":        15.0,
            "gc_overhead_pct":      4.0,
            "disk_queue_len":       2.0,
            "thread_pool_used_pct": 60.0,
            "error_rate_pct":       0.3,
            "health_check_latency_s": 1.5,
        },
        "crashed": False,  # Server survived
    }
] * 20  # Repeat 20 times to simulate 20 minutes of this state

# Record prediction BEFORE training
fwd_before = replay1._forward_pass(false_positive_data[0]["telemetry"])
crash_before = fwd_before["stress"]["Server Crash / Node Evacuation"]
print(f"  Crash stress BEFORE training: {crash_before:.4f}")

result1 = replay1.train(false_positive_data, epochs=30, verbose=True)

# Record prediction AFTER training
fwd_after = replay1._forward_pass(false_positive_data[0]["telemetry"])
crash_after = fwd_after["stress"]["Server Crash / Node Evacuation"]
print(f"\n  Crash stress AFTER training:  {crash_after:.4f}")
print(f"  Direction: {'DECREASED (correct)' if crash_after < crash_before else 'INCREASED (WRONG)'}")

# Show top drifted weights
print(f"\n  Top 5 weight changes:")
drift = replay1.get_drift_report()
for entry in drift[:5]:
    print(f"    {entry['edge']:55s} {entry['seed_weight']:.3f} -> {entry['current_weight']:.3f} ({entry['drift_pct']:+.1f}%)")


# =====================================================================
# TEST 2: FALSE NEGATIVE CORRECTION
# The Twin sees moderate metrics and says "healthy",
# but the server actually crashed (maybe a hidden issue).
# The weights should be pulled UP so the Twin catches it next time.
# =====================================================================
print_separator("TEST 2: False Negative Correction")

twin2 = ServerDigitalTwin()
replay2 = ShadowReplay(twin2, learning_rate=0.01)

# Scenario: Metrics look moderate but server DID crash
false_negative_data = [
    {
        "telemetry": {
            "cpu_util_pct":         72.0,
            "mem_used_pct":         86.0,
            "net_bw_pct":           55.0,
            "db_query_latency_ms":  120.0,
            "swap_used_pct":        12.0,
            "gc_overhead_pct":      3.0,
            "disk_queue_len":       1.5,
            "thread_pool_used_pct": 55.0,
            "error_rate_pct":       0.2,
            "health_check_latency_s": 1.2,
        },
        "crashed": True,  # Server crashed despite moderate metrics
    }
] * 20

fwd_before = replay2._forward_pass(false_negative_data[0]["telemetry"])
crash_before = fwd_before["stress"]["Server Crash / Node Evacuation"]
print(f"  Crash stress BEFORE training: {crash_before:.4f}")

result2 = replay2.train(false_negative_data, epochs=30, verbose=True)

fwd_after = replay2._forward_pass(false_negative_data[0]["telemetry"])
crash_after = fwd_after["stress"]["Server Crash / Node Evacuation"]
print(f"\n  Crash stress AFTER training:  {crash_after:.4f}")
print(f"  Direction: {'INCREASED (correct)' if crash_after > crash_before else 'DECREASED (WRONG)'}")

print(f"\n  Top 5 weight changes:")
drift = replay2.get_drift_report()
for entry in drift[:5]:
    print(f"    {entry['edge']:55s} {entry['seed_weight']:.3f} -> {entry['current_weight']:.3f} ({entry['drift_pct']:+.1f}%)")


# =====================================================================
# TEST 3: CONVERGENCE CHECK
# Use a mix of crash and no-crash samples.
# Loss should decrease over epochs.
# =====================================================================
print_separator("TEST 3: Convergence Check — Mixed Samples")

twin3 = ServerDigitalTwin()
replay3 = ShadowReplay(twin3, learning_rate=0.005)

mixed_data = [
    # Healthy — should NOT crash
    {
        "telemetry": {
            "cpu_util_pct": 40.0, "mem_used_pct": 50.0, "net_bw_pct": 25.0,
            "db_query_latency_ms": 30.0, "swap_used_pct": 0.0, "gc_overhead_pct": 0.5,
            "disk_queue_len": 0.3, "thread_pool_used_pct": 30.0,
            "error_rate_pct": 0.01, "health_check_latency_s": 0.2,
        },
        "crashed": False,
    },
    # Moderate load — should NOT crash
    {
        "telemetry": {
            "cpu_util_pct": 65.0, "mem_used_pct": 75.0, "net_bw_pct": 45.0,
            "db_query_latency_ms": 80.0, "swap_used_pct": 5.0, "gc_overhead_pct": 1.5,
            "disk_queue_len": 0.8, "thread_pool_used_pct": 50.0,
            "error_rate_pct": 0.05, "health_check_latency_s": 0.5,
        },
        "crashed": False,
    },
    # Heavy memory leak — SHOULD crash
    {
        "telemetry": {
            "cpu_util_pct": 82.0, "mem_used_pct": 97.0, "net_bw_pct": 40.0,
            "db_query_latency_ms": 200.0, "swap_used_pct": 45.0, "gc_overhead_pct": 9.0,
            "disk_queue_len": 3.5, "thread_pool_used_pct": 75.0,
            "error_rate_pct": 0.8, "health_check_latency_s": 3.5,
        },
        "crashed": True,
    },
    # Network saturation — SHOULD crash
    {
        "telemetry": {
            "cpu_util_pct": 90.0, "mem_used_pct": 60.0, "net_bw_pct": 92.0,
            "db_query_latency_ms": 400.0, "swap_used_pct": 0.0, "gc_overhead_pct": 1.0,
            "disk_queue_len": 1.0, "thread_pool_used_pct": 88.0,
            "error_rate_pct": 3.0, "health_check_latency_s": 4.0,
        },
        "crashed": True,
    },
]

result3 = replay3.train(mixed_data, epochs=50, verbose=True)

print(f"\n  Loss trend: {result3['loss_history'][:5]} ... {result3['loss_history'][-5:]}")
print(f"  Convergence achieved: {result3['convergence_achieved']}")
print(f"  Total weight drift entries: {len(result3['weight_drift'])}")


print_separator("ALL TESTS COMPLETE")
