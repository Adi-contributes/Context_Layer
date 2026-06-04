import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

"""
Test the ServerDigitalTwin with realistic failure scenarios.
This script validates that the Twin correctly:
1. Stays calm during healthy operation
2. Detects and escalates a memory leak
3. Detects a sudden DDoS attack
4. Traces the correct root cause path
"""

from digital_twin import ServerDigitalTwin


def print_separator(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_result(result: dict):
    print(f"  Alert Level:         {result['alert_level']}")
    print(f"  Will Fail:           {result['will_fail']}")
    print(f"  Minutes to Failure:  {result['minutes_to_failure']}")
    print(f"  Crash Probability:   {result['crash_probability']}")
    if result['root_cause_path']:
        print(f"  Root Cause Chain:")
        for node, stress in result['root_cause_path']:
            bar = "█" * int(stress * 20)
            print(f"    ← {node:45s} stress={stress:.3f} {bar}")


# =====================================================================
# SCENARIO 1: Healthy Server (Idle / Normal Load)
# =====================================================================
print_separator("SCENARIO 1: Healthy Server — Normal Daytime Load")

twin = ServerDigitalTwin()

healthy_telemetry = {
    "cpu_util_pct":         45.0,
    "mem_used_pct":         55.0,
    "net_bw_pct":           30.0,
    "db_query_latency_ms":  25.0,
    "ctx_switches_factor":  1.0,
    "swap_used_pct":        0.0,
    "tcp_retrans_pct":      0.02,
    "conn_pool_used_pct":   35.0,
    "gc_overhead_pct":      0.5,
    "disk_queue_len":       0.3,
    "disk_used_pct":        50.0,
    "thread_pool_used_pct": 40.0,
    "oom_kill_flag":        0.0,
    "error_rate_pct":       0.01,
    "health_check_latency_s": 0.2,
}

result = twin.predict_time_to_failure(healthy_telemetry, max_minutes=60)
print_result(result)
print("\n  ✅ EXPECTED: No failure predicted. Alert level should be HEALTHY.")


# =====================================================================
# SCENARIO 2: Memory Leak — Slow Build-up
# =====================================================================
print_separator("SCENARIO 2: Memory Leak — Server Under Pressure")

twin2 = ServerDigitalTwin()

memory_leak_telemetry = {
    "cpu_util_pct":         72.0,   # Elevated due to GC and IO wait
    "mem_used_pct":         92.0,   # Critical — very little available
    "net_bw_pct":           40.0,   # Normal
    "db_query_latency_ms":  80.0,   # Normal
    "ctx_switches_factor":  2.5,    # Elevated
    "swap_used_pct":        35.0,   # Swap is being used — bad sign
    "tcp_retrans_pct":      0.05,   # Normal
    "conn_pool_used_pct":   50.0,   # Normal
    "gc_overhead_pct":      7.0,    # High GC overhead — warning zone
    "disk_queue_len":       2.5,    # Queue backing up from swap IO
    "disk_used_pct":        60.0,   # Normal
    "thread_pool_used_pct": 55.0,   # Normal
    "oom_kill_flag":        0.0,    # Not yet
    "error_rate_pct":       0.3,    # Some errors starting
    "health_check_latency_s": 1.5,  # Slowing down
}

result = twin2.predict_time_to_failure(memory_leak_telemetry, max_minutes=60)
print_result(result)
print("\n  ✅ EXPECTED: Failure predicted. Root cause should trace through")
print("     Memory → Swap → Disk I/O → OOM → Crash")


# =====================================================================
# SCENARIO 3: DDoS Attack — Sudden Network Spike
# =====================================================================
print_separator("SCENARIO 3: DDoS Attack — Network Under Siege")

twin3 = ServerDigitalTwin()

ddos_telemetry = {
    "cpu_util_pct":         88.0,   # CPU maxing out handling packets
    "mem_used_pct":         70.0,   # Moderate
    "net_bw_pct":           95.0,   # Network almost fully saturated
    "db_query_latency_ms":  350.0,  # DB slowing down from connection flood
    "ctx_switches_factor":  4.0,    # Very high
    "swap_used_pct":        5.0,    # Normal
    "tcp_retrans_pct":      3.5,    # Very high retransmissions
    "conn_pool_used_pct":   85.0,   # Pool filling up
    "gc_overhead_pct":      1.0,    # Normal
    "disk_queue_len":       1.5,    # Slightly elevated
    "disk_used_pct":        55.0,   # Normal
    "thread_pool_used_pct": 82.0,   # Filling up
    "oom_kill_flag":        0.0,    # Not yet
    "error_rate_pct":       2.5,    # Lots of errors
    "health_check_latency_s": 3.0,  # Health checks slowing
}

result = twin3.predict_time_to_failure(ddos_telemetry, max_minutes=60)
print_result(result)
print("\n  ✅ EXPECTED: Failure predicted. Root cause should trace through")
print("     Network → TCP/Connection Pool → Thread Pool/Errors → Crash")


# =====================================================================
# SCENARIO 4: Snapshot — Current State Summary
# =====================================================================
print_separator("SCENARIO 4: State Summary of the DDoS Twin")

# Re-ingest and propagate to see the current state
twin3.ingest_telemetry(ddos_telemetry)
twin3.propagate()
summary = twin3.get_state_summary()

print(f"  Alert Level:          {summary['alert_level']}")
print(f"  Deepest Stressed:     Level {summary['deepest_stressed_level']}")
print(f"  Crash Probability:    {summary['crash_probability']}")
print(f"\n  Stressed Nodes:")
for level, nodes in summary['stressed_nodes_by_level'].items():
    print(f"    [{level}]")
    for node_info in nodes:
        print(f"      {node_info}")


print_separator("ALL TESTS COMPLETE")
