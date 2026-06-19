"""
ServerDigitalTwin — The core EWS engine (PyTorch Edition).

This class implements a causal graph-based Digital Twin of an enterprise server
as a PyTorch nn.Module. Edge weights are learnable nn.Parameter tensors, and the
forward pass builds a differentiable computation graph that PyTorch's Autograd
can backpropagate through automatically.

Key changes from the pure-Python version:
  - Edge weights are nn.Parameter (learnable via gradient descent)
  - forward() builds a full Autograd computation graph
  - torch.max(observed, propagated) automatically routes gradient
    only to edges that actually influenced the prediction
  - Feedback loops are unrolled over iterations, enabling proper BPTT

All edge weights and stress thresholds are sourced from:
- Google SRE Book / Workbook
- Brendan Gregg's USE Methodology / Systems Performance
- Red Hat RHEL Performance Tuning Guide
- Linux Kernel Documentation
- Zabbix/Nagios defaults
- HikariCP, Netflix Tech Blog, ThousandEyes research
"""

import torch
import torch.nn as nn
import networkx as nx
import copy
import math


class ServerDigitalTwin(nn.Module):
    """
    A causal-graph-based Digital Twin of an enterprise server,
    implemented as a PyTorch nn.Module.

    The Twin maintains a directed graph where each node represents a system
    metric and each edge represents a causal relationship with a learnable
    transmission weight. Telemetry is ingested, converted to stress scores,
    propagated through the graph via a differentiable forward pass, and the
    resulting state is used to predict failures.

    Edge weights are nn.Parameter tensors, enabling PyTorch's Autograd to
    compute exact gradients through the entire graph (including feedback loops)
    for self-calibration via the Shadow Replay learning loop.
    """

    # =====================================================================
    # NODE DEFINITIONS
    # Each node has:
    #   - level: its position in the 6-level hierarchy
    #   - metric_key: the telemetry field that maps to this node (None if derived)
    #   - healthy_max: below this value, stress = 0.0
    #   - critical_threshold: at or above this value, stress = 1.0
    #   - unit: what the raw metric represents
    # =====================================================================
    NODE_CONFIG = {
        # --- Level 1: Root Triggers (stress injected externally, not from telemetry) ---
        "Organic Traffic Surge":     {"level": 1, "metric_key": "traffic_surge",     "healthy_max": 0.3, "critical_threshold": 0.8, "unit": "factor"},
        "Malicious Traffic (DDoS)":  {"level": 1, "metric_key": "ddos_intensity",    "healthy_max": 0.0, "critical_threshold": 0.5, "unit": "factor"},
        "Bad Code Deployment":       {"level": 1, "metric_key": "bad_deploy_flag",   "healthy_max": 0.0, "critical_threshold": 0.5, "unit": "flag"},
        "Operator Misconfiguration": {"level": 1, "metric_key": "misconfig_flag",    "healthy_max": 0.0, "critical_threshold": 0.5, "unit": "flag"},

        # --- Level 2: Primary Vectors ---
        "CPU Utilization":       {"level": 2, "metric_key": "cpu_cores_utilization",       "healthy_max": 2.0, "critical_threshold": 5.0, "unit": "cores"},
        "Memory Usage":          {"level": 2, "metric_key": "memory_utilization",        "healthy_max": 50.0, "critical_threshold": 85.0, "unit": "% used"},
        "Network Bandwidth":     {"level": 2, "metric_key": "net_rx_bytes_per_second",          "healthy_max": 1000.0, "critical_threshold": 50000.0, "unit": "bytes/sec"},
        "Network Bandwidth Acceleration": {"level": 2, "metric_key": "net_bw_accel", "healthy_max": 500.0, "critical_threshold": 4000.0, "unit": "Mbps/min²"},
        "Database Dependencies": {"level": 2, "metric_key": "avg_db_resp_time", "healthy_max": 0.5, "critical_threshold": 5.0, "unit": "ms"},

        # --- Level 3: Secondary Metrics ---
        "Context Switches":          {"level": 3, "metric_key": "ctx_switches_factor",  "healthy_max": 1.0,  "critical_threshold": 5.0,  "unit": "× baseline"},
        "Swap & Page Faults":        {"level": 3, "metric_key": "swap_used_pct",        "healthy_max": 10.0, "critical_threshold": 50.0, "unit": "%"},
        "TCP Retransmits":           {"level": 3, "metric_key": "tcp_retrans_pct",      "healthy_max": 0.1,  "critical_threshold": 1.0,  "unit": "%"},
        "Connection Pool Depletion": {"level": 3, "metric_key": "conn_pool_used_pct",   "healthy_max": 70.0, "critical_threshold": 90.0, "unit": "%"},
        "GC Pause Loops":            {"level": 3, "metric_key": "gc_overhead_pct",       "healthy_max": 2.0,  "critical_threshold": 10.0, "unit": "% CPU time"},

        # --- Level 4: Hardware Interfaces & Capacity ---
        "Disk I/O & Queue Length":      {"level": 4, "metric_key": "disk_queue_len",     "healthy_max": 1.0,  "critical_threshold": 4.0,  "unit": "avgqu-sz"},
        "Disk Full / Storage Capacity": {"level": 4, "metric_key": "disk_used_pct",      "healthy_max": 75.0, "critical_threshold": 90.0, "unit": "%"},
        "Thread Pool Exhaustion":       {"level": 4, "metric_key": "thread_pool_used_pct", "healthy_max": 70.0, "critical_threshold": 90.0, "unit": "%"},

        # --- Level 5: Log Signals ---
        "System Warnings / OOM Kills":  {"level": 5, "metric_key": "oom_kill_flag",       "healthy_max": 0.0,  "critical_threshold": 1.0,  "unit": "flag"},
        "App Error Count (5xx Storm)":  {"level": 5, "metric_key": "error_rate",      "healthy_max": 0.1,  "critical_threshold": 1.0,  "unit": "% of requests"},
        "Health Check Timeouts":        {"level": 5, "metric_key": "health_check_latency_s", "healthy_max": 1.0, "critical_threshold": 5.0, "unit": "seconds"},

        # --- Level 6: Terminal State ---
        "Server Crash / Node Evacuation": {"level": 6, "metric_key": None, "healthy_max": 0.0, "critical_threshold": 1.0, "unit": "probability"},
    }

    # =====================================================================
    # EDGE DEFINITIONS
    # (source, target, weight, is_feedback)
    # All weights sourced from research — see weights_and_thresholds.md
    # =====================================================================
    EDGE_DEFINITIONS = [
        # --- L1 → L2: Root Triggers → Primary Vectors ---
        ("Organic Traffic Surge",        "CPU Utilization",                0.70, False),
        ("Organic Traffic Surge",        "Memory Usage",                   0.60, False),
        ("Organic Traffic Surge",        "Network Bandwidth",              0.80, False),
        ("Organic Traffic Surge",        "Database Dependencies",          0.70, False),
        ("Malicious Traffic (DDoS)",     "CPU Utilization",                0.85, False),
        ("Malicious Traffic (DDoS)",     "Network Bandwidth",              0.95, False),
        ("Malicious Traffic (DDoS)",     "Network Bandwidth Acceleration", 0.95, False),
        ("Malicious Traffic (DDoS)",     "Database Dependencies",          0.60, False),
        ("Bad Code Deployment",          "CPU Utilization",                0.75, False),
        ("Bad Code Deployment",          "Memory Usage",                   0.85, False),
        ("Bad Code Deployment",          "Database Dependencies",          0.70, False),
        ("Bad Code Deployment",          "App Error Count (5xx Storm)",    0.90, False),
        ("Operator Misconfiguration",    "Network Bandwidth",              0.60, False),
        ("Operator Misconfiguration",    "Thread Pool Exhaustion",         0.80, False),
        ("Operator Misconfiguration",    "App Error Count (5xx Storm)",    0.85, False),

        # --- L2 → L2: Intra-level feedback ---
        ("Database Dependencies",        "Memory Usage",                   0.55, True),

        # --- L2 → L3: Primary Vectors → Secondary Metrics ---
        ("CPU Utilization",              "Context Switches",               0.60, False),
        ("Memory Usage",                 "Swap & Page Faults",             0.85, False),
        ("Memory Usage",                 "GC Pause Loops",                 0.80, False),
        ("Network Bandwidth",            "TCP Retransmits",                0.75, False),
        ("Network Bandwidth",            "Health Check Timeouts",          0.65, False),
        ("Network Bandwidth",            "Connection Pool Depletion",      0.70, False),
        ("Network Bandwidth Acceleration", "TCP Retransmits",              0.85, False),
        ("Database Dependencies",        "Connection Pool Depletion",      0.85, False),
        ("Database Dependencies",        "Disk I/O & Queue Length",        0.75, False),

        # --- L3 → L2: Feedback loops ---
        ("GC Pause Loops",               "CPU Utilization",                0.90, True),
        ("GC Pause Loops",               "Memory Usage",                   0.70, True),
        ("Swap & Page Faults",           "CPU Utilization",                0.85, True),

        # --- L3 → L3/L4/L5: Secondary Metrics → Hardware/Logs ---
        ("Context Switches",             "Thread Pool Exhaustion",         0.50, False),
        ("Context Switches",             "Disk I/O & Queue Length",        0.55, False),
        ("Swap & Page Faults",           "Disk I/O & Queue Length",        0.85, False),
        ("Swap & Page Faults",           "System Warnings / OOM Kills",    0.80, False),
        ("Connection Pool Depletion",    "Thread Pool Exhaustion",         0.80, False),
        ("Connection Pool Depletion",    "App Error Count (5xx Storm)",    0.90, False),
        ("TCP Retransmits",              "Health Check Timeouts",          0.70, False),
        ("TCP Retransmits",              "App Error Count (5xx Storm)",    0.75, False),
        ("GC Pause Loops",               "Health Check Timeouts",          0.75, False),

        # --- L2 → L4: CPU directly to Thread Pool ---
        ("CPU Utilization",              "Thread Pool Exhaustion",         0.65, False),

        # --- L4 → L5: Hardware → Log Signals ---
        ("Thread Pool Exhaustion",       "App Error Count (5xx Storm)",    0.90, False),
        ("Thread Pool Exhaustion",       "Health Check Timeouts",          0.80, False),
        ("Disk I/O & Queue Length",      "App Error Count (5xx Storm)",    0.75, False),
        ("Disk I/O & Queue Length",      "System Warnings / OOM Kills",    0.65, False),
        ("App Error Count (5xx Storm)",  "Disk Full / Storage Capacity",   0.60, False),

        # --- L4/L5 Feedback Loops ---
        ("App Error Count (5xx Storm)",  "Disk I/O & Queue Length",        0.70, True),
        ("Disk Full / Storage Capacity", "App Error Count (5xx Storm)",    0.80, True),
        ("System Warnings / OOM Kills",  "App Error Count (5xx Storm)",    0.85, True),

        # --- L5 → L6: Log Signals → Terminal Crash ---
        ("System Warnings / OOM Kills",    "Server Crash / Node Evacuation", 0.90, False),
        ("App Error Count (5xx Storm)",    "Server Crash / Node Evacuation", 0.70, False),
        ("Health Check Timeouts",          "Server Crash / Node Evacuation", 0.85, False),
        ("Disk Full / Storage Capacity",   "Server Crash / Node Evacuation", 0.90, False),
    ]

    # =====================================================================
    # ALERT LEVEL THRESHOLDS
    # Based on the deepest level that has stress > 0.5
    # =====================================================================
    ALERT_LEVELS = {
        1: "HEALTHY",    # Only root triggers active
        2: "HEALTHY",    # Primary vectors stressed (normal load)
        3: "WARNING",    # Secondary metrics firing
        4: "ALERT",      # Hardware bottlenecks
        5: "CRITICAL",   # Log signals firing — failure imminent
        6: "CRASH",      # Terminal node reached
    }

    ALERT_COLORS = {
        "HEALTHY":  "\U0001f7e2",
        "WARNING":  "\U0001f7e1",
        "ALERT":    "\U0001f7e0",
        "CRITICAL": "\U0001f534",
        "CRASH":    "\U0001f480",
    }

    def __init__(self):
        """Initialize the Digital Twin with the full causal graph as a PyTorch module."""
        super().__init__()

        # -----------------------------------------------------------------
        # Build node index mapping (name <-> integer index)
        # -----------------------------------------------------------------
        self.node_names = list(self.NODE_CONFIG.keys())
        self.node_to_idx = {name: i for i, name in enumerate(self.node_names)}
        self.num_nodes = len(self.node_names)

        # -----------------------------------------------------------------
        # Separate forward and feedback edges, build index tensors
        # -----------------------------------------------------------------
        fwd_src_list, fwd_tgt_list, fwd_w_list = [], [], []
        fb_src_list, fb_tgt_list, fb_w_list = [], [], []

        for src_name, tgt_name, weight, is_feedback in self.EDGE_DEFINITIONS:
            src_idx = self.node_to_idx[src_name]
            tgt_idx = self.node_to_idx[tgt_name]
            if is_feedback:
                fb_src_list.append(src_idx)
                fb_tgt_list.append(tgt_idx)
                fb_w_list.append(weight)
            else:
                fwd_src_list.append(src_idx)
                fwd_tgt_list.append(tgt_idx)
                fwd_w_list.append(weight)

        # Edge indices — registered as buffers (saved with model, not trained)
        self.register_buffer('forward_src', torch.tensor(fwd_src_list, dtype=torch.long))
        self.register_buffer('forward_tgt', torch.tensor(fwd_tgt_list, dtype=torch.long))
        self.register_buffer('feedback_src', torch.tensor(fb_src_list, dtype=torch.long))
        self.register_buffer('feedback_tgt', torch.tensor(fb_tgt_list, dtype=torch.long))

        # Edge weights — nn.Parameter (learnable via gradient descent)
        self.forward_weights = nn.Parameter(
            torch.tensor(fwd_w_list, dtype=torch.float32)
        )
        self.feedback_weights = nn.Parameter(
            torch.tensor(fb_w_list, dtype=torch.float32)
        )

        # Seed weights — registered as buffers for drift tracking
        self.register_buffer('seed_forward_weights',
                             torch.tensor(fwd_w_list, dtype=torch.float32))
        self.register_buffer('seed_feedback_weights',
                             torch.tensor(fb_w_list, dtype=torch.float32))

        # -----------------------------------------------------------------
        # Precompute incoming edge lookup tables
        # {target_node_idx: [(edge_param_idx, source_node_idx), ...]}
        # -----------------------------------------------------------------
        self._incoming_forward = {}
        for edge_i in range(len(fwd_src_list)):
            tgt = fwd_tgt_list[edge_i]
            src = fwd_src_list[edge_i]
            self._incoming_forward.setdefault(tgt, []).append((edge_i, src))

        self._incoming_feedback = {}
        for edge_i in range(len(fb_src_list)):
            tgt = fb_tgt_list[edge_i]
            src = fb_src_list[edge_i]
            self._incoming_feedback.setdefault(tgt, []).append((edge_i, src))

        # Precompute all-predecessor lookup (forward + feedback) for root-cause tracing
        self._all_predecessors = {}
        for edge_i in range(len(fwd_src_list)):
            tgt = fwd_tgt_list[edge_i]
            src = fwd_src_list[edge_i]
            self._all_predecessors.setdefault(tgt, []).append(
                (src, 'forward', edge_i)
            )
        for edge_i in range(len(fb_src_list)):
            tgt = fb_tgt_list[edge_i]
            src = fb_src_list[edge_i]
            self._all_predecessors.setdefault(tgt, []).append(
                (src, 'feedback', edge_i)
            )

        # -----------------------------------------------------------------
        # Compute topological order on forward-only subgraph
        # (NetworkX used only here at init time, not during runtime)
        # -----------------------------------------------------------------
        fwd_graph = nx.DiGraph()
        for name in self.node_names:
            fwd_graph.add_node(self.node_to_idx[name])
        for src_name, tgt_name, _, is_fb in self.EDGE_DEFINITIONS:
            if not is_fb:
                fwd_graph.add_edge(self.node_to_idx[src_name],
                                   self.node_to_idx[tgt_name])
        self.topo_order = list(nx.topological_sort(fwd_graph))

        # -----------------------------------------------------------------
        # Compatibility: self.state dict for non-training API methods
        # -----------------------------------------------------------------
        self.state = {name: 0.0 for name in self.NODE_CONFIG}
        self.history = []

        # Number of unrolled propagation iterations (for feedback convergence)
        self.num_iterations = 3

    # =====================================================================
    # RAW METRIC → STRESS SCORE CONVERSION
    # =====================================================================
    def _raw_to_stress(self, node_name: str, raw_value: float) -> float:
        config = self.NODE_CONFIG[node_name]
        h = config["healthy_max"]
        c = config["critical_threshold"]
        curve = config.get("stress_curve", "linear")  # default keeps current behavior

        if not math.isfinite(raw_value):
            return 0.0
        if c <= h:                       # degenerate config guard
            return 1.0 if raw_value > h else 0.0
        if raw_value <= h:
            return 0.0
        if raw_value >= c:
            return 1.0

        ratio = (raw_value - h) / (c - h)  # normalized 0..1 position in the ramp

        if curve == "linear":
            return ratio
        elif curve == "convex":            # disk, memory, pools — danger near the top
            return ratio ** 2.5
        elif curve == "concave":           # early-warning signals
            return ratio ** 0.5
        elif curve == "log":               # latency, error rate — order-of-magnitude
            return math.log1p(ratio * (math.e - 1))  # maps 0→0, 1→1, concave
        else:
            return ratio

    # =====================================================================
    # TELEMETRY → OBSERVED STRESS TENSOR
    # =====================================================================
    def _telemetry_to_observed(self, telemetry: dict) -> torch.Tensor:
        """
        Convert a telemetry dict to an observed stress tensor of shape (num_nodes,).

        Nodes without a corresponding telemetry key get stress 0.0.
        The returned tensor does NOT require grad — it represents fixed observations.
        """
        observed = torch.zeros(self.num_nodes)
        for node_name, config in self.NODE_CONFIG.items():
            metric_key = config.get("metric_key")
            if metric_key and metric_key in telemetry:
                stress = self._raw_to_stress(node_name, telemetry[metric_key])
                observed[self.node_to_idx[node_name]] = stress
        return observed

    # =====================================================================
    # DIFFERENTIABLE FORWARD PASS (the core of the PyTorch migration)
    # =====================================================================
    def forward(self, observed_stress: torch.Tensor) -> torch.Tensor:
        """
        Differentiable forward pass through the causal graph.

        Processes forward edges in topological order, then applies feedback edges.
        Repeated for self.num_iterations passes to allow feedback loop convergence.

        PyTorch's Autograd automatically tracks the full computation graph through
        this forward pass, enabling exact gradient computation for all edge weights
        — including through unrolled feedback loops (Backpropagation Through Time).

        The key insight:
            torch.max(observed, propagated) routes gradient ONLY to whichever
            input was larger. If a node's stress came from direct observation,
            the gradient is zero through its incoming edges (they didn't matter).
            If it came from propagation, the gradient flows through and the
            weights are learnable. This replaces 50 lines of manual
            "observation vs propagation" tracking from the old implementation.

        Args:
            observed_stress: Tensor of shape (num_nodes,) with directly observed
                            stress values from telemetry. Non-observed nodes = 0.0.

        Returns:
            Tensor of shape (num_nodes,) with fully propagated stress values.
        """
        # Use a Python list of scalar tensors to avoid in-place tensor modification.
        # Each element is a separate node in PyTorch's computation graph.
        stress = [observed_stress[i] for i in range(self.num_nodes)]

        for _iteration in range(self.num_iterations):
            # --- Forward edges: process in topological order ---
            # In-place list updates ensure later nodes in the topo order
            # see updated stress from earlier nodes (same as old behavior).
            for node_idx in self.topo_order:
                incoming = self._incoming_forward.get(node_idx, [])
                if incoming:
                    # Sum of (parent_stress × edge_weight) for all forward parents
                    propagated = torch.stack([
                        stress[src_idx] * self.forward_weights[edge_i]
                        for edge_i, src_idx in incoming
                    ]).sum()
                else:
                    propagated = torch.tensor(0.0)

                obs = observed_stress[node_idx]
                # max(observed, propagated) — Autograd routes gradient correctly
                # Leaky clamp to prevent vanishing gradients on saturated nodes
                # If propagated > 1.0, it allows a 10% gradient to flow backward
                raw_stress = torch.max(obs, propagated)
                stress[node_idx] = torch.where(raw_stress > 1.0,
                                               1.0 + 0.1 * (raw_stress - 1.0),
                                               raw_stress)

            # --- Feedback edges: applied after forward processing ---
            # This matches the old shadow_replay behavior: feedback edges are
            # processed in a separate pass after the main topological sweep.
            for edge_i in range(self.feedback_src.shape[0]):
                src_idx = self.feedback_src[edge_i].item()
                tgt_idx = self.feedback_tgt[edge_i].item()
                w = self.feedback_weights[edge_i]

                feedback_contribution = stress[src_idx] * w
                obs = observed_stress[tgt_idx]
                current = stress[tgt_idx]
                # Feedback adds on top of observed: max(current, obs + feedback)
                # Leaky clamp for feedback edges as well
                raw_val = torch.max(current, obs + feedback_contribution)
                new_val = torch.where(raw_val > 1.0,
                                      1.0 + 0.1 * (raw_val - 1.0),
                                      raw_val)
                stress[tgt_idx] = new_val

        return torch.stack(stress)

    # =====================================================================
    # COMPATIBILITY API: ingest_telemetry + propagate
    # (Used by predict_time_to_failure and tests)
    # =====================================================================
    def ingest_telemetry(self, telemetry: dict) -> None:
        """
        Accept a telemetry snapshot and update the observed nodes' stress scores.

        Args:
            telemetry: A dict mapping metric_keys to raw values.
                       Example: {"cpu_util_pct": 82.5, "mem_used_pct": 91.0, ...}
        """
        # Reset all stress to 0.0 before re-ingesting
        for node in self.state:
            self.state[node] = 0.0

        # Map telemetry values to their corresponding nodes
        for node_name, config in self.NODE_CONFIG.items():
            metric_key = config.get("metric_key")
            if metric_key and metric_key in telemetry:
                raw_value = telemetry[metric_key]
                self.state[node_name] = self._raw_to_stress(node_name, raw_value)

    def propagate(self, iterations: int = 3) -> dict:
        """
        Propagate stress through the causal graph (non-differentiable).

        Calls the PyTorch forward() pass under torch.no_grad() and stores the
        result in self.state for compatibility with existing API methods.

        Args:
            iterations: Number of full propagation passes (handles feedback loops).

        Returns:
            The current state dict after propagation.
        """
        # Build observed stress tensor from current self.state
        observed = torch.zeros(self.num_nodes)
        for name, stress_val in self.state.items():
            observed[self.node_to_idx[name]] = stress_val

        # Save and temporarily override iteration count
        old_iters = self.num_iterations
        self.num_iterations = iterations

        with torch.no_grad():
            result = self.forward(observed)

        self.num_iterations = old_iters

        # Update state dict from tensor
        for i, name in enumerate(self.node_names):
            self.state[name] = result[i].item()

        return copy.deepcopy(self.state)

    # =====================================================================
    # ALERT LEVEL
    # =====================================================================
    def get_alert_level(self) -> tuple:
        """
        Determine the current alert level based on the deepest level
        with significant stress (> 0.5).

        Returns:
            (alert_level_str, alert_emoji, deepest_stressed_level, details)
        """
        deepest = 1
        stressed_nodes = []

        for node_name, stress in self.state.items():
            if stress > 0.5:
                level = self.NODE_CONFIG[node_name]["level"]
                stressed_nodes.append((node_name, stress, level))
                if level > deepest:
                    deepest = level

        alert_level = self.ALERT_LEVELS[deepest]
        emoji = self.ALERT_COLORS[alert_level]

        return alert_level, emoji, deepest, stressed_nodes

    # =====================================================================
    # TIME-TO-FAILURE PREDICTION (fast-forward simulation)
    # =====================================================================
    def predict_time_to_failure(self, telemetry: dict, max_minutes: int = 60,
                                 degradation_rate: float = 0.02) -> dict:
        """
        Run a fast-forward simulation to predict time-to-failure.

        Starting from the current telemetry state, the Twin simulates
        future minutes by applying a degradation rate (metrics worsen over time
        if already stressed). If the Crash node's stress reaches 1.0,
        the simulation records that minute as the time-to-failure.

        This method runs under torch.no_grad() — it is NOT part of training.

        Args:
            telemetry: Current telemetry snapshot.
            max_minutes: How many minutes into the future to simulate.
            degradation_rate: How much stressed metrics worsen per minute.

        Returns:
            {
                "will_fail": bool,
                "minutes_to_failure": int or None,
                "alert_level": str,
                "crash_probability": float,
                "root_cause_path": list,
                "simulation_timeline": list of (minute, crash_node_stress)
            }
        """
        # Take a snapshot of current telemetry to simulate forward
        sim_telemetry = copy.deepcopy(telemetry)
        timeline = []

        for minute in range(max_minutes):
            # Ingest the simulated telemetry
            self.ingest_telemetry(sim_telemetry)
            state = self.propagate(iterations=3)

            crash_stress = state.get("Server Crash / Node Evacuation", 0.0)
            timeline.append((minute, round(crash_stress, 4)))

            if crash_stress >= 1.0:
                # Failure predicted — trace root cause
                root_cause = self._trace_root_cause()
                alert_level, emoji, _, _ = self.get_alert_level()

                return {
                    "will_fail": True,
                    "minutes_to_failure": minute,
                    "alert_level": f"{emoji} {alert_level}",
                    "crash_probability": round(crash_stress, 4),
                    "root_cause_path": root_cause,
                    "simulation_timeline": timeline,
                }

            # Degrade stressed metrics for next simulation tick
            for key, value in sim_telemetry.items():
                for node_name, config in self.NODE_CONFIG.items():
                    if config.get("metric_key") == key:
                        stress = self._raw_to_stress(node_name, value)
                        if stress > 0.3:
                            healthy = config["healthy_max"]
                            critical = config["critical_threshold"]
                            range_size = critical - healthy
                            sim_telemetry[key] = min(
                                critical * 1.2,
                                value + degradation_rate * range_size
                            )
                        break

        # No failure within max_minutes
        alert_level, emoji, _, _ = self.get_alert_level()
        crash_stress = self.state.get("Server Crash / Node Evacuation", 0.0)

        return {
            "will_fail": False,
            "minutes_to_failure": None,
            "alert_level": f"{emoji} {alert_level}",
            "crash_probability": round(crash_stress, 4),
            "root_cause_path": [],
            "simulation_timeline": timeline,
        }

    # =====================================================================
    # ROOT CAUSE TRACING
    # =====================================================================
    def _trace_root_cause(self) -> list:
        """
        Trace backwards from the Crash node along the highest-stress path
        to identify the root cause chain.

        Uses the precomputed predecessor lookup to find edges and reads
        current weights from the nn.Parameter tensors.

        Returns:
            List of (node_name, stress_score) from crash back to root trigger.
        """
        path = []
        current_name = "Server Crash / Node Evacuation"
        visited = set()

        while current_name and current_name not in visited:
            visited.add(current_name)
            stress = self.state.get(current_name, 0.0)
            path.append((current_name, round(stress, 3)))

            current_idx = self.node_to_idx[current_name]
            predecessors = self._all_predecessors.get(current_idx, [])

            # Find the predecessor with the highest contributed stress
            best_predecessor_name = None
            best_contribution = 0.0

            for pred_idx, edge_type, edge_i in predecessors:
                pred_name = self.node_names[pred_idx]
                if edge_type == 'forward':
                    weight = self.forward_weights[edge_i].item()
                else:
                    weight = self.feedback_weights[edge_i].item()
                contribution = self.state.get(pred_name, 0.0) * weight
                if contribution > best_contribution:
                    best_contribution = contribution
                    best_predecessor_name = pred_name

            current_name = best_predecessor_name

        return path

    # =====================================================================
    # STATE SUMMARY
    # =====================================================================
    def get_state_summary(self) -> dict:
        """
        Return a human-readable summary of the current Twin state.

        Returns:
            Dict with alert_level, stressed_nodes by level, and crash probability.
        """
        alert_level, emoji, deepest, stressed_nodes = self.get_alert_level()

        by_level = {}
        for node, stress, level in stressed_nodes:
            level_name = self.ALERT_LEVELS.get(level, "UNKNOWN")
            by_level.setdefault(level_name, []).append(
                f"  {node}: {stress:.2%}"
            )

        return {
            "alert_level": f"{emoji} {alert_level}",
            "deepest_stressed_level": deepest,
            "crash_probability": round(
                self.state.get("Server Crash / Node Evacuation", 0.0), 4
            ),
            "stressed_nodes_by_level": by_level,
        }

    def snapshot(self) -> dict:
        """Save the current state to history and return it."""
        entry = copy.deepcopy(self.state)
        self.history.append(entry)
        return entry
