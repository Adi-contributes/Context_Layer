import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# =============================================
# 1. DEFINE THE GRAPH
# =============================================
G = nx.DiGraph()

# --- Nodes by Level ---
NODES = {
    # Level 1: Root Triggers
    "Organic Traffic Surge":          {"level": 1},
    "Malicious Traffic (DDoS)":       {"level": 1},
    "Bad Code Deployment":            {"level": 1},
    "Operator Misconfiguration":      {"level": 1},

    # Level 2: Primary Vectors
    "CPU Utilization":                {"level": 2},
    "Memory Usage":                   {"level": 2},
    "Network Bandwidth":              {"level": 2},
    "Network Bandwidth Acceleration": {"level": 2},
    "Database Dependencies":          {"level": 2},

    # Level 3: Secondary Metrics
    "Context Switches":               {"level": 3},
    "Swap & Page Faults":             {"level": 3},
    "TCP Retransmits":                {"level": 3},
    "Connection Pool Depletion":      {"level": 3},
    "GC Pause Loops":                 {"level": 3},

    # Level 4: Hardware Interfaces & Capacity
    "Disk I/O & Queue Length":        {"level": 4},
    "Disk Full / Storage Capacity":   {"level": 4},
    "Thread Pool Exhaustion":         {"level": 4},

    # Level 5: Log Signals
    "System Warnings / OOM Kills":    {"level": 5},
    "App Error Count (5xx Storm)":    {"level": 5},
    "Health Check Timeouts":          {"level": 5},

    # Level 6: Terminal State
    "Server Crash / Node Evacuation": {"level": 6},
}

for node, attrs in NODES.items():
    G.add_node(node, **attrs)

# --- Edges ---
# (source, target, is_feedback)
EDGES = [
    # L1 -> L2
    ("Organic Traffic Surge",        "CPU Utilization",              False),
    ("Organic Traffic Surge",        "Memory Usage",                 False),
    ("Organic Traffic Surge",        "Network Bandwidth",            False),
    ("Organic Traffic Surge",        "Database Dependencies",        False),
    ("Malicious Traffic (DDoS)",     "CPU Utilization",              False),
    ("Malicious Traffic (DDoS)",     "Network Bandwidth",            False),
    ("Malicious Traffic (DDoS)",     "Network Bandwidth Acceleration",False),
    ("Malicious Traffic (DDoS)",     "Database Dependencies",        False),
    ("Bad Code Deployment",          "CPU Utilization",              False),
    ("Bad Code Deployment",          "Memory Usage",                 False),
    ("Bad Code Deployment",          "Database Dependencies",        False),
    ("Bad Code Deployment",          "App Error Count (5xx Storm)",  False),
    ("Operator Misconfiguration",    "Network Bandwidth",            False),
    ("Operator Misconfiguration",    "Thread Pool Exhaustion",       False),
    ("Operator Misconfiguration",    "App Error Count (5xx Storm)",  False),

    # L2 intra-level feedback
    ("Database Dependencies",        "Memory Usage",                 True),   # Result sets bloat heap

    # L2 -> L3
    ("CPU Utilization",              "Context Switches",             False),
    ("Memory Usage",                 "Swap & Page Faults",           False),
    ("Memory Usage",                 "GC Pause Loops",               False),
    ("Network Bandwidth",            "TCP Retransmits",              False),
    ("Network Bandwidth",            "Health Check Timeouts",        False),
    ("Network Bandwidth",            "Connection Pool Depletion",    False),
    ("Network Bandwidth Acceleration", "TCP Retransmits",            False),
    ("Database Dependencies",        "Connection Pool Depletion",    False),
    ("Database Dependencies",        "Disk I/O & Queue Length",      False),

    # L3 intra-level feedback
    ("GC Pause Loops",               "CPU Utilization",              True),   # Stop-the-world GC
    ("GC Pause Loops",               "Memory Usage",                 True),   # Failed reclaim -> heap refills

    # L3 -> L4 & L5
    ("Context Switches",             "Thread Pool Exhaustion",       False),
    ("Context Switches",             "Disk I/O & Queue Length",      False),
    ("Swap & Page Faults",           "Disk I/O & Queue Length",      False),
    ("Swap & Page Faults",           "System Warnings / OOM Kills",  False),
    ("Swap & Page Faults",           "CPU Utilization",              True),   # IO Wait feedback
    ("Connection Pool Depletion",    "Thread Pool Exhaustion",       False),
    ("Connection Pool Depletion",    "App Error Count (5xx Storm)",  False),
    ("TCP Retransmits",              "Health Check Timeouts",        False),
    ("TCP Retransmits",              "App Error Count (5xx Storm)",  False),
    ("GC Pause Loops",               "Health Check Timeouts",        False),

    # L2 -> L4 (CPU -> TP)
    ("CPU Utilization",              "Thread Pool Exhaustion",       False),

    # L4 -> L5
    ("Thread Pool Exhaustion",       "App Error Count (5xx Storm)",  False),
    ("Thread Pool Exhaustion",       "Health Check Timeouts",        False),
    ("Disk I/O & Queue Length",      "App Error Count (5xx Storm)",  False),
    ("Disk I/O & Queue Length",      "System Warnings / OOM Kills",  False),

    # L4 intra-level feedback
    ("App Error Count (5xx Storm)",  "Disk I/O & Queue Length",      True),   # Log spam -> disk writes
    ("App Error Count (5xx Storm)",  "Disk Full / Storage Capacity", False),
    ("Disk Full / Storage Capacity", "App Error Count (5xx Storm)",  True),   # Full disk -> more errors

    # L5 lateral cascade
    ("System Warnings / OOM Kills",  "App Error Count (5xx Storm)",  True),   # OOM kill -> 502/503s

    # L5 -> L6
    ("System Warnings / OOM Kills",  "Server Crash / Node Evacuation", False),
    ("App Error Count (5xx Storm)",  "Server Crash / Node Evacuation", False),
    ("Health Check Timeouts",        "Server Crash / Node Evacuation", False),
    ("Disk Full / Storage Capacity", "Server Crash / Node Evacuation", False),
]

causal_edges   = [(s, t) for s, t, fb in EDGES if not fb]
feedback_edges = [(s, t) for s, t, fb in EDGES if fb]

G.add_edges_from(causal_edges,   feedback=False)
G.add_edges_from(feedback_edges, feedback=True)

# =============================================
# 2. LAYOUT — Manual hierarchical positioning
# =============================================
level_nodes = {}
for node, attrs in NODES.items():
    l = attrs["level"]
    level_nodes.setdefault(l, []).append(node)

pos = {}
Y_STEP = 2.5
for level, nodes in level_nodes.items():
    y = -level * Y_STEP
    n = len(nodes)
    for i, node in enumerate(nodes):
        x = (i - (n - 1) / 2) * 3.5
        pos[node] = (x, y)

# =============================================
# 3. COLOR PALETTE (matches the Mermaid design)
# =============================================
LEVEL_COLORS = {
    1: "#4a5568",  # Trigger   — dark grey
    2: "#2b4c7e",  # Vector    — deep blue
    3: "#2c5282",  # Metric    — medium blue
    4: "#975a16",  # Hardware  — amber/brown
    5: "#9b2c2c",  # Log       — dark red
    6: "#1a202c",  # Terminal  — near black
}
LEVEL_EDGE_COLORS = {
    1: "#a0aec0",
    2: "#63b3ed",
    3: "#63b3ed",
    4: "#f6ad55",
    5: "#fc8181",
    6: "#e53e3e",
}

node_colors      = [LEVEL_COLORS[NODES[n]["level"]] for n in G.nodes()]
node_edge_colors = [LEVEL_EDGE_COLORS[NODES[n]["level"]] for n in G.nodes()]

# =============================================
# 4. DRAW
# =============================================
fig, ax = plt.subplots(figsize=(26, 20))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

# Draw nodes
nx.draw_networkx_nodes(
    G, pos, ax=ax,
    node_color=node_colors,
    edgecolors=node_edge_colors,
    node_size=4500,
    linewidths=1.5,
)

# Draw node labels
nx.draw_networkx_labels(
    G, pos, ax=ax,
    font_color="white",
    font_size=7.5,
    font_weight="bold",
)

# Draw solid causal edges
nx.draw_networkx_edges(
    G, pos, edgelist=causal_edges, ax=ax,
    edge_color="#63b3ed",
    arrows=True,
    arrowstyle="-|>",
    arrowsize=20,
    width=1.4,
    connectionstyle="arc3,rad=0.05",
    min_source_margin=30,
    min_target_margin=30,
)

# Draw dashed feedback edges
nx.draw_networkx_edges(
    G, pos, edgelist=feedback_edges, ax=ax,
    edge_color="#f6ad55",
    style="dashed",
    arrows=True,
    arrowstyle="-|>",
    arrowsize=18,
    width=1.2,
    connectionstyle="arc3,rad=0.25",
    min_source_margin=30,
    min_target_margin=30,
)

# =============================================
# 5. LEGEND & LABELS
# =============================================
level_labels = {
    1: "Level 1 — Root Triggers",
    2: "Level 2 — Primary Vectors",
    3: "Level 3 — Secondary Metrics",
    4: "Level 4 — Hardware Interfaces",
    5: "Level 5 — Log Signals",
    6: "Level 6 — Terminal State",
}
legend_patches = [
    mpatches.Patch(facecolor=LEVEL_COLORS[l], edgecolor=LEVEL_EDGE_COLORS[l], label=label)
    for l, label in level_labels.items()
]
legend_lines = [
    Line2D([0], [0], color="#63b3ed", linewidth=2, label="Causal Edge (solid)"),
    Line2D([0], [0], color="#f6ad55", linewidth=2, linestyle="dashed", label="Feedback Loop (dashed)"),
]
ax.legend(
    handles=legend_patches + legend_lines,
    loc="lower center",
    ncol=4,
    framealpha=0.3,
    facecolor="#1a202c",
    edgecolor="#4a5568",
    labelcolor="white",
    fontsize=9,
    bbox_to_anchor=(0.5, -0.02),
)

ax.set_title(
    "EWS Digital Twin — Server Failure Causal Graph",
    color="white", fontsize=16, fontweight="bold", pad=20
)
ax.axis("off")
plt.tight_layout()

output_path = "causal_graph.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Graph saved to: {output_path}")
plt.close()
