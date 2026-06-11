import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.transforms as transforms
import numpy as np

# =============================================
# 1. DEFINE THE GRAPH (same as causal_graph.py)
# =============================================
G = nx.DiGraph()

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
    ("Database Dependencies",        "Memory Usage",                 True),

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
    ("GC Pause Loops",               "CPU Utilization",              True),
    ("GC Pause Loops",               "Memory Usage",                 True),

    # L3 -> L4 & L5
    ("Context Switches",             "Thread Pool Exhaustion",       False),
    ("Context Switches",             "Disk I/O & Queue Length",      False),
    ("Swap & Page Faults",           "Disk I/O & Queue Length",      False),
    ("Swap & Page Faults",           "System Warnings / OOM Kills",  False),
    ("Swap & Page Faults",           "CPU Utilization",              True),
    ("Connection Pool Depletion",    "Thread Pool Exhaustion",       False),
    ("Connection Pool Depletion",    "App Error Count (5xx Storm)",  False),
    ("TCP Retransmits",              "Health Check Timeouts",        False),
    ("TCP Retransmits",              "App Error Count (5xx Storm)",  False),
    ("GC Pause Loops",               "Health Check Timeouts",        False),

    # L2 -> L4
    ("CPU Utilization",              "Thread Pool Exhaustion",       False),

    # L4 -> L5
    ("Thread Pool Exhaustion",       "App Error Count (5xx Storm)",  False),
    ("Thread Pool Exhaustion",       "Health Check Timeouts",        False),
    ("Disk I/O & Queue Length",      "App Error Count (5xx Storm)",  False),
    ("Disk I/O & Queue Length",      "System Warnings / OOM Kills",  False),

    # L4 intra-level feedback
    ("App Error Count (5xx Storm)",  "Disk I/O & Queue Length",      True),
    ("App Error Count (5xx Storm)",  "Disk Full / Storage Capacity", False),
    ("Disk Full / Storage Capacity", "App Error Count (5xx Storm)",  True),

    # L5 lateral cascade
    ("System Warnings / OOM Kills",  "App Error Count (5xx Storm)",  True),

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
# 2. LAYOUT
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
# 3. COLOR PALETTE
# =============================================
LEVEL_COLORS = {
    1: "#4a5568",
    2: "#2b4c7e",
    3: "#2c5282",
    4: "#975a16",
    5: "#9b2c2c",
    6: "#1a202c",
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
# 4. BROADER CATEGORY BANDS
# Each band groups one or more graph levels into
# a human-readable category label.
# =============================================

# Map graph levels -> broader category
# (category_label, [levels], band_color, text_color)
CATEGORIES = [
    {
        "label":      "[ EXT ]  External / Business Layer",
        "sublabel":   "Traffic surges, attacks, deployments & config changes",
        "levels":     [1],
        "color":      "#805ad5",   # purple
        "alpha":      0.13,
        "edge_color": "#b794f4",
    },
    {
        "label":      "[ OS ]  OS & Runtime Layer",
        "sublabel":   "CPU, memory, network & database resource consumption",
        "levels":     [2, 3],
        "color":      "#2b6cb0",   # blue
        "alpha":      0.13,
        "edge_color": "#63b3ed",
    },
    {
        "label":      "[ HW ]  Hardware & Capacity Layer",
        "sublabel":   "Disk I/O, storage limits & thread-pool saturation",
        "levels":     [4],
        "color":      "#c05621",   # amber
        "alpha":      0.15,
        "edge_color": "#f6ad55",
    },
    {
        "label":      "[ OBS ]  Observability & Signal Layer",
        "sublabel":   "OOM kills, 5xx storms & health-check failures",
        "levels":     [5],
        "color":      "#c53030",   # red
        "alpha":      0.14,
        "edge_color": "#fc8181",
    },
    {
        "label":      "[ FAIL ]  Failure / Outcome Layer",
        "sublabel":   "Node evacuation & full server crash",
        "levels":     [6],
        "color":      "#1a202c",   # near-black
        "alpha":      0.40,
        "edge_color": "#e53e3e",
    },
]


def get_band_y_bounds(levels):
    """Return (y_bottom, y_top) in data coords for a set of levels,
    with some vertical padding around the node circles."""
    y_values = []
    for lvl in levels:
        y_values.append(-lvl * Y_STEP)
    pad = 1.0          # half-height of a node (~1 data unit) + margin
    return min(y_values) - pad, max(y_values) + pad


def get_all_x_bounds():
    """Return (x_left, x_right) across all nodes with horizontal padding."""
    xs = [p[0] for p in pos.values()]
    pad = 2.5
    return min(xs) - pad, max(xs) + pad

# =============================================
# 5. DRAW
# =============================================
fig, ax = plt.subplots(figsize=(28, 22))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

x_left, x_right = get_all_x_bounds()
band_width = x_right - x_left

# --- Draw category bands BEHIND the nodes ---
for cat in CATEGORIES:
    y_bot, y_top = get_band_y_bounds(cat["levels"])
    band_height = y_top - y_bot

    rect = mpatches.FancyBboxPatch(
        (x_left, y_bot),
        band_width, band_height,
        boxstyle="round,pad=0.15",
        linewidth=1.5,
        edgecolor=cat["edge_color"],
        facecolor=cat["color"],
        alpha=cat["alpha"],
        zorder=0,
    )
    ax.add_patch(rect)

    # Category label — positioned on the right edge, vertically centred
    label_x = x_right - 0.25
    label_y_center = y_bot + band_height / 2

    ax.text(
        label_x, label_y_center + 0.28,
        cat["label"],
        color=cat["edge_color"],
        fontsize=9.5,
        fontweight="bold",
        ha="right",
        va="center",
        zorder=1,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#0d1117",
            edgecolor=cat["edge_color"],
            alpha=0.75,
            linewidth=1.0,
        ),
    )
    ax.text(
        label_x, label_y_center - 0.35,
        cat["sublabel"],
        color=cat["edge_color"],
        fontsize=7.0,
        fontstyle="italic",
        ha="right",
        va="center",
        alpha=0.75,
        zorder=1,
    )

# --- Draw hierarchy arrows on the left side (Category to Category) ---
arrow_x = x_left + 0.5
for i in range(len(CATEGORIES) - 1):
    src_cat = CATEGORIES[i]
    tgt_cat = CATEGORIES[i + 1]
    
    src_bot, src_top = get_band_y_bounds(src_cat["levels"])
    tgt_bot, tgt_top = get_band_y_bounds(tgt_cat["levels"])
    
    # Arrow starts slightly inside the source band, to make the tail longer
    arrow = mpatches.FancyArrowPatch(
        (arrow_x, src_bot + 0.8), (arrow_x, tgt_top),
        connectionstyle="arc3,rad=0",
        color="#63b3ed",  # Theme color matching the causal edges
        alpha=0.85,
        arrowstyle="-|>",
        mutation_scale=45,  # Larger arrows
        linewidth=3.5,
        zorder=3
    )
    ax.add_patch(arrow)

# --- Draw nodes ---
nx.draw_networkx_nodes(
    G, pos, ax=ax,
    node_color=node_colors,
    edgecolors=node_edge_colors,
    node_size=4500,
    linewidths=1.5,
)

# --- Draw node labels ---
nx.draw_networkx_labels(
    G, pos, ax=ax,
    font_color="white",
    font_size=7.5,
    font_weight="bold",
)

# --- Draw solid causal edges ---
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

# --- Draw dashed feedback edges ---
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
# 6. LEGEND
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

# Category band legend patches
cat_legend = [
    mpatches.Patch(
        facecolor=cat["color"], edgecolor=cat["edge_color"],
        alpha=0.6, label=cat["label"].split("  ", 1)[-1]  # strip emoji
    )
    for cat in CATEGORIES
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
    "EWS Digital Twin — Broader Server Failure Causal Graph",
    color="white", fontsize=16, fontweight="bold", pad=20,
)
ax.axis("off")
plt.tight_layout()

output_path = "broader_causal_graph.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Graph saved to: {output_path}")
plt.close()
