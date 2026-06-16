# Self-Calibrating Server Digital Twin: Project Overview

> **CRITICAL RULE FOR ALL AI AGENTS:**
> `overview.md` HAS TO BE UPDATED WITHOUT USER PERMISSION WHENEVER THERE IS A CHANGE IN THE PROJECT. The update should contain everything that has happened, explained nicely yet briefly.

## 1. Project Purpose & Architecture
The project is an Early Warning System (EWS) for enterprise servers. It uses a **Causal Graph-based Digital Twin** to simulate server health, propagate stress metrics, and predict time-to-failure. The system self-calibrates by learning from historical telemetry, adjusting the importance of different metrics based on how the server actually behaves.

### Core Architecture Components
1. **Digital Twin (`digital_twin.py`)**: A PyTorch-based directed causal graph representing server components (nodes) and their causal relationships (edges).
2. **Shadow Replay (`shadow_replay.py`)**: The self-calibration learning loop. It replays historical telemetry through the Twin, compares predicted crash probabilities with actual outcomes, and adjusts edge weights using PyTorch's Autograd and Adam optimizer.
3. **Unstructured Log Parser (`unstructured_log_parser.py`)**: A format-agnostic ingestion engine handling JSON, tabular data (CSV/Markdown), and even images (via OCR). It normalizes arbitrary metric names into the Twin's expected schema.
4. **Dashboard (`dashboard_api.py`, `dashboard.html/js/css`)**: A lightweight Flask and Vanilla JS web interface for testing, visualizing the causal graph, tracking weight drift, and running live predictions.

## 2. Tech Stack
- **Core Engine & Machine Learning**: Python 3, PyTorch (`nn.Module`, Autograd, Adam Optimizer).
- **Graph & Visualization**: NetworkX, Matplotlib (for generating static graphs).
- **Data Ingestion & OCR**: Pandas, EasyOCR (for extracting text from screenshots/images), `csv`, `json`.
- **Web Dashboard**: Flask (Python backend), Vanilla HTML/JS/CSS (frontend).

## 3. How It Works (The Engine)

### The Causal Graph
The Twin maps server metrics into a 6-level hierarchy:
1. **Level 1 (Root Triggers)**: Traffic Surges, DDoS, Bad Deploys, Operator Misconfig.
2. **Level 2 (Primary Vectors)**: CPU, Memory, Network Bandwidth, DB Dependencies.
3. **Level 3 (Secondary Metrics)**: Context Switches, Swap, GC Pauses, TCP Retransmits, Connection Pool.
4. **Level 4 (Hardware Interfaces)**: Disk I/O, Disk Full, Thread Pool.
5. **Level 5 (Log Signals)**: OOM Kills, 5xx Storms, Health Check Timeouts.
6. **Level 6 (Terminal State)**: Server Crash / Node Evacuation.

Edges connect these nodes (e.g., CPU -> Context Switches) with a specific transmission weight. Feedback loops are also present (e.g., GC Pauses -> CPU).

### The Forward Pass (Stress Propagation)
Raw telemetry is ingested and converted into normalized "stress scores" (0.0 to 1.0) based on predefined healthy and critical thresholds. `digital_twin.py` runs a differentiable forward pass:
- It processes forward edges in topological order.
- Node stress is calculated using `torch.max(observed, propagated)`.
- Feedback loops are unrolled over a set number of iterations to allow the stress state to converge.

### Shadow Replay (Learning Loop)
This loop calibrates the Twin from seed/industry-average weights to a specific server's unique behavior:
- **Loss Calculation**: Computes Mean Squared Error (MSE) between the Twin's predicted crash stress and the actual binary outcome (Crash/No Crash) from historical data.
- **Backpropagation**: PyTorch Autograd automatically calculates exact gradients through the entire graph, including Backpropagation Through Time (BPTT) for the unrolled feedback loops.
- **Optimizer Step**: The Adam optimizer adjusts the edge weights (`nn.Parameter`) to minimize loss.
- **Clamping**: Weights are clamped within bounds `[0.05, 0.99]` to prevent dead edges (0.0) or runaway amplification (1.0+).

## 4. Key Decisions & Changes Made

1. **Migration to PyTorch**:
   - *Why*: The original pure-Python implementation required manual gradient routing which was complex and brittle, especially for feedback loops. PyTorch Autograd natively handles the exact derivative chain.
   - *Change*: Edge weights became learnable `nn.Parameter` tensors. The forward pass was rewritten using PyTorch tensor operations to build a dynamic computation graph.
2. **`torch.max(observed, propagated)`**:
   - *Why*: Needed an elegant way to determine if a node's stress came from direct observation or upstream propagation. Gradients should only flow backward if propagation was the dominant cause.
   - *Change*: PyTorch's `max` function automatically routes the gradient ONLY to the larger input, eliminating ~50 lines of manual gradient tracking logic.
3. **Unrolled Feedback Loops (BPTT)**:
   - *Why*: Feedback edges (like App Errors -> Disk I/O -> App Errors) needed to settle into a stable state during a single timestep.
   - *Change*: Feedback is applied in a secondary loop repeated `num_iterations` times during the forward pass, enabling PyTorch to compute exact gradients through time.
4. **Adam Optimizer**:
   - *Why*: Standard gradient descent oscillated heavily on volatile edges and was too slow on stale/inactive edges.
   - *Change*: Introduced the Adam optimizer in `shadow_replay.py` because it adapts per-weight learning rates, leading to faster and more stable convergence.
5. **Format-Agnostic Log Parser**:
   - *Why*: Telemetry comes from disjointed, real-world sources (e.g., Kibana JSON, Metricbeat CSVs, or even Grafana screenshots).
   - *Change*: Built `unstructured_log_parser.py` utilizing regex heuristics and EasyOCR to parse JSON, JSONL, tabular formats, and images. It employs a massive alias map (`FIELD_ALIAS_MAP`) to normalize arbitrary field names into the Twin's strict `metric_key` format.
