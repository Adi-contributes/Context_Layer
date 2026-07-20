"""
Lightweight Flask API that serves data from the EWS dataset and runs
live predictions through the calibrated Digital Twin.

This file exists ONLY for the testing/prototyping dashboard.
It does NOT modify any core engine files.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import torch
import json
from digital_twin import ServerDigitalTwin
from metric_forecaster import MetricForecaster

app = Flask(__name__)

# ---------------------------------------------------------------------------
# CORS — explicitly scoped to localhost dev origins only.
# DO NOT use CORS(app) bare — that defaults to Access-Control-Allow-Origin: *
# which allows any website's JS to call this API.
#
# For production: replace the list below with your actual dashboard domain,
# e.g. ["https://lighthouse.incedo.com"]
# ---------------------------------------------------------------------------
CORS(
    app,
    origins=["http://localhost:5050", "http://127.0.0.1:5050", "null"],  # "null" covers file:// origin
    methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# Load data and model once at startup
# ---------------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv("ews_features_dataset.csv")

print("Loading calibrated Digital Twin...")
twin = ServerDigitalTwin()
try:
    twin.load_state_dict(torch.load("calibrated_twin.pth", weights_only=True))
    twin.eval()
    print("Calibrated weights loaded successfully.")
except FileNotFoundError:
    print("WARNING: calibrated_twin.pth not found — using seed weights.")

print("Loading MetricForecaster...")
try:
    forecaster = MetricForecaster.load("models/forecaster")
    print(f"Loaded forecaster with {len(forecaster.models)} models.")
except Exception as e:
    print(f"WARNING: forecaster not found or error loading: {e}")
    forecaster = None

# ---------------------------------------------------------------------------
# Helper: Run the twin on a single telemetry row and return full state
# ---------------------------------------------------------------------------
def run_twin_on_row(row):
    telemetry = {
        "cpu_cores_utilization": float(row.get("cpu_cores_utilization", 0)),
        "memory_utilization": float(row.get("memory_utilization", 0)),
        "net_rx_bytes_per_second": float(row.get("net_rx_bytes_per_second", 0)),
        "net_bw_accel": float(row.get("net_bw_accel", 0)),
        "avg_db_resp_time": float(row.get("avg_db_resp_time", 0)),
        "error_rate": float(row.get("error_rate", 0)),
    }
    twin.ingest_telemetry(telemetry)
    twin.propagate(iterations=3)
    alert_level, emoji, deepest, stressed = twin.get_alert_level()
    crash_prob = twin.state.get("Server Crash / Node Evacuation", 0.0)

    # Gather all node stresses by level
    node_stresses = {}
    for name, cfg in twin.NODE_CONFIG.items():
        node_stresses[name] = {
            "stress": round(twin.state.get(name, 0.0), 4),
            "level": cfg["level"],
        }

    return {
        "alert_level": alert_level,
        "crash_probability": round(crash_prob, 4),
        "deepest_level": deepest,
        "node_stresses": node_stresses,
        "telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/api/overview", methods=["GET"])
def overview():
    """Return dataset overview statistics."""
    total_rows = len(df)
    failures = df[df["Outage_Flag"] == 1]
    failure_events = []
    for _, row in failures.iterrows():
        failure_events.append({
            "timestamp": row["Timestamp"],
            "type": row["Failure_Type"],
            "cpu": round(float(row["cpu_cores_utilization"]), 2),
            "memory": round(float(row["memory_utilization"]), 2),
            "network": round(float(row["net_rx_bytes_per_second"]), 2),
            "net_accel": round(float(row["net_bw_accel"]), 2),
            "db_resp": round(float(row["avg_db_resp_time"]), 2),
            "error_rate": round(float(row["error_rate"]), 4),
        })

    return jsonify({
        "total_minutes": total_rows,
        "date_range": {"start": df["Timestamp"].min(), "end": df["Timestamp"].max()},
        "total_failures": len(failures),
        "failure_events": failure_events,
        "failure_types": list(df["Failure_Type"].dropna().unique()),
    })


@app.route("/api/timeline", methods=["GET"])
def timeline():
    """Return sampled telemetry for the full 7-day timeline (every 15 min)."""
    sampled = df.iloc[::15].copy()
    records = []
    for _, row in sampled.iterrows():
        records.append({
            "timestamp": row["Timestamp"],
            "cpu": round(float(row["cpu_cores_utilization"]), 3),
            "memory": round(float(row["memory_utilization"]), 3),
            "network": round(float(row["net_rx_bytes_per_second"]), 3),
            "net_accel": round(float(row["net_bw_accel"]), 3),
            "db_resp": round(float(row["avg_db_resp_time"]), 3),
            "error_rate": round(float(row["error_rate"]), 4),
            "outage": int(row["Outage_Flag"]),
            "failure_type": row["Failure_Type"] if pd.notna(row["Failure_Type"]) else None,
            "minutes_to_failure": int(row["Minutes_to_Failure"]) if row["Minutes_to_Failure"] < 1440 else None,
        })
    return jsonify(records)


@app.route("/api/failure/<failure_type>", methods=["GET"])
def failure_detail(failure_type):
    """Return minute-by-minute data for 90 minutes around a specific failure event."""
    failure_row = df[(df["Outage_Flag"] == 1) & (df["Failure_Type"] == failure_type)]
    if failure_row.empty:
        return jsonify({"error": "Failure type not found"}), 404

    idx = failure_row.index[0]
    start = max(0, idx - 60)
    end = min(len(df), idx + 30)
    window = df.iloc[start:end]

    records = []
    for _, row in window.iterrows():
        records.append({
            "timestamp": row["Timestamp"],
            "cpu": round(float(row["cpu_cores_utilization"]), 3),
            "memory": round(float(row["memory_utilization"]), 3),
            "network": round(float(row["net_rx_bytes_per_second"]), 3),
            "net_accel": round(float(row["net_bw_accel"]), 3),
            "db_resp": round(float(row["avg_db_resp_time"]), 3),
            "error_rate": round(float(row["error_rate"]), 4),
            "outage": int(row["Outage_Flag"]),
            "minutes_to_failure": int(row["Minutes_to_Failure"]) if row["Minutes_to_Failure"] < 1440 else None,
        })
    return jsonify({
        "failure_type": failure_type,
        "crash_timestamp": failure_row.iloc[0]["Timestamp"],
        "timeline": records,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Run a live prediction from user-provided telemetry values."""
    data = request.json
    telemetry = {
        "cpu_cores_utilization": float(data.get("cpu", 0)),
        "memory_utilization": float(data.get("memory", 0)),
        "net_rx_bytes_per_second": float(data.get("network", 0)),
        "net_bw_accel": float(data.get("net_accel", 0)),
        "avg_db_resp_time": float(data.get("db_resp", 0)),
        "error_rate": float(data.get("error_rate", 0)),
    }
    prediction = twin.predict_time_to_failure(
        telemetry=telemetry, max_minutes=60, degradation_rate=0.03
    )

    # Get node stresses for the initial state
    twin.ingest_telemetry(telemetry)
    twin.propagate(iterations=3)
    node_stresses = {}
    for name, cfg in twin.NODE_CONFIG.items():
        node_stresses[name] = {
            "stress": round(twin.state.get(name, 0.0), 4),
            "level": cfg["level"],
        }

    # Run XGBoost forecaster
    forecast_results = None
    if forecaster is not None:
        try:
            # We need recent history. Take the last 60 rows from our dataset.
            recent_history = df.tail(60).copy()
            
            # Apply the injected "Live" telemetry to the entire 60-minute history
            # to simulate a steady state, so rolling averages/lags fully register it.
            for k, v in telemetry.items():
                if k in recent_history.columns:
                    recent_history[k] = v
                    
            # Generate the forecasts
            forecast_results = forecaster.forecast(recent_history)
        except Exception as e:
            print(f"Error running forecaster: {e}")
            forecast_results = None

    return jsonify({
        "will_fail": prediction["will_fail"],
        "minutes_to_failure": prediction["minutes_to_failure"],
        "alert_level": prediction["alert_level"],
        "crash_probability": prediction["crash_probability"],
        "root_cause_path": prediction["root_cause_path"],
        "simulation_timeline": prediction["simulation_timeline"],
        "node_stresses": node_stresses,
        "forecasts": forecast_results,
    })


@app.route("/api/weights", methods=["GET"])
def weights():
    """Return the current calibrated weight drift report."""
    from shadow_replay import ShadowReplay
    replay = ShadowReplay(twin)
    # We need to restore seed weights for comparison
    drift_list = []
    for i in range(len(twin.forward_src)):
        src_name = twin.node_names[twin.forward_src[i].item()]
        tgt_name = twin.node_names[twin.forward_tgt[i].item()]
        seed_w = twin.seed_forward_weights[i].item()
        current_w = twin.forward_weights[i].item()
        drift = current_w - seed_w
        drift_list.append({
            "edge": f"{src_name} → {tgt_name}",
            "source": src_name,
            "target": tgt_name,
            "seed_weight": round(seed_w, 4),
            "current_weight": round(current_w, 4),
            "drift": round(drift, 4),
            "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
        })
    for i in range(len(twin.feedback_src)):
        src_name = twin.node_names[twin.feedback_src[i].item()]
        tgt_name = twin.node_names[twin.feedback_tgt[i].item()]
        seed_w = twin.seed_feedback_weights[i].item()
        current_w = twin.feedback_weights[i].item()
        drift = current_w - seed_w
        drift_list.append({
            "edge": f"{src_name} → {tgt_name}",
            "source": src_name,
            "target": tgt_name,
            "seed_weight": round(seed_w, 4),
            "current_weight": round(current_w, 4),
            "drift": round(drift, 4),
            "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
            "is_feedback": True,
        })
    drift_list.sort(key=lambda x: abs(x["drift"]), reverse=True)
    return jsonify(drift_list)


@app.route("/api/graph", methods=["GET"])
def graph():
    """Return the full causal graph structure for visualization."""
    nodes = []
    for name, cfg in twin.NODE_CONFIG.items():
        nodes.append({
            "id": name,
            "level": cfg["level"],
            "metric_key": cfg.get("metric_key"),
            "healthy_max": cfg["healthy_max"],
            "critical_threshold": cfg["critical_threshold"],
            "unit": cfg["unit"],
        })

    edges = []
    for src, tgt, weight, is_fb in twin.EDGE_DEFINITIONS:
        # Get current calibrated weight
        if is_fb:
            idx = None
            for i in range(len(twin.feedback_src)):
                if (twin.node_names[twin.feedback_src[i].item()] == src and
                    twin.node_names[twin.feedback_tgt[i].item()] == tgt):
                    idx = i
                    break
            current_w = twin.feedback_weights[idx].item() if idx is not None else weight
        else:
            idx = None
            for i in range(len(twin.forward_src)):
                if (twin.node_names[twin.forward_src[i].item()] == src and
                    twin.node_names[twin.forward_tgt[i].item()] == tgt):
                    idx = i
                    break
            current_w = twin.forward_weights[idx].item() if idx is not None else weight

        edges.append({
            "source": src,
            "target": tgt,
            "seed_weight": weight,
            "current_weight": round(current_w, 4),
            "is_feedback": is_fb,
        })

    return jsonify({"nodes": nodes, "edges": edges})


if __name__ == "__main__":
    print("\n Dashboard API running at http://localhost:5050")
    print(" Open dashboard.html in your browser\n")
    app.run(port=5050, debug=False)
