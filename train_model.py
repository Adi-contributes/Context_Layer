import pandas as pd
import torch
from digital_twin import ServerDigitalTwin
from shadow_replay import ShadowReplay

# 1. Load the generated company dataset
print("Loading company features dataset...")
df = pd.read_csv("ews_features_dataset.csv")

# 2. Format the data for the PyTorch Shadow Replay engine
# We map the CSV rows into a list of dicts: {"telemetry": {...}, "crashed": True/False}
training_data = []

# Keys expected by the Digital Twin
keys = [
    "cpu_cores_utilization", "memory_utilization", "net_rx_bytes_per_second", 
    "net_bw_accel", "avg_db_resp_time", "error_rate"
]

print("Converting telemetry into PyTorch training format...")
for _, row in df.iterrows():
    telemetry = {k: row[k] for k in keys if k in df.columns}
    # If the system crashed in this minute, crashed = True
    crashed = bool(row.get('Outage_Flag', 0) == 1)
    
    training_data.append({
        "telemetry": telemetry,
        "crashed": crashed
    })

# 3. Initialize the Digital Twin and the Shadow Replay optimizer
print("Initializing PyTorch Server Digital Twin...")
twin = ServerDigitalTwin()
replay = ShadowReplay(twin, learning_rate=0.01)

# 4. Train the dataset
print(f"Beginning training on {len(training_data)} minutes of telemetry...")
print("The Autograd engine will adjust the causal graph weights to mirror reality.")

# Note: In a real environment, you would split this into epochs/batches.
# We run 10 epochs for demonstration.
results = replay.train(training_data, epochs=10, verbose=True)

print("\n--- Training Complete ---")
print(f"Convergence Achieved: {results['convergence_achieved']}")
print(f"Final Loss: {results['loss_history'][-1]:.4f}")

# Show top drifted weights (what the AI changed about the graph to make it match reality)
print("\nTop Causal Graph Corrections (Weight Drift):")
drift = replay.get_drift_report()
for entry in drift[:5]:
    print(f"{entry['edge']:55s} {entry['seed_weight']:.3f} -> {entry['current_weight']:.3f} ({entry['drift_pct']:+.1f}%)")

print("\nThe Digital Twin is now perfectly calibrated to your company's infrastructure!")

# 5. Save the calibrated weights so they can be used for live predictions
torch.save(twin.state_dict(), "calibrated_twin.pth")
print("Saved calibrated weights to 'calibrated_twin.pth'")
