import torch
import json
from digital_twin import ServerDigitalTwin

def main():
    # 1. Initialize the Digital Twin graph
    twin = ServerDigitalTwin()

    # 2. Load the calibrated weights we just trained
    try:
        twin.load_state_dict(torch.load("calibrated_twin.pth", weights_only=True))
        twin.eval() # Set PyTorch to evaluation mode
        print("Successfully loaded calibrated weights from 'calibrated_twin.pth'\n")
    except FileNotFoundError:
        print("Error: 'calibrated_twin.pth' not found. Please run 'train_model.py' first.")
        return

    # 3. Create a sample "live" telemetry snapshot 
    # Let's simulate a scenario: The system is experiencing a sudden DDoS-like traffic spike.
    live_telemetry = {
        "cpu_cores_utilization": 3.0,
        "memory_utilization": 70.0,
        "net_rx_bytes_per_second": 48000.0,  # High bandwidth (Critical threshold is 50,000)
        "net_bw_accel": 3800.0,              # High acceleration (Critical threshold is 4,000)
        "avg_db_resp_time": 1.0,
        "error_rate": 0.05
    }
    
    print("--- Ingesting Live Telemetry ---")
    print(json.dumps(live_telemetry, indent=2))
    print()

    # 4. Use the Twin's built-in simulation engine to predict if this will cause a crash
    print("Running Fast-Forward Simulation (Max 60 minutes)...")
    prediction = twin.predict_time_to_failure(
        telemetry=live_telemetry, 
        max_minutes=60, 
        degradation_rate=0.03 # Assume the stress worsens slightly every minute
    )

    # 5. Output the prediction results
    if prediction["will_fail"]:
        print(f"\n[ALERT] Failure predicted in {prediction['minutes_to_failure']} minutes!")
        print(f"Severity: {prediction['alert_level']}")
        print(f"Crash Probability reached: {prediction['crash_probability'] * 100:.1f}%")
        
        print("\nRoot Cause Tracing (How the Twin arrived at this conclusion):")
        for step in prediction["root_cause_path"]:
            node = step[0]
            stress = step[1]
            print(f"  -> {node} (Stress: {stress:.2f})")
    else:
        print(f"\n[OK] System is stable. No failure predicted within the next 60 minutes.")
        print(f"Current Status: {prediction['alert_level']}")

if __name__ == "__main__":
    main()
