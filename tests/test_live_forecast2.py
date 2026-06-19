import pandas as pd
from metric_forecaster import MetricForecaster

# Load data and model
df = pd.read_csv("ews_features_dataset.csv")
forecaster = MetricForecaster.load("models/forecaster")

def test_forecast_steady_state(telemetry):
    recent_history = df.tail(60).copy()
    
    # Overwrite the entire 60-minute history to simulate steady state
    for k, v in telemetry.items():
        if k in recent_history.columns:
            recent_history[k] = v
            
    return forecaster.forecast(recent_history)

print("Healthy preset (steady state):")
healthy = {"cpu_cores_utilization": 0.5, "memory_utilization": 20.0, "net_rx_bytes_per_second": 100.0, "net_bw_accel": 0.0, "avg_db_resp_time": 0.1, "error_rate": 0.001}
print(test_forecast_steady_state(healthy)[20])

print("\nDDoS preset (steady state):")
ddos = {"cpu_cores_utilization": 8.0, "memory_utilization": 40.0, "net_rx_bytes_per_second": 80000000.0, "net_bw_accel": 5000.0, "avg_db_resp_time": 0.5, "error_rate": 0.6}
print(test_forecast_steady_state(ddos)[20])
