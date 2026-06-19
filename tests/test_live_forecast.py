import pandas as pd
from metric_forecaster import MetricForecaster

# Load data and model
df = pd.read_csv("ews_features_dataset.csv")
forecaster = MetricForecaster.load("models/forecaster")

def test_forecast(telemetry):
    recent_history = df.tail(60).copy()
    last_time = pd.to_datetime(recent_history["Timestamp"].iloc[-1])
    new_row = recent_history.iloc[-1].copy()
    new_row["Timestamp"] = last_time + pd.Timedelta(minutes=1)
    for k, v in telemetry.items():
        if k in new_row.index:
            new_row[k] = v
    recent_history = pd.concat([recent_history, pd.DataFrame([new_row])], ignore_index=True)
    return forecaster.forecast(recent_history)

print("Healthy preset:")
healthy = {"cpu_cores_utilization": 0.5, "memory_utilization": 20.0, "net_rx_bytes_per_second": 100.0, "net_bw_accel": 0.0, "avg_db_resp_time": 0.1, "error_rate": 0.001}
print(test_forecast(healthy)[20])

print("\nDDoS preset:")
ddos = {"cpu_cores_utilization": 8.0, "memory_utilization": 40.0, "net_rx_bytes_per_second": 80000000.0, "net_bw_accel": 5000.0, "avg_db_resp_time": 0.5, "error_rate": 0.6}
print(test_forecast(ddos)[20])
