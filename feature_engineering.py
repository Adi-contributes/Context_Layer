import pandas as pd
import numpy as np
import os

print("Loading raw telemetry dataset...")
input_path = os.path.join(os.getcwd(), 'ews_telemetry_dataset.csv')
df = pd.read_csv(input_path)
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

print("Phase 2a: Generating Target Labels (The 'Answers' for our AI)...")

# Initialize Minutes_to_Failure with a high default value (e.g., 24 hours / 1440 mins)
# This represents "Healthy / Far from failure"
df['Minutes_to_Failure'] = 1440 

# We need to work backwards from each outage to calculate the countdown timer
outage_indices = df[df['Outage_Flag'] == 1].index

for outage_idx in outage_indices:
    # Look back 4 hours (240 minutes) before the crash
    for i in range(240):
        current_idx = outage_idx - i
        if current_idx >= 0:
            df.loc[current_idx, 'Minutes_to_Failure'] = min(df.loc[current_idx, 'Minutes_to_Failure'], i)

# Classification Targets: Escalating Alert Windows
df['Will_Fail_in_15m'] = (df['Minutes_to_Failure'] <= 15).astype(int)
df['Will_Fail_in_30m'] = (df['Minutes_to_Failure'] <= 30).astype(int)
df['Will_Fail_in_60m'] = (df['Minutes_to_Failure'] <= 60).astype(int)


print("Phase 2b: Feature Engineering (Adding rolling context)...")

features_to_roll = [
    'CPU_Util_%', 'CPU_LoadAvg', 'Mem_Used_%', 'Swap_Used_%', 
    'Disk_IOPS', 'Disk_Queue_Len', 'Net_Bandwidth_Mbps', 'Net_TCP_Retrans',
    'Log_Info_Count', 'Log_Warn_Count', 'Log_Error_Count'
]

# We calculate the 5-minute and 15-minute moving averages and volatility (std dev)
for col in features_to_roll:
    # 5-Minute context
    df[f'{col}_5m_avg'] = df[col].rolling(window=5, min_periods=1).mean().round(2)
    df[f'{col}_5m_std'] = df[col].rolling(window=5, min_periods=1).std().fillna(0).round(2)
    
    # 15-Minute context
    df[f'{col}_15m_avg'] = df[col].rolling(window=15, min_periods=1).mean().round(2)

print("Saving engineered dataset...")
output_path = os.path.join(os.getcwd(), 'ews_features_dataset.csv')
df.to_csv(output_path, index=False)

print(f"Feature engineering complete! Saved to: {output_path}")
print("New Target Summary:")
print(f"Total minutes in 'Warning (60m)' state: {df['Will_Fail_in_60m'].sum()}")
print(f"Total minutes in 'Alert (30m)' state: {df['Will_Fail_in_30m'].sum()}")
print(f"Total minutes in 'Critical (15m)' state: {df['Will_Fail_in_15m'].sum()}")
