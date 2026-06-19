import pandas as pd

df = pd.read_csv('ews_telemetry_dataset.csv')

# For each crash event, show the 30-minute ramp leading to it
crash_indices = df[df['Outage_Flag'] == 1].index.tolist()

print(f"Crash indices: {crash_indices}")
print()

for idx in crash_indices:
    failure_type = df.loc[idx, 'Failure_Type']
    timestamp = df.loc[idx, 'Timestamp']
    print(f"{'='*70}")
    print(f"CRASH: {failure_type} at {timestamp} (row {idx})")
    print(f"{'='*70}")
    
    # Show 30 minutes before crash
    start = max(0, idx - 30)
    window = df.iloc[start:idx+1]
    
    print(f"  30-min ramp (rows {start} to {idx}):")
    print(f"  CPU:  {window['CPU_Util_%'].values[-10:].round(1)}")
    print(f"  MEM:  {window['Mem_Used_%'].values[-10:].round(1)}")
    print(f"  SWAP: {window['Swap_Used_%'].values[-10:].round(1)}")
    print(f"  DISK_Q: {window['Disk_Queue_Len'].values[-10:].round(1)}")
    print(f"  NET:  {window['Net_Bandwidth_Mbps'].values[-10:].round(0)}")
    print(f"  TCP_R: {window['Net_TCP_Retrans'].values[-10:]}")
    print(f"  ERRORS: {window['Log_Error_Count'].values[-10:]}")
    print(f"  FATAL: {window['Log_Fatal_Count'].values[-10:]}")
    print()
