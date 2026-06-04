import pandas as pd

df = pd.read_csv('ews_telemetry_dataset.csv')

print("Columns:", list(df.columns))
print()
print("Outage_Flag values:", df['Outage_Flag'].unique())
print("Failure_Type values:", df['Failure_Type'].dropna().unique())
print()

outages = df[df['Outage_Flag'] == 1]
print(f"Total outage rows: {len(outages)}")
print()

# Show the start and end of each failure event
print("Outage events breakdown:")
for ft in df['Failure_Type'].dropna().unique():
    sub = df[df['Failure_Type'] == ft]
    print(f"  {ft}:")
    print(f"    Start: {sub.iloc[0]['Timestamp']}")
    print(f"    End:   {sub.iloc[-1]['Timestamp']}")
    print(f"    Duration: {len(sub)} minutes")
    print()

# Show data ranges for key columns
print("Data ranges:")
for col in ['CPU_Util_%', 'Mem_Used_%', 'Swap_Used_%', 'Disk_Queue_Len', 
            'Net_Bandwidth_Mbps', 'Net_TCP_Retrans', 'Log_Error_Count', 'Log_Fatal_Count']:
    print(f"  {col}: min={df[col].min():.2f}, max={df[col].max():.2f}, mean={df[col].mean():.2f}")
