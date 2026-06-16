import pandas as pd

df = pd.read_csv('ews_telemetry_dataset.csv')
print('Shape:', df.shape)
print('Columns:', list(df.columns))
print()
print('Unique Failure_Type:')
print(df['Failure_Type'].value_counts())
print()
print('Outage_Flag:')
print(df['Outage_Flag'].value_counts())
print()
print('Date range:', df['Timestamp'].min(), 'to', df['Timestamp'].max())
print()
print('Descriptive stats for key metrics:')
key_cols = ['cpu_cores_utilization', 'memory_utilization', 'net_rx_bytes_per_second', 'avg_db_resp_time', 'error_rate']
print(df[key_cols].describe())
