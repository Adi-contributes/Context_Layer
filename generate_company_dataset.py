import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

SEED_FILE = 'data_outage_22may.csv'
OUTPUT_FILE = 'ews_telemetry_dataset.csv'
DAYS = 7
MINUTES_PER_DAY = 24 * 60
TOTAL_MINUTES = DAYS * MINUTES_PER_DAY
START_TIME = datetime(2026, 5, 23, 0, 0) # Start the day after the seed data

print(f"Loading seed data from {SEED_FILE}...")
seed_df = pd.read_csv(SEED_FILE)

# Filter to healthy data to get baseline stats (outage == 'no')
healthy_df = seed_df[seed_df['outage'] == 'no']

# Calculate baseline stats for key columns we care about
stats = {}
cols_to_simulate = [
    'cpu_cores_utilization', 'memory_utilization', 'net_rx_bytes_per_second',
    'avg_db_resp_time', 'error_rate', 'total_request', 'latency_percentile99',
    'error_count', 'net_errors_per_second'
]

# Ensure cols exist, fallback to 0 if not found
for c in cols_to_simulate:
    if c in healthy_df.columns:
        stats[c] = {'mean': healthy_df[c].mean(), 'std': healthy_df[c].std()}
    else:
        stats[c] = {'mean': 0.0, 'std': 0.0}

print("Extrapolating 7-day baseline with diurnal traffic patterns...")
# Initialize arrays
times = [START_TIME + timedelta(minutes=i) for i in range(TOTAL_MINUTES)]
data = {c: np.zeros(TOTAL_MINUTES) for c in cols_to_simulate}
outage_flag = np.zeros(TOTAL_MINUTES)
failure_type = ['None'] * TOTAL_MINUTES

for i in range(TOTAL_MINUTES):
    hour = times[i].hour
    # Diurnal factor: peaks mid-day, low at night
    traffic_factor = np.sin(np.pi * (hour - 6) / 12) if 6 <= hour <= 18 else -0.5
    traffic_factor = max(0.2, traffic_factor) + np.random.normal(0, 0.05)
    
    # Generate baseline using seed stats scaled by traffic
    data['cpu_cores_utilization'][i] = max(0.1, traffic_factor * stats['cpu_cores_utilization']['mean'] * 2 + np.random.normal(0, stats['cpu_cores_utilization']['std']))
    data['memory_utilization'][i] = max(5.0, stats['memory_utilization']['mean'] + traffic_factor * 2 + np.random.normal(0, stats['memory_utilization']['std']))
    data['net_rx_bytes_per_second'][i] = max(0, traffic_factor * stats['net_rx_bytes_per_second']['mean'] * 3 + np.random.normal(0, stats['net_rx_bytes_per_second']['std']))
    data['avg_db_resp_time'][i] = max(0, stats['avg_db_resp_time']['mean'] + np.random.normal(0, stats['avg_db_resp_time']['std']))
    data['error_rate'][i] = max(0, np.random.normal(0, 0.001)) # Normal healthy errors
    data['total_request'][i] = max(10, traffic_factor * stats['total_request']['mean'] * 2 + np.random.normal(0, stats['total_request']['std']))
    data['latency_percentile99'][i] = max(0, stats['latency_percentile99']['mean'] + traffic_factor * 0.5 + np.random.normal(0, stats['latency_percentile99']['std']))
    data['error_count'][i] = int(data['error_rate'][i] * data['total_request'][i])
    data['net_errors_per_second'][i] = 0

print("Injecting organic failure scenarios...")
np.random.seed(42)
random.seed(42)

# 1. Organic Traffic Surge (Day 1)
start_idx = 1 * MINUTES_PER_DAY + 10 * 60 # 10 AM
duration = 240 # 4 hours
for j in range(duration):
    idx = start_idx + j
    progress = j / duration # Smooth ramp
    data['total_request'][idx] *= (1 + progress * 5) # 500% spike
    data['cpu_cores_utilization'][idx] *= (1 + progress * 4)
    data['net_rx_bytes_per_second'][idx] *= (1 + progress * 5)
    data['latency_percentile99'][idx] *= (1 + progress * 2)
    # No massive errors unless it hits extreme limits
    if progress > 0.9:
        data['error_rate'][idx] = 0.05
    
    if j == duration - 1:
        outage_flag[idx] = 1
        failure_type[idx] = 'Organic_Surge_Crash'

# 2. DDoS Attack (Day 3)
start_idx = 3 * MINUTES_PER_DAY + 14 * 60 # 2 PM
duration = 2 # Hits in 2 minutes! (Massive Double Derivative)
for j in range(duration):
    idx = start_idx + j
    progress = (j + 1) / duration
    # Network bandwidth goes to the moon instantly, but total requests (L7) drop
    data['net_rx_bytes_per_second'][idx] += progress * 100000000 # Massive byte surge
    data['net_errors_per_second'][idx] += progress * 5000 # Packet drops
    data['cpu_cores_utilization'][idx] += progress * 10 # Kernel interrupt thrashing
    data['error_rate'][idx] = 0.8
    data['total_request'][idx] *= 0.1 # Real traffic drowned out
    
    if j == duration - 1:
        outage_flag[idx] = 1
        failure_type[idx] = 'DDoS_Attack'

# 3. Memory Leak (Day 5)
start_idx = 5 * MINUTES_PER_DAY + 8 * 60 # 8 AM
duration = 360 # 6 hours
for j in range(duration):
    idx = start_idx + j
    progress = j / duration
    data['memory_utilization'][idx] = min(100.0, data['memory_utilization'][idx] + progress * 85)
    
    # As memory tops out, GC thrashing spikes CPU
    if data['memory_utilization'][idx] > 85.0:
        data['cpu_cores_utilization'][idx] += (data['memory_utilization'][idx] - 85.0) * 0.5
        data['error_rate'][idx] = min(1.0, data['error_rate'][idx] + 0.1)
        
    if j == duration - 1:
        outage_flag[idx] = 1
        failure_type[idx] = 'Memory_Leak_OOM'

# 4. Database Bottleneck (Day 6)
start_idx = 6 * MINUTES_PER_DAY + 11 * 60 # 11 AM
duration = 180 # 3 hours
for j in range(duration):
    idx = start_idx + j
    progress = j / duration
    data['avg_db_resp_time'][idx] += progress * 5000 # Latency shoots up to 5 seconds
    data['latency_percentile99'][idx] += progress * 6000
    
    # Threads lock up waiting for DB, dropping throughput
    if progress > 0.5:
        data['total_request'][idx] *= (1 - progress) 
        data['error_rate'][idx] = progress * 0.4 # 504 Gateway Timeouts
        
    if j == duration - 1:
        outage_flag[idx] = 1
        failure_type[idx] = 'DB_Lockup'

# Compile to DataFrame
df = pd.DataFrame({'Timestamp': times})
for c in cols_to_simulate:
    df[c] = data[c]
df['Outage_Flag'] = outage_flag.astype(int)
df['Failure_Type'] = failure_type

df.to_csv(OUTPUT_FILE, index=False)
print(f"Realistic 7-day dataset generated successfully: {OUTPUT_FILE}")
print("Failures injected:")
print(df[df['Outage_Flag'] == 1]['Failure_Type'].value_counts())
