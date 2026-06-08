import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Configuration
DAYS = 30
MINUTES_PER_DAY = 24 * 60
TOTAL_MINUTES = DAYS * MINUTES_PER_DAY
START_TIME = datetime(2026, 1, 1, 0, 0)

# Initialize data darrays
times = [START_TIME + timedelta(minutes=i) for i in range(TOTAL_MINUTES)]
cpu_util = np.zeros(TOTAL_MINUTES)
cpu_load = np.zeros(TOTAL_MINUTES)
mem_used = np.zeros(TOTAL_MINUTES)
swap_used = np.zeros(TOTAL_MINUTES)
disk_iops = np.zeros(TOTAL_MINUTES)
disk_queue = np.zeros(TOTAL_MINUTES)
net_bw = np.zeros(TOTAL_MINUTES)
net_tcp_retrans = np.zeros(TOTAL_MINUTES)
log_info = np.zeros(TOTAL_MINUTES)
log_warn = np.zeros(TOTAL_MINUTES)
log_error = np.zeros(TOTAL_MINUTES)
log_fatal = np.zeros(TOTAL_MINUTES)
outage_flag = np.zeros(TOTAL_MINUTES)
failure_type = ['None'] * TOTAL_MINUTES

print("Initializing dataset generation for 30 days at 1-minute resolution...")

# Baseline Generation (Healthy State)
for i in range(TOTAL_MINUTES):
    # Diurnal pattern: peaks around mid-day, low at night
    hour = times[i].hour
    traffic_factor = np.sin(np.pi * (hour - 6) / 12) if 6 <= hour <= 18 else -0.5
    traffic_factor = max(0.1, traffic_factor) + np.random.normal(0, 0.05)
    
    cpu_util[i] = min(100, max(5, traffic_factor * 40 + np.random.normal(5, 2)))
    cpu_load[i] = cpu_util[i] / 20.0 + np.random.normal(0, 0.2)
    mem_used[i] = min(100, max(20, 30 + traffic_factor * 20 + np.random.normal(2, 1)))
    swap_used[i] = 0
    disk_iops[i] = max(10, traffic_factor * 500 + np.random.normal(50, 10))
    disk_queue[i] = max(0, traffic_factor * 2 + np.random.normal(0, 0.5))
    net_bw[i] = max(1, traffic_factor * 1000 + np.random.normal(100, 20)) # Mbps
    net_tcp_retrans[i] = max(0, traffic_factor * 5 + np.random.normal(0, 1))
    
    # Logs - Normal background noise
    log_info[i] = int(max(10, traffic_factor * 100 + np.random.normal(10, 5)))
    log_warn[i] = int(max(0, traffic_factor * 5 + np.random.normal(0, 2)))
    log_error[i] = int(max(0, traffic_factor * 2 + np.random.normal(0, 1))) # Normal background errors
    log_fatal[i] = 0

print("Baseline healthy data generated. Injecting highly correlated failure scenarios...")

# Pick 5 random days for failures (avoiding the very start)
np.random.seed(42)
random.seed(42)
failure_days = random.sample(range(3, DAYS-1), 5)
failure_scenarios = ['memory_leak', 'cpu_spike', 'disk_bottleneck', 'network_ddos', 'memory_leak']

for day, scenario in zip(failure_days, failure_scenarios):
    # Start failure at a random hour on that day
    start_hour = random.randint(8, 16)
    start_idx = day * MINUTES_PER_DAY + start_hour * 60
    
    if scenario == 'memory_leak':
        # Leak builds up over 4 hours (240 mins)
        duration = 240
        for j in range(duration):
            idx = start_idx + j
            if idx >= TOTAL_MINUTES: break
            progress = j / duration
            
            # RAM linearly climbs to 100%
            mem_used[idx] = min(100, mem_used[idx] + progress * 70)
            
            # Swap starts being used heavily when RAM > 85%
            if mem_used[idx] > 85:
                swap_used[idx] = min(100, (mem_used[idx] - 85) * 6.66) 
                disk_iops[idx] += swap_used[idx] * 50 # Swapping causes huge disk IO
                disk_queue[idx] += swap_used[idx] * 0.5 # Disk bottleneck starts
                cpu_util[idx] = min(100, cpu_util[idx] + swap_used[idx] * 0.5) # IO wait increases CPU util
                
                # App starts throwing errors as memory allocation fails
                log_error[idx] += int(swap_used[idx] * 2)
            
            if j == duration - 1: # Crash moment
                log_fatal[idx] = 1 # OOM Killer invoked
                outage_flag[idx] = 1
                failure_type[idx] = 'Out_Of_Memory'

    elif scenario == 'network_ddos':
        # Sudden spike over 2 mins
        duration = 2
        for j in range(duration):
            idx = start_idx + j
            if idx >= TOTAL_MINUTES: break
            progress = (j + 1) / duration # Fix to ensure it maxes out at the end
            
            net_bw[idx] = min(10000, net_bw[idx] + progress * 9000)
            net_tcp_retrans[idx] += progress * 1000 # Connections start dropping
            cpu_util[idx] = min(100, cpu_util[idx] + progress * 80) # CPU maxes out handling packets
            log_warn[idx] += int(progress * 50)
            log_error[idx] += int(progress * 100) # App timeouts
            
            if j == duration - 1:
                log_fatal[idx] = 1 # Network interface panic
                outage_flag[idx] = 1
                failure_type[idx] = 'Network_Crash'
                
    elif scenario == 'disk_bottleneck':
        # Disk slowly fails over 2 hours
        duration = 120
        for j in range(duration):
            idx = start_idx + j
            if idx >= TOTAL_MINUTES: break
            progress = j / duration
            
            disk_queue[idx] += progress * 50 # Queue backs up
            disk_iops[idx] = max(0, disk_iops[idx] - progress * 400) # Throughput drops
            cpu_load[idx] += progress * 20 # High load due to IO wait (processes stuck in D state)
            log_warn[idx] += int(progress * 20)
            log_error[idx] += int(progress * 50) # Disk write timeouts
            
            if j == duration - 1:
                log_fatal[idx] = 1 # File system readonly / hard crash
                outage_flag[idx] = 1
                failure_type[idx] = 'Disk_Failure'
                
    elif scenario == 'cpu_spike':
        # Infinite loop bug over 45 mins
        duration = 45
        for j in range(duration):
            idx = start_idx + j
            if idx >= TOTAL_MINUTES: break
            progress = j / duration
            
            cpu_util[idx] = min(100, cpu_util[idx] + progress * 80)
            cpu_load[idx] += progress * 15
            log_warn[idx] += int(progress * 10)
            
            if cpu_util[idx] >= 99:
                log_error[idx] += int(progress * 80) # Timeout errors from other dependent services
                
            if j == duration - 1:
                log_fatal[idx] = 1 # Kernel Panic / Watchdog timeout
                outage_flag[idx] = 1
                failure_type[idx] = 'CPU_Lockup'

    # Reset metrics to 0 after crash (Simulate the server rebooting for 10 mins)
    for k in range(10):
        idx = start_idx + duration + k
        if idx < TOTAL_MINUTES:
            cpu_util[idx] = 0
            mem_used[idx] = 0
            disk_iops[idx] = 0
            net_bw[idx] = 0
            log_info[idx] = 0
            log_warn[idx] = 0
            log_error[idx] = 0
            log_fatal[idx] = 0 # No fatal errors during reboot

print("Compiling data into tabular format...")

# Create DataFrame
df = pd.DataFrame({
    'Timestamp': times,
    'CPU_Util_%': cpu_util.round(2),
    'CPU_LoadAvg': cpu_load.round(2),
    'Mem_Used_%': mem_used.round(2),
    'Swap_Used_%': swap_used.round(2),
    'Disk_IOPS': disk_iops.round(2),
    'Disk_Queue_Len': disk_queue.round(2),
    'Net_Bandwidth_Mbps': net_bw.round(2),
    'Net_TCP_Retrans': net_tcp_retrans.round(0),
    'Log_Info_Count': log_info.astype(int),
    'Log_Warn_Count': log_warn.astype(int),
    'Log_Error_Count': log_error.astype(int),
    'Log_Fatal_Count': log_fatal.astype(int),
    'Outage_Flag': outage_flag.astype(int),
    'Failure_Type': failure_type
})

output_path = os.path.join(os.getcwd(), 'ews_telemetry_dataset.csv')
df.to_csv(output_path, index=False)
print(f"Dataset generated successfully at: {output_path}")
print(f"Total rows: {len(df)}")
print("Breakdown of Failures:")
print(df[df['Outage_Flag'] == 1]['Failure_Type'].value_counts())
