import json
import os

# Path to the conversation transcript
transcript_path = r"C:\Users\singh.aditya1\.gemini\antigravity\brain\c548bb09-e041-451c-bef9-a76b6f5fb4c2\.system_generated\logs\transcript.jsonl"
output_path = r"C:\Users\singh.aditya1\.gemini\antigravity\scratch\ews_simulation\raw_company_dataset.csv"

csv_data = None

# Read transcript backwards to find the last user message with the CSV
with open(transcript_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in reversed(lines):
        step = json.loads(line)
        if step.get("type") == "USER_INPUT":
            content = step.get("content", "")
            if "date_time,container,outage,avg_db_calls" in content:
                # Extract everything from the CSV header onwards
                start_idx = content.find("date_time,container,outage,avg_db_calls")
                csv_data = content[start_idx:]
                break

if csv_data:
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(csv_data)
    print(f"Successfully extracted CSV with {len(csv_data.splitlines())} lines.")
else:
    print("Could not find the CSV data in the transcript.")
