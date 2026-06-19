"""
Quick test: run the unstructured_log_parser on a Task Manager screenshot.
"""
import pprint
from unstructured_log_parser import UnstructuredLogParser

parser = UnstructuredLogParser()

print("Running OCR on task_manager.png...")
result = parser.parse("task_manager.png")

print(f"\nFormat detected : {result.format_detected}")
print(f"Confidence      : {result.confidence:.0%}")
print(f"\n--- Raw OCR Text ---")
print(result.ocr_text)

print(f"\n--- Mapped Telemetry (ready for twin) ---")
pprint.pprint(result.telemetry)

if result.warnings:
    print(f"\n--- Warnings ---")
    for w in result.warnings:
        print(" •", w)
