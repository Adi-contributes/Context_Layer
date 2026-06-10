"""
unstructured_log_parser.py
==========================
A standalone, format-agnostic log ingestion module for the EWS Digital Twin.

Accepts logs in any of the following formats and normalises them into a
telemetry dict that can be passed directly to ServerDigitalTwin.ingest_telemetry():

  • JSON  — single object, array of objects, or JSONL (newline-delimited)
  • Table — CSV, TSV, pipe-delimited ASCII tables, Markdown tables
  • Image — JPG/PNG screenshot of a terminal, Kibana UI, Grafana panel, etc.
            (OCR via EasyOCR, then re-routed through the text parsers above)

Usage
-----
    from unstructured_log_parser import UnstructuredLogParser

    parser = UnstructuredLogParser()

    # From a file path (auto-detects format)
    result = parser.parse("logs/server_metrics.json")
    result = parser.parse("logs/kibana_export.csv")
    result = parser.parse("screenshots/grafana_panel.png")

    # From raw content
    result = parser.parse('{"cpu": 85, "memory": 72}')
    result = parser.parse(b"<raw bytes of a PNG>", hint="image")

    # Use the result
    print(result.format_detected)   # "json" | "table" | "image"
    print(result.telemetry)         # dict ready for twin.ingest_telemetry()
    print(result.warnings)          # fields that couldn't be mapped
    print(result.confidence)        # 0.0–1.0 confidence score

Design
------
  UnstructuredLogParser          ← main entry point
    ├── FormatDetector            ← sniffs format from extension + content
    ├── JSONLogParser             ← JSON / JSONL handler
    ├── TableLogParser            ← CSV / TSV / ASCII / Markdown table handler
    ├── ImageLogParser            ← OCR (EasyOCR) → text → reuse above parsers
    └── LogNormalizer             ← maps arbitrary field names → twin metric_keys

NOTE: This file is intentionally self-contained and does NOT import anything
from the rest of the EWS project. It is designed to be used as an upstream
adapter before data reaches the digital twin.
"""

import os
import re
import io
import csv
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT DATA STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ParseResult:
    """
    The normalised output of any log parsing operation.

    Attributes
    ----------
    format_detected : str
        One of "json", "table", "image", or "unknown".
    raw_records : list[dict]
        The raw, unnormalised records extracted from the input.
        Each element is a flat dict of {field_name: value}.
    telemetry : dict
        Normalised dict keyed by ServerDigitalTwin metric_keys.
        Pass this directly to twin.ingest_telemetry().
    confidence : float
        0.0–1.0. How confident the parser is in its output.
        Low values indicate many fields couldn't be mapped or OCR quality was poor.
    warnings : list[str]
        Human-readable messages about fields that were skipped,
        couldn't be mapped, or had conversion errors.
    ocr_text : str | None
        Raw OCR output (only populated for image inputs).
    """
    format_detected: str = "unknown"
    raw_records: list = field(default_factory=list)
    telemetry: dict = field(default_factory=dict)
    confidence: float = 0.0
    warnings: list = field(default_factory=list)
    ocr_text: Optional[str] = None

    def __repr__(self):
        mapped = len(self.telemetry)
        return (
            f"ParseResult(format={self.format_detected!r}, "
            f"records={len(self.raw_records)}, "
            f"mapped_keys={mapped}, "
            f"confidence={self.confidence:.0%})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# FIELD NAME → metric_key MAPPING TABLE
# ─────────────────────────────────────────────────────────────────────────────

# Maps every plausible field name a log/export tool might emit → twin metric_key.
# Matching is case-insensitive and strips punctuation before lookup.
FIELD_ALIAS_MAP: dict[str, str] = {
    # cpu_cores_utilization
    "cpu":                          "cpu_cores_utilization",
    "cpu_util":                     "cpu_cores_utilization",
    "cpu_utilization":              "cpu_cores_utilization",
    "cpu_usage":                    "cpu_cores_utilization",
    "cpu_pct":                      "cpu_cores_utilization",
    "cpu_percent":                  "cpu_cores_utilization",
    "cpu_cores_utilization":        "cpu_cores_utilization",
    "system_cpu_total_pct":         "cpu_cores_utilization",  # Metricbeat ECS
    "host_cpu_usage_total":         "cpu_cores_utilization",  # Elastic Agent

    # memory_utilization
    "mem":                          "memory_utilization",
    "memory":                       "memory_utilization",
    "mem_pct":                      "memory_utilization",
    "mem_percent":                  "memory_utilization",
    "memory_pct":                   "memory_utilization",
    "memory_usage":                 "memory_utilization",
    "memory_utilization":           "memory_utilization",
    "ram_usage":                    "memory_utilization",
    "ram_pct":                      "memory_utilization",
    "system_memory_used_pct":       "memory_utilization",     # Metricbeat ECS

    # net_rx_bytes_per_second
    "net_rx":                       "net_rx_bytes_per_second",
    "net_rx_bytes":                 "net_rx_bytes_per_second",
    "net_rx_bytes_per_second":      "net_rx_bytes_per_second",
    "network":                      "net_rx_bytes_per_second",
    "network_rx":                   "net_rx_bytes_per_second",
    "network_in":                   "net_rx_bytes_per_second",
    "bytes_in":                     "net_rx_bytes_per_second",
    "rx_bytes":                     "net_rx_bytes_per_second",
    "system_network_in_bytes":      "net_rx_bytes_per_second", # Metricbeat ECS

    # net_bw_accel
    "net_bw_accel":                 "net_bw_accel",
    "network_acceleration":         "net_bw_accel",
    "bw_accel":                     "net_bw_accel",
    "net_velocity":                 "net_bw_accel",

    # avg_db_resp_time
    "db_resp":                      "avg_db_resp_time",
    "db_response_time":             "avg_db_resp_time",
    "avg_db_resp_time":             "avg_db_resp_time",
    "database_response_time":       "avg_db_resp_time",
    "db_latency":                   "avg_db_resp_time",
    "query_time":                   "avg_db_resp_time",
    "span_duration_ms":             "avg_db_resp_time",        # APM (converted)
    "transaction_duration_ms":      "avg_db_resp_time",

    # error_rate
    "error_rate":                   "error_rate",
    "error_pct":                    "error_rate",
    "5xx_rate":                     "error_rate",
    "http_5xx_rate":                "error_rate",
    "errors_per_second":            "error_rate",
    "error_ratio":                  "error_rate",

    # ctx_switches_factor
    "ctx_switches":                 "ctx_switches_factor",
    "context_switches":             "ctx_switches_factor",
    "ctx_switch_rate":              "ctx_switches_factor",
    "context_switch_rate":          "ctx_switches_factor",
    "ctx_switches_factor":          "ctx_switches_factor",
    "system_cpu_ctx_switches":      "ctx_switches_factor",

    # swap_used_pct
    "swap":                         "swap_used_pct",
    "swap_pct":                     "swap_used_pct",
    "swap_used_pct":                "swap_used_pct",
    "swap_usage":                   "swap_used_pct",
    "page_faults":                  "swap_used_pct",
    "system_memory_swap_used_pct":  "swap_used_pct",

    # tcp_retrans_pct
    "tcp_retrans":                  "tcp_retrans_pct",
    "tcp_retransmit":               "tcp_retrans_pct",
    "tcp_retransmits":              "tcp_retrans_pct",
    "tcp_retrans_pct":              "tcp_retrans_pct",
    "retransmit_rate":              "tcp_retrans_pct",

    # conn_pool_used_pct
    "conn_pool":                    "conn_pool_used_pct",
    "connection_pool":              "conn_pool_used_pct",
    "conn_pool_pct":                "conn_pool_used_pct",
    "conn_pool_used_pct":           "conn_pool_used_pct",
    "db_connections_pct":           "conn_pool_used_pct",
    "hikari_pool_usage":            "conn_pool_used_pct",

    # gc_overhead_pct
    "gc":                           "gc_overhead_pct",
    "gc_pct":                       "gc_overhead_pct",
    "gc_overhead":                  "gc_overhead_pct",
    "gc_overhead_pct":              "gc_overhead_pct",
    "gc_pause_pct":                 "gc_overhead_pct",
    "jvm_gc_time_pct":              "gc_overhead_pct",
    "garbage_collection_pct":       "gc_overhead_pct",

    # disk_queue_len
    "disk_queue":                   "disk_queue_len",
    "disk_queue_len":               "disk_queue_len",
    "io_queue":                     "disk_queue_len",
    "disk_io_queue":                "disk_queue_len",
    "avgqu_sz":                     "disk_queue_len",
    "system_diskio_iostat_queue":   "disk_queue_len",

    # disk_used_pct
    "disk":                         "disk_used_pct",
    "disk_pct":                     "disk_used_pct",
    "disk_used_pct":                "disk_used_pct",
    "disk_usage":                   "disk_used_pct",
    "filesystem_used_pct":          "disk_used_pct",
    "storage_used_pct":             "disk_used_pct",

    # thread_pool_used_pct
    "threads":                      "thread_pool_used_pct",
    "thread_pool":                  "thread_pool_used_pct",
    "thread_pool_pct":              "thread_pool_used_pct",
    "thread_pool_used_pct":         "thread_pool_used_pct",
    "active_threads_pct":           "thread_pool_used_pct",

    # oom_kill_flag
    "oom":                          "oom_kill_flag",
    "oom_kill":                     "oom_kill_flag",
    "oom_kills":                    "oom_kill_flag",
    "oom_kill_flag":                "oom_kill_flag",
    "out_of_memory":                "oom_kill_flag",
    "oom_count":                    "oom_kill_flag",

    # health_check_latency_s
    "health_check":                 "health_check_latency_s",
    "health_check_ms":              "health_check_latency_s",
    "health_check_latency":         "health_check_latency_s",
    "health_check_latency_s":       "health_check_latency_s",
    "monitor_duration_ms":          "health_check_latency_s",  # Elastic Uptime (converted)
    "uptime_latency_ms":            "health_check_latency_s",

    # Level 1 triggers (optional — can be set directly)
    "traffic_surge":                "traffic_surge",
    "ddos":                         "ddos_intensity",
    "ddos_intensity":               "ddos_intensity",
    "bad_deploy":                   "bad_deploy_flag",
    "bad_deploy_flag":              "bad_deploy_flag",
    "misconfig":                    "misconfig_flag",
    "misconfig_flag":               "misconfig_flag",
}

# Unit conversion: some fields need scaling before being stored
# (field_alias → callable that converts raw value → target unit)
UNIT_CONVERTERS: dict[str, callable] = {
    "span_duration_ms":         lambda v: v,           # already ms
    "span_duration_us":         lambda v: v / 1000.0,  # µs → ms
    "monitor_duration_ms":      lambda v: v / 1000.0,  # ms → seconds
    "uptime_latency_ms":        lambda v: v / 1000.0,  # ms → seconds
    "health_check_ms":          lambda v: v / 1000.0,  # ms → seconds
}


# ─────────────────────────────────────────────────────────────────────────────
# FORMAT DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
JSON_EXTENSIONS   = {".json", ".jsonl", ".ndjson", ".log"}
TABLE_EXTENSIONS  = {".csv", ".tsv", ".txt", ".table", ".md"}


class FormatDetector:
    """
    Sniffs the format of an input from its file extension and/or raw content.
    Returns one of: "json", "table", "image", "unknown"
    """

    def detect(self, source: Any, hint: Optional[str] = None) -> str:
        """
        Args:
            source : file path (str), raw string, or bytes
            hint   : optional override ("json", "table", "image")
        Returns:
            format string
        """
        if hint and hint in ("json", "table", "image"):
            return hint

        # File path detection
        if isinstance(source, str) and os.path.isfile(source):
            ext = os.path.splitext(source)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                return "image"
            if ext in JSON_EXTENSIONS:
                # Could still be a table disguised as .log — content sniff
                try:
                    with open(source, "r", encoding="utf-8", errors="replace") as f:
                        head = f.read(512)
                    return self._sniff_text(head)
                except Exception:
                    return "json"
            if ext in TABLE_EXTENSIONS:
                return "table"

        # Bytes detection (check for image magic bytes)
        if isinstance(source, (bytes, bytearray)):
            return self._sniff_bytes(source)

        # Raw string content sniffing
        if isinstance(source, str):
            return self._sniff_text(source[:1024])

        return "unknown"

    def _sniff_bytes(self, data: bytes) -> str:
        """Check magic bytes for known image formats."""
        signatures = {
            b"\xff\xd8\xff": "image",     # JPEG
            b"\x89PNG":      "image",     # PNG
            b"GIF8":         "image",     # GIF
            b"BM":           "image",     # BMP
            b"II*\x00":      "image",     # TIFF (little-endian)
            b"MM\x00*":      "image",     # TIFF (big-endian)
        }
        for sig, fmt in signatures.items():
            if data.startswith(sig):
                return fmt
        # Fall back to text sniff on decoded bytes
        try:
            return self._sniff_text(data[:1024].decode("utf-8", errors="replace"))
        except Exception:
            return "unknown"

    def _sniff_text(self, text: str) -> str:
        """Heuristic content sniffing for text inputs."""
        stripped = text.strip()
        if not stripped:
            return "unknown"

        # JSON object or array
        if stripped.startswith(("{", "[", '"')):
            return "json"

        # JSONL — multiple lines each starting with {
        lines = [l.strip() for l in stripped.splitlines() if l.strip()]
        if len(lines) > 1 and all(l.startswith("{") for l in lines[:3]):
            return "json"

        # ASCII / Markdown table — detect | or +---+ patterns
        if any("|" in l for l in lines[:5]):
            return "table"
        if any(re.match(r"^\+[-+]+\+$", l) for l in lines[:5]):
            return "table"

        # CSV heuristic — consistent delimiter count across first few lines
        if len(lines) >= 2:
            for delim in (",", "\t", ";"):
                counts = [l.count(delim) for l in lines[:4] if l]
                if counts and len(set(counts)) == 1 and counts[0] > 0:
                    return "table"

        # Last resort: try JSON parse
        try:
            json.loads(stripped)
            return "json"
        except (json.JSONDecodeError, ValueError):
            pass

        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# LOG NORMALIZER
# ─────────────────────────────────────────────────────────────────────────────

class LogNormalizer:
    """
    Maps a flat dict of {arbitrary_field_name: value} to
    {twin_metric_key: float} using the FIELD_ALIAS_MAP.

    Returns (telemetry_dict, warnings, confidence).
    """

    def _normalise_key(self, key: str) -> str:
        """Lowercase + replace non-alphanumeric with underscore for fuzzy lookup."""
        return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")

    def normalise(self, record: dict) -> tuple[dict, list[str], float]:
        """
        Args:
            record: flat dict with arbitrary field names
        Returns:
            (telemetry, warnings, confidence)
        """
        telemetry: dict[str, float] = {}
        warnings: list[str] = []
        mapped = 0
        total = 0

        for raw_key, raw_value in record.items():
            total += 1
            norm_key = self._normalise_key(str(raw_key))
            metric_key = FIELD_ALIAS_MAP.get(norm_key)

            if metric_key is None:
                warnings.append(f"Unknown field ignored: '{raw_key}'")
                continue

            # Apply unit conversion if applicable
            converter = UNIT_CONVERTERS.get(norm_key)

            try:
                value = float(raw_value)
                if converter:
                    value = converter(value)
                telemetry[metric_key] = value
                mapped += 1
            except (ValueError, TypeError):
                warnings.append(
                    f"Could not convert '{raw_key}' = {raw_value!r} to float — skipped"
                )

        confidence = (mapped / total) if total > 0 else 0.0
        return telemetry, warnings, confidence

    def merge_records(self, records: list[dict]) -> tuple[dict, list[str], float]:
        """
        Merge multiple records into a single telemetry snapshot.
        Later records override earlier ones for the same metric_key.
        """
        merged_telemetry: dict[str, float] = {}
        all_warnings: list[str] = []
        confidences: list[float] = []

        for record in records:
            t, w, c = self.normalise(record)
            merged_telemetry.update(t)
            all_warnings.extend(w)
            confidences.append(c)

        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return merged_telemetry, all_warnings, avg_confidence


# ─────────────────────────────────────────────────────────────────────────────
# JSON LOG PARSER
# ─────────────────────────────────────────────────────────────────────────────

class JSONLogParser:
    """
    Parses JSON, JSON array, and JSONL (newline-delimited JSON) formats.

    Handles:
    - Single flat object:  {"cpu": 85, "memory": 72}
    - Array of objects:    [{"cpu": 85}, {"cpu": 87}]
    - JSONL:               {"cpu": 85}\n{"cpu": 87}
    - Nested objects:      {"metrics": {"cpu": 85}} (auto-flattened)
    - Elastic _source:     {"_source": {"system": {"cpu": {"total": {"pct": 0.85}}}}}
    """

    def parse(self, source: Union[str, bytes]) -> list[dict]:
        """
        Returns a list of flat dicts (one per log record).
        """
        text = self._load_text(source)
        raw = self._try_parse(text)
        return [self._flatten(r) for r in raw]

    def _load_text(self, source: Union[str, bytes]) -> str:
        if isinstance(source, bytes):
            return source.decode("utf-8", errors="replace")
        if isinstance(source, str) and os.path.isfile(source):
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        return source  # raw string

    def _try_parse(self, text: str) -> list[dict]:
        text = text.strip()

        # Try as a full JSON document first
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return [obj]
            if isinstance(obj, list):
                return [r for r in obj if isinstance(r, dict)]
        except json.JSONDecodeError:
            pass

        # Try as JSONL (one JSON object per line)
        records = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue

        if records:
            return records

        # Extract any embedded JSON objects from a mixed-content log line
        # e.g. "2024-01-01 INFO metrics: {"cpu": 85, "mem": 72}"
        embedded = re.findall(r"\{[^{}]+\}", text)
        results = []
        for fragment in embedded:
            try:
                results.append(json.loads(fragment))
            except json.JSONDecodeError:
                continue
        return results

    def _flatten(self, obj: dict, prefix: str = "") -> dict:
        """
        Recursively flatten nested dicts.
        {"system": {"cpu": {"pct": 85}}} → {"system_cpu_pct": 85}
        Also handles Elastic _source wrapper.
        """
        # Unwrap Elastic hit wrapper if present
        if "_source" in obj:
            obj = obj["_source"]

        flat = {}
        for key, value in obj.items():
            full_key = f"{prefix}{key}" if not prefix else f"{prefix}_{key}"
            if isinstance(value, dict):
                flat.update(self._flatten(value, prefix=full_key))
            elif isinstance(value, (int, float, str, bool, type(None))):
                flat[full_key] = value
            elif isinstance(value, list):
                # For list of scalars, take the average
                nums = [v for v in value if isinstance(v, (int, float))]
                if nums:
                    flat[full_key] = sum(nums) / len(nums)
        return flat


# ─────────────────────────────────────────────────────────────────────────────
# TABLE LOG PARSER
# ─────────────────────────────────────────────────────────────────────────────

class TableLogParser:
    """
    Parses tabular log formats:
    - CSV / TSV / semicolon-delimited
    - Pipe-delimited ASCII tables (e.g. MySQL CLI output, Kibana Discover exports)
    - Markdown tables
    - Fixed-width space-aligned tables (e.g. `ps`, `top`, `iostat` output)
    """

    def parse(self, source: Union[str, bytes]) -> list[dict]:
        text = self._load_text(source)
        lines = [l for l in text.splitlines() if l.strip()]

        # Detect sub-format
        if self._is_pipe_table(lines):
            return self._parse_pipe_table(lines)
        if self._is_markdown_table(lines):
            return self._parse_pipe_table(lines)  # same parser, markdown is a pipe table variant
        return self._parse_delimited(text)

    def _load_text(self, source: Union[str, bytes]) -> str:
        if isinstance(source, bytes):
            return source.decode("utf-8", errors="replace")
        if isinstance(source, str) and os.path.isfile(source):
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        return source

    def _is_pipe_table(self, lines: list[str]) -> bool:
        return any("|" in l for l in lines[:5])

    def _is_markdown_table(self, lines: list[str]) -> bool:
        return any(re.match(r"^\|?\s*[-:]+\s*\|", l) for l in lines)

    def _parse_pipe_table(self, lines: list[str]) -> list[dict]:
        """Parse | col1 | col2 | style tables."""
        rows = []
        headers = None

        for line in lines:
            # Skip separator lines (---|--- or +---+)
            if re.match(r"^[\s|+\-:=]+$", line):
                continue

            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            cells = [c for c in cells if c]  # drop empty

            if not cells:
                continue

            if headers is None:
                headers = cells
            else:
                if len(cells) == len(headers):
                    rows.append(dict(zip(headers, cells)))

        return rows

    def _parse_delimited(self, text: str) -> list[dict]:
        """Parse CSV, TSV, or auto-detect delimiter."""
        # Try csv.Sniffer first
        try:
            dialect = csv.Sniffer().sniff(text[:2048], delimiters=",\t;|")
        except csv.Error:
            dialect = csv.excel  # fallback to comma

        reader = csv.DictReader(io.StringIO(text), dialect=dialect)
        try:
            rows = list(reader)
            # Strip whitespace from keys and values
            cleaned = []
            for row in rows:
                cleaned.append({k.strip(): v.strip() for k, v in row.items() if k})
            return cleaned
        except Exception:
            return []


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE LOG PARSER (OCR)
# ─────────────────────────────────────────────────────────────────────────────

class ImageLogParser:
    """
    Extracts text from a screenshot (JPG/PNG/etc.) using EasyOCR,
    then re-routes the extracted text through the JSON or Table parsers.

    On first call, EasyOCR downloads its model files (~90MB) to ~/.EasyOCR/
    This does NOT require admin rights.
    """

    def __init__(self):
        self._reader = None  # lazy-loaded to avoid slow startup

    def _get_reader(self):
        if self._reader is None:
            try:
                import easyocr
                logger.info("Loading EasyOCR model (first run may take ~30s to download)...")
                self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                logger.info("EasyOCR ready.")
            except ImportError:
                raise ImportError(
                    "EasyOCR is required for image parsing. "
                    "Install it with: pip install easyocr"
                )
        return self._reader

    def parse(self, source: Union[str, bytes]) -> tuple[str, list[dict]]:
        """
        Args:
            source: file path or raw image bytes
        Returns:
            (ocr_text, list_of_records)
        """
        reader = self._get_reader()

        if isinstance(source, str) and os.path.isfile(source):
            results = reader.readtext(source, detail=0, paragraph=True)
        elif isinstance(source, (bytes, bytearray)):
            import numpy as np
            from PIL import Image
            img = Image.open(io.BytesIO(source)).convert("RGB")
            results = reader.readtext(np.array(img), detail=0, paragraph=True)
        else:
            raise ValueError("Image source must be a file path or bytes")

        ocr_text = "\n".join(results)
        logger.debug("OCR output:\n%s", ocr_text)

        # Try to interpret OCR text as JSON first, then as a table
        detector = FormatDetector()
        detected = detector.detect(ocr_text)

        if detected == "json":
            records = JSONLogParser().parse(ocr_text)
        elif detected == "table":
            records = TableLogParser().parse(ocr_text)
        else:
            # Last resort: try to extract key=value or key: value pairs
            records = self._parse_kv_text(ocr_text)

        return ocr_text, records

    def _parse_kv_text(self, text: str) -> list[dict]:
        """
        Extracts metrics from freeform OCR text. Handles three layouts:

        1. key: value  →  "CPU: 85%",  "disk_queue_len = 3.2"
        2. value% key  →  "13% CPU"    (Windows Task Manager / Grafana header)
        3. key value   →  "CPU 85"     (space-separated, no delimiter)

        Each line is processed independently so multi-line OCR output works correctly.
        """
        record = {}

        # Pattern 1 — "key: value" or "key = value"  (any line)
        for m in re.finditer(
            r"([a-zA-Z][a-zA-Z0-9_%/ .-]{1,40}?)\s*[:=]\s*([\d.]+)\s*%?",
            text, re.IGNORECASE
        ):
            key = re.sub(r"\s+", "_", m.group(1).strip().rstrip(":").lower())
            record[key] = m.group(2).strip()

        # Pattern 2 — "value% keyword" on the SAME line (Task Manager aggregate rows)
        # e.g. "13% CPU" / "75% Memory" / "9% Disk"
        for line in text.splitlines():
            line = line.strip()
            m = re.match(r"^([\d.]+)\s*%\s+([a-zA-Z][a-zA-Z0-9 _/-]{1,30})$", line, re.IGNORECASE)
            if m:
                value = m.group(1)
                key = re.sub(r"\s+", "_", m.group(2).strip().lower())
                record[key] = value

        # Pattern 3 — "keyword value" with no delimiter
        # Only match known metric keywords to avoid false positives
        known_keywords = [
            "cpu", "memory", "mem", "disk", "network", "swap", "gc",
            "threads", "error", "latency", "queue", "connections",
        ]
        kw_pat = "|".join(known_keywords)
        for m in re.finditer(
            rf"\b({kw_pat})\b[a-zA-Z _]*?\s+([\d.]+)\s*%?",
            text, re.IGNORECASE
        ):
            key = re.sub(r"\s+", "_", m.group(1).strip().lower())
            if key not in record:
                record[key] = m.group(2).strip()

        return [record] if record else []


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PARSER (entry point)
# ─────────────────────────────────────────────────────────────────────────────

class UnstructuredLogParser:
    """
    Main entry point. Auto-detects format and returns a ParseResult
    ready for digital_twin.ingest_telemetry().

    Example
    -------
        parser = UnstructuredLogParser()

        # File path — format auto-detected from extension + content
        result = parser.parse("metrics.json")
        result = parser.parse("kibana_export.csv")
        result = parser.parse("grafana_screenshot.png")

        # Raw content — with optional format hint
        result = parser.parse('{"cpu": 85, "memory": 72}')
        result = parser.parse("cpu,memory\\n85,72", hint="table")

        # Use the result
        twin.ingest_telemetry(result.telemetry)
    """

    def __init__(self):
        self._detector  = FormatDetector()
        self._json      = JSONLogParser()
        self._table     = TableLogParser()
        self._image     = ImageLogParser()
        self._normalizer = LogNormalizer()

    def parse(self, source: Union[str, bytes, dict], hint: Optional[str] = None) -> ParseResult:
        """
        Parse any log input and return a normalised ParseResult.

        Args:
            source : file path, raw string, raw bytes, or an already-loaded dict
            hint   : optional format override ("json", "table", "image")
        """
        result = ParseResult()

        # Already a dict — skip parsing, go straight to normalisation
        if isinstance(source, dict):
            result.format_detected = "json"
            result.raw_records = [source]
            result.telemetry, result.warnings, result.confidence = \
                self._normalizer.normalise(source)
            return result

        # Detect format
        fmt = self._detector.detect(source, hint=hint)
        result.format_detected = fmt

        try:
            if fmt == "json":
                result.raw_records = self._json.parse(source)

            elif fmt == "table":
                result.raw_records = self._table.parse(source)

            elif fmt == "image":
                ocr_text, records = self._image.parse(source)
                result.ocr_text = ocr_text
                result.raw_records = records
                if not records:
                    result.warnings.append(
                        "OCR produced text but no structured records could be extracted. "
                        "Raw OCR text is available in result.ocr_text."
                    )

            else:
                result.warnings.append(
                    f"Format could not be detected. "
                    f"Pass hint='json', 'table', or 'image' to override."
                )
                result.confidence = 0.0
                return result

        except Exception as exc:
            result.warnings.append(f"Parsing failed: {exc}")
            logger.exception("Parsing error for source %r", source)
            result.confidence = 0.0
            return result

        if not result.raw_records:
            result.warnings.append("Parser produced no records from the input.")
            result.confidence = 0.0
            return result

        # Normalise all records → single telemetry dict
        telemetry, warnings, confidence = self._normalizer.merge_records(result.raw_records)
        result.telemetry  = telemetry
        result.confidence = confidence
        result.warnings.extend(warnings)

        return result

    def parse_batch(self, sources: list, hint: Optional[str] = None) -> ParseResult:
        """
        Parse multiple sources and merge all records into a single result.
        Useful when logs are split across multiple files/screenshots.

        Args:
            sources : list of file paths, strings, or bytes
            hint    : optional format override applied to all sources
        """
        all_records: list[dict] = []
        all_warnings: list[str] = []
        formats_seen: list[str] = []
        ocr_texts: list[str] = []

        for src in sources:
            r = self.parse(src, hint=hint)
            all_records.extend(r.raw_records)
            all_warnings.extend(r.warnings)
            formats_seen.append(r.format_detected)
            if r.ocr_text:
                ocr_texts.append(r.ocr_text)

        telemetry, norm_warnings, confidence = self._normalizer.merge_records(all_records)
        all_warnings.extend(norm_warnings)

        return ParseResult(
            format_detected=", ".join(sorted(set(formats_seen))),
            raw_records=all_records,
            telemetry=telemetry,
            confidence=confidence,
            warnings=all_warnings,
            ocr_text="\n\n---\n\n".join(ocr_texts) if ocr_texts else None,
        )


# ─────────────────────────────────────────────────────────────────────────────
# QUICK DEMO (run directly to verify)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pprint
    logging.basicConfig(level=logging.INFO)

    parser = UnstructuredLogParser()

    print("=" * 60)
    print("TEST 1 — JSON object")
    r = parser.parse('{"cpu_cores_utilization": 4.2, "memory_utilization": 81.5, '
                     '"error_rate": 0.08, "avg_db_resp_time": 3.2}')
    print(r)
    pprint.pprint(r.telemetry)

    print("\n" + "=" * 60)
    print("TEST 2 — JSONL (multiple records)")
    jsonl = (
        '{"cpu": 70, "memory": 60, "disk_pct": 55}\n'
        '{"cpu": 85, "memory": 78, "tcp_retrans_pct": 0.4}\n'
        '{"cpu": 92, "memory": 90, "gc_pct": 8.5, "oom_kills": 1}'
    )
    r = parser.parse(jsonl)
    print(r)
    pprint.pprint(r.telemetry)

    print("\n" + "=" * 60)
    print("TEST 3 — CSV table")
    csv_data = (
        "timestamp,cpu,memory,disk_pct,error_rate\n"
        "2024-01-01T10:00,85.2,72.1,68.0,0.05\n"
        "2024-01-01T10:01,88.7,74.3,68.1,0.07\n"
    )
    r = parser.parse(csv_data, hint="table")
    print(r)
    pprint.pprint(r.telemetry)

    print("\n" + "=" * 60)
    print("TEST 4 — Pipe-delimited ASCII table")
    pipe_table = """
| cpu  | memory | disk_queue_len | tcp_retrans_pct |
|------|--------|----------------|-----------------|
| 91.0 | 88.5   | 3.8            | 0.6             |
"""
    r = parser.parse(pipe_table, hint="table")
    print(r)
    pprint.pprint(r.telemetry)

    print("\n" + "=" * 60)
    print("TEST 5 — Nested Elastic APM JSON (_source wrapper)")
    elastic_hit = json.dumps({
        "_source": {
            "system": {
                "cpu":    {"total": {"pct": 0.91}},
                "memory": {"used": {"pct": 88.5}},
            }
        }
    })
    r = parser.parse(elastic_hit)
    print(r)
    pprint.pprint(r.telemetry)

    print("\n" + "=" * 60)
    print("TEST 6 — Unknown field handling (warnings)")
    r = parser.parse('{"server_id": "prod-01", "region": "us-east-1", "cpu": 75}')
    print(r)
    print("Warnings:", r.warnings)
    pprint.pprint(r.telemetry)
