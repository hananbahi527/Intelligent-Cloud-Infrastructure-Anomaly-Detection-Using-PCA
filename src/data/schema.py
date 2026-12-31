"""Canonical telemetry dataset contract shared by generation and validation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    role: str
    dtype: str
    unit: str
    meaning: str
    allowed: str


FEATURE_COLUMNS = (
    "cpu_utilization_pct", "memory_utilization_pct", "disk_io_mbps",
    "network_throughput_mbps", "application_latency_ms", "request_rate_per_sec",
)
METRIC_LIMITS = {
    "cpu_utilization_pct": (0, 100),
    "memory_utilization_pct": (0, 100),
    "disk_io_mbps": (0, 200),
    "network_throughput_mbps": (0, 500),
    "application_latency_ms": (1, 1000),
    "request_rate_per_sec": (0, 1000),
}
ANOMALY_CATEGORIES = (
    "cpu_overload", "memory_leak", "network_spike", "disk_io_anomaly",
    "latency_spike", "multivariate",
)
LABEL_COLUMNS = ("is_anomaly", "anomaly_type")
CANONICAL_COLUMNS = ("timestamp", *FEATURE_COLUMNS, *LABEL_COLUMNS)
COLUMN_SPECS = (
    ColumnSpec("timestamp", "timestamp", "datetime64[ns] or datetime64[ns, UTC]", "ISO 8601", "Observation time", "valid, unique, increasing timestamp"),
    ColumnSpec("cpu_utilization_pct", "feature", "numeric", "%", "CPU utilization", "0 to 100 inclusive"),
    ColumnSpec("memory_utilization_pct", "feature", "numeric", "%", "Memory utilization", "0 to 100 inclusive"),
    ColumnSpec("disk_io_mbps", "feature", "numeric", "Mb/s", "Disk I/O throughput", "0 to 200 inclusive"),
    ColumnSpec("network_throughput_mbps", "feature", "numeric", "Mb/s", "Network throughput", "0 to 500 inclusive"),
    ColumnSpec("application_latency_ms", "feature", "numeric", "ms", "Application request latency", "1 to 1000 inclusive"),
    ColumnSpec("request_rate_per_sec", "feature", "numeric", "requests/s", "Incoming request rate", "0 to 1000 inclusive"),
    ColumnSpec("is_anomaly", "label", "bool", "none", "Whether this row belongs to an anomalous interval", "true or false"),
    ColumnSpec("anomaly_type", "category", "string", "none", "Incident category; normal rows use normal", "normal or one of the six anomaly categories"),
)
