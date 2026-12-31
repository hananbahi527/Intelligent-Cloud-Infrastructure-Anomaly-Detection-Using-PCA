# Dataset schema and validation

The Python contract in `data.schema` is the source of truth for column names,
order, metric ranges, anomaly categories, and human-readable column descriptions.
Every column is required; extra columns and reordered columns are rejected.

| Order | Column | Role / type | Unit | Meaning | Allowed values |
|---:|---|---|---|---|---|
| 1 | `timestamp` | timestamp | ISO 8601 | Observation time | Valid, unique, strictly increasing datetimes |
| 2 | `cpu_utilization_pct` | numeric feature | % | CPU utilization | 0–100 inclusive |
| 3 | `memory_utilization_pct` | numeric feature | % | Memory utilization | 0–100 inclusive |
| 4 | `disk_io_mbps` | numeric feature | Mb/s | Disk I/O throughput | 0–200 inclusive |
| 5 | `network_throughput_mbps` | numeric feature | Mb/s | Network throughput | 0–500 inclusive |
| 6 | `application_latency_ms` | numeric feature | ms | Application request latency | 1–1000 inclusive |
| 7 | `request_rate_per_sec` | numeric feature | requests/s | Incoming request rate | 0–1000 inclusive |
| 8 | `is_anomaly` | Boolean label | none | Whether the observation belongs to an anomalous interval | `true` or `false` |
| 9 | `anomaly_type` | string category | none | Incident category | `normal`, `cpu_overload`, `memory_leak`, `network_spike`, `disk_io_anomaly`, `latency_spike`, `multivariate` |

`FEATURE_COLUMNS` in `data.schema` is the only supported PCA input selection.
Do not pass `timestamp`, `is_anomaly`, or `anomaly_type` into PCA. Fit the
standardizer on normal training rows only, then transform validation/test rows.

Generated timestamps are ISO 8601 compatible datetimes. Naive timestamps remain
naive; timezone-aware values are normalized to UTC by timestamp parsing. Naive
and aware timestamps cannot be mixed. Generated data uses the configured
sampling frequency (default one minute). Validation checks increasing and
unique timestamps; pass `expected_frequency` when a consumer requires a regular
cadence. Missing timestamps, missing metrics, NaN, infinities, Boolean metrics,
out-of-range values, invalid categories, and inconsistent labels are rejected.
Validation never clips, sorts, fills, or otherwise changes caller data.

Normal rows use `is_anomaly=False` and `anomaly_type="normal"`. Anomalous rows
use `is_anomaly=True` and exactly one of the six anomaly categories.

Example CSV (illustrative values):

```csv
timestamp,cpu_utilization_pct,memory_utilization_pct,disk_io_mbps,network_throughput_mbps,application_latency_ms,request_rate_per_sec,is_anomaly,anomaly_type
2025-01-01T00:00:00,48.1,42.2,25.0,50.3,46.7,115.2,false,normal
2025-01-01T00:01:00,49.0,42.4,24.1,51.0,47.1,116.0,false,normal
2025-01-01T00:02:00,78.0,42.5,25.3,50.5,64.8,115.8,true,cpu_overload
2025-01-01T00:03:00,79.2,42.7,24.9,51.3,65.2,117.1,true,cpu_overload
```

## Python workflow

Run from the repository root with `PYTHONPATH=src` set (PowerShell: `$env:PYTHONPATH = "src"`).

```python
from data import (
    FEATURE_COLUMNS, generate_dataset, generate_normal_metrics, inject_anomalies,
    load_dataset, save_dataset, validate_dataset,
)

normal = generate_normal_metrics(n_rows=1000, seed=42, freq="min")
frame = inject_anomalies(
    normal, anomaly_types=["cpu_overload", "memory_leak"],
    anomaly_fraction=0.05, seed=42,
)
validate_dataset(frame, expected_frequency="min")
save_dataset(frame, "data/raw/cloud_metrics.csv")
loaded, metadata = load_dataset("data/raw/cloud_metrics.csv")  # validates on load
validate_dataset(loaded)
pca_input = loaded.loc[~loaded["is_anomaly"], list(FEATURE_COLUMNS)]
```

For fixed placement, use row-index triples and set `anomaly_fraction=None` with
`inject_anomalies`, for example `placements=[(820, 825, "cpu_overload")]`.
Placements are zero-based, half-open, must lie in the chronological test segment,
must meet each incident's minimum duration, and must leave at least one normal
row between incidents. Requested placements are preserved exactly or rejected.
The combined `generate_dataset()` API also accepts `placements`; there the
configured `anomaly_fraction` remains recorded as the requested target while
the explicit row intervals take precedence. Injected metric values are clipped
to their canonical limits; the actual incident spans and achieved fraction are
stored in generation metadata.

`save_dataset` validates before writing; `load_dataset` verifies its metadata
sidecar and CSV digest, then validates the loaded schema. `chronological_split`
continues to reserve anomalous rows for test data, and `Standardizer` continues
to learn statistics from normal training data only.
