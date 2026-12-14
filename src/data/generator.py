"""Deterministic synthetic cloud telemetry generation."""
from __future__ import annotations

from numbers import Real
import platform

import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "cpu_utilization_pct", "memory_utilization_pct", "disk_io_mbps",
    "network_throughput_mbps", "application_latency_ms", "request_rate_per_sec",
]
METRIC_LIMITS = {
    "cpu_utilization_pct": (0, 100), "memory_utilization_pct": (0, 100),
    "disk_io_mbps": (0, 200), "network_throughput_mbps": (0, 500),
    "application_latency_ms": (1, 1000), "request_rate_per_sec": (0, 1000),
}
ANOMALIES = (
    "cpu_overload", "memory_leak", "network_spike", "disk_io_anomaly",
    "latency_spike", "multivariate",
)
ANOMALY_MAGNITUDES = {
    "cpu_overload": {"cpu_utilization_pct": 25, "application_latency_ms": 18},
    "memory_leak": {"memory_utilization_pct_peak_increase": 35},
    "network_spike": {"network_throughput_mbps": 65, "request_rate_per_sec": 20},
    "disk_io_anomaly": {"disk_io_mbps": 45},
    "latency_spike": {"application_latency_ms": 100},
    "multivariate": dict(zip(METRIC_COLUMNS, (25, 20, 35, 50, 90, 35))),
}

_MEMORY_LEAK_MIN_ROWS = 8
_MEMORY_LEAK_MAX_ROWS = 20
_OTHER_INCIDENT_MIN_ROWS = 3
_OTHER_INCIDENT_MAX_ROWS = 8
_MIN_ROWS_FOR_SIX_TYPES = _MEMORY_LEAK_MIN_ROWS + 5 * _OTHER_INCIDENT_MIN_ROWS


def _time_components(timestamps: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return daily and three-hour phases based on elapsed timestamp time."""
    elapsed_seconds = (timestamps - timestamps[0]).total_seconds().to_numpy()
    daily = np.sin(2 * np.pi * elapsed_seconds / (24 * 60 * 60))
    short = np.sin(2 * np.pi * elapsed_seconds / (3 * 60 * 60))
    return daily, short


def _maximum_feasible_target(requested_rows: int, test_rows: int) -> tuple[int, int]:
    """Return the closest feasible anomaly count and number of separated incidents."""
    if requested_rows == 0:
        return 0, 0
    if requested_rows < _MIN_ROWS_FOR_SIX_TYPES:
        raise ValueError(f"six incident types require at least {_MIN_ROWS_FOR_SIX_TYPES} anomaly rows")
    best_rows, best_incidents = 0, 0
    max_incidents = (test_rows - 4) // 4
    for incident_count in range(6, max_incidents + 1):
        extra_count = incident_count - 6
        extra_memory_leaks = extra_count // len(ANOMALIES)
        minimum = (
            _MIN_ROWS_FOR_SIX_TYPES
            + extra_count * _OTHER_INCIDENT_MIN_ROWS
            + extra_memory_leaks * (_MEMORY_LEAK_MIN_ROWS - _OTHER_INCIDENT_MIN_ROWS)
        )
        maximum = (
            _MEMORY_LEAK_MAX_ROWS + 5 * _OTHER_INCIDENT_MAX_ROWS
            + extra_count * _OTHER_INCIDENT_MAX_ROWS
            + extra_memory_leaks * (_MEMORY_LEAK_MAX_ROWS - _OTHER_INCIDENT_MAX_ROWS)
        )
        capacity_with_gaps = test_rows - incident_count + 1
        candidate = min(requested_rows, maximum, capacity_with_gaps)
        is_more_balanced_tie = (
            candidate == best_rows
            and candidate > 0
            and incident_count % len(ANOMALIES) == 0
            and best_incidents % len(ANOMALIES) != 0
        )
        if minimum <= candidate and (candidate > best_rows or is_more_balanced_tie):
            best_rows, best_incidents = candidate, incident_count
    if not best_rows:
        raise ValueError(
            f"test partition needs at least {_MIN_ROWS_FOR_SIX_TYPES + 5} rows "
            "to fit all six incident types with normal gaps"
        )
    return best_rows, best_incidents


def _memory_leak_profile(length: int, peak_increase: float = 35.0) -> np.ndarray:
    """Model growth, an elevated plateau, and gradual recovery during the incident."""
    if length < _MEMORY_LEAK_MIN_ROWS:
        raise ValueError(f"memory leak incidents require at least {_MEMORY_LEAK_MIN_ROWS} rows")
    positions = np.linspace(0.0, 1.0, length)
    profile = np.interp(positions, (0.0, 0.4, 0.75, 1.0), (0.0, 1.0, 1.0, 0.0))
    return profile * peak_increase


def _apply_anomaly(data: np.ndarray, start: int, end: int, kind: str) -> None:
    """Apply one scenario's metric changes to its labeled incident interval."""
    if kind == "cpu_overload":
        data[start:end, 0] += 25
        data[start:end, 4] += 18
    elif kind == "memory_leak":
        data[start:end, 1] += _memory_leak_profile(end - start)
    elif kind == "network_spike":
        data[start:end, 3] += 65
        data[start:end, 5] += 20
    elif kind == "disk_io_anomaly":
        data[start:end, 2] += 45
    elif kind == "latency_spike":
        data[start:end, 4] += 100
    elif kind == "multivariate":
        data[start:end, :] += np.array([25, 20, 35, 50, 90, 35])
    else:
        raise ValueError(f"unknown anomaly type: {kind}")


def _plan_incidents(requested_rows: int, test_rows: int, rng: np.random.Generator):
    """Plan exact anomaly rows, incident types, lengths, and normal gaps."""
    anomaly_rows, incident_count = _maximum_feasible_target(requested_rows, test_rows)
    if incident_count == 0:
        return 0, [], [], [test_rows]

    type_order = list(rng.permutation(ANOMALIES))
    kinds = type_order[:]
    repeat_types = [kind for kind in type_order if kind != "memory_leak"] + ["memory_leak"]
    for index in range(incident_count - len(kinds)):
        kinds.append(repeat_types[index % len(repeat_types)])

    minimums = np.array([
        _MEMORY_LEAK_MIN_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MIN_ROWS
        for kind in kinds
    ])
    maximums = np.array([
        _MEMORY_LEAK_MAX_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MAX_ROWS
        for kind in kinds
    ])
    lengths = minimums.copy()
    remaining = anomaly_rows - int(lengths.sum())
    while remaining:
        active = rng.permutation(np.flatnonzero(lengths < maximums))
        share = max(1, remaining // len(active))
        for index in active:
            addition = min(share, int(maximums[index] - lengths[index]), remaining)
            lengths[index] += addition
            remaining -= addition
            if not remaining:
                break

    gap_count = incident_count + 1
    mandatory = np.ones(gap_count, dtype=int)
    mandatory[0] = mandatory[-1] = 0
    extra = test_rows - anomaly_rows - int(mandatory.sum())
    gaps = mandatory + extra // gap_count
    remainder = extra % gap_count
    if remainder:
        for index in rng.permutation(gap_count)[:remainder]:
            gaps[index] += 1
    return anomaly_rows, lengths.tolist(), kinds, gaps.tolist()


def generate_dataset(
    n_rows: int = 1000,
    seed: int = 42,
    anomaly_fraction: float = 0.1,
    freq: str = "min",
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> pd.DataFrame:
    """Generate deterministic telemetry with incidents restricted to test.

    The nearest-row anomaly target (half rows round up) is reduced only when
    the test partition must reserve normal gaps between incidents. Six types
    require at least 23 anomaly rows and 28 test rows. Memory leak incidents
    include growth, an elevated plateau, and recovery within their labels.
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)) or n_rows < 20:
        raise ValueError("n_rows must be an integer of at least 20")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if isinstance(anomaly_fraction, bool) or not isinstance(anomaly_fraction, Real) or not np.isfinite(anomaly_fraction) or not 0 <= anomaly_fraction < 0.5:
        raise ValueError("anomaly_fraction must be finite and in [0, .5)")
    for name, value in (("train_fraction", train_fraction), ("validation_fraction", validation_fraction)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be finite and in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than one")
    train_end = int(n_rows * train_fraction)
    validation_end = int(n_rows * (train_fraction + validation_fraction))
    if train_end == 0 or validation_end <= train_end or validation_end >= n_rows:
        raise ValueError("split fractions must produce non-empty train, validation, and test partitions")
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a non-empty pandas frequency string")
    try:
        timestamps = pd.date_range("2025-01-01", periods=n_rows, freq=freq)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid frequency {freq!r}") from error
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        raise ValueError("freq must produce unique, increasing timestamps")

    rng = np.random.default_rng(seed)
    daily, short = _time_components(timestamps)
    workload = np.clip(0.5 + 0.22 * daily + 0.12 * short + rng.normal(0, 0.045, n_rows), 0.05, 1)
    request_rate = 30 + 170 * workload + rng.normal(0, 8, n_rows)
    cpu = 12 + 0.65 * workload * 100 + rng.normal(0, 3, n_rows)
    memory = 25 + 0.38 * workload * 100 + np.linspace(0, 4, n_rows) + rng.normal(0, 2, n_rows)
    disk = 4 + 0.5 * workload * 50 + rng.normal(0, 3, n_rows)
    network = 10 + 0.8 * workload * 100 + rng.normal(0, 5, n_rows)
    latency = 25 + 0.28 * cpu + 0.12 * request_rate + rng.normal(0, 5, n_rows)
    data = np.column_stack([cpu, memory, disk, network, latency, request_rate])

    test_start = validation_end
    test_rows = n_rows - test_start
    requested_rows = int(np.floor(n_rows * anomaly_fraction + 0.5))
    labels = np.zeros(n_rows, dtype=bool)
    types = np.full(n_rows, "normal", dtype=object)
    target_rows, lengths, kinds, gaps = _plan_incidents(requested_rows, test_rows, rng)
    cursor = test_start
    incident_spans = []
    for index, (length, kind) in enumerate(zip(lengths, kinds)):
        cursor += gaps[index]
        start, end = cursor, cursor + length
        labels[start:end] = True
        types[start:end] = kind
        _apply_anomaly(data, start, end, kind)
        incident_spans.append({
            "start_row": start,
            "end_row_exclusive": end,
            "start_timestamp": timestamps[start].isoformat(),
            "end_timestamp": timestamps[end - 1].isoformat(),
            "anomaly_type": kind,
        })
        cursor = end

    for column_index, name in enumerate(METRIC_COLUMNS):
        low, high = METRIC_LIMITS[name]
        data[:, column_index] = np.clip(data[:, column_index], low, high)

    frame = pd.DataFrame(data, columns=METRIC_COLUMNS)
    frame.insert(0, "timestamp", timestamps)
    frame["is_anomaly"] = labels
    frame["anomaly_type"] = types
    achieved_fraction = float(labels.mean())
    metadata = {
        "metadata_version": 1,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "random_seed": int(seed),
        "requested_anomaly_fraction": float(anomaly_fraction),
        "achieved_anomaly_fraction": achieved_fraction,
        "requested_anomaly_rows": requested_rows,
        "planned_anomaly_rows": int(target_rows),
        "anomaly_count": int(labels.sum()),
        "n_rows": int(n_rows),
        "sampling_frequency": freq,
        "train_fraction": float(train_fraction),
        "validation_fraction": float(validation_fraction),
        "test_fraction": float(1 - train_fraction - validation_fraction),
        "test_capacity_rows": int(test_rows),
        "feature_columns": list(METRIC_COLUMNS),
        "anomaly_categories": list(ANOMALIES),
        "metric_limits": {name: list(bounds) for name, bounds in METRIC_LIMITS.items()},
        "anomaly_magnitudes": ANOMALY_MAGNITUDES,
        "memory_leak_profile": "linear growth, elevated plateau, then linear recovery within the labeled incident",
        "memory_leak_rows": [_MEMORY_LEAK_MIN_ROWS, _MEMORY_LEAK_MAX_ROWS],
        "other_incident_rows": [_OTHER_INCIDENT_MIN_ROWS, _OTHER_INCIDENT_MAX_ROWS],
        "minimum_normal_gap_rows": 1,
        "incident_spans": incident_spans,
    }
    frame.attrs["anomaly_requested_rows"] = requested_rows
    frame.attrs["anomaly_target_rows"] = target_rows
    frame.attrs["anomaly_count"] = int(labels.sum())
    frame.attrs["anomaly_fraction"] = achieved_fraction
    frame.attrs["test_capacity_rows"] = int(test_rows)
    frame.attrs["generation_metadata"] = metadata
    return frame
