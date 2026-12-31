"""Deterministic synthetic cloud telemetry generation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
import platform

import numpy as np
import pandas as pd

from .schema import ANOMALY_CATEGORIES, FEATURE_COLUMNS, METRIC_LIMITS

# Backward-compatible public names. Keep these derived from schema.py.
METRIC_COLUMNS = list(FEATURE_COLUMNS)
ANOMALIES = ANOMALY_CATEGORIES
ANOMALY_MAGNITUDES = {
    "cpu_overload": {"cpu_utilization_pct": 25, "application_latency_ms": 18},
    "memory_leak": {"memory_utilization_pct_peak_increase": 35},
    "network_spike": {"network_throughput_mbps": 65, "request_rate_per_sec": 20},
    "disk_io_anomaly": {"disk_io_mbps": 45},
    "latency_spike": {"application_latency_ms": 100},
    "multivariate": dict(zip(FEATURE_COLUMNS, (25, 20, 35, 50, 90, 35))),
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


def _normal_metrics_frame(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    """Build labeled-normal telemetry from timestamps and a caller-owned RNG."""
    n_rows = len(timestamps)
    daily, short = _time_components(timestamps)
    workload = np.clip(0.5 + 0.22 * daily + 0.12 * short + rng.normal(0, 0.045, n_rows), 0.05, 1)
    request_rate = 30 + 170 * workload + rng.normal(0, 8, n_rows)
    cpu = 12 + 0.65 * workload * 100 + rng.normal(0, 3, n_rows)
    memory = 25 + 0.38 * workload * 100 + np.linspace(0, 4, n_rows) + rng.normal(0, 2, n_rows)
    disk = 4 + 0.5 * workload * 50 + rng.normal(0, 3, n_rows)
    network = 10 + 0.8 * workload * 100 + rng.normal(0, 5, n_rows)
    latency = 25 + 0.28 * cpu + 0.12 * request_rate + rng.normal(0, 5, n_rows)
    values = np.column_stack([cpu, memory, disk, network, latency, request_rate])
    for column_index, name in enumerate(FEATURE_COLUMNS):
        low, high = METRIC_LIMITS[name]
        values[:, column_index] = np.clip(values[:, column_index], low, high)
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    frame.insert(0, "timestamp", timestamps)
    frame["is_anomaly"] = False
    frame["anomaly_type"] = "normal"
    return frame


def generate_normal_metrics(
    n_rows: int = 1000,
    seed: int = 42,
    freq: str = "min",
) -> pd.DataFrame:
    """Generate reproducible normal-only telemetry in canonical column order."""
    if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)) or n_rows < 1:
        raise ValueError("n_rows must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a non-empty pandas frequency string")
    try:
        timestamps = pd.date_range("2025-01-01", periods=int(n_rows), freq=freq)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid frequency {freq!r}") from error
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        raise ValueError("freq must produce unique, increasing timestamps")
    frame = _normal_metrics_frame(timestamps, np.random.default_rng(int(seed)))
    frame.attrs["generation_metadata"] = {
        "metadata_version": 1,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "random_seed": int(seed),
        "n_rows": int(n_rows),
        "sampling_frequency": freq,
        "feature_columns": list(FEATURE_COLUMNS),
        "anomaly_categories": list(ANOMALIES),
        "metric_limits": {name: list(bounds) for name, bounds in METRIC_LIMITS.items()},
        "anomaly_count": 0,
        "achieved_anomaly_fraction": 0.0,
    }
    from .validation import validate_dataset

    validate_dataset(frame, expected_frequency=freq)
    return frame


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


def _selected_types(value: Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ANOMALIES
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("anomaly_types must be a sequence of category names")
    selected = tuple(value)
    if not selected:
        raise ValueError("anomaly_types must not be empty")
    if any(not isinstance(kind, str) for kind in selected):
        raise ValueError("anomaly_types must contain strings")
    if len(set(selected)) != len(selected):
        raise ValueError("anomaly_types must not contain duplicates")
    unknown = set(selected).difference(ANOMALIES)
    if unknown:
        raise ValueError(f"unknown anomaly types: {', '.join(sorted(map(str, unknown)))}")
    return selected


def _incident_counts(
    types: tuple[str, ...],
    incidents_per_type: int | Mapping[str, int],
) -> dict[str, int]:
    if isinstance(incidents_per_type, bool):
        raise ValueError("incidents_per_type must be a positive integer or mapping")
    if isinstance(incidents_per_type, (int, np.integer)):
        counts = {kind: int(incidents_per_type) for kind in types}
    elif isinstance(incidents_per_type, Mapping):
        if set(incidents_per_type) != set(types):
            raise ValueError("incidents_per_type mapping keys must exactly match anomaly_types")
        counts = {}
        for kind, value in incidents_per_type.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"incident count for {kind!r} must be a positive integer")
            counts[kind] = int(value)
    else:
        raise ValueError("incidents_per_type must be a positive integer or mapping")
    if any(count < 1 for count in counts.values()):
        raise ValueError("incidents_per_type values must be positive integers")
    return counts


def _counts_for_target(
    types: tuple[str, ...],
    requested_rows: int,
    test_rows: int,
    incidents_per_type: int | Mapping[str, int] | None,
) -> dict[str, int]:
    if incidents_per_type is not None:
        return _incident_counts(types, incidents_per_type)
    if requested_rows <= 0:
        return {kind: 0 for kind in types}
    counts = {kind: (2 if types == ANOMALIES else 1) for kind in types}
    order = list(types)
    cursor = 0
    while True:
        incident_count = sum(counts.values())
        max_rows = sum(
            counts[kind] * (_MEMORY_LEAK_MAX_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MAX_ROWS)
            for kind in types
        )
        capacity = test_rows - max(0, incident_count - 1)
        if min(max_rows, capacity) >= requested_rows:
            return counts
        proposed = dict(counts)
        proposed[order[cursor % len(order)]] += 1
        proposed_count = sum(proposed.values())
        proposed_capacity = test_rows - max(0, proposed_count - 1)
        proposed_minimum = sum(
            proposed[kind] * (_MEMORY_LEAK_MIN_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MIN_ROWS)
            for kind in types
        )
        if proposed_capacity < proposed_minimum:
            return counts
        counts = proposed
        cursor += 1


def _plan_selected_incidents(
    requested_rows: int,
    test_rows: int,
    types: tuple[str, ...],
    counts: Mapping[str, int],
    rng: np.random.Generator,
):
    kinds = [kind for kind in types for _ in range(counts[kind])]
    rng.shuffle(kinds)
    minimums = np.array([_MEMORY_LEAK_MIN_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MIN_ROWS for kind in kinds])
    maximums = np.array([_MEMORY_LEAK_MAX_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MAX_ROWS for kind in kinds])
    minimum = int(minimums.sum())
    capacity = test_rows - max(0, len(kinds) - 1)
    if requested_rows < minimum:
        raise ValueError(f"selected anomaly types require at least {minimum} anomaly rows")
    if capacity < minimum:
        raise ValueError(f"test partition needs at least {minimum + max(0, len(kinds) - 1)} rows for requested incidents and normal gaps")
    target = min(requested_rows, int(maximums.sum()), capacity)
    lengths = minimums.copy()
    remaining = target - minimum
    while remaining:
        active = rng.permutation(np.flatnonzero(lengths < maximums))
        share = max(1, remaining // len(active))
        for index in active:
            addition = min(share, int(maximums[index] - lengths[index]), remaining)
            lengths[index] += addition
            remaining -= addition
            if not remaining:
                break
    gap_count = len(kinds) + 1
    gaps = np.zeros(gap_count, dtype=int)
    if len(kinds) > 1:
        gaps[1:-1] = 1
    extra = test_rows - target - int(gaps.sum())
    gaps += np.full(gap_count, extra // gap_count, dtype=int)
    remainder = extra % gap_count
    if remainder:
        gaps[rng.permutation(gap_count)[:remainder]] += 1
    return target, lengths.tolist(), kinds, gaps.tolist()


def _apply_placements(frame, placements, test_start, selected_types):
    validated = []
    for placement in placements:
        if not isinstance(placement, Sequence) or isinstance(placement, str) or len(placement) != 3:
            raise ValueError("each placement must be (start_row, end_row_exclusive, anomaly_type)")
        start, end, kind = placement
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in (start, end)):
            raise ValueError("placement row boundaries must be integers")
        if kind not in selected_types:
            raise ValueError(f"placement anomaly type {kind!r} is not in anomaly_types")
        minimum = _MEMORY_LEAK_MIN_ROWS if kind == "memory_leak" else _OTHER_INCIDENT_MIN_ROWS
        if start < test_start or end > len(frame) or end - start < minimum:
            raise ValueError(f"placement for {kind!r} must be at least {minimum} rows and lie entirely in the test partition")
        validated.append((int(start), int(end), kind))
    if not validated:
        raise ValueError("placements must contain at least one incident")
    if tuple(sorted(validated)) != tuple(validated):
        raise ValueError("placements must be in chronological order")
    for previous, current in zip(validated, validated[1:]):
        if current[0] - previous[1] < 1:
            raise ValueError("placements must not overlap and need at least one normal row between incidents")
    if set(kind for _, _, kind in validated) != set(selected_types):
        raise ValueError("placements must include every selected anomaly type")
    return validated


def _apply_spans(normal_frame, spans):
    """Return a labeled copy with exactly the requested incident spans applied."""
    frame = normal_frame.copy(deep=True)
    values = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=float, copy=True)
    for start, end, kind in spans:
        frame.iloc[start:end, frame.columns.get_loc("is_anomaly")] = True
        frame.iloc[start:end, frame.columns.get_loc("anomaly_type")] = kind
        _apply_anomaly(values, start, end, kind)
    for index, name in enumerate(FEATURE_COLUMNS):
        low, high = METRIC_LIMITS[name]
        values[:, index] = np.clip(values[:, index], low, high)
    frame.loc[:, list(FEATURE_COLUMNS)] = values
    return frame


def inject_anomalies(
    normal_frame: pd.DataFrame,
    anomaly_types: Sequence[str] | None = None,
    anomaly_fraction: float | None = 0.1,
    *,
    seed: int = 42,
    placements: Sequence[tuple[int, int, str]] | None = None,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    incidents_per_type: int | Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Inject reproducible incidents into normal canonical data.

    Explicit placements are half-open ``(start_row, end_row_exclusive, type)``
    triples in absolute dataset row coordinates. Set ``anomaly_fraction=None``
    when supplying placements; otherwise random placement targets the fraction.
    """
    from .validation import validate_dataset

    validate_dataset(normal_frame)
    if normal_frame["is_anomaly"].any() or not normal_frame["anomaly_type"].eq("normal").all():
        raise ValueError("inject_anomalies requires a normal-only dataset")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    n_rows = len(normal_frame)
    for name, value in (("train_fraction", train_fraction), ("validation_fraction", validation_fraction)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be finite and in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than one")
    train_end = int(n_rows * train_fraction)
    test_start = int(n_rows * (train_fraction + validation_fraction))
    if train_end == 0 or test_start <= train_end or test_start >= n_rows:
        raise ValueError("split fractions must produce non-empty train, validation, and test partitions")
    rng = np.random.default_rng(int(seed))
    if placements is None:
        selected = _selected_types(anomaly_types)
        if anomaly_fraction is None or isinstance(anomaly_fraction, bool) or not isinstance(anomaly_fraction, Real) or not np.isfinite(anomaly_fraction) or not 0 <= anomaly_fraction < 0.5:
            raise ValueError("anomaly_fraction must be finite and in [0, .5)")
        requested_rows = int(np.floor(n_rows * anomaly_fraction + 0.5))
        if requested_rows == 0:
            counts = {kind: 0 for kind in selected}
            target_rows, lengths, kinds, gaps = 0, [], [], [n_rows - test_start]
        elif selected == ANOMALIES and incidents_per_type is None:
            target_rows, lengths, kinds, gaps = _plan_incidents(
                requested_rows, n_rows - test_start, rng
            )
            counts = {kind: kinds.count(kind) for kind in selected}
        else:
            counts = _counts_for_target(selected, requested_rows, n_rows - test_start, incidents_per_type)
            target_rows, lengths, kinds, gaps = _plan_selected_incidents(
                requested_rows, n_rows - test_start, selected, counts, rng
            )
        spans = []
        cursor = test_start
        for index, (length, kind) in enumerate(zip(lengths, kinds)):
            cursor += gaps[index]
            spans.append((cursor, cursor + length, kind))
            cursor += length
    else:
        if anomaly_fraction is not None:
            raise ValueError("set anomaly_fraction=None when using explicit placements")
        if isinstance(placements, (str, bytes)) or not isinstance(placements, Sequence):
            raise ValueError("placements must be a sequence of incident triples")
        selected = _selected_types(anomaly_types) if anomaly_types is not None else tuple(dict.fromkeys(p[2] for p in placements if isinstance(p, Sequence) and len(p) == 3))
        if not selected:
            raise ValueError("placements must specify at least one supported anomaly type")
        _selected_types(selected)
        spans = _apply_placements(normal_frame, placements, test_start, selected)
        requested_rows = target_rows = sum(end - start for start, end, _ in spans)
        lengths = [end - start for start, end, _ in spans]
        kinds = [kind for _, _, kind in spans]
        gaps = []

    frame = _apply_spans(normal_frame, spans)
    achieved_fraction = float(frame["is_anomaly"].mean())
    metadata = {
        **dict(normal_frame.attrs.get("generation_metadata", {})),
        "random_seed": int(seed),
        "requested_anomaly_fraction": None if placements is not None else float(anomaly_fraction),
        "achieved_anomaly_fraction": achieved_fraction,
        "requested_anomaly_rows": int(requested_rows),
        "planned_anomaly_rows": int(target_rows),
        "anomaly_count": int(frame["is_anomaly"].sum()),
        "n_rows": int(n_rows),
        "train_fraction": float(train_fraction),
        "validation_fraction": float(validation_fraction),
        "test_fraction": float(1 - train_fraction - validation_fraction),
        "test_capacity_rows": int(n_rows - test_start),
        "anomaly_categories": list(selected),
        "incident_counts": {kind: sum(span_kind == kind for _, _, span_kind in spans) for kind in selected},
        "incident_spans": [
            {"start_row": int(start), "end_row_exclusive": int(end),
             "start_timestamp": pd.Timestamp(frame.iloc[start]["timestamp"]).isoformat(),
             "end_timestamp": pd.Timestamp(frame.iloc[end - 1]["timestamp"]).isoformat(),
             "anomaly_type": kind}
            for start, end, kind in spans
        ],
        "placement_mode": "explicit" if placements is not None else "random",
        "metric_clipping": "anomaly-adjusted metrics are clipped to canonical metric limits",
        "anomaly_magnitudes": ANOMALY_MAGNITUDES,
        "memory_leak_profile": "linear growth, elevated plateau, then linear recovery within the labeled incident",
    }
    frame.attrs.update(normal_frame.attrs)
    frame.attrs["anomaly_requested_rows"] = int(requested_rows)
    frame.attrs["anomaly_target_rows"] = int(target_rows)
    frame.attrs["anomaly_count"] = int(frame["is_anomaly"].sum())
    frame.attrs["anomaly_fraction"] = achieved_fraction
    frame.attrs["generation_metadata"] = metadata
    frame.attrs["test_capacity_rows"] = int(n_rows - test_start)
    frame.attrs["anomaly_injection"] = {
        "anomaly_types": list(selected),
        "incidents_per_type": counts if placements is None else None,
        "placement_mode": "explicit" if placements is not None else "random",
    }
    validate_dataset(frame)
    return frame


def generate_dataset(
    n_rows: int = 1000,
    seed: int = 42,
    anomaly_fraction: float = 0.1,
    freq: str = "min",
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    anomaly_types: Sequence[str] | None = None,
    placements: Sequence[tuple[int, int, str]] | None = None,
    incidents_per_type: int | Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Generate deterministic telemetry and inject incidents in the test split.

    ``anomaly_types`` selects a unique subset of supported categories; the
    default preserves the historical all-category output. ``placements`` uses
    exact half-open row intervals and overrides random placement. Random anomaly
    counts may be capped by incident duration and required normal gaps; actual
    counts and spans are recorded in ``frame.attrs['generation_metadata']``.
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
    requested_rows = int(np.floor(n_rows * anomaly_fraction + 0.5))
    normal_frame = generate_normal_metrics(n_rows=n_rows, seed=seed, freq=freq)
    frame = inject_anomalies(
        normal_frame,
        anomaly_types=anomaly_types,
        anomaly_fraction=None if placements is not None else anomaly_fraction,
        seed=seed,
        placements=placements,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        incidents_per_type=incidents_per_type,
    )
    metadata = frame.attrs["generation_metadata"]
    metadata.update({
        "metadata_version": 1,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "random_seed": int(seed),
        "requested_anomaly_fraction": float(anomaly_fraction),
        "requested_anomaly_rows": requested_rows,
        "sampling_frequency": freq,
        "feature_columns": list(FEATURE_COLUMNS),
        "metric_limits": {name: list(bounds) for name, bounds in METRIC_LIMITS.items()},
        "memory_leak_rows": [_MEMORY_LEAK_MIN_ROWS, _MEMORY_LEAK_MAX_ROWS],
        "other_incident_rows": [_OTHER_INCIDENT_MIN_ROWS, _OTHER_INCIDENT_MAX_ROWS],
        "minimum_normal_gap_rows": 1,
    })
    frame.attrs["anomaly_requested_rows"] = requested_rows
    frame.attrs["generation_metadata"] = metadata
    from .validation import validate_dataset

    validate_dataset(frame, expected_frequency=freq)
    return frame
