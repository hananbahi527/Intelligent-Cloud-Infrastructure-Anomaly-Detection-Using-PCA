"""Reusable, non-mutating validation for externally supplied telemetry frames."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from .schema import ANOMALY_CATEGORIES, CANONICAL_COLUMNS, FEATURE_COLUMNS, METRIC_LIMITS
from .dataset import _parse_timestamps


def validate_dataset(
    frame: pd.DataFrame,
    *,
    expected_frequency: str | None = None,
) -> None:
    """Validate a dataset against the canonical contract without changing it.

    Extra or reordered columns are rejected. ``expected_frequency`` optionally
    enforces a regular interval; omission permits any strictly increasing cadence.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if frame.columns.has_duplicates:
        raise ValueError("dataset contains duplicate column names")
    missing = [column for column in CANONICAL_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if tuple(frame.columns) != CANONICAL_COLUMNS:
        unexpected = [column for column in frame.columns if column not in CANONICAL_COLUMNS]
        if unexpected:
            raise ValueError(f"unexpected columns: {', '.join(map(str, unexpected))}")
        raise ValueError("columns are not in canonical schema order")
    if frame.empty:
        raise ValueError("dataset must not be empty")

    try:
        timestamps = _parse_timestamps(frame["timestamp"])
    except (ValueError, TypeError) as error:
        raise ValueError(f"invalid timestamp column: {error}") from error
    if timestamps.duplicated().any():
        raise ValueError("timestamp column contains duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("timestamp column must be in chronological order")
    if expected_frequency is not None:
        if not isinstance(expected_frequency, str) or not expected_frequency.strip():
            raise ValueError("expected_frequency must be a non-empty pandas frequency string")
        try:
            offset = pd.tseries.frequencies.to_offset(expected_frequency)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid expected_frequency {expected_frequency!r}") from error
        if len(timestamps) > 1:
            expected = pd.date_range(start=timestamps.iloc[0], periods=len(timestamps), freq=offset)
            if not timestamps.reset_index(drop=True).equals(pd.Series(expected)):
                raise ValueError(f"timestamp column does not match expected frequency {expected_frequency!r}")

    for name in FEATURE_COLUMNS:
        values = frame[name]
        if is_bool_dtype(values.dtype) or is_complex_dtype(values.dtype) or not is_numeric_dtype(values.dtype):
            raise ValueError(f"column {name!r} must contain numeric, non-Boolean values")
        array = values.to_numpy(dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"column {name!r} contains missing or non-finite values")
        low, high = METRIC_LIMITS[name]
        if ((array < low) | (array > high)).any():
            raise ValueError(f"column {name!r} values must be within [{low:g}, {high:g}]")

    labels = frame["is_anomaly"]
    if labels.isna().any() or not labels.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("column 'is_anomaly' must contain Boolean labels only")
    categories = frame["anomaly_type"]
    if categories.isna().any() or not categories.map(lambda value: isinstance(value, str)).all():
        raise ValueError("column 'anomaly_type' must contain non-missing strings")
    allowed = {"normal", *ANOMALY_CATEGORIES}
    invalid = sorted(set(categories).difference(allowed))
    if invalid:
        raise ValueError(f"column 'anomaly_type' contains unsupported categories: {invalid}")
    normal_mismatch = (~labels) != categories.eq("normal")
    if normal_mismatch.any():
        raise ValueError("columns 'is_anomaly' and 'anomaly_type' contain contradictory labels")
