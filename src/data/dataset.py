"""Chronological splitting and CSV/JSON dataset persistence."""
from datetime import date, datetime
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from .generator import ANOMALIES, METRIC_COLUMNS


def _parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse timestamps, require a consistent timezone mode, normalize aware data to UTC."""
    allowed = (str, date, datetime, np.datetime64, pd.Timestamp)
    for value in values:
        if not isinstance(value, allowed):
            if np.isscalar(value) and pd.isna(value):
                continue
            raise ValueError("timestamp values must be datetimes or parseable date strings")

    if is_datetime64_any_dtype(values.dtype):
        if getattr(values.dtype, "tz", None) is not None:
            return values.dt.tz_convert("UTC")
        timestamps = values
    else:
        awareness = set()
        for value in values:
            if pd.isna(value):
                continue
            try:
                parsed = pd.Timestamp(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("timestamp values must be valid datetimes") from error
            awareness.add(parsed.tzinfo is not None and parsed.utcoffset() is not None)
        if len(awareness) > 1:
            raise ValueError("naive and timezone-aware timestamps cannot be mixed")
        try:
            timestamps = pd.to_datetime(
                values,
                format="mixed",
                utc=bool(awareness == {True}),
                errors="raise",
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("timestamp values must be valid datetimes") from error
    if timestamps.isna().any():
        raise ValueError("timestamp values must not be missing")
    return timestamps


def chronological_split(frame: pd.DataFrame, train_fraction=0.6, validation_fraction=0.2):
    """Return chronological normal train/validation and labeled test partitions.

    Datetime values and parseable date strings are accepted. Aware timestamps
    are normalized to UTC; naive timestamps remain naive, and the two modes
    cannot be mixed. Timestamps must be unique. Anomalies in train or validation
    cause an error instead of being silently dropped.
    """
    if "timestamp" not in frame or "is_anomaly" not in frame:
        raise ValueError("frame must contain timestamp and is_anomaly columns")
    for name, value in (("train_fraction", train_fraction), ("validation_fraction", validation_fraction)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be finite and in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("fractions must be positive and sum to less than one")
    if frame.empty:
        raise ValueError("frame must not be empty")

    timestamps = _parse_timestamps(frame["timestamp"])
    if timestamps.duplicated().any():
        raise ValueError("timestamp values must be unique")
    labels = frame["is_anomaly"]
    if labels.isna().any() or not labels.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("is_anomaly must contain only Boolean labels")

    ordered = frame.assign(timestamp=timestamps).sort_values("timestamp", kind="stable").reset_index(drop=True)
    train_end = int(len(ordered) * train_fraction)
    validation_end = int(len(ordered) * (train_fraction + validation_fraction))
    if train_end == 0 or validation_end <= train_end or validation_end >= len(ordered):
        raise ValueError("fractions must produce non-empty train, validation, and test partitions")
    train = ordered.iloc[:train_end]
    validation = ordered.iloc[train_end:validation_end]
    test = ordered.iloc[validation_end:]
    if train.is_anomaly.any() or validation.is_anomaly.any():
        raise ValueError("anomalies in train or validation partitions are not allowed")
    return train.copy(), validation.copy(), test.copy()


def _metadata_for_frame(frame: pd.DataFrame) -> dict:
    """Merge generation settings with facts measured from the frame being saved."""
    metadata = dict(frame.attrs.get("generation_metadata", {}))
    metadata.update({
        "n_rows": int(len(frame)),
        "csv_columns": list(frame.columns),
        "feature_columns": [
            column for column in frame.columns
            if column not in {"timestamp", "is_anomaly", "anomaly_type"}
        ],
    })
    if "is_anomaly" in frame:
        labels = frame["is_anomaly"]
        count = int(labels.sum())
        metadata["anomaly_count"] = count
        metadata["achieved_anomaly_fraction"] = float(count / len(frame)) if len(frame) else 0.0
    if "anomaly_type" in frame and "is_anomaly" in frame:
        mask = frame["is_anomaly"].to_numpy(dtype=bool)
        types = frame["anomaly_type"].astype(str).to_numpy()
        counts = pd.Series(types[mask]).value_counts()
        metadata["anomaly_category_counts"] = {
            category: int(counts.get(category, 0)) for category in ANOMALIES
        }
        spans = []
        positions = np.flatnonzero(mask)
        start = previous = None
        current_type = None
        for position in positions:
            kind = types[position]
            if start is not None and position == previous + 1 and kind == current_type:
                previous = position
                continue
            if start is not None:
                spans.append((start, previous, current_type))
            start = previous = int(position)
            current_type = kind
        if start is not None:
            spans.append((start, previous, current_type))
        if "timestamp" in frame:
            metadata["incident_spans"] = [
                {
                    "start_row": int(first),
                    "end_row_exclusive": int(last + 1),
                    "start_timestamp": pd.Timestamp(frame.iloc[first]["timestamp"]).isoformat(),
                    "end_timestamp": pd.Timestamp(frame.iloc[last]["timestamp"]).isoformat(),
                    "anomaly_type": kind,
                }
                for first, last, kind in spans
            ]
    return metadata


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_dataset(frame: pd.DataFrame, path):
    """Save CSV data and a JSON metadata sidecar at ``<path>.json``."""
    from .validation import validate_dataset

    validate_dataset(frame)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=False)
    metadata_path = dest.with_suffix(dest.suffix + ".json")
    metadata = _metadata_for_frame(frame)
    metadata["csv_sha256"] = _sha256_file(dest)
    with metadata_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_dataset(path):
    """Load a saved CSV and its required JSON sidecar; return ``(frame, metadata)``."""
    dest = Path(path)
    metadata_path = dest.with_suffix(dest.suffix + ".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"dataset metadata sidecar not found: {metadata_path}")
    try:
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid dataset metadata sidecar: {metadata_path}") from error
    if not isinstance(metadata, dict):
        raise ValueError("dataset metadata must be a JSON object")
    if not isinstance(metadata.get("csv_sha256"), str):
        raise ValueError("dataset metadata is missing its CSV SHA-256 digest")
    if _sha256_file(dest) != metadata["csv_sha256"]:
        raise ValueError("dataset CSV does not match its metadata sidecar")
    frame = pd.read_csv(dest)
    if "timestamp" in frame:
        frame["timestamp"] = _parse_timestamps(frame["timestamp"])
    if metadata.get("n_rows") != len(frame):
        raise ValueError("dataset row count does not match its metadata sidecar")
    if metadata.get("csv_columns") != list(frame.columns):
        raise ValueError("dataset columns do not match its metadata sidecar")
    if "is_anomaly" in frame and metadata.get("anomaly_count") != int(frame["is_anomaly"].sum()):
        raise ValueError("dataset anomaly count does not match its metadata sidecar")
    from .validation import validate_dataset

    validate_dataset(frame)
    frame.attrs["generation_metadata"] = metadata
    return frame, metadata
