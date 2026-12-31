"""Training-only standardization with metadata kept outside features."""
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from .generator import METRIC_COLUMNS

class Standardizer:
    """Standardize features using normal training rows and population std (ddof=0)."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None
        self.feature_names_in_ = None

    @property
    def is_fitted(self):
        return self.mean_ is not None and self.scale_ is not None

    def fit(self, frame: pd.DataFrame):
        self._validate_labels(frame, require_normal=True)
        x = self._values(frame)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mean = x.mean(axis=0)
            scale = x.std(axis=0, ddof=0)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("feature means or population standard deviations overflowed")
        scale[scale == 0] = 1
        self.mean_ = mean
        self.scale_ = scale
        self.feature_names_in_ = tuple(METRIC_COLUMNS)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("fit on normal training data first")
        self._validate_labels(frame)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            transformed = (self._values(frame) - self.mean_) / self.scale_
        if not np.isfinite(transformed).all():
            raise ValueError("transformed features contain non-finite values")
        return transformed

    @staticmethod
    def _validate_labels(frame, require_normal=False):
        if "is_anomaly" not in frame:
            return
        labels = frame["is_anomaly"]
        if labels.isna().any() or not labels.map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise ValueError("is_anomaly must contain only Boolean labels")
        if require_normal and labels.any():
            raise ValueError("standardization accepts normal-only data")

    @staticmethod
    def _values(frame):
        if frame.empty:
            raise ValueError("features frame must not be empty")
        missing = set(METRIC_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"missing metric columns: {', '.join(sorted(missing))}")
        for name in METRIC_COLUMNS:
            column = frame[name]
            if column.isna().any():
                raise ValueError(f"feature {name} contains missing values")
            if is_bool_dtype(column.dtype) or is_complex_dtype(column.dtype) or not is_numeric_dtype(column.dtype):
                raise ValueError(f"feature {name} must contain numeric values")
        x = frame[METRIC_COLUMNS].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("features contain non-finite values")
        return x
