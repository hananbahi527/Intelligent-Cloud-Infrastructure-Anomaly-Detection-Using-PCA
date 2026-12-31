"""Load and validate the small YAML configuration used by the generator."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from .generator import _maximum_feasible_target

_DEFAULTS = {
    "seed": 42,
    "n_rows": 1000,
    "anomaly_fraction": 0.1,
    "frequency": "min",
    "train_fraction": 0.6,
    "validation_fraction": 0.2,
}


def load_config(path="configs/config.yaml"):
    """Return validated generator settings from a YAML mapping."""
    with Path(path).open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError("configuration must be a YAML mapping")
    unknown = set(values).difference(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    config = {**_DEFAULTS, **values}
    if not isinstance(config["frequency"], str) or not config["frequency"].strip():
        raise ValueError("frequency must be a non-empty string")
    try:
        pd.tseries.frequencies.to_offset(config["frequency"])
        sample_times = pd.date_range("2025-01-01", periods=2, freq=config["frequency"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid frequency {config['frequency']!r}") from error
    if sample_times.has_duplicates or not sample_times.is_monotonic_increasing:
        raise ValueError("frequency must produce unique, increasing timestamps")
    if (isinstance(config["n_rows"], bool) or not isinstance(config["n_rows"], int)
            or config["n_rows"] < 20):
        raise ValueError("n_rows must be an integer of at least 20")
    if (isinstance(config["seed"], bool) or not isinstance(config["seed"], int)
            or not 0 <= config["seed"] < 2**32):
        raise ValueError("seed must be an integer in [0, 2**32)")
    fraction = config["anomaly_fraction"]
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not np.isfinite(fraction) or not 0 <= fraction < 0.5):
        raise ValueError("anomaly_fraction must be finite and in [0, .5)")
    for key in ("train_fraction", "validation_fraction"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{key} must be finite and in (0, 1)")
    if config["train_fraction"] + config["validation_fraction"] >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than one")
    train_end = int(config["n_rows"] * config["train_fraction"])
    test_start = int(config["n_rows"] * (config["train_fraction"] + config["validation_fraction"]))
    if train_end == 0 or test_start <= train_end or test_start >= config["n_rows"]:
        raise ValueError("split fractions must produce non-empty train, validation, and test partitions")
    requested = int(np.floor(config["n_rows"] * fraction + 0.5))
    _maximum_feasible_target(requested, config["n_rows"] - test_start)
    return config
