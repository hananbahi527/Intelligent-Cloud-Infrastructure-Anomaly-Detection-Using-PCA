import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from data import (
    ANOMALIES, METRIC_COLUMNS, METRIC_LIMITS, Standardizer, chronological_split,
    generate_dataset, load_config, load_dataset, save_dataset,
)
from data.generator import _apply_anomaly, _memory_leak_profile, _time_components


def test_generation_reproducible_and_six_type_coverage():
    a = generate_dataset(1000, seed=7)
    b = generate_dataset(1000, seed=7)
    assert a.equals(b)
    assert list(a.columns) == ["timestamp", *METRIC_COLUMNS, "is_anomaly", "anomaly_type"]
    assert a.timestamp.is_monotonic_increasing and a.is_anomaly.dtype == bool
    assert set(a.loc[a.is_anomaly, "anomaly_type"]) == set(ANOMALIES)
    incident_types = [span["anomaly_type"] for span in a.attrs["generation_metadata"]["incident_spans"]]
    assert {kind: incident_types.count(kind) for kind in ANOMALIES} == {kind: 2 for kind in ANOMALIES}
    assert (a.anomaly_type.eq("normal") == ~a.is_anomaly).all()
    assert int(a.is_anomaly.sum()) == round(1000 * 0.1)
    assert a.attrs["anomaly_count"] == 100
    assert a.attrs["anomaly_fraction"] == 0.1
    assert a.attrs["generation_metadata"]["incident_spans"] == b.attrs["generation_metadata"]["incident_spans"]


def test_normal_telemetry_contains_expected_positive_correlations():
    frame = generate_dataset(1000)
    normal = frame.loc[~frame.is_anomaly, METRIC_COLUMNS]
    correlations = normal.corr()
    assert correlations.loc["cpu_utilization_pct", "request_rate_per_sec"] > 0.8
    assert correlations.loc["cpu_utilization_pct", "network_throughput_mbps"] > 0.8


def test_split_aware_placement_and_achieved_fraction():
    frame = generate_dataset(
        1000, seed=3, anomaly_fraction=0.1, train_fraction=0.5, validation_fraction=0.3
    )
    train, validation, test = chronological_split(
        frame, train_fraction=0.5, validation_fraction=0.3
    )
    assert not train.is_anomaly.any() and not validation.is_anomaly.any()
    assert train.timestamp.max() < validation.timestamp.min() < test.timestamp.min()
    assert test.is_anomaly.sum() == 100
    assert frame.is_anomaly.mean() == 0.1
    assert frame.attrs["test_capacity_rows"] == len(test)
    assert set(test.loc[test.is_anomaly, "anomaly_type"]) == set(ANOMALIES)
    spans = frame.attrs["generation_metadata"]["incident_spans"]
    assert spans[0]["start_row"] > 800
    assert spans[-1]["end_row_exclusive"] < len(frame)
    assert all(right["start_row"] - left["end_row_exclusive"] >= 1 for left, right in zip(spans, spans[1:]))
    quartile_counts = np.histogram(frame.index[frame.is_anomaly], bins=[800, 850, 900, 950, 1000])[0]
    assert (quartile_counts > 0).all()


def test_zero_anomaly_small_data_and_unsupported_coverage():
    zero = generate_dataset(20, anomaly_fraction=0)
    assert not zero.is_anomaly.any()
    with pytest.raises(ValueError, match="23 anomaly rows"):
        generate_dataset(100, anomaly_fraction=0.1)
    with pytest.raises(ValueError, match="23 anomaly rows"):
        generate_dataset(20)
    with pytest.raises(ValueError, match="at least 28 rows"):
        generate_dataset(100, anomaly_fraction=0.49)
    capped = generate_dataset(100, anomaly_fraction=0.49, train_fraction=0.6, validation_fraction=0.1)
    assert capped.attrs["anomaly_count"] == 25
    assert capped.attrs["anomaly_fraction"] == 0.25


def test_generator_input_validation():
    for kwargs in (
        {"n_rows": True}, {"seed": True}, {"seed": -1},
        {"anomaly_fraction": True}, {"train_fraction": True},
        {"validation_fraction": False},
        {"validation_fraction": float("nan")}, {"freq": "nonsense"},
        {"freq": ""}, {"train_fraction": 0.8, "validation_fraction": 0.2},
    ):
        with pytest.raises(ValueError):
            generate_dataset(**kwargs)


def test_split_rejects_invalid_timestamps_duplicates_labels_and_anomalies_outside_test():
    frame = generate_dataset(200, anomaly_fraction=0.2)
    train, validation, test = chronological_split(frame)
    assert len(train) and len(validation) and len(test)
    assert train.timestamp.is_monotonic_increasing
    assert validation.timestamp.is_monotonic_increasing
    assert test.timestamp.is_monotonic_increasing
    assert test.is_anomaly.any()

    duplicate = frame.copy()
    duplicate.loc[1, "timestamp"] = duplicate.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="unique"):
        chronological_split(duplicate)
    invalid_time = frame.copy()
    invalid_time["timestamp"] = invalid_time["timestamp"].astype(object)
    invalid_time.loc[0, "timestamp"] = "not a date"
    with pytest.raises(ValueError, match="valid datetimes"):
        chronological_split(invalid_time)
    invalid_label = frame.copy()
    invalid_label["is_anomaly"] = invalid_label.is_anomaly.astype(object)
    invalid_label.loc[0, "is_anomaly"] = "false"
    with pytest.raises(ValueError, match="Boolean labels"):
        chronological_split(invalid_label)
    misplaced = frame.copy()
    misplaced.loc[0, "is_anomaly"] = True
    with pytest.raises(ValueError, match="not allowed"):
        chronological_split(misplaced)


def test_timezone_policy_normalizes_aware_times_and_rejects_mixed_modes():
    frame = generate_dataset(200, anomaly_fraction=0.3)
    aware = frame.copy()
    aware["timestamp"] = aware.timestamp.dt.tz_localize("America/New_York")
    train, validation, test = chronological_split(aware)
    assert str(train.timestamp.dt.tz) == "UTC"
    assert str(validation.timestamp.dt.tz) == "UTC"
    assert str(test.timestamp.dt.tz) == "UTC"
    assert train.timestamp.max() < validation.timestamp.min() < test.timestamp.min()

    mixed = frame.copy()
    mixed["timestamp"] = mixed.timestamp.astype(object)
    mixed.loc[0, "timestamp"] = pd.Timestamp(mixed.loc[0, "timestamp"], tz="UTC")
    with pytest.raises(ValueError, match="cannot be mixed"):
        chronological_split(mixed)


def test_incident_transformations_and_metric_limits():
    baseline = np.tile(np.array([10., 20., 30., 40., 50., 60.]), (20, 1))
    expected_changed = {
        "cpu_overload": {0, 4}, "memory_leak": {1}, "network_spike": {3, 5},
        "disk_io_anomaly": {2}, "latency_spike": {4},
        "multivariate": set(range(6)),
    }
    for kind in ANOMALIES:
        incident = baseline.copy()
        length = 8 if kind == "memory_leak" else 3
        _apply_anomaly(incident, 0, length, kind)
        changed = set(np.flatnonzero(np.any(incident[:length] != baseline[:length], axis=0)))
        assert changed == expected_changed[kind]
        if kind != "memory_leak":
            assert np.all(incident[0, list(changed)] > baseline[0, list(changed)])

    frame = generate_dataset(1000)
    for feature, (low, high) in METRIC_LIMITS.items():
        assert frame[feature].between(low, high).all()
    assert set(frame.loc[frame.is_anomaly, "anomaly_type"]).issubset(ANOMALIES)


def test_minute_and_hourly_workload_cycles_follow_elapsed_time():
    minute = pd.date_range("2025-01-01", periods=24 * 60 * 2 + 1, freq="min")
    hourly = pd.date_range("2025-01-01", periods=49, freq="h")
    minute_daily, minute_short = _time_components(minute)
    hour_daily, hour_short = _time_components(hourly)
    np.testing.assert_allclose(minute_daily[::60], hour_daily, atol=1e-12)
    np.testing.assert_allclose(minute_short[::60], hour_short, atol=1e-12)
    assert minute_daily[1440] == pytest.approx(hour_daily[24])
    assert minute_short[180] == pytest.approx(hour_short[3])
    minute_data = generate_dataset(49, anomaly_fraction=0, freq="min", seed=5)
    hourly_data = generate_dataset(49, anomaly_fraction=0, freq="h", seed=5)
    assert minute_data.timestamp.diff().dropna().iloc[0] == pd.Timedelta(minutes=1)
    assert hourly_data.timestamp.diff().dropna().iloc[0] == pd.Timedelta(hours=1)
    assert hourly_data.equals(generate_dataset(49, anomaly_fraction=0, freq="h", seed=5))


def test_memory_leak_growth_plateau_and_recovery_profile():
    profile = _memory_leak_profile(16)
    assert profile[0] == pytest.approx(0)
    assert profile[-1] == pytest.approx(0)
    assert profile[3] < profile[6]
    assert profile[6] == pytest.approx(profile[10])
    assert profile[10] > profile[-2] > profile[-1]
    assert np.all(np.diff(profile[:7]) >= 0)
    assert np.all(np.diff(profile[10:]) <= 0)


def test_csv_round_trip_preserves_schema_and_generation_metadata(tmp_path):
    frame = generate_dataset(1000, seed=19)
    csv_path = tmp_path / "telemetry.csv"
    save_dataset(frame, csv_path)
    assert (tmp_path / "telemetry.csv.json").is_file()
    loaded, metadata = load_dataset(csv_path)
    assert list(loaded.columns) == list(frame.columns)
    assert loaded.timestamp.equals(frame.timestamp)
    assert loaded.is_anomaly.sum() == frame.is_anomaly.sum()
    assert metadata["random_seed"] == 19
    assert metadata["n_rows"] == 1000
    assert metadata["requested_anomaly_fraction"] == 0.1
    assert metadata["achieved_anomaly_fraction"] == frame.is_anomaly.mean()
    assert metadata["anomaly_category_counts"] == {
        kind: int((frame.anomaly_type.eq(kind) & frame.is_anomaly).sum()) for kind in ANOMALIES
    }
    assert metadata["incident_spans"] == frame.attrs["generation_metadata"]["incident_spans"]
    csv_path.write_bytes(csv_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match"):
        load_dataset(csv_path)


def test_standardizer_strict_labels_features_and_population_std():
    frame = generate_dataset(1000)
    train, _, test = chronological_split(frame)
    scaler = Standardizer().fit(train)
    assert scaler.is_fitted and scaler.feature_names_in_ == tuple(METRIC_COLUMNS)
    expected_scale = train[METRIC_COLUMNS].to_numpy().std(axis=0, ddof=0)
    np.testing.assert_allclose(scaler.scale_, expected_scale)
    mean_before, scale_before = scaler.mean_.copy(), scaler.scale_.copy()
    scaler.transform(test)  # labeled anomalies are allowed at transform time
    np.testing.assert_equal(mean_before, scaler.mean_)
    np.testing.assert_equal(scale_before, scaler.scale_)
    with pytest.raises(ValueError, match="empty"):
        scaler.fit(train.iloc[:0])
    with pytest.raises(ValueError, match="empty"):
        scaler.transform(test.iloc[:0])
    with pytest.raises(ValueError, match="numeric"):
        scaler.fit(train.assign(cpu_utilization_pct="unknown"))
    with pytest.raises(ValueError, match="Boolean labels"):
        scaler.fit(train.assign(is_anomaly="false"))
    with pytest.raises(ValueError, match="Boolean labels"):
        scaler.transform(test.assign(is_anomaly="unknown"))
    with pytest.raises(ValueError, match="normal-only"):
        scaler.fit(test)


def test_standardizer_overflow_and_zero_variance_safety():
    constant = pd.DataFrame({name: np.full(4, 7.0) for name in METRIC_COLUMNS})
    scaler = Standardizer().fit(constant)
    np.testing.assert_array_equal(scaler.scale_, np.ones(len(METRIC_COLUMNS)))
    np.testing.assert_array_equal(scaler.transform(constant), np.zeros((4, len(METRIC_COLUMNS))))

    huge = pd.DataFrame({name: np.full(4, 1e308) for name in METRIC_COLUMNS})
    with pytest.raises(ValueError, match="overflowed"):
        Standardizer().fit(huge)
    normal = pd.DataFrame({name: [0.0, 1.0] for name in METRIC_COLUMNS})
    fitted = Standardizer().fit(normal)
    extreme = pd.DataFrame({name: [-1e308] for name in METRIC_COLUMNS})
    with pytest.raises(ValueError, match="non-finite"):
        fitted.transform(extreme)


def test_config_loads_split_and_generator_defaults():
    config = load_config(Path(__file__).parents[1] / "configs" / "config.yaml")
    assert config == {
        "seed": 42, "n_rows": 1000, "anomaly_fraction": 0.1, "frequency": "min",
        "train_fraction": 0.6, "validation_fraction": 0.2,
    }
    generated = generate_dataset(
        n_rows=config["n_rows"], seed=config["seed"],
        anomaly_fraction=config["anomaly_fraction"], freq=config["frequency"],
        train_fraction=config["train_fraction"],
        validation_fraction=config["validation_fraction"],
    )
    metadata = generated.attrs["generation_metadata"]
    assert metadata["random_seed"] == config["seed"]
    assert metadata["sampling_frequency"] == config["frequency"]
    assert metadata["train_fraction"] == config["train_fraction"]
    assert metadata["validation_fraction"] == config["validation_fraction"]


def test_config_rejects_invalid_and_unsupported_values(tmp_path):
    invalid_configs = (
        "seed: -1\n", "frequency: nope\n", "anomaly_fraction: true\n",
        "n_rows: 100\nanomaly_fraction: 0.1\n", "unknown_option: 2\n",
    )
    for index, contents in enumerate(invalid_configs):
        path = tmp_path / f"invalid-{index}.yaml"
        path.write_text(contents, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)
