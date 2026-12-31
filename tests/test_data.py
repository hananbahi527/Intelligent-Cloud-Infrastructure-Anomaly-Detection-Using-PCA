import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from data import (
    ANOMALIES, ANOMALY_CATEGORIES, CANONICAL_COLUMNS, COLUMN_SPECS, FEATURE_COLUMNS,
    METRIC_COLUMNS, METRIC_LIMITS, Standardizer, chronological_split,
    generate_dataset, generate_normal_metrics, inject_anomalies, load_config,
    load_dataset, save_dataset, validate_dataset,
)
from data.generator import _apply_anomaly, _memory_leak_profile, _time_components
from data.generator import ANOMALIES as GENERATOR_ANOMALIES
from data.generator import METRIC_COLUMNS as GENERATOR_METRIC_COLUMNS
from data.generator import METRIC_LIMITS as GENERATOR_METRIC_LIMITS
from data import schema


def test_canonical_schema_matches_generator_contract():
    frame = generate_dataset(1000)
    assert tuple(frame.columns) == CANONICAL_COLUMNS
    assert tuple(METRIC_COLUMNS) == FEATURE_COLUMNS
    assert tuple(ANOMALIES) == ANOMALY_CATEGORIES
    schema_doc = (Path(__file__).parents[1] / "docs" / "dataset-schema.md").read_text(encoding="utf-8")
    for spec in COLUMN_SPECS:
        assert f"`{spec.name}`" in schema_doc
        assert spec.unit in schema_doc
    assert validate_dataset(frame) is None


def test_schema_constants_keep_public_imports_and_values_compatible():
    assert METRIC_COLUMNS == list(schema.FEATURE_COLUMNS)
    assert GENERATOR_METRIC_COLUMNS == list(schema.FEATURE_COLUMNS)
    assert ANOMALIES is schema.ANOMALY_CATEGORIES
    assert GENERATOR_ANOMALIES is schema.ANOMALY_CATEGORIES
    assert METRIC_LIMITS is schema.METRIC_LIMITS
    assert GENERATOR_METRIC_LIMITS is schema.METRIC_LIMITS
    assert METRIC_LIMITS == {
        "cpu_utilization_pct": (0, 100),
        "memory_utilization_pct": (0, 100),
        "disk_io_mbps": (0, 200),
        "network_throughput_mbps": (0, 500),
        "application_latency_ms": (1, 1000),
        "request_rate_per_sec": (0, 1000),
    }
    assert ANOMALIES == (
        "cpu_overload", "memory_leak", "network_spike", "disk_io_anomaly",
        "latency_spike", "multivariate",
    )


@pytest.mark.parametrize("count", [1, 20, 10_000])
def test_normal_metrics_generation_is_normal_finite_bounded_and_reproducible(count):
    first = generate_normal_metrics(count, seed=17)
    second = generate_normal_metrics(count, seed=17)
    assert first.equals(second)
    assert tuple(first.columns) == CANONICAL_COLUMNS
    assert not first["is_anomaly"].any()
    assert first["anomaly_type"].eq("normal").all()
    for name, (low, high) in METRIC_LIMITS.items():
        assert pd.api.types.is_numeric_dtype(first[name])
        assert np.isfinite(first[name]).all()
        assert first[name].between(low, high).all()


def test_normal_generation_seed_frequency_and_global_random_state():
    np.random.seed(91)
    before = np.random.get_state()
    minute = generate_normal_metrics(30, seed=5, freq="min")
    after = np.random.get_state()
    hourly = generate_normal_metrics(30, seed=5, freq="h")
    different_seed = generate_normal_metrics(30, seed=6, freq="min")
    np.testing.assert_equal(before, after)
    assert minute.timestamp.diff().dropna().iloc[0] == pd.Timedelta(minutes=1)
    assert hourly.timestamp.diff().dropna().iloc[0] == pd.Timedelta(hours=1)
    assert not minute.equals(different_seed)
    for kwargs in ({"n_rows": 0}, {"n_rows": True}, {"seed": True}, {"freq": "bad"}, {"freq": ""}):
        with pytest.raises(ValueError):
            generate_normal_metrics(**kwargs)


def test_configurable_single_and_multiple_anomaly_types():
    single = generate_dataset(1000, anomaly_fraction=0.01, seed=3,
                              anomaly_types=["cpu_overload"], incidents_per_type=1)
    assert set(single.loc[single.is_anomaly, "anomaly_type"]) == {"cpu_overload"}
    assert set(single.loc[~single.is_anomaly, "anomaly_type"]) == {"normal"}
    multiple = generate_dataset(1000, anomaly_fraction=0.04, seed=3,
                                anomaly_types=["cpu_overload", "memory_leak"], incidents_per_type=1)
    assert set(multiple.loc[multiple.is_anomaly, "anomaly_type"]) == {"cpu_overload", "memory_leak"}
    assert multiple.attrs["generation_metadata"]["anomaly_categories"] == ["cpu_overload", "memory_leak"]
    for invalid in (["unknown"], ["cpu_overload", "cpu_overload"], [], [1]):
        with pytest.raises(ValueError):
            generate_dataset(1000, anomaly_types=invalid)
    auto_sized = generate_dataset(1000, anomaly_fraction=0.05, seed=3,
                                  anomaly_types=["cpu_overload"])
    assert auto_sized.is_anomaly.sum() == 50
    assert auto_sized.attrs["generation_metadata"]["incident_counts"] == {"cpu_overload": 7}
    mapped = generate_dataset(
        1000, anomaly_fraction=0.03, anomaly_types=["cpu_overload", "memory_leak"],
        incidents_per_type={"cpu_overload": 1, "memory_leak": 1},
    )
    assert mapped.attrs["generation_metadata"]["incident_counts"] == {
        "cpu_overload": 1, "memory_leak": 1,
    }
    with pytest.raises(ValueError, match="mapping keys"):
        generate_dataset(1000, anomaly_types=["cpu_overload"],
                         incidents_per_type={"memory_leak": 1})
    assert not generate_dataset(1000, seed=44).equals(generate_dataset(1000, seed=45))


def test_explicit_anomaly_placements_are_exact_and_reproducible():
    normal = generate_normal_metrics(1000, seed=4)
    normal.index = np.arange(100, 1100)
    before = normal.copy(deep=True)
    placements = [(820, 825, "cpu_overload"), (830, 838, "memory_leak")]
    first = inject_anomalies(normal, placements=placements, anomaly_fraction=None, seed=8)
    second = inject_anomalies(normal, placements=placements, anomaly_fraction=None, seed=8)
    assert first.equals(second)
    assert int(first.is_anomaly.sum()) == 13
    assert first.loc[first.is_anomaly, "anomaly_type"].value_counts().to_dict() == {
        "cpu_overload": 5, "memory_leak": 8,
    }
    assert first.attrs["generation_metadata"]["placement_mode"] == "explicit"
    assert first.attrs["generation_metadata"]["incident_spans"][0]["start_row"] == 820
    assert first.attrs["generation_metadata"]["incident_spans"][1]["end_row_exclusive"] == 838
    pd.testing.assert_frame_equal(normal, before)
    for invalid in (
        [(700, 705, "cpu_overload")],
        [(820, 825, "cpu_overload"), (824, 830, "memory_leak")],
        [(820, 822, "cpu_overload")],
        [(820, 825, "unknown")],
    ):
        with pytest.raises(ValueError):
            inject_anomalies(normal, placements=invalid, anomaly_fraction=None)
    generated = generate_dataset(
        1000, placements=[(820, 825, "cpu_overload")],
        anomaly_types=["cpu_overload"], seed=8,
    )
    assert generated.is_anomaly.sum() == 5
    assert generated.attrs["generation_metadata"]["incident_spans"][0]["start_row"] == 820


def test_injected_dataset_labels_metadata_ranges_and_integration():
    frame = generate_dataset(1000, seed=23, anomaly_fraction=0.1)
    validate_dataset(frame)
    metadata = frame.attrs["generation_metadata"]
    assert metadata["random_seed"] == 23
    assert metadata["requested_anomaly_fraction"] == 0.1
    assert metadata["achieved_anomaly_fraction"] == frame.is_anomaly.mean()
    assert metadata["anomaly_count"] == int(frame.is_anomaly.sum())
    assert metadata["incident_spans"]
    for span in metadata["incident_spans"]:
        start, end = span["start_row"], span["end_row_exclusive"]
        assert frame.iloc[start:end].is_anomaly.all()
        assert frame.iloc[start:end].anomaly_type.eq(span["anomaly_type"]).all()
    train, validation, test = chronological_split(frame)
    assert not train.is_anomaly.any() and not validation.is_anomaly.any()
    assert test.is_anomaly.any()


def test_complete_pipeline_round_trip_split_and_training_only_preprocessing(tmp_path):
    normal = generate_normal_metrics(1000, seed=72)
    frame = inject_anomalies(normal, ["cpu_overload", "memory_leak"], 0.05, seed=14)
    validate_dataset(frame, expected_frequency="min")
    path = tmp_path / "telemetry.csv"
    save_dataset(frame, path)
    loaded, metadata = load_dataset(path)
    validate_dataset(loaded)
    assert loaded.equals(frame)
    assert metadata["incident_spans"] == frame.attrs["generation_metadata"]["incident_spans"]
    train, validation, test = chronological_split(loaded)
    scaler = Standardizer().fit(train)
    train_values = scaler.transform(train)
    validation_values = scaler.transform(validation)
    test_values = scaler.transform(test)
    np.testing.assert_allclose(train_values.mean(axis=0), np.zeros(len(FEATURE_COLUMNS)), atol=1e-12)
    assert validation_values.shape[1] == test_values.shape[1] == len(FEATURE_COLUMNS)
    assert not train.is_anomaly.any() and not validation.is_anomaly.any()
    assert test.is_anomaly.any()


@pytest.mark.parametrize("mutation, message", [
    (lambda f: f.drop(columns="cpu_utilization_pct"), "missing required columns"),
    (lambda f: f.assign(extra=1), "unexpected columns"),
    (lambda f: f.rename(columns={"cpu_utilization_pct": "timestamp"}), "duplicate column names"),
    (lambda f: f.rename(columns={"timestamp": "cpu_utilization_pct"}), "duplicate column names"),
    (lambda f: f.assign(cpu_utilization_pct=True), "numeric, non-Boolean"),
    (lambda f: f.assign(cpu_utilization_pct="bad"), "numeric, non-Boolean"),
    (lambda f: f.assign(cpu_utilization_pct=np.nan), "non-finite"),
    (lambda f: f.assign(cpu_utilization_pct=np.inf), "non-finite"),
    (lambda f: f.assign(cpu_utilization_pct=-1), "within"),
    (lambda f: f.assign(cpu_utilization_pct=101), "within"),
    (lambda f: f.assign(timestamp=pd.NaT), "invalid timestamp"),
    (lambda f: f.assign(timestamp="not a timestamp"), "invalid timestamp"),
    (lambda f: f.assign(is_anomaly="false"), "Boolean labels"),
    (lambda f: f.assign(anomaly_type="mystery"), "unsupported categories"),
    (lambda f: f.assign(anomaly_type="cpu_overload"), "contradictory"),
    (lambda f: f.iloc[:0], "must not be empty"),
])
def test_validator_rejects_invalid_dataset_without_mutation(mutation, message):
    frame = generate_dataset(1000)
    invalid = mutation(frame.copy(deep=True))
    before = invalid.copy(deep=True)
    with pytest.raises(ValueError, match=message):
        validate_dataset(invalid)
    pd.testing.assert_frame_equal(invalid, before)


def test_validator_rejects_duplicates_order_timezone_and_frequency():
    frame = generate_dataset(1000)
    duplicate = frame.copy()
    duplicate.loc[1, "timestamp"] = duplicate.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="duplicate timestamps"):
        validate_dataset(duplicate)
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="chronological order"):
        validate_dataset(reversed_frame)
    reordered = frame[list(reversed(frame.columns))]
    with pytest.raises(ValueError, match="canonical schema order"):
        validate_dataset(reordered)
    aware = frame.copy()
    aware["timestamp"] = aware.timestamp.dt.tz_localize("UTC")
    assert validate_dataset(aware, expected_frequency="min") is None
    with pytest.raises(ValueError, match="expected frequency"):
        validate_dataset(frame, expected_frequency="h")


def test_validator_rejects_mixed_timezone_modes_and_public_custom_schema_argument():
    frame = generate_dataset(1000)
    mixed = frame.copy()
    mixed["timestamp"] = mixed.timestamp.astype(object)
    mixed.loc[0, "timestamp"] = pd.Timestamp(mixed.loc[0, "timestamp"], tz="UTC")
    with pytest.raises(ValueError, match="cannot be mixed"):
        validate_dataset(mixed)
    with pytest.raises(TypeError, match="DataFrame"):
        validate_dataset([])
    with pytest.raises(TypeError, match="unexpected keyword argument 'schema'"):
        validate_dataset(frame, schema=CANONICAL_COLUMNS)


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
    assert validate_dataset(loaded) is None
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
