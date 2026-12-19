"""Tests for synthetic-data assumptions and preprocessing safeguards."""
import numpy as np
import pytest

from modules.preprocessing import generate_dataset, clean_data, engineer_features, FEATURE_COLS


def test_generator_anomaly_rate_is_configurable():
    df = generate_dataset(n=2000, seed=7, anomaly_rate=0.08)
    assert df["anomaly_label"].mean() == pytest.approx(0.08, abs=1 / 2000)


def test_device_type_is_associated_with_traffic_profile():
    df = generate_dataset(n=8000, seed=12, anomaly_rate=0.0)
    means = df.groupby("device_type")["traffic_mbps"].mean()
    assert means["Remote Surgery"] > means["ICU Monitoring"]
    assert means["ICU Monitoring"] > means["Wearable Devices"]


def test_engineered_features_include_device_context_and_are_numeric():
    df = engineer_features(clean_data(generate_dataset(n=100, seed=3)))
    assert {
        "device_remote_surgery", "device_icu_monitoring",
        "device_wearable", "device_ambulance",
    }.issubset(FEATURE_COLS)
    assert df[FEATURE_COLS].shape[1] == len(FEATURE_COLS)
    assert np.isfinite(df[FEATURE_COLS].to_numpy()).all()
