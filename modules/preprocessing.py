"""
modules/preprocessing.py
Data generation, cleaning, feature engineering, and scaling.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from config import (
    DATA_PATH, SCALER_PATH, N_SAMPLES, RANDOM_SEED, SEQ_LEN, TEST_SPLIT,
    SYNTHETIC_ANOMALY_RATE, DEVICE_TYPE_FEATURES
)


# ── Synthetic dataset ──────────────────────────────────────────────────────

def generate_dataset(
    n: int = N_SAMPLES,
    seed: int = RANDOM_SEED,
    anomaly_rate: float = SYNTHETIC_ANOMALY_RATE,
) -> pd.DataFrame:
    """Generate a synthetic per-service telemetry stream with type-conditioned load.

    This is a controlled simulator, not a trace of real hospital traffic.
    Service classes have distinct nominal load ranges; emergency ambulance
    samples occasionally enter a high-load state.
    """
    if not 0.0 <= anomaly_rate < 1.0:
        raise ValueError("anomaly_rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    device_types = rng.choice(
        ["Remote Surgery", "ICU Monitoring", "Wearable Devices", "Emergency Ambulance"],
        size=n, p=[0.15, 0.35, 0.35, 0.15]
    )
    base_by_type = {
        "Remote Surgery": 100.0,
        "ICU Monitoring": 30.0,
        "Wearable Devices": 5.0,
        "Emergency Ambulance": 7.0,
    }
    amplitude_by_type = {
        "Remote Surgery": 18.0,
        "ICU Monitoring": 7.0,
        "Wearable Devices": 1.5,
        "Emergency Ambulance": 3.0,
    }
    base = np.array([base_by_type[d] for d in device_types])
    amplitude = np.array([amplitude_by_type[d] for d in device_types])
    diurnal = np.sin(2 * np.pi * t / 144)
    weekly = np.sin(2 * np.pi * t / (144 * 7))
    trend = 0.001 * t
    traffic = base + amplitude * diurnal + 0.15 * base * weekly + trend
    traffic += rng.normal(0, np.maximum(0.5, 0.08 * base), n)

    # Ambulance emergency state is a service-specific burst, not a generic
    # independent device label. Other classes retain their nominal profiles.
    ambulance_idx = np.flatnonzero(device_types == "Emergency Ambulance")
    emergency_idx = ambulance_idx[rng.random(len(ambulance_idx)) < 0.10]
    traffic[emergency_idx] = rng.uniform(40.0, 80.0, len(emergency_idx))

    anomaly_idx = rng.choice(n, size=int(anomaly_rate * n), replace=False)
    traffic[anomaly_idx] += rng.uniform(40.0, 80.0, len(anomaly_idx))
    traffic = np.clip(traffic, 0.1, 200.0)

    latency_base = {
        "Remote Surgery": 0.8,
        "ICU Monitoring": 3.0,
        "Wearable Devices": 18.0,
        "Emergency Ambulance": 2.5,
    }
    latency = np.array([latency_base[d] for d in device_types])
    latency = latency + 0.025 * traffic + rng.normal(0, 0.25, n)
    bandwidth = traffic * rng.uniform(0.75, 0.95, n) + rng.normal(0, 1.5, n)
    packet_loss = np.clip(0.0005 * traffic + rng.normal(0, 0.01, n), 0, 1)
    packet_loss[anomaly_idx] = np.clip(
        packet_loss[anomaly_idx] + rng.uniform(0.05, 0.25, len(anomaly_idx)), 0, 1
    )
    reliability = np.clip(100 - packet_loss * 10, 90, 100)
    jitter = 0.1 * latency + rng.normal(0, 0.1, n)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="10min"),
        "traffic_mbps": traffic,
        "latency_ms": latency,
        "bandwidth_mbps": bandwidth,
        "packet_loss": packet_loss,
        "reliability": reliability,
        "jitter_ms": jitter,
        "device_type": device_types,
        "anomaly_label": 0,
    })
    df.loc[anomaly_idx, "anomaly_label"] = 1
    return df


# ── Cleaning ───────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, and type casting."""
    df = df.drop_duplicates()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.reset_index(drop=True)


# ── Feature engineering ────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal and rolling features."""
    df = df.copy()
    for device_type, feature_name in DEVICE_TYPE_FEATURES.items():
        df[feature_name] = (df["device_type"] == device_type).astype(float)
    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_peak"]     = ((df["hour"] >= 8) & (df["hour"] <= 20)).astype(int)

    for w in [6, 12, 24]:
        df[f"traffic_roll_mean_{w}"] = (
            df["traffic_mbps"].rolling(w, min_periods=1).mean()
        )
        df[f"traffic_roll_std_{w}"] = (
            df["traffic_mbps"].rolling(w, min_periods=1).std().fillna(0)
        )

    df["traffic_diff1"] = df["traffic_mbps"].diff().fillna(0)
    df["traffic_diff2"] = df["traffic_diff1"].diff().fillna(0)
    return df


# ── Scaling ────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "traffic_mbps", "latency_ms", "bandwidth_mbps",
    "packet_loss", "reliability", "jitter_ms",
    "device_remote_surgery", "device_icu_monitoring",
    "device_wearable", "device_ambulance",
    "hour", "day_of_week", "is_peak",
    "traffic_roll_mean_6", "traffic_roll_std_6",
    "traffic_roll_mean_12", "traffic_roll_std_12",
    "traffic_roll_mean_24", "traffic_roll_std_24",
    "traffic_diff1", "traffic_diff2",
]


def scale_features(df: pd.DataFrame, fit: bool = True):
    """Scale features; fit=True trains a new scaler, False loads saved."""
    if fit:
        scaler = MinMaxScaler()
        df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        df[FEATURE_COLS] = scaler.transform(df[FEATURE_COLS])
    return df, scaler


# ── Sequence builder ───────────────────────────────────────────────────────

def build_sequences(series: np.ndarray, seq_len: int = SEQ_LEN):
    """Convert 1-D array to (X, y) supervised sequences."""
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i: i + seq_len])
        y.append(series[i + seq_len])
    return np.array(X)[..., np.newaxis], np.array(y)


# ── Train/test split ───────────────────────────────────────────────────────

def train_test_split_ts(X: np.ndarray, y: np.ndarray, test_ratio: float = TEST_SPLIT):
    """Chronological split (no shuffle)."""
    split = int(len(X) * (1 - test_ratio))
    return X[:split], X[split:], y[:split], y[split:]


# ── Pipeline ───────────────────────────────────────────────────────────────

def run_pipeline(save: bool = True):
    """End-to-end preprocessing pipeline."""
    df = generate_dataset()
    df = clean_data(df)
    df = engineer_features(df)

    # Fit preprocessing only on the chronological training partition. Fitting
    # MinMaxScaler on the complete series leaks future extrema into training.
    train_end = int(len(df) * (1 - TEST_SPLIT))
    scaler = MinMaxScaler()
    scaler.fit(df.iloc[:train_end][FEATURE_COLS])
    df[FEATURE_COLS] = scaler.transform(df[FEATURE_COLS])
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    if save:
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    traffic = df["traffic_mbps"].values
    X, y    = build_sequences(traffic)
    X_tr, X_te, y_tr, y_te = train_test_split_ts(X, y)
    return df, scaler, X_tr, X_te, y_tr, y_te
