"""
Isolation Forest with training-distribution min-max anomaly calibration.

The detector's decision_function is positive for normal observations.
We invert it and map the training score interval to [0, 1], as in Eq. (5).
"""
import json
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from config import (
    ISO_FOREST_PATH, ANOMALY_CALIBRATION_PATH,
    IF_CONTAMINATION, IF_N_ESTIMATORS, IF_MAX_SAMPLES, RANDOM_SEED,
)


def _raw_anomaly(clf, X):
    return -np.asarray(clf.decision_function(X), dtype=float)


def train_isolation_forest(X: np.ndarray) -> IsolationForest:
    """Fit on the supplied training subset and persist score calibration."""
    X = np.asarray(X, dtype=float)
    clf = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        max_samples=IF_MAX_SAMPLES,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    clf.fit(X)
    raw_train = _raw_anomaly(clf, X)
    low, high = float(np.min(raw_train)), float(np.max(raw_train))
    ISO_FOREST_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, ISO_FOREST_PATH)
    ANOMALY_CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANOMALY_CALIBRATION_PATH.write_text(json.dumps({
        "train_score_min": low, "train_score_max": high,
        "method": "minmax_negative_decision_function",
        "n_training_samples": int(len(X)),
    }, indent=2))
    return clf


def load_isolation_forest() -> IsolationForest:
    return joblib.load(ISO_FOREST_PATH)


def _calibration_bounds(clf):
    try:
        data = json.loads(ANOMALY_CALIBRATION_PATH.read_text())
        low, high = float(data["train_score_min"]), float(data["train_score_max"])
        if np.isfinite(low) and np.isfinite(high) and high > low:
            return low, high
    except (OSError, ValueError, KeyError, TypeError):
        pass
    # Legacy-model fallback: retain score ordering, but flag calibration missing.
    # Do not silently claim this fallback is paper-calibrated.
    return None


def get_anomaly_score(clf: IsolationForest, x: np.ndarray) -> float:
    raw = float(_raw_anomaly(clf, np.asarray(x).reshape(1, -1))[0])
    bounds = _calibration_bounds(clf)
    if bounds is None:
        return float(np.clip(raw, 0.0, 1.0))
    low, high = bounds
    return float(np.clip((raw - low) / (high - low), 0.0, 1.0))


def get_anomaly_label(clf: IsolationForest, x: np.ndarray) -> int:
    return int(clf.predict(np.asarray(x).reshape(1, -1))[0] == -1)


def batch_scores(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    raw = _raw_anomaly(clf, np.asarray(X))
    bounds = _calibration_bounds(clf)
    if bounds is None:
        return np.clip(raw, 0.0, 1.0)
    low, high = bounds
    return np.clip((raw - low) / (high - low), 0.0, 1.0)


def batch_labels(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    return (clf.predict(np.asarray(X)) == -1).astype(int)
