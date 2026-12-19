"""
modules/confidence.py
Confidence score and multi-factor Adaptive Escalation Score.

Escalation Score: S = w_e*E_t + w_a*A_t + w_q*Q_t
Confidence:       C = exp(-lambda * E_t)
"""

import numpy as np
from config import (
    LAMBDA_DECAY, W_ERROR, W_ANOMALY, W_QOS,
    PREDICTION_ERROR_SCALE_MBPS,
)


def normalise_error(
    actual: float,
    predicted: float,
    max_val: float = PREDICTION_ERROR_SCALE_MBPS,
) -> float:
    """Scale absolute Mbps prediction error into [0, 1]."""
    if max_val <= 0:
        raise ValueError("max_val must be positive")
    return float(np.clip(abs(actual - predicted) / max_val, 0.0, 1.0))


def confidence_score(norm_error: float, lam: float = LAMBDA_DECAY) -> float:
    """C = exp(-lambda * E_t): high confidence for small prediction error."""
    return float(np.exp(-lam * np.clip(norm_error, 0.0, 1.0)))


def escalation_score(
    norm_error: float,
    anomaly_score: float,
    qos_risk: float,
    w_e: float = W_ERROR,
    w_a: float = W_ANOMALY,
    w_q: float = W_QOS,
) -> float:
    """Weighted escalation score for inputs normalised to [0, 1]."""
    weights = np.asarray([w_e, w_a, w_q], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("Escalation weights must be non-negative and sum to 1")
    values = np.clip([norm_error, anomaly_score, qos_risk], 0.0, 1.0)
    return float(np.dot(weights, values))


def should_invoke_llm(score: float, threshold: float) -> bool:
    """Trigger LLM when the fused score exceeds the configured threshold."""
    return score > threshold
