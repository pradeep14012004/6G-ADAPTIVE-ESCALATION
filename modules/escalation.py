"""
modules/escalation.py
Adaptive escalation engine for the offline/synchronous evaluation pipeline.

Emergency requests use a deterministic local fast path. The LLM is reserved
for non-emergency cases whose fused risk score exceeds the configured threshold.
"""

from modules.confidence import (
    normalise_error, confidence_score, escalation_score, should_invoke_llm,
)
from modules.intent import compute_qos_risk, get_qos_profile
from modules.qos import compute_qos, default_slice
from modules.llm import invoke_llm
from config import DEFAULT_THRESHOLD, PREDICTION_ERROR_SCALE_MBPS


def run_escalation(
    actual_traffic: float,
    predicted_traffic: float,
    anomaly_score: float,
    latency_ms: float,
    bandwidth_mbps: float,
    reliability: float,
    device_type: str,
    threshold: float = DEFAULT_THRESHOLD,
    emergency: bool = False,
) -> dict:
    """Run one decision step and return intermediate metrics and allocation."""
    norm_err = normalise_error(
        actual_traffic, predicted_traffic,
        max_val=PREDICTION_ERROR_SCALE_MBPS,
    )
    confidence = confidence_score(norm_err)
    qos_risk = compute_qos_risk(
        device_type, latency_ms, bandwidth_mbps, reliability
    )
    esc_score = escalation_score(norm_err, anomaly_score, qos_risk)
    qos_score = compute_qos(
        bandwidth_mbps, reliability, latency_ms, device_type
    )

    # Emergency handling must not wait for or depend on an external LLM.
    invoke = False if emergency else should_invoke_llm(esc_score, threshold)

    if emergency:
        profile = get_qos_profile(device_type)
        slice_rec = {
            "slice": "Emergency-URLLC",
            "bandwidth": profile["bandwidth_mbps"],
            "latency": profile["latency_ms"],
            "priority": "Critical",
            "reason": "Deterministic emergency fast path; external LLM bypassed.",
        }
        decision_path = "emergency_fast_path"
    elif invoke:
        context = {
            "device_type": device_type,
            "traffic_mbps": actual_traffic,
            "predicted_mbps": predicted_traffic,
            "pred_error": norm_err,
            "confidence": confidence,
            "anomaly_score": anomaly_score,
            "escalation_score": esc_score,
            "latency_ms": latency_ms,
            "bandwidth_mbps": bandwidth_mbps,
            "reliability": reliability,
            "current_slice": device_type,
            "qos_score": qos_score,
            "emergency": False,
        }
        slice_rec = invoke_llm(context)
        decision_path = "selective_llm"
    else:
        slice_rec = default_slice(device_type)
        decision_path = "local_policy"

    return {
        "actual_traffic": actual_traffic,
        "predicted_traffic": predicted_traffic,
        "norm_error": norm_err,
        "confidence": confidence,
        "anomaly_score": anomaly_score,
        "qos_risk": qos_risk,
        "escalation_score": esc_score,
        "qos_score": qos_score,
        "llm_invoked": invoke,
        "decision_path": decision_path,
        "slice": slice_rec,
        "threshold": threshold,
        "emergency": emergency,
    }
