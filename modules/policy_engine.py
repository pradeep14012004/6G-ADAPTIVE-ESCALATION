"""
Paper-aligned policy engine for adaptive healthcare network slicing.

The LLM trigger follows Algorithm 1 in the paper:
    invoke LLM iff escalation_score > tau OR emergency_mode is active.
Routine service-specific safeguards remain deterministic local rules.
"""
import time
from config import (
    QOS_PROFILES, DEFAULT_THRESHOLD, ANOMALY_SCORE_THRESHOLD,
    ISOLATE_RECOVER_SEC, NETWORK_CAPACITY_MBPS,
)

_isolated: dict[str, float] = {}


def evaluate(
    device_id: str,
    device_type: str,
    priority: int,
    bandwidth: float,
    latency: float,
    predicted_bw: float,
    anomaly_score: float,
    esc_score: float,
    congested: bool,
    total_usage: float,
    network_capacity: float = NETWORK_CAPACITY_MBPS,
    emergency: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    profile = QOS_PROFILES.get(device_type, QOS_PROFILES["ICU Monitoring"])
    utilization = float(total_usage) / max(float(network_capacity), 1e-8)

    action, severity, reason = "NO_ACTION", "LOW", "Normal operation"
    allocation = {
        "allocated_bandwidth": float(profile["bandwidth_mbps"]),
        "allocated_latency": float(profile["latency_ms"]),
        "priority": profile["priority"],
    }

    # Recover an isolated device after its calibrated anomaly score clears.
    if device_id in _isolated and anomaly_score < ANOMALY_SCORE_THRESHOLD:
        if time.time() - _isolated[device_id] > ISOLATE_RECOVER_SEC:
            del _isolated[device_id]
            action = "RECOVER_DEVICE"
            reason = f"{device_id} anomaly cleared; restoring profile allocation"
            return {"action": action, "severity": "LOW", "reason": reason,
                    "invoke_llm": False, "allocation": allocation}

    # Deterministic local safeguards remain active on the normal path.
    if device_type == "Emergency Ambulance" and (emergency or bandwidth > 20):
        action, severity = "RESERVE_CAPACITY", "CRITICAL"
        reason = "Ambulance emergency; reserve URLLC capacity"
        allocation = {"allocated_bandwidth": 100.0, "allocated_latency": 2.0,
                      "priority": "Critical"}
    elif device_type == "Remote Surgery" and predicted_bw > bandwidth * 1.15:
        action, severity = "RESERVE_CAPACITY", "HIGH"
        reason = f"Surgery demand forecast rising to {predicted_bw:.1f} Mbps"
        allocation = {"allocated_bandwidth": min(max(1.2 * predicted_bw, 0.5 * profile["bandwidth_mbps"]),
                                                   2.0 * profile["bandwidth_mbps"]),
                      "allocated_latency": profile["latency_ms"], "priority": "Critical"}
    elif device_type == "ICU Monitoring" and latency > profile["latency_ms"]:
        action, severity = "INCREASE_PRIORITY", "HIGH"
        reason = f"ICU latency {latency:.2f} ms exceeds {profile['latency_ms']} ms QoS target"
        allocation = {"allocated_bandwidth": profile["bandwidth_mbps"],
                      "allocated_latency": profile["latency_ms"], "priority": "High"}
    elif congested and device_type == "Wearable Devices":
        action, severity = "THROTTLE", "MEDIUM"
        reason = f"Network utilisation {utilization:.1%}; throttle lower-priority wearable traffic"
        allocation = {"allocated_bandwidth": min(bandwidth * 0.3, 3.0),
                      "allocated_latency": profile["latency_ms"], "priority": "Low"}

    # Isolation is a local safety action; it is not an extra LLM trigger.
    if anomaly_score > ANOMALY_SCORE_THRESHOLD:
        _isolated[device_id] = time.time()
        if action == "NO_ACTION":
            action, severity = "ISOLATE_DEVICE", "CRITICAL"
            reason = f"Calibrated anomaly score {anomaly_score:.3f}; isolate device locally"
            allocation = {
                "allocated_bandwidth": max(profile["bandwidth_mbps"] * 0.2, 1.0),
                "allocated_latency": profile["latency_ms"] * 2,
                "priority": "Low",
            }

    # Paper's independent decision gate: score threshold OR emergency flag.
    invoke_llm = bool(esc_score > threshold or emergency)
    if invoke_llm:
        action, severity = "LLM_ESCALATION", "CRITICAL"
        trigger = "emergency flag" if emergency else f"score {esc_score:.3f} > tau {threshold:.3f}"
        reason = f"Selective LLM escalation triggered by {trigger}"

    return {
        "action": action,
        "severity": severity,
        "reason": reason,
        "invoke_llm": invoke_llm,
        "allocation": allocation,
        "escalation_score": float(esc_score),
        "threshold": float(threshold),
        "emergency": bool(emergency),
    }
