"""
modules/policy_engine.py
Deterministic policy decisions for routine and emergency cases.

The LLM is considered only for non-emergency cases where the fused escalation
score exceeds the configured threshold while the network is congested.
Anomaly isolation itself is deterministic and does not automatically invoke LLM.
"""

import time
from config import (
    QOS_PROFILES, LLM_ESC_THRESHOLD, ANOMALY_SCORE_THRESHOLD,
    ISOLATE_RECOVER_SEC, NETWORK_CAPACITY_MBPS,
)

LLM_THRESHOLD = LLM_ESC_THRESHOLD
ANOMALY_THRESH = ANOMALY_SCORE_THRESHOLD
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
) -> dict:
    profile = QOS_PROFILES.get(device_type, QOS_PROFILES["ICU Monitoring"])
    utilization = total_usage / max(network_capacity, 1e-8)

    allocation = {
        "allocated_bandwidth": profile["bandwidth_mbps"],
        "allocated_latency": profile["latency_ms"],
        "priority": profile["priority"],
    }

    # Highest-priority deterministic path: never call an external LLM.
    if emergency:
        emergency_allocation = {
            "allocated_bandwidth": profile["bandwidth_mbps"],
            "allocated_latency": profile["latency_ms"],
            "priority": "Critical",
        }
        return {
            "action": "EMERGENCY_FAST_PATH",
            "severity": "CRITICAL",
            "reason": "Emergency traffic handled locally without external LLM dependency",
            "invoke_llm": False,
            "allocation": emergency_allocation,
            "decision_path": "emergency_fast_path",
        }

    action = "NO_ACTION"
    severity = "LOW"
    reason = "Normal operation"
    invoke_llm = False

    # Auto-recovery: restore the device after the anomaly has cleared.
    if device_id in _isolated and anomaly_score < ANOMALY_THRESH:
        elapsed = time.time() - _isolated[device_id]
        if elapsed > ISOLATE_RECOVER_SEC:
            del _isolated[device_id]
            return {
                "action": "RECOVER_DEVICE",
                "severity": "LOW",
                "reason": f"{device_id} anomaly cleared — restoring normal allocation",
                "invoke_llm": False,
                "allocation": allocation,
                "decision_path": "local_policy",
            }

    # Rule 1: Emergency ambulance burst, even if not explicitly flagged.
    if device_type == "Emergency Ambulance" and bandwidth > 20:
        action = "RESERVE_CAPACITY"
        severity = "CRITICAL"
        reason = "Ambulance traffic burst — reserving deterministic priority capacity"
        allocation = {
            "allocated_bandwidth": profile["bandwidth_mbps"],
            "allocated_latency": profile["latency_ms"],
            "priority": "Critical",
        }

    # Rule 2: Surgery traffic rising.
    elif device_type == "Remote Surgery" and predicted_bw > bandwidth * 1.15:
        action = "RESERVE_CAPACITY"
        severity = "HIGH"
        reason = f"Surgery traffic rising to {predicted_bw:.1f} Mbps — pre-allocating"
        allocation = {
            "allocated_bandwidth": min(predicted_bw * 1.2, profile["bandwidth_mbps"]),
            "allocated_latency": profile["latency_ms"],
            "priority": "Critical",
        }

    # Rule 3: ICU latency spike.
    elif device_type == "ICU Monitoring" and latency > profile["latency_ms"]:
        action = "INCREASE_PRIORITY"
        severity = "HIGH"
        reason = f"ICU latency {latency:.1f} ms exceeds profile target"
        allocation = {
            "allocated_bandwidth": profile["bandwidth_mbps"],
            "allocated_latency": profile["latency_ms"],
            "priority": "High",
        }

    # Rule 4: Congestion-aware wearable throttling.
    elif congested and device_type == "Wearable Devices":
        action = "THROTTLE"
        severity = "MEDIUM"
        reason = f"Network at {utilization * 100:.0f}% — throttling wearables"
        allocation = {
            "allocated_bandwidth": min(bandwidth * 0.3, 3.0),
            "allocated_latency": profile["latency_ms"] * 2,
            "priority": "Low",
        }

    # Rule 5: Anomaly containment is local and deterministic.
    elif anomaly_score > ANOMALY_THRESH:
        _isolated[device_id] = time.time()
        action = "ISOLATE_DEVICE"
        severity = "CRITICAL"
        reason = f"Anomaly score {anomaly_score:.3f} on {device_id} — isolating"
        allocation = {
            "allocated_bandwidth": max(profile["bandwidth_mbps"] * 0.2, 1.0),
            "allocated_latency": profile["latency_ms"] * 2,
            "priority": "Low",
        }

    # LLM escalation is selective: high fused risk AND congestion.
    if esc_score > LLM_THRESHOLD and congested and priority >= 2:
        invoke_llm = True
        action = "LLM_ESCALATION"
        severity = "HIGH"
        reason = (
            f"Fused escalation score {esc_score:.3f} exceeds "
            f"{LLM_THRESHOLD:.2f} under network congestion "
            f"({utilization * 100:.0f}% utilisation)"
        )

    return {
        "action": action,
        "severity": severity,
        "reason": reason,
        "invoke_llm": invoke_llm,
        "allocation": allocation,
        "decision_path": "selective_llm" if invoke_llm else "local_policy",
    }
