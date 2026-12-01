"""
modules/policy_engine.py
Rule-based decisions for routine cases.
LLM reserved for esc > 0.9 AND congestion conflict.
"""
import numpy as np
from config import (
    QOS_PROFILES, POLICY_LLM_THRESHOLD, POLICY_ANOMALY_THRESHOLD,
    ISOLATION_RECOVERY_SECONDS, NETWORK_CAPACITY_MBPS,
    AMBULANCE_BURST_THRESHOLD_MBPS, SURGERY_GROWTH_FACTOR,
    SURGERY_RESERVATION_FACTOR, SURGERY_MAX_BANDWIDTH_MBPS,
    ICU_LATENCY_THRESHOLD_MS, WEARABLE_THROTTLE_FACTOR,
    WEARABLE_MAX_BANDWIDTH_MBPS, ISOLATION_BANDWIDTH_FACTOR,
    POLICY_ISOLATION_MIN_BANDWIDTH_MBPS, ISOLATION_LATENCY_FACTOR,
    POLICY_AMBULANCE_ALLOCATION_MBPS, POLICY_AMBULANCE_LATENCY_MS,
    POLICY_SURGERY_LATENCY_MS, POLICY_ICU_ALLOCATION_MBPS,
    POLICY_ICU_ALLOCATION_LATENCY_MS, POLICY_WEARABLE_LATENCY_MS,
)

LLM_THRESHOLD = POLICY_LLM_THRESHOLD
ANOMALY_THRESH = POLICY_ANOMALY_THRESHOLD

# Track which devices are currently isolated so we can auto-recover
_isolated: dict[str, float] = {}   # device_id → timestamp of isolation
ISOLATE_RECOVER_SEC = ISOLATION_RECOVERY_SECONDS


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
) -> dict:
    import time
    profile     = QOS_PROFILES.get(device_type, QOS_PROFILES["ICU Monitoring"])
    utilization = total_usage / max(float(network_capacity), 1e-9)

    action     = "NO_ACTION"
    severity   = "LOW"
    reason     = "Normal operation"
    invoke_llm = False
    allocation = {
        "allocated_bandwidth": profile["bandwidth_mbps"],
        "allocated_latency":   profile["latency_ms"],
        "priority":            profile["priority"],
    }

    # ── Auto-recovery: device was isolated, anomaly cleared ───────────────
    if device_id in _isolated and anomaly_score < ANOMALY_THRESH:
        elapsed = time.time() - _isolated[device_id]
        if elapsed > ISOLATE_RECOVER_SEC:
            del _isolated[device_id]
            action   = "RECOVER_DEVICE"
            severity = "LOW"
            reason   = f"{device_id} anomaly cleared — restoring normal allocation"
            allocation = {
                "allocated_bandwidth": profile["bandwidth_mbps"],
                "allocated_latency":   profile["latency_ms"],
                "priority":            profile["priority"],
            }
            return {"action": action, "severity": severity, "reason": reason,
                    "invoke_llm": False, "allocation": allocation}

    # Anomaly isolation has precedence over all lower-priority allocation rules.
    if anomaly_score > ANOMALY_THRESH:
        _isolated[device_id] = time.time()
        action, severity = "ISOLATE_DEVICE", "CRITICAL"
        reason = f"Anomaly score {anomaly_score:.3f} on {device_id} — isolating"
        invoke_llm = True
        allocation = {"allocated_bandwidth": max(profile["bandwidth_mbps"] * ISOLATION_BANDWIDTH_FACTOR, POLICY_ISOLATION_MIN_BANDWIDTH_MBPS),
                      "allocated_latency": profile["latency_ms"] * ISOLATION_LATENCY_FACTOR,
                      "priority": "Low"}
    # ── Rule 1: Emergency device ───────────────────────────────────────────
    elif device_type == "Emergency Ambulance" and bandwidth > AMBULANCE_BURST_THRESHOLD_MBPS:
        action     = "RESERVE_CAPACITY"
        severity   = "CRITICAL"
        reason     = "Ambulance emergency burst — reserving URLLC capacity"
        allocation = {"allocated_bandwidth": POLICY_AMBULANCE_ALLOCATION_MBPS,
                      "allocated_latency": POLICY_AMBULANCE_LATENCY_MS, "priority": "Critical"}

    # ── Rule 2: Surgery traffic rising ────────────────────────────────────
    elif device_type == "Remote Surgery" and predicted_bw > bandwidth * SURGERY_GROWTH_FACTOR:
        action     = "RESERVE_CAPACITY"
        severity   = "HIGH"
        reason     = f"Surgery traffic rising to {predicted_bw:.1f} Mbps — pre-allocating"
        allocation = {"allocated_bandwidth": min(predicted_bw * SURGERY_RESERVATION_FACTOR, SURGERY_MAX_BANDWIDTH_MBPS),
                      "allocated_latency": POLICY_SURGERY_LATENCY_MS, "priority": "Critical"}

    # ── Rule 3: ICU latency spike ─────────────────────────────────────────
    elif device_type == "ICU Monitoring" and latency > ICU_LATENCY_THRESHOLD_MS:
        action     = "INCREASE_PRIORITY"
        severity   = "HIGH"
        reason     = f"ICU latency {latency:.1f}ms exceeds configured ICU latency threshold"
        allocation = {"allocated_bandwidth": POLICY_ICU_ALLOCATION_MBPS,
                      "allocated_latency": POLICY_ICU_ALLOCATION_LATENCY_MS, "priority": "High"}

    # ── Rule 4: Network congested — throttle wearables ────────────────────
    elif congested and device_type == "Wearable Devices":
        action     = "THROTTLE"
        severity   = "MEDIUM"
        reason     = f"Network at {utilization*100:.0f}% — throttling wearables"
        allocation = {"allocated_bandwidth": min(bandwidth * WEARABLE_THROTTLE_FACTOR, WEARABLE_MAX_BANDWIDTH_MBPS),
                      "allocated_latency": POLICY_WEARABLE_LATENCY_MS, "priority": "Low"}

    # ── Rule 6: Escalate to LLM — high esc + congestion ──────────────────
    if action != "ISOLATE_DEVICE" and esc_score > LLM_THRESHOLD and congested and priority >= 6:
        invoke_llm = True
        action     = "LLM_ESCALATION"
        severity   = "CRITICAL"
        reason     = (f"esc={esc_score:.3f} > {LLM_THRESHOLD} with congestion "
                      f"({utilization*100:.0f}%) — escalating to LLM")

    return {
        "action":     action,
        "severity":   severity,
        "reason":     reason,
        "invoke_llm": invoke_llm,
        "allocation": allocation,
    }
