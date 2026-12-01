"""Reproducible synthetic traffic patterns for virtual healthcare devices."""
import numpy as np
from config import (
    TRAFFIC_ANOMALY_PROBABILITY, TRAFFIC_ANOMALY_SPIKE_RANGE,
    TRAFFIC_PACKET_LOSS_RANGE, TRAFFIC_LATENCY_SPIKE_RANGE,
    TRAFFIC_ICU_BANDWIDTH_RANGE, TRAFFIC_ICU_LATENCY_RANGE,
    TRAFFIC_SURGERY_BANDWIDTH_RANGE, TRAFFIC_SURGERY_LATENCY_RANGE,
    TRAFFIC_AMBULANCE_EMERGENCY_PROBABILITY,
    TRAFFIC_AMBULANCE_EMERGENCY_BANDWIDTH_RANGE,
    TRAFFIC_AMBULANCE_IDLE_BANDWIDTH_RANGE, TRAFFIC_AMBULANCE_LATENCY_RANGE,
    TRAFFIC_WEARABLE_BANDWIDTH_RANGE, TRAFFIC_WEARABLE_LATENCY_RANGE,
    SIGNAL_ICU_RANGE, SIGNAL_SURGERY_RANGE, SIGNAL_AMBULANCE_RANGE,
    SIGNAL_WEARABLE_RANGE, PACKET_LOSS_ICU_MAX, PACKET_LOSS_SURGERY_MAX,
    PACKET_LOSS_AMBULANCE_MAX, PACKET_LOSS_WEARABLE_MAX,
)
def _maybe_anomaly(metrics, rng):
    if rng.random() < TRAFFIC_ANOMALY_PROBABILITY:
        kind = rng.choice(["spike", "packet_loss", "latency", "disconnect"])
        if kind == "spike": metrics["bandwidth"] *= rng.uniform(*TRAFFIC_ANOMALY_SPIKE_RANGE)
        elif kind == "packet_loss": metrics["packet_loss"] = rng.uniform(*TRAFFIC_PACKET_LOSS_RANGE)
        elif kind == "latency": metrics["latency"] *= rng.uniform(*TRAFFIC_LATENCY_SPIKE_RANGE)
        else:
            metrics["status"] = "DISCONNECTED"
            metrics["bandwidth"] = 0.0
    return metrics
def icu_pattern(rng):
    return _maybe_anomaly({"bandwidth":rng.uniform(*TRAFFIC_ICU_BANDWIDTH_RANGE),"latency":rng.uniform(*TRAFFIC_ICU_LATENCY_RANGE),"packet_loss":rng.uniform(0,PACKET_LOSS_ICU_MAX),"signal_strength":int(rng.integers(SIGNAL_ICU_RANGE[0], SIGNAL_ICU_RANGE[1] + 1)),"status":"ACTIVE"},rng)
def surgery_pattern(rng):
    return _maybe_anomaly({"bandwidth":rng.uniform(*TRAFFIC_SURGERY_BANDWIDTH_RANGE),"latency":rng.uniform(*TRAFFIC_SURGERY_LATENCY_RANGE),"packet_loss":rng.uniform(0,PACKET_LOSS_SURGERY_MAX),"signal_strength":int(rng.integers(SIGNAL_SURGERY_RANGE[0], SIGNAL_SURGERY_RANGE[1] + 1)),"status":"ACTIVE"},rng)
def ambulance_pattern(rng):
    emergency=rng.random()<TRAFFIC_AMBULANCE_EMERGENCY_PROBABILITY
    band=TRAFFIC_AMBULANCE_EMERGENCY_BANDWIDTH_RANGE if emergency else TRAFFIC_AMBULANCE_IDLE_BANDWIDTH_RANGE
    return _maybe_anomaly({"bandwidth":rng.uniform(*band),"latency":rng.uniform(*TRAFFIC_AMBULANCE_LATENCY_RANGE),"packet_loss":rng.uniform(0,PACKET_LOSS_AMBULANCE_MAX),"signal_strength":int(rng.integers(SIGNAL_AMBULANCE_RANGE[0], SIGNAL_AMBULANCE_RANGE[1] + 1)),"status":"EMERGENCY" if emergency else "IDLE"},rng)
def wearable_pattern(rng):
    return _maybe_anomaly({"bandwidth":rng.uniform(*TRAFFIC_WEARABLE_BANDWIDTH_RANGE),"latency":rng.uniform(*TRAFFIC_WEARABLE_LATENCY_RANGE),"packet_loss":rng.uniform(0,PACKET_LOSS_WEARABLE_MAX),"signal_strength":int(rng.integers(SIGNAL_WEARABLE_RANGE[0], SIGNAL_WEARABLE_RANGE[1] + 1)),"status":"ACTIVE"},rng)
PATTERN_MAP={"Remote Surgery":surgery_pattern,"ICU Monitoring":icu_pattern,"Wearable Devices":wearable_pattern,"Emergency Ambulance":ambulance_pattern}
