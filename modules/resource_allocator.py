"""
modules/resource_allocator.py
Dynamic resource allocation based on predicted traffic and slice recommendation.
"""

import numpy as np
from config import (ALPHA_RESOURCE, QOS_PROFILES, RESOURCE_MIN_PROFILE_FACTOR,
    RESOURCE_MAX_PROFILE_FACTOR, RESOURCE_MIN_LATENCY_FACTOR,
    RESOURCE_MAX_LATENCY_FACTOR, NETWORK_CAPACITY_MBPS, ALLOWED_PRIORITIES,
    DEVICE_SLICE_MAP, SLICE_CAPACITIES_MBPS)


def allocate_resources(
    predicted_traffic: float,
    slice_rec: dict,
    llm_invoked: bool,
    device_type: str,
) -> dict:
    """
    R = alpha * predicted_traffic  (baseline)
    If LLM was invoked, use LLM-recommended bandwidth/latency/priority.
    """
    if device_type not in DEVICE_SLICE_MAP:
        raise ValueError(f"Unsupported device type: {device_type}")
    profile = QOS_PROFILES[device_type]

    if llm_invoked:
        bandwidth = float(np.clip(slice_rec.get("bandwidth", profile["bandwidth_mbps"]),
            RESOURCE_MIN_PROFILE_FACTOR * profile["bandwidth_mbps"],
            min(RESOURCE_MAX_PROFILE_FACTOR * profile["bandwidth_mbps"],
                NETWORK_CAPACITY_MBPS, SLICE_CAPACITIES_MBPS[DEVICE_SLICE_MAP[device_type]])))
        latency = float(np.clip(slice_rec.get("latency", profile["latency_ms"]),
            RESOURCE_MIN_LATENCY_FACTOR * profile["latency_ms"],
            RESOURCE_MAX_LATENCY_FACTOR * profile["latency_ms"]))
        priority = slice_rec.get("priority", profile["priority"])
        if priority not in ALLOWED_PRIORITIES: priority = profile["priority"]
    else:
        bandwidth = float(np.clip(ALPHA_RESOURCE * predicted_traffic,
                                  profile["bandwidth_mbps"] * RESOURCE_MIN_PROFILE_FACTOR,
                                  min(profile["bandwidth_mbps"] * RESOURCE_MAX_PROFILE_FACTOR,
                                      NETWORK_CAPACITY_MBPS, SLICE_CAPACITIES_MBPS[DEVICE_SLICE_MAP[device_type]])))
        latency   = profile["latency_ms"]
        priority  = profile["priority"]

    utilisation = float(np.clip(predicted_traffic / (bandwidth + 1e-8), 0, 1))

    return {
        "allocated_bandwidth": bandwidth,
        "allocated_latency":   latency,
        "priority":            priority,
        "utilisation":         utilisation,
        "resource_waste":      max(0.0, bandwidth - predicted_traffic),
    }
