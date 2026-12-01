"""
modules/network_manager.py
Maintains slice capacity, applies policy decisions, sends control commands.
"""
import time
import threading
import json
import paho.mqtt.client as mqtt
from config import (MQTT_BROKER, MQTT_PORT, NETWORK_CAPACITY_MBPS,
                    CONGESTION_UTILIZATION, SLICE_CAPACITIES_MBPS,
                    CONTROL_INTERVAL_CRITICAL_MS, CONTROL_INTERVAL_MEDIUM_MS,
                    CONTROL_INTERVAL_LOW_MS, DEVICE_USAGE_TTL_SECONDS)



# 6G slice definitions
SLICES = {
    "URLLC": {"capacity": SLICE_CAPACITIES_MBPS["URLLC"], "used": 0.0},   # Ultra-Reliable Low Latency (Surgery, Ambulance)
    "eMBB":  {"capacity": SLICE_CAPACITIES_MBPS["eMBB"], "used": 0.0},   # Enhanced Mobile Broadband (ICU)
    "mMTC":  {"capacity": SLICE_CAPACITIES_MBPS["mMTC"], "used": 0.0},   # Massive Machine Type (Wearables)
}

DEVICE_TYPE_TO_SLICE = {
    "Remote Surgery":      "URLLC",
    "Emergency Ambulance": "URLLC",
    "ICU Monitoring":      "eMBB",
    "Wearable Devices":    "mMTC",
}

_lock    = threading.Lock()
_history: list[dict] = []
_device_usage: dict[str, tuple[str, float, float]] = {}
_legacy_usage: dict[str, float] = {}
_client: mqtt.Client | None = None


def _get_client() -> mqtt.Client:
    global _client
    if _client is None:
        _client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        _client.connect(MQTT_BROKER, MQTT_PORT)
        _client.loop_start()
    return _client


# ── Capacity tracking ──────────────────────────────────────────────────────

def _recompute_usage_locked():
    for slice_name in SLICES:
        legacy = _legacy_usage.get(slice_name, 0.0)
        devices = sum(value for assigned, value, _ in _device_usage.values()
                      if assigned == slice_name)
        SLICES[slice_name]["used"] = legacy + devices

def update_usage(device_type: str, bandwidth: float, device_id: str | None = None):
    """Aggregate per-device samples; support legacy per-slice updates for callers without IDs."""
    slice_name = DEVICE_TYPE_TO_SLICE.get(device_type)
    if slice_name is None:
        raise ValueError(f"Unsupported device type: {device_type}")
    with _lock:
        if device_id is None:
            _legacy_usage[slice_name] = max(0.0, float(bandwidth))
        else:
            _device_usage[device_id] = (slice_name, max(0.0, float(bandwidth)), time.monotonic())
        _prune_stale_usage_locked()

def _prune_stale_usage_locked():
    cutoff = time.monotonic() - DEVICE_USAGE_TTL_SECONDS
    stale = [did for did, (_, _, seen) in _device_usage.items() if seen < cutoff]
    for did in stale:
        _device_usage.pop(did, None)
    _recompute_usage_locked()

def remove_device_usage(device_id):
    with _lock:
        _device_usage.pop(device_id, None)
        _recompute_usage_locked()

def reset_usage():
    with _lock:
        _device_usage.clear()
        _legacy_usage.clear()
        _recompute_usage_locked()


def get_slice_state() -> dict:
    with _lock:
        _prune_stale_usage_locked()
        return {k: dict(v) for k, v in SLICES.items()}


def get_total_usage() -> float:
    with _lock:
        _prune_stale_usage_locked()
        return sum(s["used"] for s in SLICES.values())


def is_congested() -> bool:
    return get_total_usage() > NETWORK_CAPACITY_MBPS * CONGESTION_UTILIZATION


# ── Control command dispatcher ─────────────────────────────────────────────

def send_control(device_id: str, command: dict, reason: str = ""):
    topic   = f"hospital/control/{device_id}"
    payload = json.dumps({**command, "timestamp": int(time.time())})
    info = _get_client().publish(topic, payload)
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        raise RuntimeError(f"MQTT publish failed for {topic}: rc={info.rc}")

    entry = {
        "timestamp":  time.strftime("%H:%M:%S"),
        "device_id":  device_id,
        "command":    command,
        "reason":     reason,
    }
    with _lock:
        _history.append(entry)
    print(f"[NET_MGR] → {device_id}: {command} | {reason}")


def get_action_log(n: int = 50) -> list[dict]:
    with _lock:
        return list(_history)[-n:]


# ── Policy application ─────────────────────────────────────────────────────

def apply_allocation(device_id: str, device_type: str, allocation: dict, reason: str = ""):
    """Translate resource allocator output into a control command and send it."""
    cmd = {}

    bw = allocation.get("allocated_bandwidth")
    if bw is not None:
        cmd["max_bandwidth"] = round(bw, 1)

    priority = allocation.get("priority", "")
    if priority in ("Critical", "High"):
        cmd["publish_interval"] = CONTROL_INTERVAL_CRITICAL_MS    # faster publish = higher priority
        cmd["priority"]         = 10 if priority == "Critical" else 8
    elif priority == "Low":
        cmd["publish_interval"] = CONTROL_INTERVAL_LOW_MS
        cmd["throttle"]         = True
        cmd["priority"]         = 2
    elif priority == "Medium":
        cmd["publish_interval"] = CONTROL_INTERVAL_MEDIUM_MS

    if cmd:
        send_control(device_id, cmd, reason)
