"""
Closed-loop MQTT subscriber.
Flow: telemetry → LSTM → IsolationForest → PolicyEngine → NetworkManager → control command → device
"""
import json
import threading
import time
import joblib
import numpy as np
import paho.mqtt.client as mqtt

from modules.sim_state import sim_state
from modules.confidence import normalise_error, escalation_score
from modules.anomaly_detector import get_anomaly_score
from modules.predictor import predict_next
from modules.llm import invoke_llm
from modules import policy_engine, network_manager
from modules.storage import (
    init_db, save_telemetry, save_prediction,
    save_anomaly, save_action, save_llm_call,
)
from config import (
    MQTT_BROKER, MQTT_PORT, MQTT_DEVICE_TOPIC, MQTT_ANOMALY_ALERT,
    SEQ_LEN, DEFAULT_THRESHOLD, PREDICTION_ERROR_SCALE_MBPS, QOS_PROFILES,
    DEVICE_TYPE_FEATURES, SCALER_PATH,
)

BROKER = MQTT_BROKER
PORT = MQTT_PORT
TOPIC = MQTT_DEVICE_TOPIC

_lstm = None
_iso = None
_tau = DEFAULT_THRESHOLD
_scaler = None

REQUIRED = {
    "device_id", "device_type", "bandwidth", "latency",
    "packet_loss", "signal_strength",
}


def _build_feature_vector(history: list[dict]) -> np.ndarray:
    bw = np.array([s["bandwidth"] for s in history], dtype=float)
    lat = np.array([s["latency"] for s in history], dtype=float)
    pl = np.array([s["packet_loss"] for s in history], dtype=float)

    now = time.localtime()
    hour = float(now.tm_hour)
    day_of_week = float(now.tm_wday)
    is_peak = float(8 <= now.tm_hour <= 20)

    roll6_mean = float(bw[-6:].mean()) if len(bw) >= 6 else float(bw.mean())
    roll6_std = float(bw[-6:].std()) if len(bw) >= 6 else 0.0
    roll12_mean = float(bw[-12:].mean()) if len(bw) >= 12 else float(bw.mean())
    roll12_std = float(bw[-12:].std()) if len(bw) >= 12 else 0.0
    roll24_mean = float(bw[-24:].mean()) if len(bw) >= 24 else float(bw.mean())
    roll24_std = float(bw[-24:].std()) if len(bw) >= 24 else 0.0
    diff1 = float(bw[-1] - bw[-2]) if len(bw) >= 2 else 0.0
    diff2 = float((bw[-1] - bw[-2]) - (bw[-2] - bw[-3])) if len(bw) >= 3 else 0.0

    return np.array([
        bw[-1], lat[-1], bw[-1] * 0.8,
        pl[-1], float(np.clip(100 - pl[-1] * 10, 90, 100)), lat[-1] * 0.1,
        *[
            float(history[-1].get("device_type") == device_type)
            for device_type in DEVICE_TYPE_FEATURES
        ],
        hour, day_of_week, is_peak,
        roll6_mean, roll6_std, roll12_mean, roll12_std,
        roll24_mean, roll24_std, diff1, diff2,
    ], dtype=float)


def _process(telemetry: dict):
    did = telemetry["device_id"]
    dtype = telemetry["device_type"]
    bw = telemetry["bandwidth"]
    emergency = str(telemetry.get("status", "")).upper() == "EMERGENCY"

    sim_state.update(telemetry)
    save_telemetry(telemetry)
    network_manager.update_usage(dtype, bw)

    history = sim_state.get_history(did)
    if len(history) < SEQ_LEN:
        # Emergency traffic must receive deterministic local handling even
        # during model warm-up, before an LSTM/Isolation Forest decision exists.
        if emergency:
            profile = QOS_PROFILES.get(dtype, QOS_PROFILES["ICU Monitoring"])
            allocation = {
                "allocated_bandwidth": profile["bandwidth_mbps"],
                "allocated_latency": profile["latency_ms"],
                "priority": "Critical",
            }
            reason = "Emergency fast path during model warm-up; LLM bypassed"
            network_manager.apply_allocation(did, dtype, allocation, reason)
            save_action(did, "EMERGENCY_FAST_PATH", "CRITICAL", reason)
            sim_state.add_event(f"🔴 EMERGENCY_FAST_PATH on {did} — {reason}")
            sim_state.update({
                **telemetry, "predicted_bw": bw, "anomaly_score": 0.0,
                "escalation_score": 0.0, "llm_needed": False,
                "llm_response": None, "congested": network_manager.is_congested(),
                "total_network_usage": network_manager.get_total_usage(),
                "allocated_bandwidth": allocation["allocated_bandwidth"],
                "allocated_latency": allocation["allocated_latency"],
                "policy_action": "EMERGENCY_FAST_PATH",
                "decision_path": "emergency_fast_path",
            })
        else:
            sim_state.update({
                **telemetry, "predicted_bw": bw, "anomaly_score": 0.0,
                "escalation_score": 0.0, "llm_needed": False,
                "llm_response": None, "congested": False,
                "total_network_usage": 0.0, "decision_path": "warmup",
            })
        return

    # LSTM traffic prediction.
    bw_window = np.array([s["bandwidth"] for s in history], dtype=float)
    # LSTM target traffic was MinMax-scaled during training; scale its input
    # and inverse-transform its prediction back to Mbps for policy decisions.
    traffic_scale = float(_scaler.scale_[0])
    traffic_offset = float(_scaler.min_[0])
    bw_window_scaled = bw_window * traffic_scale + traffic_offset
    predicted_scaled = predict_next(_lstm, bw_window_scaled)
    predicted = (predicted_scaled - traffic_offset) / traffic_scale
    save_prediction(did, predicted, bw)

    # Isolation Forest anomaly detection.
    # The LSTM and Isolation Forest are trained on scaled features. Apply the
    # same persisted training scaler at inference to avoid train/serve skew.
    x_feat_raw = _build_feature_vector(history)
    x_feat = _scaler.transform(x_feat_raw.reshape(1, -1))[0]
    a_score = get_anomaly_score(_iso, x_feat)

    norm_err = normalise_error(
        bw, predicted, max_val=PREDICTION_ERROR_SCALE_MBPS
    )
    qos_risk = float(np.clip(telemetry["packet_loss"] * 10, 0, 1))
    esc = escalation_score(norm_err, a_score, qos_risk)

    if a_score > MQTT_ANOMALY_ALERT:
        save_anomaly(did, a_score, esc)

    congested = network_manager.is_congested()
    total_usage = network_manager.get_total_usage()

    policy = policy_engine.evaluate(
        device_id=did,
        device_type=dtype,
        priority=telemetry.get("priority", 0),
        bandwidth=bw,
        latency=telemetry["latency"],
        predicted_bw=predicted,
        anomaly_score=a_score,
        esc_score=esc,
        congested=congested,
        total_usage=total_usage,
        emergency=emergency,
    )

    llm_response = None
    allocation = policy["allocation"]

    if policy["invoke_llm"]:
        context = {
            "device_type": dtype,
            "traffic_mbps": bw,
            "predicted_mbps": predicted,
            "pred_error": norm_err,
            "confidence": float(np.exp(-norm_err)),
            "anomaly_score": a_score,
            "escalation_score": esc,
            "latency_ms": telemetry["latency"],
            "bandwidth_mbps": bw,
            "reliability": float(np.clip(1 - telemetry["packet_loss"] * 10, 0, 1) * 100),
            "current_slice": dtype,
            "qos_score": float(np.clip(1 - qos_risk, 0, 1)),
            "emergency": False,
        }
        llm_response = invoke_llm(context)
        allocation = {
            "allocated_bandwidth": llm_response.get(
                "bandwidth", allocation["allocated_bandwidth"]
            ),
            "allocated_latency": llm_response.get(
                "latency", allocation["allocated_latency"]
            ),
            "priority": llm_response.get("priority", allocation["priority"]),
        }
        save_llm_call(did, llm_response)
        sim_state.add_event(
            f"🤖 LLM {did} → {llm_response.get('slice', '?')} "
            f"BW={allocation['allocated_bandwidth']:.0f}Mbps | "
            f"{llm_response.get('reason', '')}"
        )

    if policy["action"] != "NO_ACTION":
        network_manager.apply_allocation(did, dtype, allocation, policy["reason"])
        save_action(did, policy["action"], policy["severity"], policy["reason"])
        icon = (
            "🔴" if policy["severity"] == "CRITICAL"
            else "⚡" if policy["severity"] == "HIGH" else "🟡"
        )
        sim_state.add_event(f"{icon} {policy['action']} on {did} — {policy['reason']}")

    sim_state.update({
        **telemetry,
        "predicted_bw": round(predicted, 3),
        "anomaly_score": round(a_score, 4),
        "escalation_score": round(esc, 4),
        "llm_needed": policy["invoke_llm"],
        "llm_response": llm_response,
        "allocated_bandwidth": allocation["allocated_bandwidth"],
        "allocated_latency": allocation["allocated_latency"],
        "policy_action": policy["action"],
        "decision_path": policy["decision_path"],
        "congested": congested,
        "total_network_usage": round(total_usage, 1),
    })

    if a_score > MQTT_ANOMALY_ALERT:
        sim_state.add_event(f"🔴 ANOMALY {did} (score={a_score:.3f})")
    elif esc > _tau and not policy["invoke_llm"]:
        sim_state.add_event(f"⚡ Escalation {did} (esc={esc:.3f})")


def _on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        if REQUIRED.issubset(data.keys()):
            _process(data)
    except Exception as exc:
        print(f"[SUBSCRIBER] Error: {exc}")


def start(lstm_model, iso_clf, tau: float = DEFAULT_THRESHOLD):
    global _lstm, _iso, _tau, _scaler
    _lstm, _iso, _tau = lstm_model, iso_clf, tau
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Training scaler not found at {SCALER_PATH}; run preprocessing first."
        )
    _scaler = joblib.load(SCALER_PATH)
    init_db()

    def _run():
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_message = _on_message
        try:
            client.connect(BROKER, PORT)
            client.subscribe(TOPIC)
            client.loop_forever()
        except Exception as exc:
            print(f"[SUBSCRIBER] Could not connect: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    print("[SUBSCRIBER] Closed-loop backend started")
