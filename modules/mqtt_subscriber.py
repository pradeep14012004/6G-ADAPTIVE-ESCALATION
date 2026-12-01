"""
Closed-loop MQTT subscriber aligned with the paper's runtime algorithm.
Live simulator bandwidth is used as the traffic-demand proxy; it is scaled with
the persisted training scaler before LSTM inference. IF receives the same
17-feature order and scaling used during training.
"""
import json
import threading
import time
import numpy as np
import joblib
import paho.mqtt.client as mqtt

from modules.sim_state import sim_state
from modules.confidence import normalise_error, escalation_score, confidence_score
from modules.anomaly_detector import get_anomaly_score
from modules.predictor import predict_next
from modules.llm import invoke_llm
from modules import policy_engine, network_manager
from modules.intent import compute_qos_risk
from modules.storage import (
    init_db, save_telemetry, save_prediction,
    save_anomaly, save_action, save_llm_call,
)
from config import (
    MQTT_BROKER, MQTT_PORT, MQTT_DEVICE_TOPIC, MQTT_ANOMALY_ALERT,
    SEQ_LEN, DEFAULT_THRESHOLD, SCALER_PATH, NETWORK_CAPACITY_MBPS,
)
from modules.preprocessing import FEATURE_COLS

BROKER, PORT, TOPIC = MQTT_BROKER, MQTT_PORT, MQTT_DEVICE_TOPIC
_lstm = _iso = _scaler = None
_tau = DEFAULT_THRESHOLD
REQUIRED = {"device_id", "device_type", "bandwidth", "latency", "packet_loss", "signal_strength"}


def _build_feature_vector(history: list[dict]) -> np.ndarray:
    bw = np.array([s["bandwidth"] for s in history], dtype=float)
    lat = np.array([s["latency"] for s in history], dtype=float)
    pl = np.array([s["packet_loss"] for s in history], dtype=float)
    now = time.localtime()
    reliability = np.clip(100.0 - pl[-1] * 10.0, 90.0, 100.0)
    roll = lambda n: bw[-n:] if len(bw) >= n else bw
    diff1 = float(bw[-1] - bw[-2]) if len(bw) >= 2 else 0.0
    diff2 = float((bw[-1] - bw[-2]) - (bw[-2] - bw[-3])) if len(bw) >= 3 else 0.0
    # Exact FEATURE_COLS order from preprocessing.py (17 features).
    return np.array([[
        bw[-1], lat[-1], bw[-1] * 0.8, pl[-1], reliability, lat[-1] * 0.1,
        float(now.tm_hour), float(now.tm_wday), float(8 <= now.tm_hour <= 20),
        float(roll(6).mean()), float(roll(6).std()),
        float(roll(12).mean()), float(roll(12).std()),
        float(roll(24).mean()), float(roll(24).std()), diff1, diff2,
    ]], dtype=float)


def _scale_traffic(values: np.ndarray) -> np.ndarray:
    # Traffic is FEATURE_COLS[0]; reuse its training min/max from the shared scaler.
    lo = float(_scaler.data_min_[0])
    span = float(_scaler.data_range_[0])
    return np.clip((np.asarray(values, dtype=float) - lo) / (span if span else 1.0), 0.0, 1.0)


def _inverse_traffic(value: float) -> float:
    return float(value * _scaler.data_range_[0] + _scaler.data_min_[0])


def _process(telemetry: dict):
    did, dtype = telemetry["device_id"], telemetry["device_type"]
    bw = float(telemetry["bandwidth"])
    sim_state.update(telemetry)
    save_telemetry(telemetry)
    network_manager.update_usage(dtype, bw)

    history = sim_state.get_history(did)
    if len(history) < SEQ_LEN:
        sim_state.update({**telemetry, "predicted_bw": bw, "anomaly_score": 0.0,
                          "escalation_score": 0.0, "llm_needed": False,
                          "llm_response": None, "congested": False,
                          "total_network_usage": network_manager.get_total_usage()})
        return

    # LSTM: 20 historical traffic observations in training-scaled units.
    bw_window_raw = np.array([s["bandwidth"] for s in history[-SEQ_LEN:]], dtype=float)
    bw_window_scaled = _scale_traffic(bw_window_raw)
    predicted_scaled = predict_next(_lstm, bw_window_scaled)
    predicted = _inverse_traffic(predicted_scaled)
    actual_scaled = float(_scale_traffic(np.array([bw]))[0])
    norm_err = normalise_error(actual_scaled, predicted_scaled, max_val=1.0)
    save_prediction(did, predicted, bw)

    # IF: 17 engineered features transformed by the training-fitted scaler.
    x_raw = _build_feature_vector(history)
    x_scaled = _scaler.transform(x_raw)
    a_score = get_anomaly_score(_iso, x_scaled[0])

    reliability = float(np.clip(100.0 - float(telemetry["packet_loss"]) * 10.0, 90.0, 100.0))
    qos_risk = compute_qos_risk(
        dtype, float(telemetry["latency"]), bw * 0.8, reliability
    )
    esc = escalation_score(norm_err, a_score, qos_risk)
    emergency = str(telemetry.get("status", "")).upper() == "EMERGENCY"

    if a_score > MQTT_ANOMALY_ALERT:
        save_anomaly(did, a_score, esc)

    congested = network_manager.is_congested()
    total_usage = network_manager.get_total_usage()
    policy = policy_engine.evaluate(
        device_id=did, device_type=dtype,
        priority=int(telemetry.get("priority", 1)),
        bandwidth=bw, latency=float(telemetry["latency"]),
        predicted_bw=predicted, anomaly_score=a_score, esc_score=esc,
        congested=congested, total_usage=total_usage,
        network_capacity=NETWORK_CAPACITY_MBPS,
        emergency=emergency, threshold=_tau,
    )

    allocation = dict(policy["allocation"])
    llm_response = None
    if policy["invoke_llm"]:
        context = {
            "device_type": dtype, "traffic_mbps": bw,
            "predicted_mbps": predicted, "pred_error": norm_err,
            "confidence": confidence_score(norm_err),
            "anomaly_score": a_score, "escalation_score": esc,
            "latency_ms": float(telemetry["latency"]),
            "bandwidth_mbps": bw * 0.8, "reliability": reliability,
            "current_slice": dtype, "qos_score": float(1.0 - qos_risk),
            "emergency": emergency,
        }
        try:
            llm_response = invoke_llm(context)
            allocation = {
                "allocated_bandwidth": float(llm_response.get("bandwidth", allocation["allocated_bandwidth"])),
                "allocated_latency": float(llm_response.get("latency", allocation["allocated_latency"])),
                "priority": llm_response.get("priority", allocation["priority"]),
            }
            save_llm_call(did, llm_response)
            sim_state.add_event(
                f"🤖 LLM {did} → {llm_response.get('slice', '?')} "
                f"BW={allocation['allocated_bandwidth']:.1f} Mbps"
            )
        except Exception as exc:
            sim_state.add_event(f"⚠️ LLM path error for {did}: {exc}")

    if policy["action"] != "NO_ACTION":
        network_manager.apply_allocation(did, dtype, allocation, policy["reason"])
        save_action(did, policy["action"], policy["severity"], policy["reason"])
        sim_state.add_event(f"{policy['severity']} {policy['action']} {did}: {policy['reason']}")

    sim_state.update({
        **telemetry,
        "predicted_bw": round(predicted, 3),
        "anomaly_score": round(a_score, 4),
        "escalation_score": round(esc, 4),
        "llm_needed": bool(policy["invoke_llm"]),
        "llm_response": llm_response,
        "allocated_bandwidth": allocation["allocated_bandwidth"],
        "allocated_latency": allocation["allocated_latency"],
        "policy_action": policy["action"],
        "congested": congested,
        "total_network_usage": round(total_usage, 1),
        "prediction_error": round(norm_err, 4),
        "qos_risk": round(qos_risk, 4),
        "emergency_trigger": emergency,
    })


def _on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        if REQUIRED.issubset(data):
            _process(data)
    except Exception as exc:
        print(f"[SUBSCRIBER] Error: {exc}")


def start(lstm_model, iso_clf, tau: float = DEFAULT_THRESHOLD):
    global _lstm, _iso, _tau, _scaler
    _lstm, _iso, _tau = lstm_model, iso_clf, float(tau)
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
    print(f"[SUBSCRIBER] Paper-aligned closed-loop backend started (tau={_tau:.3f})")
