"""
config.py — Central configuration for Adaptive Escalation 6G Framework
IEEE Software Architecture: All tunable parameters in one place.
No hardcoded values in source modules.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

DATA_PATH          = DATA_DIR  / "healthcare_network.csv"
LSTM_MODEL_PATH    = MODEL_DIR / "lstm_model.keras"
ISO_FOREST_PATH    = MODEL_DIR / "isolation_forest.pkl"
SCALER_PATH        = MODEL_DIR / "scaler.pkl"
THRESHOLD_PATH     = MODEL_DIR / "optimal_threshold.json"

# ── Dataset generation ─────────────────────────────────────────────────────
N_SAMPLES        = 5000
RANDOM_SEED      = 42
SYNTHETIC_ANOMALY_RATE = float(os.getenv("SYNTHETIC_ANOMALY_RATE", "0.05"))
DEVICE_TYPE_FEATURES = {
    "Remote Surgery": "device_remote_surgery",
    "ICU Monitoring": "device_icu_monitoring",
    "Wearable Devices": "device_wearable",
    "Emergency Ambulance": "device_ambulance",
}

# ── LSTM ───────────────────────────────────────────────────────────────────
SEQ_LEN          = 20
LSTM_UNITS_1     = 64
LSTM_UNITS_2     = 32
DENSE_UNITS      = 16
DROPOUT_RATE     = 0.2
BATCH_SIZE       = 32
MAX_EPOCHS       = 100
PATIENCE         = 10
TEST_SPLIT       = 0.2

# ── Isolation Forest ───────────────────────────────────────────────────────
IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS  = 200
IF_MAX_SAMPLES   = "auto"

# ── Threshold optimisation ─────────────────────────────────────────────────
THRESHOLD_SEARCH_LOW  = 0.40
THRESHOLD_SEARCH_HIGH = 0.95
THRESHOLD_STEPS       = 56
DEFAULT_THRESHOLD     = 0.65

# ── Adaptive Escalation Score weights ─────────────────────────────────────
W_ERROR   = 0.5
W_ANOMALY = 0.3
W_QOS     = 0.2

# Prediction error is measured in Mbps. A fixed 100 Mbps scale keeps
# ordinary errors informative without clipping nearly every non-zero error.
# Validate this scale against the empirical training distribution.
PREDICTION_ERROR_SCALE_MBPS = float(
    os.getenv("PREDICTION_ERROR_SCALE_MBPS", "100.0")
)

# ── Confidence decay ───────────────────────────────────────────────────────
LAMBDA_DECAY = 1.0

# ── Resource allocation ───────────────────────────────────────────────────
ALPHA_RESOURCE = 1.2

# ── QoS weights ───────────────────────────────────────────────────────────
W1_BW   = 0.4
W2_REL  = 0.35
W3_LAT  = 0.25

# ── Cost function weights ──────────────────────────────────────────────────
ALPHA_COST  = 0.30
BETA_COST   = 0.25
GAMMA_COST  = 0.30
DELTA_COST  = 0.15

# ── QoS profiles (intent → requirements) ──────────────────────────────────
QOS_PROFILES = {
    "Remote Surgery": {
        "latency_ms": 1.0,
        "reliability": 99.999,
        "bandwidth_mbps": 150.0,
        "priority": "Critical",
    },
    "ICU Monitoring": {
        "latency_ms": 5.0,
        "reliability": 99.99,
        "bandwidth_mbps": 80.0,
        "priority": "High",
    },
    "Wearable Devices": {
        "latency_ms": 20.0,
        "reliability": 99.9,
        "bandwidth_mbps": 20.0,
        "priority": "Medium",
    },
    "Emergency Ambulance": {
        "latency_ms": 2.0,
        "reliability": 99.999,
        "bandwidth_mbps": 100.0,
        "priority": "Critical",
    },
}

# ── MQTT Broker ───────────────────────────────────────────────────────────
MQTT_BROKER        = "localhost"
MQTT_PORT          = 1883
MQTT_ANOMALY_ALERT = 0.6
MQTT_DEVICE_TOPIC  = "hospital/device/#"
MQTT_CONTROL_TOPIC = "hospital/control/#"
MQTT_CONTROL_FMT   = "hospital/control/{}"
MQTT_DEVICE_FMT    = "hospital/device/{}"

# ── Network capacity ───────────────────────────────────────────────────────
NETWORK_CAPACITY_MBPS = 200.0
CONGESTION_RATIO      = 0.85

# ── Policy engine ─────────────────────────────────────────────────────────
LLM_ESC_THRESHOLD       = 0.85
ANOMALY_SCORE_THRESHOLD = 0.5
ISOLATE_RECOVER_SEC     = 20

# ── Device state machine ───────────────────────────────────────────────────
DEVICE_RECOVER_SEC        = 15
DEVICE_ACTIVE_SEC         = 10
DEVICE_PUBLISH_INTERVAL   = 1.0
DEVICE_EMERGENCY_INTERVAL = 0.2
SIM_HISTORY_WINDOW        = 20

# ── Groq LLM (OpenAI-compatible) ──────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_TIMEOUT = 30
# Set these from the provider's current published pricing before reporting cost.
# Defaults intentionally remain zero rather than assuming a price.
GROQ_INPUT_COST_PER_1M  = float(os.getenv("GROQ_INPUT_COST_PER_1M", "0"))
GROQ_OUTPUT_COST_PER_1M = float(os.getenv("GROQ_OUTPUT_COST_PER_1M", "0"))

