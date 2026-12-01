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

# ── LSTM ───────────────────────────────────────────────────────────────────
SEQ_LEN          = 20          # look-back window
LSTM_UNITS_1     = 64
LSTM_UNITS_2     = 32
DENSE_UNITS      = 16
DROPOUT_RATE     = 0.2
BATCH_SIZE       = 32
MAX_EPOCHS       = 100
PATIENCE         = 10          # EarlyStopping patience
TEST_SPLIT       = 0.2

# ── Isolation Forest ───────────────────────────────────────────────────────
IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS  = 200
IF_MAX_SAMPLES   = "auto"

# ── Threshold optimisation ─────────────────────────────────────────────────
THRESHOLD_SEARCH_LOW  = 0.40
THRESHOLD_SEARCH_HIGH = 0.95
THRESHOLD_STEPS       = 56     # granularity of grid search
DEFAULT_THRESHOLD     = 0.65   # fallback if file not found

# ── Adaptive Escalation Score weights ─────────────────────────────────────
W_ERROR   = 0.5   # prediction error weight
W_ANOMALY = 0.3   # anomaly score weight
W_QOS     = 0.2   # QoS risk weight

# ── Confidence decay ───────────────────────────────────────────────────────
LAMBDA_DECAY = 1.0   # C = exp(-lambda * normalised_error)

# ── Resource allocation ────────────────────────────────────────────────────
ALPHA_RESOURCE = 1.2   # R = alpha * predicted_traffic
BANDWIDTH_TRAFFIC_RATIO = 0.8  # estimated available bandwidth as a fraction of offered traffic
SIMULATION_STEPS = 50
SIM_TRAFFIC_MIN = 20.0
SIM_TRAFFIC_MAX = 150.0
SIM_PREDICTION_ERROR_STD = 5.0
SIM_ANOMALY_SCORE_MAX = 0.6

# ── QoS weights ───────────────────────────────────────────────────────────
W1_BW   = 0.4
W2_REL  = 0.35
W3_LAT  = 0.25

# ── Cost function weights ──────────────────────────────────────────────────
ALPHA_COST  = 0.30   # latency
BETA_COST   = 0.25   # energy
GAMMA_COST  = 0.30   # LLM calls
DELTA_COST  = 0.15   # resource waste

# ── QoS profiles (intent → requirements) ──────────────────────────────────
QOS_PROFILES = {
    "Remote Surgery": {
        "latency_ms":    1.0,
        "reliability":   99.999,
        "bandwidth_mbps": 150.0,
        "priority":      "Critical",
    },
    "ICU Monitoring": {
        "latency_ms":    5.0,
        "reliability":   99.99,
        "bandwidth_mbps": 80.0,
        "priority":      "High",
    },
    "Wearable Devices": {
        "latency_ms":    20.0,
        "reliability":   99.9,
        "bandwidth_mbps": 20.0,
        "priority":      "Medium",
    },
    "Emergency Ambulance": {
        "latency_ms":    2.0,
        "reliability":   99.999,
        "bandwidth_mbps": 100.0,
        "priority":      "Critical",
    },
}

# ── MQTT Broker ───────────────────────────────────────────────────────────
MQTT_BROKER        = "localhost"
MQTT_PORT          = 1883
MQTT_ANOMALY_ALERT = 0.6   # anomaly score threshold for LLM trigger

# ── Groq LLM ───────────────────────────────────────────────────────────────
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL    = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TIMEOUT  = 30   # seconds

# ── Streamlit UI defaults ──────────────────────────────────────────────────
DEFAULT_DEVICE    = "ICU Monitoring"
DEFAULT_TRAFFIC   = 60.0
DEFAULT_PRED_WIN  = 10
DEFAULT_EMERGENCY = False

# ── Simulated network and policy controls ──────────────────────────────────
NETWORK_CAPACITY_MBPS = 300.0
CONGESTION_UTILIZATION = 0.85
SLICE_CAPACITIES_MBPS = {"URLLC": 200.0, "eMBB": 200.0, "mMTC": 100.0}
POLICY_LLM_THRESHOLD = 0.90
POLICY_ANOMALY_THRESHOLD = 0.60
ISOLATION_RECOVERY_SECONDS = 20
AMBULANCE_BURST_THRESHOLD_MBPS = 20.0
SURGERY_GROWTH_FACTOR = 1.15
SURGERY_RESERVATION_FACTOR = 1.20
SURGERY_MAX_BANDWIDTH_MBPS = 150.0
ICU_LATENCY_THRESHOLD_MS = 5.0
WEARABLE_THROTTLE_FACTOR = 0.30
WEARABLE_MAX_BANDWIDTH_MBPS = 3.0
ISOLATION_BANDWIDTH_FACTOR = 0.20
CONTROL_INTERVAL_CRITICAL_MS = 200
CONTROL_INTERVAL_MEDIUM_MS = 1000
CONTROL_INTERVAL_LOW_MS = 2000

# ── Simulator reproducibility and device profiles ──────────────────────────
SIMULATOR_SEED = RANDOM_SEED
DEVICE_ROSTER = {
    "ICU Monitoring": 5,
    "Remote Surgery": 3,
    "Emergency Ambulance": 4,
    "Wearable Devices": 8,
}
DEVICE_PRIORITIES = {
    "Remote Surgery": 10,
    "ICU Monitoring": 8,
    "Emergency Ambulance": 6,
    "Wearable Devices": 2,
}
DEVICE_RECOVER_SECONDS = 15
DEVICE_ACTIVE_SECONDS = 10
DEVICE_DEFAULT_PUBLISH_SECONDS = 1.0
DEVICE_RECOVERY_PUBLISH_SECONDS = 0.5
DEVICE_EMERGENCY_PUBLISH_SECONDS = 0.2
DEVICE_INITIAL_BANDWIDTH_MBPS = 10.0
DEVICE_INITIAL_LATENCY_MS = 2.0
DEVICE_INITIAL_PACKET_LOSS = 0.01
DEVICE_INITIAL_SIGNAL_DBM = -55
TRAFFIC_ANOMALY_PROBABILITY = 0.02
TRAFFIC_ANOMALY_SPIKE_RANGE = (3.0, 5.0)
TRAFFIC_PACKET_LOSS_RANGE = (0.1, 0.4)
TRAFFIC_LATENCY_SPIKE_RANGE = (5.0, 12.0)
TRAFFIC_ICU_BANDWIDTH_RANGE = (15.0, 25.0)
TRAFFIC_ICU_LATENCY_RANGE = (1.0, 3.0)
TRAFFIC_SURGERY_BANDWIDTH_RANGE = (80.0, 120.0)
TRAFFIC_SURGERY_LATENCY_RANGE = (0.5, 1.0)
TRAFFIC_AMBULANCE_EMERGENCY_PROBABILITY = 0.1
TRAFFIC_AMBULANCE_EMERGENCY_BANDWIDTH_RANGE = (40.0, 80.0)
TRAFFIC_AMBULANCE_IDLE_BANDWIDTH_RANGE = (0.0, 5.0)
TRAFFIC_AMBULANCE_LATENCY_RANGE = (2.0, 5.0)
TRAFFIC_WEARABLE_BANDWIDTH_RANGE = (1.0, 10.0)
TRAFFIC_WEARABLE_LATENCY_RANGE = (10.0, 40.0)
SIGNAL_ICU_RANGE = (-60, -45)
SIGNAL_SURGERY_RANGE = (-50, -40)
SIGNAL_AMBULANCE_RANGE = (-75, -55)
SIGNAL_WEARABLE_RANGE = (-80, -60)
PACKET_LOSS_ICU_MAX = 0.001
PACKET_LOSS_SURGERY_MAX = 0.0001
PACKET_LOSS_AMBULANCE_MAX = 0.005
PACKET_LOSS_WEARABLE_MAX = 0.02
TRAFFIC_DEFAULT_PACKET_LOSS = 0.0
POLICY_AMBULANCE_ALLOCATION_MBPS = 100.0
POLICY_AMBULANCE_LATENCY_MS = 2.0
POLICY_SURGERY_LATENCY_MS = 1.0
POLICY_ICU_ALLOCATION_MBPS = 80.0
POLICY_ICU_ALLOCATION_LATENCY_MS = 5.0
POLICY_WEARABLE_LATENCY_MS = 40.0
POLICY_ISOLATION_MIN_BANDWIDTH_MBPS = 1.0
COST_LATENCY_NORMALIZER_MS = 100.0
COST_ENERGY_NORMALIZER_J = 100.0
COST_WASTE_NORMALIZER_MBPS = 200.0
ENERGY_PER_MBPS_J = 0.5
ENERGY_LLM_OVERHEAD_J = 15.0
APP_TRAFFIC_MIN_MBPS = 5.0
APP_TRAFFIC_MAX_MBPS = 200.0
APP_PREDICTION_MIN_STEPS = 1
APP_PREDICTION_MAX_STEPS = 30
APP_QOS_HISTORY_POINTS = 100
APP_QOS_BANDWIDTH_NOISE_MBPS = 5.0
APP_QOS_LATENCY_NOISE_MS = 0.5
APP_QOS_SCORE_NOISE = 0.05
APP_FAILURE_ICU_BANDWIDTH_MBPS = 0.1
APP_FAILURE_WEARABLE_BANDWIDTH_MBPS = 50.0
APP_FAILURE_SURGERY_BANDWIDTH_MBPS = 150.0
APP_FAILURE_EMERGENCY_PUBLISH_MS = 200
APP_FAILURE_FLOOD_PUBLISH_MS = 100
APP_FAILURE_ICU_PUBLISH_MS = 200
APP_FAILURE_SURGERY_PUBLISH_MS = 200
ANOMALY_SCORE_DISPLAY_THRESHOLD = 0.6

# ── Additional policy, resource and simulator safeguards ───────────────────
POLICY_ISOLATION_MIN_BANDWIDTH_MBPS = 1.0
ISOLATION_LATENCY_FACTOR = 2.0
RESOURCE_MIN_PROFILE_FACTOR = 0.5
RESOURCE_MAX_PROFILE_FACTOR = 2.0
RESOURCE_MIN_LATENCY_FACTOR = 0.5
RESOURCE_MAX_LATENCY_FACTOR = 2.0
ALLOWED_PRIORITIES = ("Critical", "High", "Medium", "Low")

LLM_DEVICE_COOLDOWN_SECONDS = 60
DEVICE_USAGE_TTL_SECONDS = 15
LLM_FALLBACK_EMERGENCY_TRAFFIC_MBPS = 120.0
LLM_FALLBACK_HIGH_TRAFFIC_MBPS = 80.0
LLM_FALLBACK_EMERGENCY_BANDWIDTH_MBPS = 180.0
LLM_FALLBACK_HIGH_BANDWIDTH_MBPS = 120.0
LLM_FALLBACK_STANDARD_BANDWIDTH_MBPS = 60.0
LLM_FALLBACK_EMERGENCY_LATENCY_MS = 1.0
LLM_FALLBACK_HIGH_LATENCY_MS = 3.0
LLM_FALLBACK_STANDARD_LATENCY_MS = 10.0
LLM_MAX_RESPONSE_TOKENS = 256
LLM_TEMPERATURE = 0.1

IF_SCORE_TEMPERATURE = 0.10
APP_ANOMALY_SAMPLE_MAX = 200
ALLOWED_SLICE_NAMES = ('URLLC', 'eMBB', 'mMTC', 'Emergency', 'High-Priority', 'Standard', 'Remote Surgery', 'ICU Monitoring', 'Wearable Devices', 'Emergency Ambulance')

ANOMALY_SCORE_VERSION = 2

DEVICE_SLICE_MAP = {
    "Remote Surgery": "URLLC",
    "Emergency Ambulance": "URLLC",
    "ICU Monitoring": "eMBB",
    "Wearable Devices": "mMTC",
}

APP_THRESHOLD_STEP = 0.01
APP_TRAFFIC_HISTORY_MAX = 100
APP_QOS_LATENCY_MIN_MS = 0.1
APP_QOS_LATENCY_MAX_MS = 50.0
APP_DEVICE_TABLE_HEIGHT = 300
APP_ACTION_LOG_LIMIT = 10
APP_ACTION_LOG_HEIGHT = 200
STRATEGY_DEFAULT_BANDWIDTH_MBPS = 80.0
STRATEGY_DEFAULT_LATENCY_MS = 10.0
NETWORK_PRIORITY_LEVELS = {"Critical": 10, "High": 8, "Medium": 5, "Low": 2}
