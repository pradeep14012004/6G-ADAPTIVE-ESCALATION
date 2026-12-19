# 6G Adaptive Escalation for Healthcare Network Slicing

An AI-driven research prototype for adaptive healthcare network slicing using traffic prediction, anomaly detection and selective LLM reasoning.

## Overview

The system uses lightweight ML models for routine network conditions and escalates only anomalous or low-confidence cases to an LLM. This is intended to reduce unnecessary LLM calls while supporting QoS-aware resource allocation.

## Pipeline

```text
Healthcare / IoT Telemetry
          |
          v
   Preprocessing
      /       \
     v         v
   LSTM    Isolation Forest
     |         |
     +----+----+
          |
          v
    Confidence + QoS
          |
          v
 Adaptive Escalation
      /       \
 Normal       Risk / Low Confidence
   |                 |
   v                 v
Local Decision       LLM Reasoning
      \               /
       +------v------+
       Slice Reconfiguration
              |
              v
     Resource Allocation
              |
              v
        QoS Monitoring
              |
              v
        Streamlit UI
```

## Key Features

- LSTM-based traffic prediction
- Isolation Forest anomaly detection
- Prediction-confidence estimation
- Selective LLM escalation
- QoS-aware resource allocation
- MQTT-based healthcare-device simulation
- Streamlit/Plotly monitoring dashboard

## Dataset

The current generator produces **5,000 synthetic telemetry records** and **21 numeric engineered features** (plus timestamp, service class and anomaly label). Traffic distributions are conditioned on service class: remote-surgery and ICU traffic have higher nominal load than wearables, while ambulance traffic includes a separate emergency-burst state. Anomaly rate is configurable and should be varied in sensitivity experiments. These assumptions are controlled simulation choices, not empirically validated hospital traffic distributions.

The dataset is synthetic and should not be presented as real hospital or telecom traffic.

## Reported Evaluation

The research evaluation reported:

- **92.7–96.8% traffic prediction accuracy**
- **5–10% selective LLM invocation**

These figures are experimental results from the prototype and should not be interpreted as production 6G performance.

## Reviewer-revision experiments

Run the following from the repository root after installing the requirements:

```bash
# Synthetic service-profile and Isolation Forest contamination sensitivity
python experiments/dataset_if_sensitivity.py --seed 42 --samples 5000

# Escalation-score ablation (requires an independently labelled CSV)
python experiments/escalation_ablation.py --input data/escalation_labels.csv

# Real provider-call comparison (requires GROQ_API_KEY and a context JSON file)
python experiments/llm_benchmark.py --input data/llm_contexts.json --repeats 3
```

The Isolation Forest experiment varies injected anomaly prevalence independently
from the model's contamination parameter and evaluates on a chronological holdout.
The escalation ablation requires independently adjudicated escalation labels;
do not create those labels from the proposed fused score itself. The LLM benchmark
measures provider round-trip time and token usage. It does not measure the
network-control-loop deadline or prove recommendation correctness. Recommendation
quality must be assessed against an independently reviewed reference decision set.

The current synthetic generator and revised feature pipeline are experimental
assumptions. Re-run model training after changing the generated dataset or feature
schema; previously saved scaler and model artifacts are not compatible with the
new 21-feature Isolation Forest schema.

## Technology Stack

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy / Pandas
- Streamlit / Plotly
- MQTT / Paho MQTT / Mosquitto
- Groq API
- Jupyter / Google Colab

## Project Structure

```text
6G-ADAPTIVE-ESCALATION/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── modules/
├── notebooks/
├── simulator/
└── tests/
```

## Setup

```bash
git clone https://github.com/pradeep14012004/6G-ADAPTIVE-ESCALATION.git
cd 6G-ADAPTIVE-ESCALATION

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\\Scripts\\activate

pip install -r requirements.txt
```

Configure the required LLM credentials in a local `.env` file. **Never commit API keys.**

Run the dashboard:

```bash
streamlit run app.py
```

Run tests:

```bash
pytest
```

## Limitations

This is a software research prototype. It does not provide validation on real 6G infrastructure, live hospital traffic, physical network hardware or a telecom testbed.

## Future Work

- 5G/6G testbed integration
- Realistic network traces
- SDN/NFV orchestration
- Edge deployment
- Reinforcement-learning-based slice optimization
- Real IoMT integration
- Multi-domain network slicing

## Research Areas

**AI/ML · 6G Networks · Network Slicing · Healthcare IoT · LLM-based Networking · Intelligent Network Management**
