# Professor Demonstration Guide — 6G Adaptive Escalation

## What this prototype demonstrates

An intent-aware healthcare network-slicing research prototype using:
- LSTM traffic forecasting
- Isolation Forest anomaly scoring
- Confidence and weighted escalation scoring
- Selective Groq LLM recommendations for exceptional cases
- QoS-aware resource allocation
- MQTT virtual medical devices and closed-loop control commands

**Research limitation:** The dataset and virtual devices are synthetic. This is a software simulation, not a live 5G/6G testbed, hospital deployment, or measured telecom network.

## A. Prepare the environment

From the repository root, first switch to the corrected branch:

```bash
git fetch origin
git checkout fix/scaling-groq-demo-and-config
git pull origin fix/scaling-groq-demo-and-config
source .venv311/bin/activate
cp .env.example .env   # only if .env does not already exist
```

Edit `.env` and set your own Groq key and model:

```env
GROQ_API_KEY=your_real_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never show the key on screen or commit `.env`.

Install dependencies and verify:

```bash
python -m pip install -r requirements.txt
python -m compileall .
python -m pytest tests/test_pipeline.py -v
```

When the dashboard reports that the saved threshold uses an older anomaly-score calibration, click **Recalibrate escalation threshold** once. Existing model files can be retained; the threshold is recalculated using raw traffic and QoS values.

## B. Start the dashboard and train models

Terminal 1:

```bash
streamlit run app.py
```

Open http://localhost:8501.

In **Framework Analysis**, if the app says trained models are missing, click **Bootstrap Demo (train models now)**. Wait for the success message, then refresh the page. This creates the synthetic dataset, scaler, LSTM, Isolation Forest and optimized threshold files.

## C. Demonstrate the decision pipeline

In **Framework Analysis**:
1. Select **ICU Monitoring**.
2. Set a moderate traffic value and leave **Emergency Mode** off.
3. Click **Run Framework**.
4. Explain the historical traffic and LSTM forecast (both shown in Mbps), Isolation Forest score, confidence, escalation score, threshold, QoS score and resource allocation.
5. Explain that the LLM is not called when the escalation condition is below threshold.
6. Turn **Emergency Mode** on and click **Run Framework** again. This deliberately forces an escalation for a controlled demonstration.
7. Show the returned recommendation and its source label. If the source says rule-based fallback, the Groq request or response parsing failed; do not describe it as a Groq-generated decision.

## D. Demonstrate the MQTT closed-loop simulator

Install Mosquitto if needed (macOS with Homebrew):

```bash
brew install mosquitto
```

Start the broker in Terminal 1:

```bash
mosquitto -v
```

Start virtual devices in Terminal 2:

```bash
source .venv311/bin/activate
python -m simulator.publisher
```

Start the Streamlit app in Terminal 3 if it is not already running:

```bash
source .venv311/bin/activate
streamlit run app.py
```

In the browser, open **Live Simulator**. The dashboard starts the MQTT subscriber when that tab is opened. Wait for telemetry from the configured virtual-device roster (20 by default). Device traffic is seeded for repeatable simulation. Network utilisation is aggregated across devices and stale device samples expire automatically.

Demonstrate:
1. Incoming device telemetry and device states.
2. LSTM traffic prediction after a device has accumulated the required history.
3. Isolation Forest anomaly score and escalation score.
4. Policy-engine action such as reserve capacity, throttle, isolate or recover (depending on the generated scenario).
5. MQTT control message published by the network manager.
6. Device response to that control message.
7. Event/action log and persisted SQLite records. The dashboard reports actual LLM attempts separately from escalation requests, and repeated calls per device are subject to a cooldown.

Use the dashboard's failure-injection controls one at a time (ICU Failure, Wearable Flood, Ambulance Emergency, Surgery Spike). Explain the injected condition, expected policy response, and observed control message. Avoid claiming an injection is a real-world attack or clinical event.

Stop the publisher with Ctrl+C. Stop Mosquitto with Ctrl+C if it was launched in the foreground. Stop Streamlit with Ctrl+C.

## E. Suggested 5-minute oral explanation

- 0:00–0:40 — Problem: different healthcare intents need different latency, reliability and bandwidth targets.
- 0:40–1:30 — Architecture: synthetic telemetry → preprocessing → LSTM + Isolation Forest → confidence/QoS risk → weighted escalation.
- 1:30–2:20 — Framework Analysis: show forecast, anomaly score, confidence, escalation threshold and local decision.
- 2:20–3:00 — Enable Emergency Mode and run once to demonstrate the selective LLM escalation path.
- 3:00–4:30 — Live Simulator: show MQTT devices, inject one failure, and trace policy decision → control command → device response.
- 4:30–5:00 — Results and limitations: report only measured experiment outputs, distinguish synthetic evaluation from real network validation, and describe future 5G/6G testbed integration.

## Important interpretation notes

- The strategy-comparison chart uses synthetic trials and local fallback decisions; it is not a batch of live Groq calls.
- The QoS history chart in Framework Analysis is illustrative synthetic data around the current allocation, not measured QoS telemetry.
- A successful API smoke test proves the Groq key/model connection. The dashboard's recommendation source must separately confirm whether an actual Groq response or fallback was used.
- Do not present simulated bandwidth allocation as a real radio-resource scheduler or production network control.
