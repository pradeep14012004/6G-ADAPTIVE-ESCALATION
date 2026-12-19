"""
Escalation-score ablation and weight-sensitivity experiment.

Input CSV columns:
norm_error, anomaly_score, qos_risk, escalation_label
where escalation_label is an independently assigned ground-truth label (0/1).
Do not derive the label from the same fused score being evaluated.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


def evaluate(y_true, score, threshold):
    pred = (np.asarray(score) > threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "invocation_rate": float(pred.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="results/escalation_ablation.csv")
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"norm_error", "anomaly_score", "qos_risk", "escalation_label"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    y = df["escalation_label"].astype(int).to_numpy()
    e = df["norm_error"].clip(0, 1).to_numpy()
    a = df["anomaly_score"].clip(0, 1).to_numpy()
    q = df["qos_risk"].clip(0, 1).to_numpy()

    variants = {
        "prediction_error_only": e,
        "anomaly_only": a,
        "qos_risk_only": q,
        "error_anomaly": 0.5 * e + 0.5 * a,
        "error_qos": 0.5 * e + 0.5 * q,
        "anomaly_qos": 0.5 * a + 0.5 * q,
        "fused_0.5_0.3_0.2": 0.5 * e + 0.3 * a + 0.2 * q,
    }

    rows = []
    for name, score in variants.items():
        rows.append({"variant": name, **evaluate(y, score, args.threshold)})

    # Weight sensitivity: non-negative triples summing to one.
    for we in np.arange(0.0, 1.01, 0.1):
        for wa in np.arange(0.0, 1.01 - we, 0.1):
            wq = round(1.0 - we - wa, 10)
            if wq < -1e-9:
                continue
            score = we * e + wa * a + wq * q
            rows.append({
                "variant": f"weights_{we:.1f}_{wa:.1f}_{wq:.1f}",
                "w_error": round(float(we), 1),
                "w_anomaly": round(float(wa), 1),
                "w_qos": round(float(wq), 1),
                **evaluate(y, score, args.threshold),
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {len(rows)} ablation/sensitivity rows to {output}")


if __name__ == "__main__":
    main()
