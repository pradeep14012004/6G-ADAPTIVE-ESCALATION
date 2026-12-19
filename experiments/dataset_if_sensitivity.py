"""
Synthetic-data realism and Isolation Forest contamination sensitivity.

This is a simulator sensitivity analysis, not clinical/telecom validation.
The test split is chronological. Contamination is varied independently from
the injected anomaly prevalence to avoid hard-coding a matching 5% assumption.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler

from modules.preprocessing import generate_dataset, clean_data, engineer_features, FEATURE_COLS


def run_sweep(seed=42, n=5000):
    rows = []
    realism = []
    for anomaly_rate in (0.02, 0.05, 0.08, 0.10):
        df = engineer_features(clean_data(
            generate_dataset(n=n, seed=seed, anomaly_rate=anomaly_rate)
        ))
        split = int(len(df) * 0.8)
        scaler = MinMaxScaler().fit(df.iloc[:split][FEATURE_COLS])
        X = scaler.transform(df[FEATURE_COLS])
        y = df["anomaly_label"].astype(int).to_numpy()
        X_train, X_test = X[:split], X[split:]
        y_test = y[split:]

        grouped = df.groupby("device_type")["traffic_mbps"].agg(
            ["count", "mean", "median", "std"]
        )
        for device, row in grouped.iterrows():
            realism.append({
                "injected_anomaly_rate": anomaly_rate,
                "device_type": device,
                "count": int(row["count"]),
                "mean_traffic_mbps": float(row["mean"]),
                "median_traffic_mbps": float(row["median"]),
                "std_traffic_mbps": float(row["std"]),
            })

        for contamination in (0.01, 0.025, 0.05, 0.075, 0.10):
            model = IsolationForest(
                n_estimators=200,
                contamination=contamination,
                random_state=seed,
                n_jobs=-1,
            )
            model.fit(X_train)
            pred = (model.predict(X_test) == -1).astype(int)
            score = -model.decision_function(X_test)
            rows.append({
                "seed": seed,
                "injected_anomaly_rate": anomaly_rate,
                "if_contamination": contamination,
                "test_anomaly_prevalence": float(y_test.mean()),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, score) if len(np.unique(y_test)) > 1 else np.nan,
                "predicted_anomaly_rate": float(pred.mean()),
            })
    return pd.DataFrame(rows), pd.DataFrame(realism)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    results, realism = run_sweep(args.seed, args.samples)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "if_contamination_sensitivity.csv", index=False)
    realism.to_csv(out / "synthetic_device_traffic_profile.csv", index=False)
    print(results.to_string(index=False))
    print("\nDevice-conditioned traffic summary:")
    print(realism.to_string(index=False))


if __name__ == "__main__":
    main()
