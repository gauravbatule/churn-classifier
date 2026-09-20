"""
train.py — Train, evaluate, and save a churn-classification model.

Dataset: synthetic but realistic customer-churn data (generated below so this
script runs with zero external downloads). Swap load_data() for
pd.read_csv("your_real_churn.csv") if you have a real dataset — the rest of
the pipeline (split/train/eval/save) does not need to change.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
METRICS_PATH = "metrics.json"

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "contract_type",  # 0=month-to-month, 1=one-year, 2=two-year
]


def load_data(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generates a synthetic but realistic churn dataset.
    Churn probability is deliberately tied to the features in a believable
    way (longer tenure + longer contracts -> less churn; more support
    tickets + higher monthly charges -> more churn) so the model has real
    signal to learn, not just noise.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    tenure_months = rng.integers(0, 72, n_samples)
    monthly_charges = rng.uniform(20, 120, n_samples)
    total_charges = tenure_months * monthly_charges * rng.uniform(0.85, 1.0, n_samples)
    num_support_tickets = rng.poisson(1.5, n_samples)
    contract_type = rng.choice([0, 1, 2], n_samples, p=[0.55, 0.25, 0.20])

    # Linear combination of risk factors -> logistic -> churn probability
    risk = (
        -0.04 * tenure_months
        + 0.015 * monthly_charges
        + 0.35 * num_support_tickets
        - 0.9 * contract_type
        + rng.normal(0, 1.2, n_samples)  # noise
    )
    churn_prob = 1 / (1 + np.exp(-risk))
    churn = (rng.uniform(0, 1, n_samples) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "num_support_tickets": num_support_tickets,
            "contract_type": contract_type,
            "churn": churn,
        }
    )


def main():
    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} rows, churn rate: {df['churn'].mean():.1%}")

    X = df[FEATURE_NAMES]
    y = df["churn"]

    # train/val/test split: 70/15/15
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"  train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    # Scale features (helps if you later swap in a linear/logistic model too)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    model.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - t0
    print(f"  trained in {train_time:.2f}s")

    # Validation check (used during development to catch overfitting)
    val_preds = model.predict(X_val_scaled)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"  validation accuracy: {val_acc:.4f}")

    # Final held-out test evaluation (report this number, not train accuracy)
    test_preds = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, test_preds)
    report = classification_report(y_test, test_preds, output_dict=True)
    cm = confusion_matrix(y_test, test_preds)

    print("\n=== Test set results ===")
    print(f"Accuracy: {test_acc:.4f}")
    print(classification_report(y_test, test_preds))
    print("Confusion matrix:")
    print(cm)

    # Save model + scaler (this pair must travel together — the API loads both)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved model to {MODEL_PATH}, scaler to {SCALER_PATH}")

    # Save metrics so the API/README can report real, reproducible numbers
    metrics = {
        "test_accuracy": round(test_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "precision_class1": round(report["1"]["precision"], 4),
        "recall_class1": round(report["1"]["recall"], 4),
        "f1_class1": round(report["1"]["f1-score"], 4),
        "confusion_matrix": cm.tolist(),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_names": FEATURE_NAMES,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
