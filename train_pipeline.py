"""Train fraud detection models from creditcard.csv and export web artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RF_PKL_PATH = BASE_DIR / "fraud_detection_model.pkl"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
DASHBOARD_JSON_PATH = ARTIFACTS_DIR / "dashboard_data.json"


def _evaluate_model(
    name: str,
    key: str,
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix on test split."""
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "key": key,
        "name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _top_importances(
    model: Any,
    feature_names: list[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Return top-N sorted feature importances for tree models."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return []
    pairs = sorted(
        zip(feature_names, [float(v) for v in importances]),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]
    return [{"feature": feat, "importance": val} for feat, val in pairs]


def _extract_samples(
    raw_x_test: pd.DataFrame,
    y_test: pd.Series,
    per_class: int = 8,
) -> list[dict[str, Any]]:
    """Sample real unscaled test transactions for the inference playground."""
    samples: list[dict[str, Any]] = []
    for label, label_name in [(0, "Legitimate"), (1, "Fraudulent")]:
        idx = y_test[y_test == label].index[:per_class]
        for row_idx in idx:
            row = raw_x_test.loc[row_idx].to_dict()
            samples.append(
                {
                    "id": int(row_idx),
                    "true_class": int(label),
                    "label": label_name,
                    "features": {k: round(float(v), 6) for k, v in row.items()},
                }
            )
    return samples


def train_and_export(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run the notebook pipeline locally and save models plus dashboard JSON."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download creditcard.csv first."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    feature_columns = [c for c in df.columns if c != "Class"]
    x_raw = df[feature_columns].copy()
    y = df["Class"].astype(int)

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x_raw,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit scaler strictly on training data to prevent test leakage
    scaler = StandardScaler()
    x_train = x_train_raw.copy()
    x_test = x_test_raw.copy()
    x_train[["Time", "Amount"]] = scaler.fit_transform(x_train[["Time", "Amount"]])
    x_test[["Time", "Amount"]] = scaler.transform(x_test[["Time", "Amount"]])

    smote = SMOTE(random_state=42)
    x_train_sm, y_train_sm = smote.fit_resample(x_train, y_train)

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(x_train_sm, y_train_sm)

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(x_train_sm, y_train_sm)

    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb_model.fit(x_train_sm, y_train_sm)

    models_summary = [
        _evaluate_model("Logistic Regression", "lr", lr_model, x_test, y_test),
        _evaluate_model("Random Forest", "rf", rf_model, x_test, y_test),
        _evaluate_model("XGBoost", "xgb", xgb_model, x_test, y_test),
    ]

    legit_df = df[df["Class"] == 0]
    fraud_df = df[df["Class"] == 1]

    dashboard_data: dict[str, Any] = {
        "dataset": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "missing_values": int(df.isnull().sum().sum()),
            "legit_count": int((y == 0).sum()),
            "fraud_count": int((y == 1).sum()),
            "fraud_percentage": float((y == 1).mean() * 100.0),
            "time_span_hours": float(df["Time"].max() / 3600.0),
            "amount_stats": {
                "overall_mean": float(df["Amount"].mean()),
                "overall_median": float(df["Amount"].median()),
                "overall_max": float(df["Amount"].max()),
                "legit_mean": float(legit_df["Amount"].mean()),
                "fraud_mean": float(fraud_df["Amount"].mean()),
                "fraud_max": float(fraud_df["Amount"].max()),
            },
        },
        "split": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_legit": int((y_train == 0).sum()),
            "train_fraud_before_smote": int((y_train == 1).sum()),
            "train_fraud_after_smote": int((y_train_sm == 1).sum()),
            "test_legit": int((y_test == 0).sum()),
            "test_fraud": int((y_test == 1).sum()),
        },
        "models": models_summary,
        "feature_importances": {
            "rf": _top_importances(rf_model, feature_columns, top_n=10),
            "xgb": _top_importances(xgb_model, feature_columns, top_n=10),
        },
        "feature_columns": feature_columns,
        "samples": _extract_samples(x_test_raw, y_test, per_class=8),
    }

    joblib.dump(rf_model, RF_PKL_PATH)
    joblib.dump(
        {
            "scaler": scaler,
            "feature_columns": feature_columns,
            "models": {
                "lr": lr_model,
                "rf": rf_model,
                "xgb": xgb_model,
            },
        },
        BUNDLE_PATH,
    )
    DASHBOARD_JSON_PATH.write_text(
        json.dumps(dashboard_data, indent=2),
        encoding="utf-8",
    )
    return dashboard_data


if __name__ == "__main__":
    summary = train_and_export()
    print("Training complete. Exported fraud_detection_model.pkl and artifacts.")
    for m in summary["models"]:
        print(
            f"- {m['name']}: Acc={m['accuracy']:.4f}, "
            f"Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, "
            f"F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}"
        )
