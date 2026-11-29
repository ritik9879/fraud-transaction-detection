"""Flask web application for the Fraud Transaction Detection project."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_pipeline import (
    BASE_DIR,
    BUNDLE_PATH,
    DASHBOARD_JSON_PATH,
    DATA_PATH,
    RF_PKL_PATH,
    train_and_export,
)

app = Flask(__name__)

_STATE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, Any] | None = None
_DASHBOARD_CACHE: dict[str, Any] | None = None


def _ensure_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load trained model bundle and dashboard JSON, training once if missing."""
    global _BUNDLE_CACHE, _DASHBOARD_CACHE
    with _STATE_LOCK:
        if _BUNDLE_CACHE is None or _DASHBOARD_CACHE is None:
            if not BUNDLE_PATH.exists() or not DASHBOARD_JSON_PATH.exists():
                train_and_export(DATA_PATH)
            _BUNDLE_CACHE = joblib.load(BUNDLE_PATH)
            _DASHBOARD_CACHE = json.loads(
                DASHBOARD_JSON_PATH.read_text(encoding="utf-8")
            )
        return _BUNDLE_CACHE, _DASHBOARD_CACHE


def _infer_cell_title(source: str, cell_type: str, idx: int) -> str:
    """Return a concise, human-readable label for a notebook cell."""
    if cell_type == "markdown" and "colab.research.google.com" in source:
        return "Google Colab Launcher"
    if "%pip install" in source or "!pip install" in source:
        return "Install Python Dependencies"
    if "pd.read_csv" in source:
        return "Load creditcard.csv Dataset"
    if "df.info()" in source:
        return "Dataset Shape & Schema"
    if "isnull()" in source:
        return "Missing Values Check"
    if "value_counts" in source:
        return "Class Imbalance Breakdown"
    if "countplot" in source:
        return "Class Distribution Plot"
    if 'df.drop("Class"' in source:
        return "Split Features & Target"
    if "StandardScaler" in source:
        return "Scale Time & Amount"
    if "train_test_split" in source:
        return "Stratified 80/20 Split"
    if "SMOTE" in source:
        return "SMOTE Oversampling"
    if "LogisticRegression" in source:
        return "Train Logistic Regression"
    if "y_pred_lr =" in source:
        return "Predict with Logistic Regression"
    if "y_pred_lr)" in source and "confusion_matrix" in source:
        return "Evaluate Logistic Regression"
    if "RandomForestClassifier" in source:
        return "Train Random Forest"
    if "y_pred_rf)" in source and "confusion_matrix" in source:
        return "Evaluate Random Forest"
    if "XGBClassifier" in source:
        return "Train XGBoost"
    if "y_pred_xgb)" in source and "confusion_matrix" in source:
        return "Evaluate XGBoost"
    if "results = pd.DataFrame" in source:
        return "Model Comparison Table"
    if "joblib.dump" in source:
        return "Export fraud_detection_model.pkl"
    if "rf_model.predict(sample)" in source:
        return "Single Sample Inference"
    return f"Notebook Cell {idx + 1}"


def _extract_cell_outputs(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract plain text and PNG image outputs from a Jupyter cell."""
    text_parts: list[str] = []
    images: list[str] = []

    for out in outputs:
        otype = out.get("output_type")
        if otype == "stream":
            text_parts.append("".join(out.get("text", [])))
        elif otype in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "image/png" in data:
                img_b64 = "".join(data["image/png"]).strip()
                if img_b64:
                    images.append(f"data:image/png;base64,{img_b64}")
            elif "text/plain" in data:
                plain = "".join(data["text/plain"])
                if not plain.startswith("<Figure size"):
                    text_parts.append(plain)
        elif otype == "error":
            text_parts.append(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")

    combined_text = "\n".join(part.rstrip() for part in text_parts if part.strip())
    return {"text": combined_text, "images": images}


def _read_folder_elements() -> dict[str, Any]:
    """Read project metadata and notebook cells directly from the workspace."""
    import re

    readme_path = BASE_DIR / "README.md"
    datasets_path = BASE_DIR / "DATASETS"
    notebook_path = BASE_DIR / "fraud-transaction-detection.ipynb"

    readme_text = (
        readme_path.read_text(encoding="utf-8").strip()
        if readme_path.exists()
        else ""
    )
    dataset_url = (
        datasets_path.read_text(encoding="utf-8").strip()
        if datasets_path.exists()
        else ""
    )

    notebook_cells: list[dict[str, Any]] = []
    if notebook_path.exists():
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            source = "".join(cell.get("source", [])).strip()
            if not source:
                continue
            cell_type = cell.get("cell_type", "code")
            colab_match = re.search(
                r'href="(https://colab\.research\.google\.com/[^"]+)"', source
            )
            extracted_outputs = _extract_cell_outputs(cell.get("outputs", []))
            notebook_cells.append(
                {
                    "index": idx + 1,
                    "execution_count": cell.get("execution_count"),
                    "type": cell_type,
                    "title": _infer_cell_title(source, cell_type, idx),
                    "source": source,
                    "colab_url": colab_match.group(1) if colab_match else None,
                    "output_text": extracted_outputs["text"],
                    "output_images": extracted_outputs["images"],
                }
            )

    files_inventory = []
    for item in sorted(BASE_DIR.iterdir(), key=lambda p: p.name.lower()):
        if item.name.startswith(".") or item.name in {"__pycache__", "artifacts", "static", "templates"}:
            continue
        files_inventory.append(
            {
                "name": item.name,
                "is_dir": item.is_dir(),
                "size_bytes": item.stat().st_size if item.is_file() else 0,
            }
        )

    return {
        "readme": readme_text,
        "dataset_url": dataset_url,
        "notebook_cells": notebook_cells,
        "files": files_inventory,
        "rf_model_exists": RF_PKL_PATH.exists(),
    }


def _risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.40:
        return "Elevated"
    if probability >= 0.15:
        return "Moderate"
    return "Low"


def _prepare_feature_frame(
    rows: list[dict[str, Any]],
    feature_columns: list[str],
    scaler: Any,
) -> pd.DataFrame:
    """Validate and scale incoming transaction feature dictionaries."""
    df = pd.DataFrame(rows)
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing[:8])}")
    ordered = df[feature_columns].astype(float).copy()
    ordered[["Time", "Amount"]] = scaler.transform(ordered[["Time", "Amount"]])
    return ordered


@app.route("/")
def index() -> str:
    """Serve the main single-page dashboard."""
    return render_template("index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    """Return dataset stats, model comparison, samples, and workspace elements."""
    _, dashboard = _ensure_artifacts()
    elements = _read_folder_elements()
    return jsonify({**dashboard, "workspace": elements})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Run single-transaction fraud prediction using the selected model."""
    payload = request.get_json(silent=True) or {}
    model_key = payload.get("model", "rf")
    features = payload.get("features")

    if not isinstance(features, dict):
        return jsonify({"error": "Request body must include a 'features' object."}), 400

    bundle, _ = _ensure_artifacts()
    models = bundle["models"]
    if model_key not in models:
        return jsonify({"error": f"Unknown model '{model_key}'. Use lr, rf, or xgb."}), 400

    try:
        x_scaled = _prepare_feature_frame(
            [features],
            bundle["feature_columns"],
            bundle["scaler"],
        )
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    model = models[model_key]
    pred = int(model.predict(x_scaled)[0])
    prob = float(model.predict_proba(x_scaled)[0, 1])

    model_labels = {
        "lr": "Logistic Regression",
        "rf": "Random Forest",
        "xgb": "XGBoost",
    }

    return jsonify(
        {
            "model": model_key,
            "model_name": model_labels[model_key],
            "prediction": pred,
            "label": "Fraudulent" if pred == 1 else "Legitimate",
            "probability": prob,
            "risk_level": _risk_level(prob),
        }
    )


@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    """Run batch predictions on an uploaded CSV file (up to 5,000 rows)."""
    file = request.files.get("file")
    model_key = request.form.get("model", "rf")
    if file is None or not file.filename:
        return jsonify({"error": "Please attach a CSV file."}), 400

    bundle, _ = _ensure_artifacts()
    models = bundle["models"]
    if model_key not in models:
        return jsonify({"error": f"Unknown model '{model_key}'."}), 400

    try:
        raw_df = pd.read_csv(file, nrows=5000)
        feature_cols = bundle["feature_columns"]
        missing = [col for col in feature_cols if col not in raw_df.columns]
        if missing:
            return (
                jsonify(
                    {
                        "error": (
                            "CSV is missing required columns: "
                            + ", ".join(missing[:8])
                        )
                    }
                ),
                400,
            )

        x_scaled = raw_df[feature_cols].astype(float).copy()
        x_scaled[["Time", "Amount"]] = bundle["scaler"].transform(
            x_scaled[["Time", "Amount"]]
        )
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

    model = models[model_key]
    preds = model.predict(x_scaled)
    probs = model.predict_proba(x_scaled)[:, 1]

    results = []
    for i in range(len(raw_df)):
        results.append(
            {
                "row": i + 1,
                "time": float(raw_df.iloc[i]["Time"]),
                "amount": float(raw_df.iloc[i]["Amount"]),
                "prediction": int(preds[i]),
                "label": "Fraudulent" if int(preds[i]) == 1 else "Legitimate",
                "probability": float(probs[i]),
                "risk_level": _risk_level(float(probs[i])),
            }
        )

    flagged = [r for r in results if r["prediction"] == 1]
    results_sorted = sorted(results, key=lambda r: r["probability"], reverse=True)[:50]

    return jsonify(
        {
            "total_rows": len(raw_df),
            "flagged_count": len(flagged),
            "legit_count": len(raw_df) - len(flagged),
            "top_rows": results_sorted,
        }
    )


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    """Retrain all three models from creditcard.csv and refresh caches."""
    global _BUNDLE_CACHE, _DASHBOARD_CACHE
    with _STATE_LOCK:
        dashboard = train_and_export(DATA_PATH)
        _BUNDLE_CACHE = joblib.load(BUNDLE_PATH)
        _DASHBOARD_CACHE = dashboard
    return jsonify({"status": "ok", "models": dashboard["models"]})


if __name__ == "__main__":
    import sys
    import threading as _threading
    import webbrowser

    _ensure_artifacts()
    if "--open" in sys.argv and "--no-open" not in sys.argv:
        _threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
