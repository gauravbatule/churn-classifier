"""
app.py — Serve the trained churn model behind a Flask API.

Endpoints:
  GET  /health   -> liveness check + whether the model loaded
  POST /predict  -> validated input -> prediction + confidence
  GET  /stats    -> basic request count + latency percentiles (p50/p95)

Run:
  python train.py   # produces model.joblib, scaler.joblib, metrics.json
  python app.py      # starts the API on http://localhost:5000
"""

import logging
import time
from collections import deque

import joblib
import numpy as np
from flask import Flask, jsonify, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

FEATURE_SPEC = {
    "tenure_months": (int, float),
    "monthly_charges": (int, float),
    "total_charges": (int, float),
    "num_support_tickets": (int, float),
    "contract_type": (int,),  # must be 0, 1, or 2
}
FEATURE_ORDER = list(FEATURE_SPEC.keys())

# --- Load model + scaler at startup (fail loudly if missing) ---
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    MODEL_LOADED = True
    logger.info("Model and scaler loaded successfully.")
except FileNotFoundError:
    model, scaler = None, None
    MODEL_LOADED = False
    logger.error(
        "model.joblib / scaler.joblib not found. Run `python train.py` first."
    )

# --- Basic in-memory monitoring (per your "monitoring basics" resume line) ---
# Deliberately simple: a rolling window of the last N request latencies.
# This is NOT production-grade monitoring (no persistence, resets on restart)
# but it is real, and it is exactly what "latency tracking (p50/p95)" means
# at a basic level -- be ready to say that plainly in an interview.
_LATENCY_WINDOW = deque(maxlen=500)
_REQUEST_COUNT = 0
_ERROR_COUNT = 0


def _validate_input(payload: dict):
    """Returns (cleaned_values_list, error_message_or_None)."""
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    missing = [f for f in FEATURE_ORDER if f not in payload]
    if missing:
        return None, f"Missing required fields: {missing}"

    values = []
    for field in FEATURE_ORDER:
        val = payload[field]
        if not isinstance(val, FEATURE_SPEC[field]) or isinstance(val, bool):
            return None, f"Field '{field}' must be numeric."
        values.append(float(val))

    contract_type = payload["contract_type"]
    if contract_type not in (0, 1, 2):
        return None, "Field 'contract_type' must be 0, 1, or 2."

    if payload["tenure_months"] < 0 or payload["monthly_charges"] < 0:
        return None, "tenure_months and monthly_charges must be non-negative."

    return values, None


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok" if MODEL_LOADED else "degraded",
            "model_loaded": MODEL_LOADED,
        }
    ), (200 if MODEL_LOADED else 503)


@app.route("/predict", methods=["POST"])
def predict():
    global _REQUEST_COUNT, _ERROR_COUNT

    if not MODEL_LOADED:
        _ERROR_COUNT += 1
        return jsonify({"error": "Model not loaded on server."}), 503

    start = time.perf_counter()

    payload = request.get_json(silent=True)
    if payload is None:
        _ERROR_COUNT += 1
        return jsonify({"error": "Request body must be valid JSON."}), 400

    values, err = _validate_input(payload)
    if err:
        _ERROR_COUNT += 1
        logger.info(f"Rejected prediction request: {err}")
        return jsonify({"error": err}), 400

    try:
        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)
        prediction = int(model.predict(X_scaled)[0])
        proba = model.predict_proba(X_scaled)[0]
        confidence = float(proba[prediction])
    except Exception as exc:  # pragma: no cover - defensive fallback
        _ERROR_COUNT += 1
        logger.exception("Prediction failed")
        return jsonify({"error": "Internal error during prediction."}), 500

    latency_ms = (time.perf_counter() - start) * 1000
    _LATENCY_WINDOW.append(latency_ms)
    _REQUEST_COUNT += 1

    logger.info(
        f"Prediction served in {latency_ms:.2f}ms "
        f"(pred={prediction}, confidence={confidence:.3f})"
    )

    return jsonify(
        {
            "churn_prediction": prediction,
            "churn_label": "will_churn" if prediction == 1 else "will_stay",
            "confidence": round(confidence, 4),
            "latency_ms": round(latency_ms, 2),
        }
    ), 200


@app.route("/stats", methods=["GET"])
def stats():
    if not _LATENCY_WINDOW:
        return jsonify(
            {"request_count": _REQUEST_COUNT, "error_count": _ERROR_COUNT, "note": "no requests yet"}
        )

    latencies = sorted(_LATENCY_WINDOW)
    p50 = latencies[int(len(latencies) * 0.50)]
    p95 = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)]

    return jsonify(
        {
            "request_count": _REQUEST_COUNT,
            "error_count": _ERROR_COUNT,
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "window_size": len(_LATENCY_WINDOW),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
