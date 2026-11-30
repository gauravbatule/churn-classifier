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
from flask import Flask, jsonify, request, Response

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


_TESTER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Churn Classifier</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #f5f5f4;
    color: #1c1917;
    min-height: 100vh;
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding: 48px 16px;
  }
  .wrap { width: 100%; max-width: 400px; }
  h1 { font-size: 1.1rem; font-weight: 600; letter-spacing: -0.01em; margin-bottom: 4px; }
  .sub { font-size: 0.8rem; color: #78716c; margin-bottom: 32px; }
  .links { display: flex; gap: 8px; margin-bottom: 32px; }
  .links a {
    flex: 1; text-align: center; padding: 8px 0;
    font-size: 0.78rem; color: #57534e;
    border: 1px solid #d6d3d1; border-radius: 6px;
    text-decoration: none; transition: background 0.15s;
  }
  .links a:hover { background: #e7e5e4; }
  label { display: block; font-size: 0.78rem; color: #57534e; margin-bottom: 4px; margin-top: 16px; }
  input, select {
    width: 100%; padding: 9px 11px;
    border: 1px solid #d6d3d1; border-radius: 6px;
    font-size: 0.9rem; color: #1c1917; background: #fff;
    outline: none; transition: border 0.15s;
  }
  input:focus, select:focus { border-color: #a8a29e; }
  button {
    margin-top: 24px; width: 100%; padding: 11px;
    background: #1c1917; color: #fff;
    border: none; border-radius: 7px;
    font-size: 0.9rem; font-weight: 500;
    cursor: pointer; transition: opacity 0.15s;
  }
  button:hover { opacity: 0.85; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  .result {
    margin-top: 20px; padding: 16px;
    border-radius: 8px; font-size: 0.88rem;
    display: none; line-height: 1.6;
  }
  .churn  { background: #fef2f2; border: 1px solid #fecaca; }
  .stay   { background: #f0fdf4; border: 1px solid #bbf7d0; }
  .err    { background: #fffbeb; border: 1px solid #fde68a; }
  .verdict { font-weight: 600; font-size: 1rem; margin-bottom: 6px; }
  .verdict.churn-text { color: #dc2626; }
  .verdict.stay-text  { color: #16a34a; }
  .verdict.err-text   { color: #92400e; }
  .meta { color: #78716c; font-size: 0.78rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Churn Classifier</h1>
  <p class="sub">Predict whether a customer will churn</p>

  <div class="links">
    <a href="/health" target="_blank">/health</a>
    <a href="/stats"  target="_blank">/stats</a>
  </div>

  <label>Tenure (months)</label>
  <input type="number" id="tenure"  value="2"   min="0" max="120">

  <label>Monthly Charges</label>
  <input type="number" id="monthly" value="105" min="0">

  <label>Total Charges</label>
  <input type="number" id="total"   value="210" min="0">

  <label>Support Tickets</label>
  <input type="number" id="tickets" value="6"   min="0">

  <label>Contract Type</label>
  <select id="contract">
    <option value="0" selected>Month-to-month</option>
    <option value="1">One-year</option>
    <option value="2">Two-year</option>
  </select>

  <button id="btn" onclick="run()">Predict</button>

  <div class="result" id="result">
    <div class="verdict" id="verdict"></div>
    <div class="meta"   id="meta"></div>
  </div>
</div>

<script>
async function run() {
  const btn = document.getElementById('btn');
  btn.disabled = true; btn.textContent = 'Predicting…';

  const body = {
    tenure_months:       +document.getElementById('tenure').value,
    monthly_charges:     +document.getElementById('monthly').value,
    total_charges:       +document.getElementById('total').value,
    num_support_tickets: +document.getElementById('tickets').value,
    contract_type:       +document.getElementById('contract').value,
  };

  const resultEl  = document.getElementById('result');
  const verdictEl = document.getElementById('verdict');
  const metaEl    = document.getElementById('meta');

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const data = await res.json();

    resultEl.style.display = 'block';
    resultEl.className = 'result';

    if (!res.ok) {
      resultEl.classList.add('err');
      verdictEl.className = 'verdict err-text';
      verdictEl.textContent = 'Invalid input';
      metaEl.textContent = data.error;
    } else if (data.churn_prediction === 1) {
      resultEl.classList.add('churn');
      verdictEl.className = 'verdict churn-text';
      verdictEl.textContent = 'Will churn';
      metaEl.textContent = `Confidence ${(data.confidence*100).toFixed(1)}%  ·  ${data.latency_ms} ms`;
    } else {
      resultEl.classList.add('stay');
      verdictEl.className = 'verdict stay-text';
      verdictEl.textContent = 'Will stay';
      metaEl.textContent = `Confidence ${(data.confidence*100).toFixed(1)}%  ·  ${data.latency_ms} ms`;
    }
  } catch {
    resultEl.style.display = 'block';
    resultEl.className = 'result err';
    verdictEl.className = 'verdict err-text';
    verdictEl.textContent = 'Cannot reach server';
    metaEl.textContent = 'Make sure app.py is running.';
  } finally {
    btn.disabled = false; btn.textContent = 'Predict';
  }
}
</script>
</body>
</html>"""


@app.route("/", methods=["GET"])
def tester():
    return Response(_TESTER_HTML, mimetype="text/html")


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
