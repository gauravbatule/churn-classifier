# Churn Classifier — Trained Model Served via API

A small, complete ML pipeline: train a model, save it, and serve it behind a
Flask API with input validation and basic monitoring.

## What this is (and isn't)

This closes the gap between "I understand ML fundamentals" and "I've deployed
a trained model behind an API." It is deliberately small in scope:

- **Is:** a real train/val/test split, a real scikit-learn model, real saved
  artifacts (`joblib`), a real Flask API that loads them and serves live
  predictions, basic input validation, and basic latency/error monitoring.
- **Is not:** a production deployment (no Docker, no cloud hosting, no auth,
  no persistent monitoring/database) — that's honestly out of scope for what
  I built here, and I'd say so if asked.

## Dataset

Synthetic customer-churn data, generated in `train.py` with realistic signal
built in (longer tenure and longer contracts reduce churn risk; more support
tickets and higher monthly charges increase it, plus noise). This was a
deliberate choice so the project runs standalone with no external download —
swap `load_data()` for `pd.read_csv(...)` to point it at a real dataset; the
rest of the pipeline (split → scale → train → evaluate → save) doesn't change.

## Results (from the actual run — see `metrics.json`)

- Test accuracy: **65.0%**
- Class "churn" precision: **0.59**, recall: **0.49**, F1: **0.53**
- Train/val/test split: 1400 / 300 / 300

(These numbers are honest for a synthetic dataset with a deliberately
moderate signal-to-noise ratio — a RandomForest can't do much better than
this without more signal, and that's a fine thing to say plainly if asked.)

## Setup

```bash
pip install -r requirements.txt
python train.py     # trains model, prints metrics, saves model.joblib + scaler.joblib
python app.py        # starts API on http://localhost:5000
```

## API

### `GET /health`
Returns `{"status": "ok", "model_loaded": true}` (200), or 503 if the model
failed to load.

### `POST /predict`
Request body:
```json
{
  "tenure_months": 3,
  "monthly_charges": 95.5,
  "total_charges": 286.5,
  "num_support_tickets": 5,
  "contract_type": 0
}
```
`contract_type`: 0 = month-to-month, 1 = one-year, 2 = two-year.

Response:
```json
{
  "churn_prediction": 1,
  "churn_label": "will_churn",
  "confidence": 0.8126,
  "latency_ms": 19.65
}
```

Invalid input (missing field, wrong type, out-of-range `contract_type`)
returns `400` with an error message. A server-side prediction failure
returns `500`. An unloaded model returns `503`.

### `GET /stats`
Basic in-memory monitoring — request count, error count, and p50/p95
latency over the last 500 requests. Resets on restart; not persisted. This
is intentionally basic — it demonstrates the concept (latency percentiles,
error tracking) without claiming production-grade observability.

## What I'd add next (and know I haven't)

- Jitter on any retry logic (none needed here yet — no external calls)
- Persisted/exported metrics (currently in-memory only)
- Basic drift check: comparing incoming feature distributions to the
  training distribution and flagging deviation
- Containerization if asked to ship it somewhere
