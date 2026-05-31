"""
Phase 3 — FastAPI serving application.

Endpoints:
  POST /predict  — run inference with the latest model
  GET  /metrics  — Prometheus metrics in text format (Phase 4)
  GET  /health   — liveness probe
"""

import sys
from pathlib import Path

# Make project root importable inside the container
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from exporter.metrics import MODEL_ACCURACY, RESPONSE_DELAY
from model.train import load_latest_model, load_metadata

app = FastAPI(title="MLOps Model Server")

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    prediction: int
    confidence: float


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(
        generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    with RESPONSE_DELAY.time():
        model = load_latest_model()
        if model is None:
            raise HTTPException(status_code=503, detail="No trained model available.")

        expected = model.n_features_in_
        if len(body.features) != expected:
            raise HTTPException(
                status_code=422,
                detail=f"Model expects {expected} features, got {len(body.features)}.",
            )

        import numpy as np
        X = np.array(body.features).reshape(1, -1)
        prediction = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        confidence = float(max(proba))

        # Keep model_accuracy gauge current from persisted metadata
        meta = load_metadata()
        if meta:
            MODEL_ACCURACY.set(meta["accuracy"])

        return PredictResponse(prediction=prediction, confidence=confidence)
