"""Serve the model.  uvicorn api:app --reload   ->  http://localhost:8000/docs"""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ART = Path(os.getenv("ARTIFACTS", "artifacts"))
app = FastAPI(title="Fraud Detection API")
_bundle, _meta = None, None


def load():
    global _bundle, _meta
    if _bundle is None:
        if not (ART / "model.joblib").exists():
            raise HTTPException(503, "No model. Run: python train.py")
        _bundle = joblib.load(ART / "model.joblib")
        _meta = json.loads((ART / "meta.json").read_text())
    return _bundle, _meta


class Transaction(BaseModel):
    features: dict[str, float] = Field(..., description="V1..V28 and Amount")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    _, meta = load()
    return {k: meta[k] for k in ("model", "threshold", "resample", "test_metrics")}


@app.post("/predict")
def predict(tx: Transaction):
    bundle, meta = load()
    missing = [f for f in meta["features"] if f not in tx.features]
    if missing:
        raise HTTPException(422, f"missing features: {missing[:5]}")
    x = np.array([[tx.features[f] for f in meta["features"]]])
    score = float(bundle["model"].predict_proba(bundle["scaler"].transform(x))[0, 1])
    return {"fraud_score": round(score, 5), "is_fraud": score >= meta["threshold"], "threshold": meta["threshold"]}
