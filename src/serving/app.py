from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from src.serving.schema import Transaction, ScoreResponse
from src.features.build_features import build_features
from src.modeling.thresholds import expected_value_threshold

MODEL_DIR = Path("models")
DECLINE_PATH = MODEL_DIR / "decline_model_calibrated.joblib"
SPEND_PATH = MODEL_DIR / "spend_model.joblib"

app = FastAPI(title="BILL DS POC: Decline + Spend Scoring")

decline_model = None
spend_model = None

@app.on_event("startup")
def load_models():
    global decline_model, spend_model
    if not DECLINE_PATH.exists() or not SPEND_PATH.exists():
        # Keep the service up, but return informative errors on requests
        decline_model, spend_model = None, None
        return
    decline_model = joblib.load(DECLINE_PATH)
    spend_model = joblib.load(SPEND_PATH)

@app.get("/health")
def health():
    return {"ok": True, "models_loaded": bool(decline_model and spend_model)}

@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction):
    if decline_model is None or spend_model is None:
        return ScoreResponse(
            p_decline=0.0,
            spend_next_30d_pred=0.0,
            decision="enqueue_review",
            reason="Models not found. Train first: python -m src.modeling.train ...",
        )

    df = pd.DataFrame([txn.model_dump()])
    # Add placeholders for columns expected by build_features targets
    df["declined"] = 0
    df["spend_next_30d"] = 0.0

    X, _, _ = build_features(df)

    p_decline = float(decline_model.predict_proba(X)[:, 1][0])
    spend_pred = float(spend_model.predict(X)[0])

    # Decision policy (demo)
    # - auto_decline if very high risk
    # - enqueue if positive expected value to intervene
    # - otherwise auto_approve
    if p_decline >= 0.85:
        decision = "auto_decline"
        reason = "Very high decline risk"
    else:
        enqueue = bool(expected_value_threshold(np.array([p_decline]), np.array([txn.amount]))[0])
        if enqueue:
            decision = "enqueue_review"
            reason = "Borderline risk and intervention has positive expected value"
        else:
            decision = "auto_approve"
            reason = "Low decline risk"

    return ScoreResponse(
        p_decline=p_decline,
        spend_next_30d_pred=spend_pred,
        decision=decision,
        reason=reason,
    )
