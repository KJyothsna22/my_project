"""
predict.py — /predict/* endpoints for churn and LTV predictions.
"""
import json
import logging
from typing import Optional

import joblib
import numpy as np
from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    CustomerInput, ChurnPredictionResponse, LTVPredictionResponse,
    FullPredictionResponse, BatchPredictionRequest, BatchPredictionResponse,
    SHAPFeature,
)
from src.config import settings
from src.etl.preprocess import build_inference_vector
from src.ml.explain import get_explainer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["Predictions"])

# ── Lazy model loaders ────────────────────────────────────────────────────────
_churn_model = None
_ltv_model = None


def _load_churn():
    global _churn_model
    if _churn_model is None:
        if not settings.churn_model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Churn model not trained yet. Run: python scripts/train_models.py --model churn",
            )
        _churn_model = joblib.load(settings.churn_model_path)
    return _churn_model


def _load_ltv():
    global _ltv_model
    if _ltv_model is None:
        if not settings.ltv_model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="LTV model not trained yet. Run: python scripts/train_models.py --model ltv",
            )
        _ltv_model = joblib.load(settings.ltv_model_path)
    return _ltv_model


# ── Risk tier helper ──────────────────────────────────────────────────────────
def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "HIGH"
    elif prob >= 0.40:
        return "MEDIUM"
    return "LOW"


def _ltv_segment(ltv: float) -> str:
    if ltv >= 5000:
        return "VIP"
    elif ltv >= 3000:
        return "HIGH"
    elif ltv >= 1500:
        return "MED"
    return "LOW"


# ── Single churn prediction ───────────────────────────────────────────────────
@router.post(
    "/churn",
    response_model=ChurnPredictionResponse,
    summary="Predict churn probability for one customer",
    description=(
        "Takes raw customer fields and returns churn probability, risk tier, "
        "and top SHAP feature attributions explaining the prediction."
    ),
)
def predict_churn(customer: CustomerInput) -> ChurnPredictionResponse:
    model = _load_churn()
    explainer = get_explainer()

    X = build_inference_vector(customer.model_dump())
    prob = float(model.predict_proba(X)[0][1])
    pred = prob >= 0.5

    # SHAP explanations
    shap_features = explainer.top_features(X, n=5)
    shap_list = [SHAPFeature(**f) for f in shap_features]

    return ChurnPredictionResponse(
        customer_id=customer.customer_id,
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        churn_risk_tier=_risk_tier(prob),
        confidence_pct=round(max(prob, 1 - prob) * 100, 1),
        shap_top_features=shap_list,
        model_version="v1.0",
    )


# ── Single LTV prediction ─────────────────────────────────────────────────────
@router.post(
    "/ltv",
    response_model=LTVPredictionResponse,
    summary="Predict Customer Lifetime Value for one customer",
)
def predict_ltv(customer: CustomerInput) -> LTVPredictionResponse:
    model = _load_ltv()
    X = build_inference_vector(customer.model_dump())
    ltv = float(model.predict(X)[0])

    return LTVPredictionResponse(
        customer_id=customer.customer_id,
        predicted_ltv=round(ltv, 2),
        ltv_segment=_ltv_segment(ltv),
        model_version="v1.0",
    )


# ── Combined prediction ───────────────────────────────────────────────────────
@router.post(
    "/full",
    response_model=FullPredictionResponse,
    summary="Combined churn + LTV prediction in one call",
)
def predict_full(customer: CustomerInput) -> FullPredictionResponse:
    return FullPredictionResponse(
        churn=predict_churn(customer),
        ltv=predict_ltv(customer),
    )


# ── Batch prediction ──────────────────────────────────────────────────────────
@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Batch predict churn + LTV for up to 500 customers",
)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    results = []
    failed = 0

    for customer in request.customers:
        try:
            result = predict_full(customer)
            results.append(result)
        except Exception as exc:
            logger.warning("Failed prediction for %s: %s", customer.customer_id, exc)
            failed += 1

    return BatchPredictionResponse(
        results=results,
        processed=len(results),
        failed=failed,
    )
