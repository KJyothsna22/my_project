"""
analytics.py — Aggregated analytics endpoints for the dashboard.
"""
import logging
from typing import Dict, List

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, case
from sqlalchemy.orm import Session

from src.api.schemas import (
    AnalyticsSummaryResponse, SummaryStats, SegmentBreakdown,
    GlobalFeatureImportance,
)
from src.database.connection import get_db
from src.database.models import Customer, ChurnScore, ModelMetadata
from src.ml.explain import get_explainer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics", tags=["Analytics"])


# ── Executive summary ─────────────────────────────────────────────────────────
@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    summary="Full analytics summary for the dashboard",
)
def get_summary(db: Session = Depends(get_db)) -> AnalyticsSummaryResponse:
    # ── Basic customer stats ───────────────────────────────────
    total = db.query(func.count(Customer.id)).scalar() or 0
    churned = db.query(func.count(Customer.id)).filter(Customer.churn == True).scalar() or 0
    churn_rate = (churned / total * 100) if total > 0 else 0.0

    avg_monthly = db.query(func.avg(Customer.monthly_charges)).scalar() or 0.0
    avg_tenure = db.query(func.avg(Customer.tenure)).scalar() or 0.0

    # ── Churn score aggregates ─────────────────────────────────
    high_risk = (
        db.query(func.count(ChurnScore.id))
        .filter(ChurnScore.churn_risk_tier == "HIGH")
        .scalar() or 0
    )
    avg_ltv = db.query(func.avg(ChurnScore.predicted_ltv)).scalar() or 0.0

    # ── LTV segments breakdown ─────────────────────────────────
    ltv_segs: List[SegmentBreakdown] = []
    for seg in ["VIP", "HIGH", "MED", "LOW"]:
        seg_count = (
            db.query(func.count(ChurnScore.id))
            .filter(ChurnScore.ltv_segment == seg)
            .scalar() or 0
        )
        seg_avg_ltv = (
            db.query(func.avg(ChurnScore.predicted_ltv))
            .filter(ChurnScore.ltv_segment == seg)
            .scalar() or 0.0
        )

        # Join with customers to get churn rate per segment
        joined = (
            db.query(Customer.churn)
            .join(ChurnScore, Customer.customer_id == ChurnScore.customer_id)
            .filter(ChurnScore.ltv_segment == seg)
            .all()
        )
        seg_churn_rate = (
            sum(1 for (c,) in joined if c) / len(joined) * 100
            if joined else 0.0
        )

        ltv_segs.append(SegmentBreakdown(
            segment=seg,
            count=seg_count,
            avg_ltv=round(float(seg_avg_ltv), 2),
            churn_rate_pct=round(seg_churn_rate, 2),
        ))

    # ── Churn risk distribution ────────────────────────────────
    risk_dist: Dict[str, int] = {}
    for tier in ["HIGH", "MEDIUM", "LOW", "UNKNOWN"]:
        cnt = (
            db.query(func.count(ChurnScore.id))
            .filter(ChurnScore.churn_risk_tier == tier)
            .scalar() or 0
        )
        risk_dist[tier] = cnt

    # ── Contract churn rates ───────────────────────────────────
    contract_types = ["Month-to-month", "One year", "Two year"]
    contract_churn: Dict[str, float] = {}
    for ct in contract_types:
        rows = db.query(Customer.churn).filter(Customer.contract == ct).all()
        if rows:
            rate = sum(1 for (c,) in rows if c) / len(rows) * 100
            contract_churn[ct] = round(rate, 2)
        else:
            contract_churn[ct] = 0.0

    # ── Revenue by LTV segment ────────────────────────────────
    revenue_by_seg: Dict[str, float] = {}
    for seg in ["VIP", "HIGH", "MED", "LOW"]:
        rev = (
            db.query(func.sum(Customer.monthly_charges))
            .join(ChurnScore, Customer.customer_id == ChurnScore.customer_id)
            .filter(ChurnScore.ltv_segment == seg)
            .scalar() or 0.0
        )
        revenue_by_seg[seg] = round(float(rev), 2)

    return AnalyticsSummaryResponse(
        summary=SummaryStats(
            total_customers=total,
            churn_rate_pct=round(churn_rate, 2),
            avg_monthly_revenue=round(float(avg_monthly), 2),
            avg_tenure_months=round(float(avg_tenure), 1),
            high_risk_count=high_risk,
            avg_ltv=round(float(avg_ltv), 2),
        ),
        ltv_segments=ltv_segs,
        churn_risk_distribution=risk_dist,
        contract_churn_rates=contract_churn,
        monthly_revenue_by_segment=revenue_by_seg,
    )


# ── SHAP Global Feature Importance ────────────────────────────────────────────
@router.get(
    "/feature-importance",
    response_model=GlobalFeatureImportance,
    summary="Global SHAP feature importance for the churn model",
)
def get_feature_importance(db: Session = Depends(get_db)) -> GlobalFeatureImportance:
    from src.etl.preprocess import build_feature_matrix
    import pandas as pd

    explainer = get_explainer()
    if explainer._explainer is None:
        raise HTTPException(
            status_code=503,
            detail="Churn model not loaded. Train it first.",
        )

    # Use a random sample of customers for speed
    rows = db.query(Customer).limit(500).all()
    if not rows:
        raise HTTPException(status_code=404, detail="No customer data in DB.")

    records = [
        {c.key: getattr(row, c.key) for c in Customer.__table__.columns}
        for row in rows
    ]
    df = pd.DataFrame(records)
    X, _ = build_feature_matrix(df, fit_scaler=False)

    importance = explainer.global_feature_importance(X, n=15)
    return GlobalFeatureImportance(features=importance, model="churn_xgboost_v1")


# ── Model metadata ────────────────────────────────────────────────────────────
@router.get(
    "/models",
    summary="List all trained model versions with metrics",
)
def list_model_versions(db: Session = Depends(get_db)):
    models = db.query(ModelMetadata).order_by(ModelMetadata.trained_at.desc()).all()
    return [
        {
            "model_name": m.model_name,
            "version": m.model_version,
            "algorithm": m.algorithm,
            "accuracy": m.accuracy,
            "roc_auc": m.roc_auc,
            "rmse": m.rmse,
            "training_rows": m.training_rows,
            "trained_at": m.trained_at.isoformat() if m.trained_at else None,
        }
        for m in models
    ]


# ── Churn trend by tenure buckets ─────────────────────────────────────────────
@router.get(
    "/churn-by-tenure",
    summary="Churn rate bucketed by customer tenure (months)",
)
def churn_by_tenure(db: Session = Depends(get_db)):
    buckets = [(0, 12), (12, 24), (24, 36), (36, 48), (48, 60), (60, 999)]
    result = []
    for low, high in buckets:
        rows = (
            db.query(Customer.churn)
            .filter(Customer.tenure >= low, Customer.tenure < high)
            .all()
        )
        total = len(rows)
        churned = sum(1 for (c,) in rows if c)
        result.append({
            "tenure_bucket": f"{low}-{min(high,72)}m",
            "total": total,
            "churned": churned,
            "churn_rate_pct": round(churned / total * 100, 2) if total else 0.0,
        })
    return result
