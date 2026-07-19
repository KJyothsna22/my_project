"""
schemas.py — Pydantic v2 request/response models for FastAPI endpoints.

All I/O validation, serialization, and OpenAPI doc generation flows
through these schemas — never raw dicts.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict


# ── Shared ────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime


# ── Customer Input (for prediction endpoints) ─────────────────────────────────
class CustomerInput(BaseModel):
    """Raw customer fields — mirrors the Telco dataset columns."""
    model_config = ConfigDict(populate_by_name=True)

    customer_id: Optional[str] = Field(None, description="Optional customer ID for tracing.")

    # Demographics
    gender: str = Field(..., examples=["Male", "Female"])
    senior_citizen: bool = Field(..., examples=[False])
    partner: bool = Field(..., examples=[True])
    dependents: bool = Field(..., examples=[False])

    # Account
    tenure: int = Field(..., ge=0, le=120, description="Months with company.")
    contract: str = Field(..., examples=["Month-to-month", "One year", "Two year"])
    paperless_billing: bool = Field(..., examples=[True])
    payment_method: str = Field(
        ...,
        examples=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    # Charges
    monthly_charges: float = Field(..., ge=0, description="USD monthly charges.")
    total_charges: float = Field(..., ge=0, description="USD cumulative charges.")

    # Services
    phone_service: bool = Field(..., examples=[True])
    multiple_lines: str = Field(..., examples=["No", "Yes", "No phone service"])
    internet_service: str = Field(..., examples=["DSL", "Fiber optic", "No"])
    online_security: str = Field(..., examples=["Yes", "No", "No internet service"])
    online_backup: str = Field(..., examples=["Yes", "No", "No internet service"])
    device_protection: str = Field(..., examples=["Yes", "No", "No internet service"])
    tech_support: str = Field(..., examples=["Yes", "No", "No internet service"])
    streaming_tv: str = Field(..., examples=["Yes", "No", "No internet service"])
    streaming_movies: str = Field(..., examples=["Yes", "No", "No internet service"])


# ── Churn Prediction Response ─────────────────────────────────────────────────
class SHAPFeature(BaseModel):
    feature: str
    shap_value: float
    direction: str  # "increases_churn" | "decreases_churn"


class ChurnPredictionResponse(BaseModel):
    customer_id: Optional[str]
    churn_probability: float = Field(..., description="Probability of churn (0–1).")
    churn_prediction: bool = Field(..., description="True if churn predicted (threshold=0.5).")
    churn_risk_tier: str = Field(..., description="LOW | MEDIUM | HIGH")
    confidence_pct: float = Field(..., description="Confidence percentage (0–100).")
    shap_top_features: List[SHAPFeature] = Field(
        default_factory=list, description="Top SHAP features driving this prediction."
    )
    model_version: str


# ── LTV Prediction Response ───────────────────────────────────────────────────
class LTVPredictionResponse(BaseModel):
    customer_id: Optional[str]
    predicted_ltv: float = Field(..., description="Predicted Customer Lifetime Value in USD.")
    ltv_segment: str = Field(..., description="LOW | MED | HIGH | VIP")
    model_version: str


# ── Combined Prediction Response ──────────────────────────────────────────────
class FullPredictionResponse(BaseModel):
    churn: ChurnPredictionResponse
    ltv: LTVPredictionResponse


# ── Customer DB response ──────────────────────────────────────────────────────
class CustomerResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_id: str
    gender: Optional[str]
    senior_citizen: Optional[bool]
    tenure: Optional[int]
    contract: Optional[str]
    monthly_charges: Optional[float]
    total_charges: Optional[float]
    internet_service: Optional[str]
    churn: Optional[bool]
    created_at: Optional[datetime]


class CustomerListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    customers: List[CustomerResponse]


# ── ChurnScore DB response ────────────────────────────────────────────────────
class ChurnScoreResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    customer_id: str
    churn_probability: float
    churn_prediction: bool
    churn_risk_tier: Optional[str]
    predicted_ltv: Optional[float]
    ltv_segment: Optional[str]
    model_version: str
    scored_at: Optional[datetime]


# ── Analytics ─────────────────────────────────────────────────────────────────
class SummaryStats(BaseModel):
    total_customers: int
    churn_rate_pct: float
    avg_monthly_revenue: float
    avg_tenure_months: float
    high_risk_count: int
    avg_ltv: float


class SegmentBreakdown(BaseModel):
    segment: str
    count: int
    avg_ltv: float
    churn_rate_pct: float


class AnalyticsSummaryResponse(BaseModel):
    summary: SummaryStats
    ltv_segments: List[SegmentBreakdown]
    churn_risk_distribution: Dict[str, int]
    contract_churn_rates: Dict[str, float]
    monthly_revenue_by_segment: Dict[str, float]


class GlobalFeatureImportance(BaseModel):
    features: Dict[str, float]
    model: str


# ── Batch prediction ──────────────────────────────────────────────────────────
class BatchPredictionRequest(BaseModel):
    customers: List[CustomerInput] = Field(..., max_length=500)


class BatchPredictionResponse(BaseModel):
    results: List[FullPredictionResponse]
    processed: int
    failed: int
