"""
SQLAlchemy ORM models — one table per domain entity.

Tables
------
customers       : Raw ingested customer records (from Telco CSV)
churn_scores    : Model predictions per customer (churn + LTV)
model_metadata  : Version tracking for deployed model artifacts
"""
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer,
    String, Text, UniqueConstraint, func,
)

from src.database.connection import Base


# ── 1. Customers ──────────────────────────────────────────────────────────────
class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(50), unique=True, nullable=False, index=True)

    # Demographics
    gender = Column(String(10))
    senior_citizen = Column(Boolean, default=False)
    partner = Column(Boolean, default=False)
    dependents = Column(Boolean, default=False)

    # Account info
    tenure = Column(Integer)                      # months with company
    contract = Column(String(30))                 # Month-to-month / One year / Two year
    paperless_billing = Column(Boolean, default=False)
    payment_method = Column(String(50))

    # Charges
    monthly_charges = Column(Float)
    total_charges = Column(Float)

    # Services
    phone_service = Column(Boolean, default=False)
    multiple_lines = Column(String(20))
    internet_service = Column(String(30))
    online_security = Column(String(20))
    online_backup = Column(String(20))
    device_protection = Column(String(20))
    tech_support = Column(String(20))
    streaming_tv = Column(String(20))
    streaming_movies = Column(String(20))

    # Target label (ground truth from dataset)
    churn = Column(Boolean, nullable=True)

    # Audit
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    def __repr__(self) -> str:
        return f"<Customer id={self.customer_id} churn={self.churn}>"


# ── 2. Churn & LTV Predictions ────────────────────────────────────────────────
class ChurnScore(Base):
    __tablename__ = "churn_scores"
    __table_args__ = (
        UniqueConstraint("customer_id", "model_version", name="uq_customer_model"),
    )

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(50), nullable=False, index=True)

    # Churn prediction
    churn_probability = Column(Float, nullable=False)   # 0.0 – 1.0
    churn_prediction = Column(Boolean, nullable=False)  # threshold @ 0.5
    churn_risk_tier = Column(String(10))                # LOW / MEDIUM / HIGH

    # LTV prediction
    predicted_ltv = Column(Float, nullable=True)        # USD
    ltv_segment = Column(String(10))                    # LOW / MED / HIGH / VIP

    # Explainability: top 3 SHAP features stored as JSON text
    shap_top_features = Column(Text, nullable=True)

    # Model tracking
    model_version = Column(String(30), default="v1.0")
    scored_at = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return (
            f"<ChurnScore customer={self.customer_id} "
            f"prob={self.churn_probability:.3f} ltv={self.predicted_ltv}>"
        )


# ── 3. Model Metadata ─────────────────────────────────────────────────────────
class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(50), nullable=False)       # churn / ltv
    model_version = Column(String(30), nullable=False)
    algorithm = Column(String(50))                        # XGBoost / GradientBoosting
    accuracy = Column(Float, nullable=True)
    roc_auc = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)
    feature_count = Column(Integer, nullable=True)
    training_rows = Column(Integer, nullable=True)
    artifact_path = Column(String(255))
    trained_at = Column(DateTime, server_default=func.now())
    notes = Column(Text, nullable=True)

    def __repr__(self) -> str:
        return f"<ModelMetadata {self.model_name} {self.model_version}>"
