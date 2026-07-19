"""
train_ltv.py — Train a Gradient Boosting Regressor to predict Customer Lifetime Value.

LTV Definition (engineered from Telco data)
-------------------------------------------
    LTV = total_charges * (1 + loyalty_bonus) * (1 - churn_risk_discount)

Since the dataset doesn't have true LTV labels we derive a realistic proxy:
    proxy_ltv = total_charges + (avg_monthly_charges * predicted_remaining_tenure)

Where predicted_remaining_tenure is estimated from contract type & tenure.
This approach is industry-standard for datasets without explicit LTV columns.

Usage
-----
    from src.ml.train_ltv import train_ltv_model
    result = train_ltv_model()
"""
import json
import logging
from datetime import datetime
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, KFold, train_test_split

from src.config import settings
from src.database.connection import db_session
from src.database.models import Customer, ModelMetadata, ChurnScore
from src.etl.preprocess import build_feature_matrix

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ── Hyperparameter search space ───────────────────────────────────────────────
PARAM_DIST = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.15],
    "subsample": [0.7, 0.8, 0.9],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}


# ── LTV proxy engineering ─────────────────────────────────────────────────────
CONTRACT_EXPECTED_MONTHS = {
    0: 12,    # Month-to-month → assume 12 months expected
    1: 24,    # One year
    2: 48,    # Two year
}


def _compute_proxy_ltv(df: pd.DataFrame) -> pd.Series:
    """
    Compute a realistic LTV proxy from available Telco fields.

    Formula:
        remaining_tenure = max(expected_contract_months - tenure, 3)
        ltv = total_charges + (monthly_charges * remaining_tenure * loyalty_factor)

    loyalty_factor: +10% for long-tenure customers (>24 months).
    """
    # Contract encoding: 0=Month-to-month, 1=One year, 2=Two year
    contract_enc = df.get("contract", pd.Series(0, index=df.index))
    if contract_enc.dtype == object:
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        contract_enc = contract_enc.map(contract_map).fillna(0)

    expected_months = contract_enc.map(CONTRACT_EXPECTED_MONTHS).fillna(12)
    tenure = df.get("tenure", pd.Series(1, index=df.index)).clip(lower=1)
    monthly = df.get("monthly_charges", pd.Series(50, index=df.index))
    total = df.get("total_charges", pd.Series(0, index=df.index))

    remaining = (expected_months - tenure).clip(lower=3)
    loyalty_factor = np.where(tenure > 24, 1.10, 1.0)

    proxy_ltv = total + (monthly * remaining * loyalty_factor)
    return pd.Series(proxy_ltv, index=df.index, name="ltv")


# ── Data loader ───────────────────────────────────────────────────────────────
def _load_customers_from_db() -> pd.DataFrame:
    with db_session() as session:
        rows = session.query(Customer).all()

    if not rows:
        raise RuntimeError("No customer records. Run ETL first.")

    records = [
        {c.key: getattr(row, c.key) for c in Customer.__table__.columns}
        for row in rows
    ]
    return pd.DataFrame(records)


# ── Training ──────────────────────────────────────────────────────────────────
def train_ltv_model(test_size: float = 0.2, n_iter: int = 20) -> Dict[str, Any]:
    """
    Train GradientBoostingRegressor for LTV prediction.

    Returns
    -------
    dict with keys: model, rmse, mae, r2, feature_importance
    """
    # 1. Load raw data (we need pre-encoded cols for LTV computation)
    raw_df = _load_customers_from_db()

    # 2. Compute LTV proxy BEFORE encoding
    ltv_series = _compute_proxy_ltv(raw_df)

    # 3. Feature engineering (drop churn target, keep everything else)
    X, _ = build_feature_matrix(raw_df, fit_scaler=False)
    y = ltv_series.loc[X.index].values

    logger.info(
        "LTV range → min=%.2f, median=%.2f, max=%.2f",
        y.min(), np.median(y), y.max()
    )

    # 4. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # 5. Randomized search
    base_model = GradientBoostingRegressor(random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=PARAM_DIST,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=42,
    )
    logger.info("Starting RandomizedSearchCV for LTV (%d iterations) ...", n_iter)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    logger.info("Best params: %s", search.best_params_)

    # 6. Evaluate
    y_pred = best_model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    logger.info("RMSE: %.2f  |  MAE: %.2f  |  R2: %.4f", rmse, mae, r2)

    # 7. Feature importance
    feat_imp = dict(sorted(
        zip(list(X.columns), best_model.feature_importances_.tolist()),
        key=lambda x: x[1], reverse=True
    ))

    # 8. Persist model
    model_path = settings.ltv_model_path
    joblib.dump(best_model, model_path)
    logger.info("LTV model saved -> %s", model_path)

    # 9. Score all customers and write to churn_scores table
    _write_ltv_scores(raw_df, X, best_model)

    # 10. Record metadata
    version = f"v1.{datetime.utcnow().strftime('%Y%m%d%H%M')}"
    with db_session() as session:
        meta = ModelMetadata(
            model_name="ltv",
            model_version=version,
            algorithm="GradientBoostingRegressor",
            rmse=rmse,
            feature_count=len(list(X.columns)),
            training_rows=len(X_train),
            artifact_path=str(model_path),
            notes=json.dumps(search.best_params_),
        )
        session.add(meta)

    logger.info("[SUCCESS] LTV model training complete. Version: %s", version)

    return {
        "model": best_model,
        "version": version,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "feature_importance": feat_imp,
        "best_params": search.best_params_,
    }


def _ltv_segment(ltv: float, q25: float, q75: float, q90: float) -> str:
    if ltv >= q90:
        return "VIP"
    elif ltv >= q75:
        return "HIGH"
    elif ltv >= q25:
        return "MED"
    return "LOW"


def _write_ltv_scores(raw_df: pd.DataFrame, X: pd.DataFrame, model) -> None:
    """Write LTV predictions into churn_scores table using a fast Postgres bulk upsert."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    predicted_ltv = model.predict(X)
    q25, q75, q90 = np.percentile(predicted_ltv, [25, 75, 90])

    records = []
    for i, (_, row) in enumerate(raw_df.iterrows()):
        cid = row["customer_id"]
        ltv = float(predicted_ltv[i])
        seg = _ltv_segment(ltv, q25, q75, q90)

        records.append({
            "customer_id": cid,
            "churn_probability": 0.0,
            "churn_prediction": False,
            "churn_risk_tier": "UNKNOWN",
            "predicted_ltv": ltv,
            "ltv_segment": seg,
            "model_version": "v1.0",
        })

    with db_session() as session:
        stmt = pg_insert(ChurnScore).values(records)
        stmt = stmt.on_conflict_do_update(
            constraint="uq_customer_model",
            set_={
                "predicted_ltv": stmt.excluded.predicted_ltv,
                "ltv_segment": stmt.excluded.ltv_segment,
            }
        )
        session.execute(stmt)

    logger.info("Wrote LTV scores for %d customers in bulk.", len(raw_df))
