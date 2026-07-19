"""
preprocess.py — Feature engineering for ML training and inference.

Transforms raw customer data (from DB rows or DataFrames) into a
numeric feature matrix ready for XGBoost / Scikit-Learn models.

Exports
-------
build_feature_matrix(df)  → X (pd.DataFrame), y (pd.Series | None)
load_scaler()             → fitted StandardScaler
build_inference_vector(customer_dict) → np.ndarray  (single row)
"""
import json
import logging
from pathlib import Path
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import settings

logger = logging.getLogger(__name__)

# ── Categorical column definitions ────────────────────────────────────────────
BINARY_YES_NO_COLS = [
    "multiple_lines", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
]

ORDINAL_MAP = {
    "contract": {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "internet_service": {"No": 0, "DSL": 1, "Fiber optic": 2},
    "payment_method": {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3,
    },
}

NUMERIC_COLS = ["tenure", "monthly_charges", "total_charges"]
BOOL_COLS = ["senior_citizen", "partner", "dependents", "phone_service", "paperless_billing"]


# ── Feature engineering helpers ───────────────────────────────────────────────
def _encode_binary_yes_no(df: pd.DataFrame) -> pd.DataFrame:
    """Map 'Yes'→1, 'No'→0, 'No phone/internet service'→0."""
    for col in BINARY_YES_NO_COLS:
        if col in df.columns:
            df[col] = (
                df[col].str.strip().str.lower()
                .map({"yes": 1, "no": 0, "no phone service": 0, "no internet service": 0})
                .fillna(0)
                .astype(int)
            )
    return df


def _encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    if "gender" in df.columns:
        df["gender"] = (df["gender"].str.lower() == "male").astype(int)
    return df


def _encode_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    for col, mapping in ORDINAL_MAP.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)
    return df


def _cast_bools(df: pd.DataFrame) -> pd.DataFrame:
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(int)
    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features that improve model signal."""
    df = df.copy()
    # Revenue per month of tenure
    df["avg_monthly_spend"] = (
        df["total_charges"] / (df["tenure"].replace(0, 1))
    )
    # Ratio of monthly charges vs avg spend (captures price increases)
    df["charge_trend"] = df["monthly_charges"] / (df["avg_monthly_spend"] + 1e-6)
    # Number of add-on services subscribed
    service_cols = [c for c in BINARY_YES_NO_COLS if c in df.columns]
    df["service_count"] = df[service_cols].sum(axis=1)
    return df


# ── Public API ────────────────────────────────────────────────────────────────
FEATURE_COLUMNS: Optional[list] = None   # populated after first build


def build_feature_matrix(
    df: pd.DataFrame,
    fit_scaler: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    df          : Raw customer DataFrame (from DB query or CSV).
    fit_scaler  : If True, fit a new StandardScaler and save it.

    Returns
    -------
    X : Feature DataFrame (numeric, ready for model).
    y : Series of churn labels (bool) if 'churn' column present, else None.
    """
    global FEATURE_COLUMNS

    df = df.copy()

    # Extract target before transforms
    y: Optional[pd.Series] = None
    if "churn" in df.columns:
        y = df["churn"].astype(int)
        df.drop(columns=["churn"], inplace=True)

    # Drop ID / audit columns
    drop_cols = ["id", "customer_id", "created_at", "updated_at"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Encoding
    df = _encode_gender(df)
    df = _encode_binary_yes_no(df)
    df = _encode_ordinals(df)
    df = _cast_bools(df)
    df = _engineer_features(df)

    # Ensure all numeric
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Scale numeric features
    scaler_path = settings.scaler_path
    if fit_scaler:
        scaler = StandardScaler()
        scale_targets = [c for c in NUMERIC_COLS + ["avg_monthly_spend", "charge_trend"] if c in df.columns]
        df[scale_targets] = scaler.fit_transform(df[scale_targets])
        joblib.dump(scaler, scaler_path)
        logger.info("Scaler fitted & saved → %s", scaler_path)
    elif scaler_path.exists():
        scaler = joblib.load(scaler_path)
        scale_targets = [c for c in NUMERIC_COLS + ["avg_monthly_spend", "charge_trend"] if c in df.columns]
        df[scale_targets] = scaler.transform(df[scale_targets])

    FEATURE_COLUMNS = list(df.columns)
    # Save feature names for inference alignment
    joblib.dump(FEATURE_COLUMNS, settings.feature_names_path)

    return df, y


def build_inference_vector(customer_dict: dict) -> np.ndarray:
    """
    Build a single-row feature array for a live prediction request.
    Aligns columns with the training schema.
    """
    feature_names = joblib.load(settings.feature_names_path)
    df = pd.DataFrame([customer_dict])
    X, _ = build_feature_matrix(df, fit_scaler=False)

    # Align to training columns (add missing cols as 0)
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names]
    return X.values
