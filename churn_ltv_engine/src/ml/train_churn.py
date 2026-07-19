"""
train_churn.py — Train an XGBoost binary classifier to predict customer churn.

Pipeline
--------
1. Load customers from PostgreSQL.
2. Feature engineering via preprocess.py.
3. Train/test split with stratification.
4. XGBoost with Bayesian-style grid search (RandomizedSearchCV).
5. Evaluate: accuracy, ROC-AUC, classification report, confusion matrix.
6. Persist model artifact + metadata to DB.

Usage
-----
    from src.ml.train_churn import train_churn_model
    result = train_churn_model()
"""
import json
import logging
from datetime import datetime
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.config import settings
from src.database.connection import db_session
from src.database.models import Customer, ModelMetadata
from src.etl.preprocess import build_feature_matrix

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ── Hyperparameter search space ───────────────────────────────────────────────
PARAM_DIST = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.15],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.2, 0.3],
    "reg_alpha": [0, 0.01, 0.1],
    "reg_lambda": [1.0, 1.5, 2.0],
    "scale_pos_weight": [1, 2, 3],   # handles class imbalance
}


# ── Data loader ───────────────────────────────────────────────────────────────
def _load_customers_from_db() -> pd.DataFrame:
    """Query all customers with known churn labels."""
    with db_session() as session:
        rows = session.query(Customer).filter(Customer.churn.isnot(None)).all()

    if not rows:
        raise RuntimeError(
            "No customer records in DB. Run 'python scripts/run_etl.py' first."
        )

    records = [
        {c.key: getattr(row, c.key) for c in Customer.__table__.columns}
        for row in rows
    ]
    df = pd.DataFrame(records)
    logger.info("Loaded %d labelled customers from DB.", len(df))
    return df


# ── Training ──────────────────────────────────────────────────────────────────
def train_churn_model(test_size: float = 0.2, n_iter: int = 20) -> Dict[str, Any]:
    """
    Train XGBoost churn classifier.

    Returns
    -------
    dict with keys: model, accuracy, roc_auc, report, feature_importance
    """
    # 1. Load & preprocess
    df = _load_customers_from_db()
    X, y = build_feature_matrix(df, fit_scaler=True)

    if y is None or len(y) == 0:
        raise RuntimeError("No churn labels found in dataset.")

    # 2. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    logger.info("Split → train=%d, test=%d rows.", len(X_train), len(X_test))

    # 3. XGBoost base model
    base_xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    # 4. Randomized hyper-parameter search
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=base_xgb,
        param_distributions=PARAM_DIST,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=42,
    )
    logger.info("Starting RandomizedSearchCV (%d iterations) …", n_iter)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    logger.info("Best params: %s", search.best_params_)

    # 5. Evaluate
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    logger.info("Accuracy: %.4f  |  ROC-AUC: %.4f", acc, roc)

    # 6. Feature importance
    feature_names = list(X.columns)
    importances = best_model.feature_importances_
    feat_imp = dict(sorted(
        zip(feature_names, importances.tolist()),
        key=lambda x: x[1], reverse=True
    ))

    # 7. Persist model
    model_path = settings.churn_model_path
    joblib.dump(best_model, model_path)
    logger.info("Model saved → %s", model_path)

    # 8. Record metadata in DB
    version = f"v1.{datetime.utcnow().strftime('%Y%m%d%H%M')}"
    with db_session() as session:
        meta = ModelMetadata(
            model_name="churn",
            model_version=version,
            algorithm="XGBoostClassifier",
            accuracy=float(acc),
            roc_auc=float(roc),
            feature_count=len(feature_names),
            training_rows=len(X_train),
            artifact_path=str(model_path),
            notes=json.dumps(search.best_params_),
        )
        session.add(meta)

    logger.info("[SUCCESS] Churn model training complete. Version: %s", version)

    return {
        "model": best_model,
        "version": version,
        "accuracy": acc,
        "roc_auc": roc,
        "classification_report": report,
        "confusion_matrix": cm,
        "feature_importance": feat_imp,
        "best_params": search.best_params_,
    }
