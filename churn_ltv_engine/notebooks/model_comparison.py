"""
model_comparison.py — Week 2: Train & compare Logistic Regression,
Random Forest, and XGBoost classifiers.

Outputs a comparison table (precision, recall, F1, ROC-AUC) and saves
the best model as the production churn model.

Usage:
    python notebooks/model_comparison.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score,
    classification_report, confusion_matrix,
    RocCurveDisplay,
)
from xgboost import XGBClassifier

from src.etl.ingest import download_dataset, load_and_clean
from src.etl.preprocess import build_feature_matrix
from src.config import settings

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "reports" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="darkgrid", font_scale=1.1)


# ── Model definitions ─────────────────────────────────────────────────────────
MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=0.5, solver="lbfgs",
        class_weight="balanced", random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8,
        class_weight="balanced", n_jobs=-1,
        random_state=42,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=5,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=3,
        eval_metric="auc", use_label_encoder=False,
        random_state=42, n_jobs=-1, verbosity=0,
    ),
}

CV_SCORING = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


# ── Load data ─────────────────────────────────────────────────────────────────
def load_data():
    csv_path = download_dataset()
    df = load_and_clean(csv_path)
    X, y = build_feature_matrix(df, fit_scaler=True)
    return X, y


# ── Cross-validation comparison ───────────────────────────────────────────────
def run_cv_comparison(X, y) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, model in MODELS.items():
        print(f"  Cross-validating {name} …")
        scores = cross_validate(
            model, X, y, cv=cv, scoring=CV_SCORING,
            n_jobs=-1, return_train_score=False,
        )
        rows.append({
            "Model": name,
            "Accuracy":  round(scores["test_accuracy"].mean(), 4),
            "ROC-AUC":   round(scores["test_roc_auc"].mean(), 4),
            "F1-Score":  round(scores["test_f1"].mean(), 4),
            "Precision": round(scores["test_precision"].mean(), 4),
            "Recall":    round(scores["test_recall"].mean(), 4),
        })
        print(f"    ROC-AUC={rows[-1]['ROC-AUC']:.4f}  F1={rows[-1]['F1-Score']:.4f}")

    return pd.DataFrame(rows).set_index("Model")


# ── Confusion matrices ────────────────────────────────────────────────────────
def plot_confusion_matrices(X_test, y_test, trained_models: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Confusion Matrices (Hold-out Test Set)", fontsize=15, fontweight="bold")

    for ax, (name, model) in zip(axes, trained_models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            ax=ax, linewidths=0.5,
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"],
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    path = OUTPUT_DIR / "confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path.name}")


# ── ROC curves ───────────────────────────────────────────────────────────────
def plot_roc_curves(X_test, y_test, trained_models: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#2ecc71", "#e74c3c"]

    for (name, model) in trained_models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")

    path = OUTPUT_DIR / "roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path.name}")


# ── Metric bar chart ──────────────────────────────────────────────────────────
def plot_metric_comparison(results: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results.index))
    width = 0.15
    metrics = ["Accuracy", "ROC-AUC", "F1-Score", "Precision", "Recall"]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, results[metric], width, label=metric, color=color, edgecolor="white")

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results.index, fontsize=12)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Model Performance Comparison (5-Fold CV)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.5)

    path = OUTPUT_DIR / "metric_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path.name}")


# ── Feature importance (RF + XGB) ────────────────────────────────────────────
def plot_feature_importance(trained_models: dict, feature_names: list) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Feature Importances", fontsize=14, fontweight="bold")

    for ax, model_name in zip(axes, ["Random Forest", "XGBoost"]):
        model = trained_models[model_name]
        imp = model.feature_importances_
        top_idx = np.argsort(imp)[-15:]
        ax.barh(
            [feature_names[i] for i in top_idx],
            imp[top_idx],
            color="#3498db", edgecolor="white",
        )
        ax.set_title(f"{model_name} — Top 15 Features")
        ax.set_xlabel("Importance")

    path = OUTPUT_DIR / "feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path.name}")


# ── Save best model ───────────────────────────────────────────────────────────
def save_best_model(results: pd.DataFrame, trained_models: dict) -> str:
    best_name = results["ROC-AUC"].idxmax()
    best_model = trained_models[best_name]
    joblib.dump(best_model, settings.churn_model_path)
    print(f"\n  [BEST MODEL] {best_name} (ROC-AUC={results.loc[best_name,'ROC-AUC']:.4f})")
    print(f"  [SAVED] {settings.churn_model_path}")
    return best_name


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "=" * 60)
    print("  Week 2 — Multi-Model Comparison & Selection")
    print("=" * 60 + "\n")

    # Load & split
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    feature_names = list(X.columns)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows\n")

    # Cross-validate all models
    print("Running 5-Fold Cross-Validation ...")
    results = run_cv_comparison(X, y)

    print("\n" + "-" * 60)
    print("  Cross-Validation Results:")
    print("-" * 60)
    print(results.to_string())
    print("-" * 60)

    # Train on full train set for plots
    print("\nTraining on full train set for evaluation plots ...")
    trained_models = {}
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    # Plots
    print("\nGenerating comparison plots ...")
    plot_metric_comparison(results)
    plot_confusion_matrices(X_test, y_test, trained_models)
    plot_roc_curves(X_test, y_test, trained_models)
    plot_feature_importance(trained_models, feature_names)

    # Save best model
    best = save_best_model(results, trained_models)

    # Save results CSV
    csv_path = OUTPUT_DIR / "model_comparison_results.csv"
    results.to_csv(csv_path)
    print(f"  [SAVED] Results CSV -> {csv_path.name}")

    # Print classification report for best model
    best_model = trained_models[best]
    y_pred = best_model.predict(X_test)
    print(f"\n  Classification Report - {best}:")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    print(f"\n[SUCCESS] Model comparison complete. Outputs in reports/model_comparison/")


if __name__ == "__main__":
    main()
