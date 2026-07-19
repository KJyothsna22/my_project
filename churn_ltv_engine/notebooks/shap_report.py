"""
shap_report.py — Week 2 Day 7: Generate SHAP explainability report.

Produces:
  - reports/shap/shap_summary_beeswarm.png
  - reports/shap/shap_bar_global.png
  - reports/shap/shap_waterfall_sample.png  (single customer explanation)

Usage:
    python notebooks/shap_report.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
import pandas as pd
import numpy as np

from src.etl.ingest import download_dataset, load_and_clean
from src.etl.preprocess import build_feature_matrix
from src.config import settings

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "reports" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 500   # rows to use for summary plots (for speed)


def load_data_and_model():
    if not settings.churn_model_path.exists():
        raise FileNotFoundError(
            f"Churn model not found at {settings.churn_model_path}.\n"
            "Run: python notebooks/model_comparison.py  OR  python scripts/train_models.py"
        )
    csv_path = download_dataset()
    df = load_and_clean(csv_path)
    X, y = build_feature_matrix(df, fit_scaler=False)
    model = joblib.load(settings.churn_model_path)
    return X, y, model


def main():
    print("\n" + "=" * 55)
    print("  Week 2 Day 7 - SHAP Explainability Report")
    print("=" * 55 + "\n")

    X, y, model = load_data_and_model()
    feature_names = list(X.columns)

    # Sample for speed
    idx = np.random.default_rng(42).choice(len(X), size=min(SAMPLE_SIZE, len(X)), replace=False)
    X_sample = X.iloc[idx]

    print("Computing SHAP values ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Handle list or 3D numpy array output (binary classifiers)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    # ── 1. Beeswarm summary ──────────────────────────────────
    print("  Generating beeswarm plot ...")
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        sv, X_sample,
        feature_names=feature_names,
        show=False, max_display=15,
    )
    plt.title("SHAP Feature Impact - Churn Model", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    p = OUTPUT_DIR / "shap_summary_beeswarm.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {p.name}")

    # ── 2. Global bar chart ──────────────────────────────────
    print("  Generating global importance bar chart ...")
    shap.summary_plot(
        sv, X_sample,
        feature_names=feature_names,
        plot_type="bar", show=False, max_display=15,
    )
    plt.title("Mean |SHAP| - Global Feature Importance", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    p = OUTPUT_DIR / "shap_bar_global.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {p.name}")

    # ── 3. Waterfall for a high-risk customer ────────────────
    print("  Generating waterfall plot for a sample high-risk customer ...")
    # Find the customer with highest predicted churn probability in sample
    probs = model.predict_proba(X_sample)[:, 1]
    high_risk_idx = int(np.argmax(probs))

    # Extract scalar base value for binary classifiers
    if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1:
        base_val = explainer.expected_value[1]
    else:
        base_val = explainer.expected_value

    shap_exp = shap.Explanation(
        values=sv[high_risk_idx],
        base_values=base_val,
        data=X_sample.iloc[high_risk_idx].values,
        feature_names=feature_names,
    )
    shap.plots.waterfall(shap_exp, max_display=12, show=False)
    plt.title(
        f"SHAP Waterfall - High-Risk Customer (P(churn)={probs[high_risk_idx]:.3f})",
        fontsize=13, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    p = OUTPUT_DIR / "shap_waterfall_sample.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {p.name}")

    # ── Text summary ─────────────────────────────────────────
    mean_abs_shap = np.abs(sv).mean(axis=0)
    top = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)[:10]

    print("\n  Top 10 Global Features (Mean |SHAP|):")
    print("  " + "-" * 40)
    for rank, (feat, val) in enumerate(top, 1):
        print(f"  {rank:2d}. {feat:<30} {val:.4f}")

    print(f"\n[SUCCESS] SHAP report complete. Outputs in reports/shap/")


if __name__ == "__main__":
    main()
