"""
train_models.py — Orchestrate training of both churn and LTV models.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --model churn
    python scripts/train_models.py --model ltv
    python scripts/train_models.py --n-iter 30
"""
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ml.train_churn import train_churn_model
from src.ml.train_ltv import train_ltv_model


def _banner(title: str) -> None:
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Churn & LTV prediction models.")
    parser.add_argument(
        "--model", choices=["churn", "ltv", "all"], default="all",
        help="Which model to train (default: all)."
    )
    parser.add_argument(
        "--n-iter", type=int, default=20,
        help="Number of RandomizedSearchCV iterations (default: 20)."
    )
    args = parser.parse_args()

    # ── Churn model ───────────────────────────────────────────
    if args.model in ("churn", "all"):
        _banner("Training Churn Classifier (XGBoost)")
        t0 = time.time()
        result = train_churn_model(n_iter=args.n_iter)
        elapsed = time.time() - t0

        print(f"\n[RESULTS] Churn Model Results ({elapsed:.1f}s)")
        print(f"    Version  : {result['version']}")
        print(f"    Accuracy : {result['accuracy']:.4f}")
        print(f"    ROC-AUC  : {result['roc_auc']:.4f}")
        print("\n    Top 5 Features by Importance:")
        for i, (feat, imp) in enumerate(list(result["feature_importance"].items())[:5], 1):
            print(f"      {i}. {feat:<30} {imp:.4f}")

    # ── LTV model ─────────────────────────────────────────────
    if args.model in ("ltv", "all"):
        _banner("Training LTV Regressor (GradientBoosting)")
        t0 = time.time()
        result = train_ltv_model(n_iter=args.n_iter)
        elapsed = time.time() - t0

        print(f"\n[RESULTS] LTV Model Results ({elapsed:.1f}s)")
        print(f"    Version  : {result['version']}")
        print(f"    RMSE     : ${result['rmse']:,.2f}")
        print(f"    MAE      : ${result['mae']:,.2f}")
        print(f"    R2       : {result['r2']:.4f}")
        print("\n    Top 5 Features by Importance:")
        for i, (feat, imp) in enumerate(list(result["feature_importance"].items())[:5], 1):
            print(f"      {i}. {feat:<30} {imp:.4f}")

    print("\n[SUCCESS] All models trained and saved successfully.")


if __name__ == "__main__":
    main()
