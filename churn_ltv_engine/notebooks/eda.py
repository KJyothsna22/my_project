"""
eda.py — Week 1: Exploratory Data Analysis for the Telco Churn Dataset.

Generates plots and a summary report saved to reports/eda_output/

Usage:
    python notebooks/eda.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script mode

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
import numpy as np

from src.config import settings
from src.etl.ingest import download_dataset, load_and_clean

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "reports" / "eda_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.15)
PALETTE = {"Churned": "#e74c3c", "Retained": "#2ecc71"}
FIG_SIZE = (14, 6)


def save(fig, name: str) -> None:
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {path.name}")


# ── Load data ─────────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    csv_path = download_dataset()
    df = load_and_clean(csv_path)
    df["churn_label"] = df["churn"].map({True: "Churned", False: "Retained"})
    return df


# ── 1. Dataset Overview ───────────────────────────────────────────────────────
def plot_churn_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
    fig.suptitle("Churn Distribution Overview", fontsize=16, fontweight="bold")

    # Pie chart
    counts = df["churn_label"].value_counts()
    axes[0].pie(
        counts,
        labels=counts.index,
        colors=[PALETTE["Churned"], PALETTE["Retained"]],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[0].set_title("Overall Churn Rate")

    # Bar chart
    sns.countplot(
        data=df, x="churn_label",
        palette={"Churned": "#e74c3c", "Retained": "#2ecc71"},
        ax=axes[1], edgecolor="white",
    )
    axes[1].set_title("Churn Count")
    axes[1].set_xlabel("")
    for bar in axes[1].patches:
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{int(bar.get_height()):,}",
            ha="center", fontweight="bold",
        )

    save(fig, "01_churn_distribution")


# ── 2. Tenure vs Churn ────────────────────────────────────────────────────────
def plot_tenure_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
    fig.suptitle("Customer Tenure vs Churn", fontsize=16, fontweight="bold")

    sns.histplot(
        data=df, x="tenure", hue="churn_label",
        palette=PALETTE, bins=30, kde=True, ax=axes[0],
    )
    axes[0].set_title("Tenure Distribution by Churn")
    axes[0].set_xlabel("Tenure (months)")

    # Box plot
    sns.boxplot(
        data=df, x="churn_label", y="tenure",
        palette={"Churned": "#e74c3c", "Retained": "#2ecc71"},
        ax=axes[1],
    )
    axes[1].set_title("Tenure Spread by Churn")
    axes[1].set_xlabel("")

    save(fig, "02_tenure_vs_churn")


# ── 3. Contract Type vs Churn ─────────────────────────────────────────────────
def plot_contract_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
    fig.suptitle("Contract Type Analysis", fontsize=16, fontweight="bold")

    sns.countplot(
        data=df, x="contract", hue="churn_label",
        palette=PALETTE, ax=axes[0], edgecolor="white",
    )
    axes[0].set_title("Churn Count by Contract Type")
    axes[0].set_xlabel("Contract Type")
    axes[0].tick_params(axis="x", rotation=15)

    # Churn rate per contract
    rate = df.groupby("contract")["churn"].mean() * 100
    axes[1].bar(rate.index, rate.values, color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
    axes[1].set_title("Churn Rate (%) by Contract")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=15)
    for i, v in enumerate(rate.values):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

    save(fig, "03_contract_vs_churn")


# ── 4. Monthly Charges vs Churn ───────────────────────────────────────────────
def plot_charges_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
    fig.suptitle("Charges vs Churn", fontsize=16, fontweight="bold")

    sns.violinplot(
        data=df, x="churn_label", y="monthly_charges",
        palette={"Churned": "#e74c3c", "Retained": "#2ecc71"},
        ax=axes[0], inner="quartile",
    )
    axes[0].set_title("Monthly Charges Distribution")
    axes[0].set_xlabel("")

    sns.scatterplot(
        data=df.sample(min(1000, len(df))),
        x="tenure", y="monthly_charges", hue="churn_label",
        palette=PALETTE, alpha=0.6, ax=axes[1],
    )
    axes[1].set_title("Tenure vs Monthly Charges (sample)")

    save(fig, "04_charges_vs_churn")


# ── 5. Internet Service vs Churn ──────────────────────────────────────────────
def plot_internet_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
    fig.suptitle("Internet Service vs Churn", fontsize=16, fontweight="bold")

    sns.countplot(
        data=df, x="internet_service", hue="churn_label",
        palette=PALETTE, ax=axes[0], edgecolor="white",
    )
    axes[0].set_title("Count by Internet Service")
    axes[0].set_xlabel("")

    rate = df.groupby("internet_service")["churn"].mean() * 100
    colors = ["#3498db", "#e74c3c", "#95a5a6"]
    axes[1].barh(rate.index, rate.values, color=colors, edgecolor="white")
    axes[1].set_title("Churn Rate by Internet Service")
    axes[1].set_xlabel("Churn Rate (%)")
    for i, v in enumerate(rate.values):
        axes[1].text(v + 0.3, i, f"{v:.1f}%", va="center", fontweight="bold")

    save(fig, "05_internet_service_vs_churn")


# ── 6. Correlation Heatmap ────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_cols = ["tenure", "monthly_charges", "total_charges", "churn",
                    "senior_citizen", "partner", "dependents", "phone_service",
                    "paperless_billing"]
    corr_df = df[[c for c in numeric_cols if c in df.columns]].copy()
    corr_df = corr_df.apply(pd.to_numeric, errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    mask = np.triu(np.ones_like(corr_df.corr(), dtype=bool))
    sns.heatmap(
        corr_df.corr(), mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, linewidths=0.5,
        square=True, ax=ax, cbar_kws={"shrink": 0.8},
    )
    save(fig, "06_correlation_heatmap")


# ── 7. Payment Method vs Churn ────────────────────────────────────────────────
def plot_payment_churn(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.suptitle("Payment Method vs Churn", fontsize=16, fontweight="bold")

    rate = df.groupby("payment_method")["churn"].mean() * 100
    colors = sns.color_palette("muted", len(rate))
    bars = ax.barh(rate.index, rate.values, color=colors, edgecolor="white")
    ax.set_xlabel("Churn Rate (%)")
    for i, v in enumerate(rate.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontweight="bold")

    save(fig, "07_payment_vs_churn")


# ── 8. Summary statistics text report ────────────────────────────────────────
def generate_text_report(df: pd.DataFrame) -> None:
    report_path = OUTPUT_DIR / "eda_summary.txt"
    total = len(df)
    churned = df["churn"].sum()
    retained = total - churned

    lines = [
        "=" * 60,
        "  TELCO CUSTOMER CHURN — EDA SUMMARY REPORT",
        "=" * 60,
        f"\nDataset Shape       : {df.shape[0]:,} rows × {df.shape[1]} columns",
        f"Total Customers     : {total:,}",
        f"Churned             : {churned:,}  ({churned/total*100:.1f}%)",
        f"Retained            : {retained:,}  ({retained/total*100:.1f}%)",
        "",
        "── Numeric Summary ─────────────────────────────────",
        df[["tenure", "monthly_charges", "total_charges"]].describe().to_string(),
        "",
        "── Missing Values ──────────────────────────────────",
        df.isnull().sum()[df.isnull().sum() > 0].to_string() or "  None found",
        "",
        "── Churn Rate by Contract ──────────────────────────",
        (df.groupby("contract")["churn"].mean() * 100).round(2).to_string(),
        "",
        "── Churn Rate by Internet Service ──────────────────",
        (df.groupby("internet_service")["churn"].mean() * 100).round(2).to_string(),
        "",
        "── Churn Rate by Payment Method ────────────────────",
        (df.groupby("payment_method")["churn"].mean() * 100).round(2).to_string(),
        "",
        "── Average Tenure (months) by Churn ────────────────",
        df.groupby("churn_label")["tenure"].mean().round(1).to_string(),
        "=" * 60,
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [SAVED] Text report -> {report_path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "=" * 55)
    print("  Week 1 — Exploratory Data Analysis")
    print("=" * 55)
    print(f"\nOutput directory: {OUTPUT_DIR}\n")

    df = load_data()
    print(f"Loaded {len(df):,} rows.\n")

    print("Generating plots ...")
    plot_churn_distribution(df)
    plot_tenure_churn(df)
    plot_contract_churn(df)
    plot_charges_churn(df)
    plot_internet_churn(df)
    plot_correlation_heatmap(df)
    plot_payment_churn(df)
    generate_text_report(df)

    print(f"\n[SUCCESS] EDA complete. {len(list(OUTPUT_DIR.iterdir()))} files saved to reports/eda_output/")


if __name__ == "__main__":
    main()
