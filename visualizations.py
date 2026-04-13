"""
visualizations.py
==================
Dengue Outbreak Risk Prediction Project
-----------------------------------------
Generates all static analysis charts:
  1. Time series of cases for top-10 states (2019–2024)
  2. Risk level distribution (bar chart)
  3. Correlation heatmap of numeric features
  4. Year-wise total cases across India (bar chart)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_dengue.csv")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Consistent colour palette
PALETTE   = ["#2ecc71", "#f39c12", "#e74c3c"]   # Low / Medium / High
RISK_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}


def plot_time_series(df: pd.DataFrame):
    """Top 10 states by total cases — line chart."""
    totals = df.groupby("State")["Cases"].sum().nlargest(10).index
    subset = df[df["State"].isin(totals)]

    fig, ax = plt.subplots(figsize=(13, 6))
    for state, grp in subset.groupby("State"):
        grp = grp.sort_values("Year")
        ax.plot(grp["Year"], grp["Cases"], marker="o", linewidth=2, label=state)

    ax.set_title("📈 Dengue Cases (2019–2024) — Top 10 States", fontsize=15, fontweight="bold")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Reported Cases", fontsize=12)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    ax.set_xticks([2019, 2020, 2021, 2022, 2023, 2024])
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "time_series.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_risk_distribution(df: pd.DataFrame):
    """Bar chart of Low / Medium / High count."""
    counts = df["RiskLevel"].value_counts().reindex(["Low", "Medium", "High"])
    colors = [RISK_COLORS[l] for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(val), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Risk Level Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("Risk Level")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "risk_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of numeric feature columns."""
    num_cols = ["Cases", "Deaths", "DeathRate", "CaseGrowthRate",
                "MovingAvgCases", "Rainfall_mm", "Temperature_C",
                "Humidity_pct", "PopDensity", "CasesPer1000Density"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def plot_yearwise_totals(df: pd.DataFrame):
    """Year-wise total dengue cases across India."""
    yearly = df.groupby("Year")["Cases"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(yearly["Year"].astype(str), yearly["Cases"],
                  color="#3498db", edgecolor="white", linewidth=1)
    for bar, val in zip(bars, yearly["Cases"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                f"{int(val):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("India — Total Dengue Cases per Year", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Cases")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "yearwise_totals.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def run_visualizations():
    print("=" * 60)
    print("  DENGUE OUTBREAK — VISUALIZATIONS")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"[+] Generating all visualization charts...")

    plot_time_series(df)
    plot_risk_distribution(df)
    plot_correlation_heatmap(df)
    plot_yearwise_totals(df)

    print(f"\n✅ All charts saved to → outputs/")


if __name__ == "__main__":
    run_visualizations()
