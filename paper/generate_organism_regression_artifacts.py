"""
Generates manuscript artifacts from ``data/sample_final_release/organism_regression_report.json``:
  1. Supplementary data tables (CSV + TSV) with complete regression validation metrics,
     95% bootstrap CIs, y-randomization null checks, and applicability domain parameters
     for every evaluated (organism, metric, unit) cohort.
  2. Publication-grade 4-panel distribution figure:
     ``paper/figures/18_organism_regression_metrics.png`` and ``.pdf``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "data" / "sample_final_release" / "organism_regression_report.json"
OUT_CSV = REPO_ROOT / "paper" / "supplementary_organism_regression_metrics.csv"
OUT_TSV = REPO_ROOT / "paper" / "supplementary_organism_regression_metrics.tsv"
FIG_PNG = REPO_ROOT / "paper" / "figures" / "18_organism_regression_metrics.png"
FIG_PDF = REPO_ROOT / "paper" / "figures" / "18_organism_regression_metrics.pdf"


def build_artifacts(report_path: Path = REPORT_PATH) -> Dict[str, Any]:
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)

    models_map = report.get("models") or {}
    rows: List[Dict[str, Any]] = []
    for mid, rec in models_map.items():
        h = rec.get("holdout") or {}
        ci = rec.get("holdout_ci95") or {}
        cv = rec.get("cv") or {}
        yr = rec.get("y_randomization") or {}
        nc = (rec.get("null_comparison") or {}).get("r2") or {}
        ad = rec.get("applicability_domain") or {}

        r2_ci = ci.get("r2") or [None, None]
        sp_ci = ci.get("spearman_r") or [None, None]
        rmse_ci = ci.get("rmse") or [None, None]

        rows.append({
            "target_organism": rec.get("target"),
            "metric": rec.get("metric"),
            "unit": rec.get("unit"),
            "target_scale": rec.get("target_scale"),
            "n_samples": rec.get("n_samples"),
            "n_measurements": rec.get("n_measurements"),
            "n_clusters_cdhit40": rec.get("n_clusters"),
            "n_train": rec.get("n_train"),
            "n_test": rec.get("n_test"),
            "holdout_r2": h.get("r2"),
            "holdout_r2_ci95_low": r2_ci[0],
            "holdout_r2_ci95_high": r2_ci[1],
            "holdout_spearman_rho": h.get("spearman_r"),
            "holdout_spearman_ci95_low": sp_ci[0],
            "holdout_spearman_ci95_high": sp_ci[1],
            "holdout_pearson_r": h.get("pearson_r"),
            "holdout_ccc": h.get("ccc"),
            "holdout_rmse": h.get("rmse"),
            "holdout_rmse_ci95_low": rmse_ci[0],
            "holdout_rmse_ci95_high": rmse_ci[1],
            "holdout_mae": h.get("mae"),
            "cv5_r2_mean": cv.get("r2_mean"),
            "cv5_r2_std": cv.get("r2_std"),
            "cv5_spearman_mean": cv.get("spearman_r_mean"),
            "y_rand_r2_mean": yr.get("mean_r2"),
            "y_rand_r2_std": yr.get("std_r2"),
            "null_test": nc.get("primary_test"),
            "null_pvalue": nc.get("primary_pvalue"),
            "ad_k": ad.get("k"),
            "ad_threshold": ad.get("threshold"),
            "ad_train_mean_dist": ad.get("training_mean_distance"),
            "ad_train_std_dist": ad.get("training_std_distance"),
            "quality_passed_r2_0_50": bool(rec.get("quality_passed")),
            "is_preferred_unit": bool(rec.get("is_preferred_unit")),
            "model_id": mid,
        })

    df = pd.DataFrame(rows)
    df.sort_values(
        by=["quality_passed_r2_0_50", "holdout_r2", "holdout_spearman_rho"],
        ascending=[False, False, False],
        inplace=True,
    )
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    df.to_csv(OUT_TSV, sep="\t", index=False)

    # Legends are drawn opaque and in a fixed corner; each panel below then opens enough
    # headroom above its data for the box to sit in empty space rather than over the plot.
    legend_style = dict(frameon=True, facecolor="white", framealpha=1.0,
                        edgecolor="#94a3b8", borderpad=0.5)

    # Build 4-panel distribution figure.
    #
    # Sizing is set from the 6.2 in this figure is PLACED at in the manuscript, not from the
    # canvas it is drawn on. At the original 13.5 in everything was reduced to 46% on the page,
    # putting the legends (8 and 7.5 pt) and panel D's tick labels (7.5 pt) at 3.4-3.7 pt, under
    # the 4.5 pt minimum for published artwork. Point sizes are absolute, so the drawn width is
    # cut to 11 in (56% reduction) and the few sub-floor sizes are raised; going all the way down
    # to the placed width instead made the text so large relative to the canvas that the panel
    # titles collided and panel D's organism labels ran into panel C. The extra wspace is what
    # keeps those long right-hand labels clear of the left column.
    PLACED_WIDTH_IN = 6.2
    DRAWN_WIDTH_IN = 11.0
    fig, axes = plt.subplots(2, 2, figsize=(DRAWN_WIDTH_IN, 8.0), dpi=400, facecolor="white")
    plt.subplots_adjust(wspace=0.62, hspace=0.42)

    r2 = pd.to_numeric(df["holdout_r2"], errors="coerce").dropna()
    yr_r2 = pd.to_numeric(df["y_rand_r2_mean"], errors="coerce").dropna()
    sp = pd.to_numeric(df["holdout_spearman_rho"], errors="coerce").dropna()
    rmse = pd.to_numeric(df["holdout_rmse"], errors="coerce").dropna()

    # Panel A: Real holdout R^2 vs y-randomization null R^2 distribution
    ax = axes[0, 0]
    bins_a = np.linspace(max(-1.0, float(min(r2.min(), yr_r2.min())) - 0.05), 1.0, 32)
    counts_real, _, _ = ax.hist(r2, bins=bins_a, color="#0284c7", alpha=0.78, edgecolor="white",
                                label=f"Real XGBoost (n={len(r2)})")
    counts_null, _, _ = ax.hist(yr_r2, bins=bins_a, color="#94a3b8", alpha=0.65, edgecolor="white",
                                label="y-Randomization null")
    ax.axvline(0.50, color="#dc2626", linestyle="--", linewidth=1.6, label="Reliability gate (R² = 0.50)")
    ax.axvline(float(r2.median()), color="#0f766e", linestyle=":", linewidth=1.5, label=f"Median R² = {r2.median():.3f}")
    ax.set_title("A. Cluster-Isolated Holdout R² vs. y-Randomization Null", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Holdout R² (40% CD-HIT split)")
    ax.set_ylabel("Number of cohorts")
    # Four legend rows need roughly a third of the axes height; open that above the tallest bar.
    ax.set_ylim(0, max(counts_real.max(), counts_null.max()) * 1.46)
    ax.legend(fontsize=9, loc="upper right", **legend_style)
    ax.grid(True, alpha=0.25)

    # Panel B: Holdout Spearman rho and RMSE distributions (by unit)
    ax = axes[0, 1]
    for unit_lbl, color in (("uM", "#0284c7"), ("ug/mL", "#0f766e"), ("mg/mL", "#d97706")):
        sub = pd.to_numeric(df.loc[df["unit"] == unit_lbl, "holdout_spearman_rho"], errors="coerce").dropna()
        if len(sub):
            ax.hist(sub, bins=np.linspace(-0.4, 1.0, 24), alpha=0.65, color=color, edgecolor="white",
                    label=f"{unit_lbl} (n={len(sub)}, med={sub.median():.2f})")
    ax.axvline(float(sp.median()), color="#1e293b", linestyle="--", linewidth=1.3, label=f"Overall median ρ = {sp.median():.3f}")
    ax.set_title("B. Holdout Rank Correlation (Spearman ρ) by Reported Unit", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Holdout Spearman ρ (unit-pure, metric-pure)")
    ax.set_ylabel("Number of cohorts")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.34)
    ax.legend(fontsize=9, loc="upper left", **legend_style)
    ax.grid(True, alpha=0.25)

    # Panel C: Holdout R^2 vs Sample Size (log scale) colored by unit & passing status
    ax = axes[1, 0]
    unit_colors = {"uM": "#0284c7", "ug/mL": "#0f766e", "mg/mL": "#d97706", "nM": "#7c3aed", "ng/mL": "#db2777"}
    for unit_lbl, grp in df.groupby("unit"):
        c = unit_colors.get(str(unit_lbl), "#64748b")
        passed = grp[grp["quality_passed_r2_0_50"]]
        failed = grp[~grp["quality_passed_r2_0_50"]]
        if len(failed):
            ax.scatter(failed["n_samples"], failed["holdout_r2"], s=26, alpha=0.55, color=c,
                       marker="o", edgecolors="none", label=f"{unit_lbl} (below gate)")
        if len(passed):
            ax.scatter(passed["n_samples"], passed["holdout_r2"], s=65, alpha=0.95, color=c,
                       marker="*", edgecolors="#0f172a", linewidths=0.6, label=f"{unit_lbl} (R² ≥ 0.50 published)")
    ax.axhline(0.50, color="#dc2626", linestyle="--", linewidth=1.4)
    ax.set_xscale("log")
    # The published models are the highest points and sit at the left edge, exactly where a
    # two-row legend wants to go, so the top of the axis is extended past them to make room.
    ax.set_ylim(max(-0.8, float(r2.min()) - 0.05), 2.1)
    ax.set_title("C. Holdout R² vs. Cohort Size (Never Mixing Units or Metrics)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Unique Standard Peptides per Cohort (log scale)")
    ax.set_ylabel("Holdout R²")
    ax.legend(fontsize=9, ncol=1, loc="upper left", **legend_style)
    ax.grid(True, alpha=0.25)

    # Panel D: Top 15 Organism-Metric-Unit Cohorts with 95% Bootstrap CIs
    ax = axes[1, 1]
    top = df.head(15).iloc[::-1]
    def abbreviate(organism: str) -> str:
        """:returns: "Candida albicans" as "C. albicans"; non-binomial names pass through."""
        parts = str(organism).split()
        if len(parts) >= 2 and parts[0][:1].isalpha() and parts[0][:1].isupper():
            return f"{parts[0][0]}. {' '.join(parts[1:3])}"
        return str(organism)[:22]

    labels = [f"{abbreviate(r.target_organism)} ({r.metric}, {r.unit})" for r in top.itertuples()]
    y_pos = np.arange(len(top))
    vals = top["holdout_r2"].to_numpy(dtype=float)
    ci_lo_arr = pd.to_numeric(top["holdout_r2_ci95_low"], errors="coerce").to_numpy(dtype=float)
    ci_hi_arr = pd.to_numeric(top["holdout_r2_ci95_high"], errors="coerce").to_numpy(dtype=float)
    lo = np.maximum(0.0, vals - np.where(np.isfinite(ci_lo_arr), ci_lo_arr, vals))
    hi = np.maximum(0.0, np.where(np.isfinite(ci_hi_arr), ci_hi_arr, vals) - vals)
    bar_colors = ["#0f766e" if p else "#64748b" for p in top["quality_passed_r2_0_50"]]
    ax.barh(y_pos, vals, xerr=[lo, hi], color=bar_colors, alpha=0.88, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"})
    ax.axvline(0.50, color="#dc2626", linestyle="--", linewidth=1.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Holdout R² with 95% Bootstrap CI")
    ax.set_title("D. Top 15 Organism–Metric–Unit XGBoost Regressors", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="x", alpha=0.25)

    for a in axes.ravel():
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "total_models": int(len(df)),
        "passed_r2_0_50": int(df["quality_passed_r2_0_50"].sum()),
        "r2_median": float(r2.median()),
        "r2_iqr": [float(r2.quantile(0.25)), float(r2.quantile(0.75))],
        "r2_min": float(r2.min()),
        "r2_max": float(r2.max()),
        "spearman_median": float(sp.median()),
        "spearman_iqr": [float(sp.quantile(0.25)), float(sp.quantile(0.75))],
        "rmse_median": float(rmse.median()),
        "rmse_iqr": [float(rmse.quantile(0.25)), float(rmse.quantile(0.75))],
        "yrand_r2_median": float(yr_r2.median()),
        "csv": str(OUT_CSV),
        "tsv": str(OUT_TSV),
        "png": str(FIG_PNG),
        "pdf": str(FIG_PDF),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_artifacts()
