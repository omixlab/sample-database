#!/usr/bin/env python3
"""
Builds the Supporting Information data tables for the JCIM manuscript.

Each table is written to ``paper/supplementary/`` as CSV, derived directly from the
release evaluation artifacts in ``data/sample_final_release/`` so that every number in
the Supporting Information traces to a build artifact rather than to transcription.

Run:  python paper/generate_si_tables.py
"""
import csv
import json
import os
import shutil
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
RELEASE = REPO_DIR / "data" / "sample_final_release"
OUT_DIR = PAPER_DIR / "supplementary"


def _load(name):
    with open(RELEASE / f"{name}.json", encoding="utf-8") as fh:
        return json.load(fh)


def _r(value, places=4):
    """Rounds a float for publication without turning None into a fake zero."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return round(float(value), places)
    return value


def _ci(block, key):
    lo_hi = (block or {}).get(key) or [None, None]
    return _r(lo_hi[0]), _r(lo_hi[1])


def write_table(filename, header, rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {path.name}: {len(rows)} rows")
    return path


def table_s1():
    """Table S1 is produced by generate_organism_regression_artifacts.py; copy it in."""
    src = PAPER_DIR / "supplementary_organism_regression_metrics.csv"
    if not src.exists():
        print("  WARNING: organism regression metrics missing; run "
              "generate_organism_regression_artifacts.py first")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / "Table_S1_organism_regression_135_cohorts.csv"
    shutil.copyfile(src, dst)
    with open(dst, encoding="utf-8") as fh:
        n = sum(1 for _ in fh) - 1
    print(f"  {dst.name}: {n} rows")


def table_s2():
    """Every supervised FLAML/XGBoost namespace in the rollout, with its serving outcome."""
    completed = _load("flaml_rollout_progress")["completed"]
    rows = []
    for namespace in sorted(completed):
        e = completed[namespace]
        h = e.get("holdout") or {}
        ci = e.get("holdout_ci95") or {}
        passed = bool(e.get("quality_passed"))
        failures = "; ".join(e.get("quality_failures") or [])
        # The one served model, the 23 that passed ranking gates but were withdrawn for
        # prior-shift miscalibration, and the 9 that failed the gates outright.
        if not passed:
            outcome = "failed statistical gate"
        elif namespace == "antibacterial/general/any/classification":
            outcome = "served"
        else:
            outcome = "withdrawn (prior-shift miscalibration)"
        roc_lo, roc_hi = _ci(ci, "roc_auc")
        pre_lo, pre_hi = _ci(ci, "precision")
        rows.append([
            namespace, outcome, _r(e.get("threshold")),
            _r(h.get("roc_auc")), roc_lo, roc_hi,
            _r(h.get("average_precision")),
            _r(h.get("precision")), pre_lo, pre_hi,
            _r(h.get("recall")), _r(h.get("specificity")),
            _r(h.get("f1")), _r(h.get("mcc")), _r(h.get("brier")),
            _r(h.get("balanced_accuracy")), _r(h.get("accuracy")),
            passed, failures,
        ])
    write_table(
        "Table_S2_supervised_model_rollout_33_namespaces.csv",
        ["namespace", "serving_outcome", "calibrated_threshold",
         "holdout_roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high",
         "holdout_average_precision",
         "holdout_precision", "precision_ci95_low", "precision_ci95_high",
         "holdout_recall", "holdout_specificity", "holdout_f1", "holdout_mcc",
         "holdout_brier", "holdout_balanced_accuracy", "holdout_accuracy",
         "quality_gate_passed", "quality_gate_failures"],
        rows)


def table_s3():
    """Out-of-fold kNN classification validation: every activity class and target."""
    d = _load("knn_annotation_validation")
    rows = []
    for section, label in (("activity_classes", "activity class"),
                           ("biological_targets", "biological target")):
        for e in d.get(section, []):
            roc_lo, roc_hi = _ci(e, "roc_auc_ci95")
            pr_lo, pr_hi = _ci(e, "pr_auc_ci95")
            yr = e.get("y_randomization") or {}
            rows.append([
                label, e.get("name"), e.get("n_evaluated"), e.get("n_positives"),
                _r(e.get("prevalence")),
                _r(e.get("roc_auc")), roc_lo, roc_hi,
                _r(e.get("pr_auc")), pr_lo, pr_hi,
                _r(e.get("brier_score")), _r(e.get("ece")),
                _r(e.get("uniform_knn_roc_auc")), _r(e.get("uniform_knn_pr_auc")),
                _r(e.get("uniform_knn_brier")),
                _r(yr.get("mean_roc_auc") if isinstance(yr, dict) else None),
                _r(yr.get("p_value") if isinstance(yr, dict) else None, 8),
            ])
    write_table(
        "Table_S3_knn_classification_validation.csv",
        ["endpoint_kind", "endpoint", "n_evaluated", "n_positives", "prevalence",
         "roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high",
         "pr_auc", "pr_auc_ci95_low", "pr_auc_ci95_high",
         "brier_score", "ece",
         "uniform_knn_roc_auc", "uniform_knn_pr_auc", "uniform_knn_brier",
         "y_randomization_mean_roc_auc", "y_randomization_p"],
        rows)


def table_s4():
    """Out-of-fold kNN quantitative potency: full cohort and high-trust gated subset."""
    d = _load("knn_annotation_validation")
    rows = []
    for e in d.get("quantitative_potency", []):
        f = e.get("full_coverage") or {}
        g = e.get("high_trust_selective") or {}
        rows.append([
            e.get("endpoint"), e.get("target"), e.get("metric"),
            e.get("n_measured"), e.get("n_evaluable"),
            _r(f.get("mae")), _r(f.get("rmse")), _r(f.get("r2")),
            _r(f.get("spearman_rho")), _r(f.get("spearman_p"), 8), _r(f.get("pearson_r")),
            _r(f.get("pi90_coverage")), _r(f.get("pi90_mean_width")),
            _r(f.get("error_uncertainty_spearman")), _r(f.get("error_uncertainty_p"), 8),
            g.get("served"), g.get("n_selected"), _r(g.get("coverage")),
            _r(g.get("mae")), _r(g.get("rmse")), _r(g.get("r2")),
            _r(g.get("spearman_rho")), _r(g.get("pi90_coverage")),
            _r(g.get("mae_reduction_pct"), 2),
        ])
    write_table(
        "Table_S4_knn_quantitative_potency.csv",
        ["endpoint", "target", "metric", "n_measured", "n_evaluable",
         "full_mae", "full_rmse", "full_r2", "full_spearman_rho", "full_spearman_p",
         "full_pearson_r", "full_pi90_coverage", "full_pi90_mean_width",
         "error_uncertainty_spearman", "error_uncertainty_p",
         "high_trust_served", "high_trust_n_selected", "high_trust_coverage",
         "high_trust_mae", "high_trust_rmse", "high_trust_r2",
         "high_trust_spearman_rho", "high_trust_pi90_coverage",
         "high_trust_mae_reduction_pct"],
        rows)


def table_s5():
    """Feature-block ablation behind the ESM-2 shuffled-decoy shortcut finding."""
    d = _load("decoy_strategy_results")
    rows = []
    for task in sorted(d):
        for block in sorted(d[task]):
            e = d[task][block]
            h = e.get("holdout") or {}
            ci = e.get("holdout_ci95") or {}
            roc_lo, roc_hi = _ci(ci, "roc_auc")
            rows.append([
                task, block, _r(e.get("threshold")),
                _r(h.get("roc_auc")), roc_lo, roc_hi,
                _r(h.get("average_precision")), _r(h.get("accuracy")),
                _r(h.get("balanced_accuracy")), _r(h.get("precision")),
                _r(h.get("recall")), _r(h.get("specificity")),
                _r(h.get("f1")), _r(h.get("mcc")), _r(h.get("brier")),
            ])
    write_table(
        "Table_S5_feature_block_shortcut_learning.csv",
        ["task", "feature_block", "calibrated_threshold",
         "holdout_roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high",
         "holdout_average_precision", "holdout_accuracy", "holdout_balanced_accuracy",
         "holdout_precision", "holdout_recall", "holdout_specificity",
         "holdout_f1", "holdout_mcc", "holdout_brier"],
        rows)


def main():
    print("Building Supporting Information tables ->", OUT_DIR)
    table_s1()
    table_s2()
    table_s3()
    table_s4()
    table_s5()
    print("Done.")


if __name__ == "__main__":
    main()
