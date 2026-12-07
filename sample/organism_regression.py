"""
Cluster-aware, unit-pure, metric-pure XGBoost regression models per biological target.

Trains one default-hyperparameter :class:`xgboost.XGBRegressor` (no hyperparameter tuning) for every
``(target_organism, activity_type, canonical_unit)`` cohort in the sAMPle release database that has
at least ``min_samples`` unique standard peptide sequences across at least 5 sequence-identity
clusters.

Strict scientific invariants:
  1. **No metric mixing:** MIC, MBC, IC50, MIC50, MIC90, EC50, MFC, LD50, LC50, CC50, HC50, etc.
     are modeled separately.
  2. **No unit mixing:** Only spelling variants of the same reported unit (e.g. ``µM`` / ``uM`` /
     ``umol/L``; ``µg/ml`` / ``ug/mL``) are unified via :data:`sample.db.UNIT_SYNONYMS`. Mass
     concentrations (``ug/mL``, ``mg/mL``) are NEVER converted to or pooled with molar
     concentrations (``uM``, ``nM``), avoiding the molecular-weight division artifact.
  3. **Cluster-aware splitting:** Sequences are clustered at 40% sequence identity via CD-HIT
     (``sample.families.cluster_cdhit``) and split into 80% train / 20% holdout via
     :class:`sklearn.model_selection.GroupKFold` so no homologous analogue leaks across the split.
  4. **Default XGBoost without hyperparameter tuning:** Every cohort uses out-of-the-box
     ``xgboost.XGBRegressor(random_state=42)`` fitted strictly on ``X_train`` and evaluated once
     on the untouched cluster-isolated holdout set (plus bootstrap 95% CI, y-randomization null
     control, and 5-fold GroupKFold CV diagnostic).
  5. **Zero train/inference feature skew:** Uses the exact 586-column sequence-computable feature
     block reproduced by :func:`sample.inference.build_feature_frame` (11 physicochemical
     descriptors + 28 amino-acid/group frequencies + 400 DPC + 147 CTD).
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import pickle
import re
import sqlite3
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("sample.organism_regression")

#: Quantitative concentration-style assay metrics eligible for per-organism regression.
ELIGIBLE_METRICS: Tuple[str, ...] = (
    "MIC", "MBC", "IC50", "MIC50", "MIC90", "EC50", "MFC", "LD50", "LC50",
    "MEC", "CC50", "HC50", "MBEC", "MBIC", "MBC50", "MBC90", "LD90", "LC",
)

#: Canonical concentration units kept strictly separate (never mixed or mass<->molar converted).
ELIGIBLE_UNITS: Tuple[str, ...] = ("uM", "ug/mL", "mg/mL", "nM", "ng/mL")

#: Minimum unique standard peptide sequences required to train a regression cohort.
DEFAULT_MIN_SAMPLES: int = 80

#: Minimum distinct sequence clusters required for 5-fold cluster-aware splitting.
MIN_CLUSTERS: int = 5

#: Sequence-identity threshold for CD-HIT homology clustering (matches sample.ml_models).
CLUSTER_IDENTITY: float = 0.40

#: Random seed for deterministic XGBoost fitting, bootstrapping, and y-randomization.
RANDOM_STATE: int = 42

#: Feature block identifier stored in pickle paths and the model registry.
FEATURE_BLOCK_NAME: str = "xgb_default"

#: Output report filename beside ``model_dir``.
REPORT_FILENAME: str = "organism_regression_report.json"

#: Minimum held-out R^2 required for a regression model to be published/served.
MIN_HOLDOUT_R2: float = 0.50

#: Unit preference order when selecting/displaying models for a (target, metric) pair.
UNIT_PREFERENCE_ORDER: Tuple[str, ...] = ("uM", "nM", "ug/mL", "mg/mL", "ng/mL")

_STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _concordance_cc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient (CCC) measuring both precision and accuracy."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if len(y_t) < 2:
        return float("nan")
    mean_t, mean_p = float(np.mean(y_t)), float(np.mean(y_p))
    var_t, var_p = float(np.var(y_t)), float(np.var(y_p))
    if var_t <= 0.0 or var_p <= 0.0:
        return float("nan")
    cov = float(np.mean((y_t - mean_t) * (y_p - mean_p)))
    denom = var_t + var_p + (mean_t - mean_p) ** 2
    return float((2.0 * cov) / denom) if denom > 0.0 else float("nan")


def compute_raw_and_potency(
    pred_neg_log10: float,
    unit: str,
    sequence: str = "",
) -> Dict[str, Any]:
    """
    Converts a model's predicted ``-log10(value_in_unit)`` back into both the raw concentration
    in ``unit`` AND standard molar potency ``-log10[M]`` (matching ``activities.potency``).
    """
    raw_value = float(10.0 ** (-float(pred_neg_log10)))
    u = str(unit or "").strip()
    potency_molar: Optional[float] = None
    potency_note: str = "exact"

    if u == "uM":
        # 1 uM = 1e-6 M -> -log10(value_uM * 1e-6) = 6 + (-log10(value_uM))
        potency_molar = float(6.0 + float(pred_neg_log10))
    elif u == "nM":
        potency_molar = float(9.0 + float(pred_neg_log10))
    elif u in ("ug/mL", "mg/mL", "ng/mL") and sequence:
        try:
            import peptides as pep_lib

            mw = float(pep_lib.Peptide(str(sequence).strip().upper()).molecular_weight())
            if mw > 0.0 and np.isfinite(mw):
                factor_g_per_l = {"mg/mL": 1.0, "ug/mL": 1e-3, "ng/mL": 1e-6}[u]
                molar = (raw_value * factor_g_per_l) / mw
                if molar > 0.0 and np.isfinite(molar):
                    potency_molar = float(-np.log10(molar))
                    potency_note = "mw_derived"
        except Exception:
            potency_molar = None

    return {
        "neg_log10_value": float(pred_neg_log10),
        "raw_value": raw_value,
        "unit": u,
        "potency": potency_molar,
        "potency_note": potency_note,
    }


def _slugify(text: str) -> str:
    """Converts an organism, metric, or unit label into a filesystem-safe slug."""
    s = str(text or "").strip()
    s = s.replace("µ", "u").replace("μ", "u").replace("/", "_per_")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s or "unknown"


def _unit_canonical_map() -> Dict[str, str]:
    """Maps lower-cased spelling variants of the same unit to their canonical label."""
    from sample.db import UNIT_SYNONYMS

    mapping: Dict[str, str] = {}
    for canon, syns in UNIT_SYNONYMS.items():
        mapping[canon.lower()] = canon
        for s in syns:
            mapping[s.lower()] = canon
    return mapping


def _build_586_columns() -> List[str]:
    """Returns the exact 586 sequence-computable feature columns matching sample.inference."""
    from sample.inference import (
        AA_GROUPS,
        AMINO_ACIDS,
        CTD_COLUMNS,
        DESCRIPTOR_COLUMNS,
        DPC_COLUMNS,
    )

    named_comp = [f"aa_freq_{aa}" for aa in AMINO_ACIDS] + [
        f"aa_group_freq_{g}" for g in AA_GROUPS
    ]
    return list(DESCRIPTOR_COLUMNS) + named_comp + list(DPC_COLUMNS) + list(CTD_COLUMNS)


def discover_regression_cohorts(
    db_path: str,
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    exclude_anomalies: bool = False,
    metrics: Sequence[str] = ELIGIBLE_METRICS,
    units: Sequence[str] = ELIGIBLE_UNITS,
) -> List[Dict[str, Any]]:
    """
    Extracts every ``(target_organism, metric, unit)`` cohort with at least ``min_samples`` unique
    standard sequences.

    Strains are folded into their binomial parent organism using the exact same rule as
    :func:`sample.db._target_rollup` (leaving cell lines distinct). Repeat measurements of the
    same sequence within a single ``(target, metric, unit)`` cohort are collapsed by averaging
    ``-log10(value)`` (the geometric mean on the concentration scale, identical to
    :mod:`sample.sar`).
    """
    allowed_metrics = {m.strip().upper(): m.strip() for m in metrics}
    allowed_units = set(units)
    unit_map = _unit_canonical_map()

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # Check whether descriptors.is_anomaly exists
        desc_cols = {r[1] for r in conn.execute("PRAGMA table_info(descriptors)").fetchall()}
        has_anom = "is_anomaly" in desc_cols
        anom_sql = (
            " AND NOT EXISTS (SELECT 1 FROM descriptors d WHERE d.entry_id = p.entry_id AND d.is_anomaly = 1)"
            if (exclude_anomalies and has_anom)
            else ""
        )

        raw_names = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT target_organism FROM activities "
                "WHERE target_organism IS NOT NULL AND trim(target_organism) != ''"
            ).fetchall()
        }

        def fold_target(name: str) -> str:
            parts = name.split()
            for i in range(2, len(parts)):
                cand = " ".join(parts[:i])
                if cand in raw_names:
                    return cand
            return name

        rows = conn.execute(
            "SELECT a.target_organism, a.activity_type, a.unit, a.value, "
            "       p.entry_id, p.sequence "
            "FROM activities a "
            "JOIN peptides p ON p.entry_id = a.entry_id "
            "WHERE p.is_decoy = 0 "
            "  AND a.target_organism IS NOT NULL AND trim(a.target_organism) != '' "
            "  AND a.activity_type IS NOT NULL AND trim(a.activity_type) != '' "
            "  AND a.unit IS NOT NULL AND trim(a.unit) != '' "
            "  AND a.value IS NOT NULL AND a.value > 0"
            + anom_sql
        ).fetchall()
    finally:
        conn.close()

    # Group measurements by (folded_target, canonical_metric, canonical_unit) -> sequence -> [(entry_id, -log10(val))]
    grouped: Dict[Tuple[str, str, str], Dict[str, List[Tuple[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        metric_key = str(r["activity_type"]).strip().upper()
        if metric_key not in allowed_metrics:
            continue
        metric = allowed_metrics[metric_key]
        unit = unit_map.get(str(r["unit"]).strip().lower())
        if unit not in allowed_units:
            continue
        seq = str(r["sequence"] or "").strip().upper()
        if len(seq) < 2 or not set(seq).issubset(_STD_AA):
            continue
        try:
            val = float(r["value"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val <= 0.0:
            continue
        org = fold_target(str(r["target_organism"]).strip())
        grouped[(org, metric, unit)][seq].append((str(r["entry_id"]), float(-np.log10(val))))

    cohorts: List[Dict[str, Any]] = []
    for (org, metric, unit), by_seq in grouped.items():
        if len(by_seq) < min_samples:
            continue
        records: List[Dict[str, Any]] = []
        for seq in sorted(by_seq.keys()):
            pairs = by_seq[seq]
            # Deterministic representative entry_id (lexicographically smallest)
            entry_id = sorted(p[0] for p in pairs)[0]
            y_val = float(np.mean([p[1] for p in pairs]))
            records.append({
                "entry_id": entry_id,
                "sequence": seq,
                "y": y_val,
                "n_measurements": len(pairs),
            })
        target_slug = _slugify(org)
        metric_slug = _slugify(metric)
        unit_slug = _slugify(unit)
        assay_slug = f"{metric_slug}__{unit_slug}"
        namespace = f"organism_regression/{target_slug}/{assay_slug}/regression"
        cohorts.append({
            "target": org,
            "target_slug": target_slug,
            "metric": metric,
            "metric_slug": metric_slug,
            "unit": unit,
            "unit_slug": unit_slug,
            "assay_slug": assay_slug,
            "namespace": namespace,
            "model_id": f"{namespace}/{FEATURE_BLOCK_NAME}",
            "target_scale": f"-log10({unit})",
            "n_samples": len(records),
            "n_measurements": sum(r["n_measurements"] for r in records),
            "records": records,
        })

    unit_rank = {u: idx for idx, u in enumerate(UNIT_PREFERENCE_ORDER)}
    cohorts.sort(
        key=lambda c: (
            unit_rank.get(c["unit"], 99),
            -c["n_samples"],
            c["target"].lower(),
            c["metric"],
        )
    )
    return cohorts


def build_sequence_feature_table(
    sequences: Sequence[str],
    *,
    dataset_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Computes the exact 586-column feature matrix (11 descriptors + 28 AAC/group + 400 DPC +
    147 CTD) for all unique sequences, indexed by uppercase sequence string.

    Reuses precomputed descriptors and composition columns from ``dataset_csv`` where present
    to avoid recomputing RDKit descriptors on tens of thousands of peptides, while falling back
    to :func:`sample.inference._descriptor_row` for any sequence not present in the CSV.
    """
    from sample.inference import (
        AA_GROUPS,
        AMINO_ACIDS,
        CTD_COLUMNS,
        DESCRIPTOR_COLUMNS,
        DPC_COLUMNS,
        _composition_row,
        _ctd_row,
        _descriptor_row,
        _dpc_row,
    )

    unique_seqs = sorted(set(str(s).strip().upper() for s in sequences if s))
    named_comp = [f"aa_freq_{aa}" for aa in AMINO_ACIDS] + [
        f"aa_group_freq_{g}" for g in AA_GROUPS
    ]
    all_cols = list(DESCRIPTOR_COLUMNS) + named_comp + list(DPC_COLUMNS) + list(CTD_COLUMNS)

    precomputed: Dict[str, Dict[str, float]] = {}
    if dataset_csv and os.path.isfile(dataset_csv):
        use_cols = ["sequence"] + list(DESCRIPTOR_COLUMNS) + named_comp
        header = pd.read_csv(dataset_csv, nrows=0).columns.tolist()
        avail = [c for c in use_cols if c in header]
        if "sequence" in avail:
            needed_set = set(unique_seqs)
            for chunk in pd.read_csv(dataset_csv, usecols=avail, chunksize=25000, low_memory=False):
                chunk["sequence"] = chunk["sequence"].astype(str).str.strip().str.upper()
                sub = chunk[chunk["sequence"].isin(needed_set)].drop_duplicates("sequence")
                for row in sub.to_dict("records"):
                    seq = row.pop("sequence")
                    if seq not in precomputed:
                        precomputed[seq] = row

    desc_rows: List[Dict[str, float]] = []
    comp_rows: List[List[float]] = []
    dpc_rows: List[List[float]] = []
    ctd_rows: List[List[float]] = []

    missing_desc = 0
    for seq in unique_seqs:
        cached = precomputed.get(seq)
        if cached and all(c in cached for c in DESCRIPTOR_COLUMNS):
            desc_rows.append({c: float(cached[c]) if pd.notna(cached[c]) else float("nan")
                              for c in DESCRIPTOR_COLUMNS})
        else:
            missing_desc += 1
            desc_rows.append(_descriptor_row(seq))

        if cached and all(c in cached and pd.notna(cached[c]) for c in named_comp):
            comp_rows.append([float(cached[c]) for c in named_comp])
        else:
            comp_rows.append(_composition_row(seq))

        dpc_rows.append(_dpc_row(seq))
        ctd_rows.append(_ctd_row(seq))

    if missing_desc:
        logger.info("Computed RDKit/peptides descriptors on the fly for %d sequence(s).", missing_desc)

    df_desc = pd.DataFrame(desc_rows, index=unique_seqs, columns=list(DESCRIPTOR_COLUMNS))
    df_comp = pd.DataFrame(comp_rows, index=unique_seqs, columns=named_comp)
    df_dpc = pd.DataFrame(dpc_rows, index=unique_seqs, columns=list(DPC_COLUMNS))
    df_ctd = pd.DataFrame(ctd_rows, index=unique_seqs, columns=list(CTD_COLUMNS))
    frame = pd.concat([df_desc, df_comp, df_dpc, df_ctd], axis=1)[all_cols]
    return frame.astype(np.float32)


def cluster_sequences(
    sequences: Sequence[str],
    *,
    identity: float = CLUSTER_IDENTITY,
) -> Tuple[Dict[str, int], str]:
    """
    Assigns every unique sequence to a 40% sequence-identity cluster via CD-HIT.

    Falls back to exact-sequence / near-identity clustering only if ``cd-hit`` is absent,
    and returns ``(seq_to_cluster_id, mechanism_name)``.
    """
    from sample.families import cdhit_available, cluster_cdhit

    unique_seqs = sorted(set(str(s).strip().upper() for s in sequences if s))
    if not unique_seqs:
        return {}, "empty"

    if cdhit_available():
        import tempfile

        id_to_seq = {f"s{i}": seq for i, seq in enumerate(unique_seqs)}
        with tempfile.TemporaryDirectory(prefix="sample_cdhit_") as tmp_dir:
            raw_clusters = cluster_cdhit(id_to_seq, identity=identity, work_dir=tmp_dir)
        if raw_clusters:
            # Map returned cluster labels (strings or ints) to compact integer cluster IDs.
            label_to_int: Dict[Any, int] = {}
            mapping: Dict[str, int] = {}
            next_id = 0
            for sid, seq in id_to_seq.items():
                lbl = raw_clusters.get(sid)
                if lbl is None:
                    mapping[seq] = next_id
                    next_id += 1
                else:
                    if lbl not in label_to_int:
                        label_to_int[lbl] = next_id
                        next_id += 1
                    mapping[seq] = label_to_int[lbl]
            return mapping, f"cdhit_{int(round(identity * 100))}"

    logger.warning("cd-hit unavailable; falling back to exact-sequence grouping.")
    return {seq: idx for idx, seq in enumerate(unique_seqs)}, "exact_sequence_fallback"


def cluster_aware_train_test_split(
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    target_test_fraction: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produces a single deterministic cluster-isolated train/holdout split using
    :class:`sklearn.model_selection.GroupKFold`, picking the fold whose holdout fraction is
    closest to ``target_test_fraction`` and asserting zero cluster overlap.
    """
    from sklearn.model_selection import GroupKFold

    unique_groups = np.unique(groups)
    effective_splits = min(n_splits, len(unique_groups))
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 distinct sequence clusters; found {len(unique_groups)}.")

    dummy_x = np.zeros((len(groups), 1), dtype=np.float32)
    best_split: Optional[Tuple[np.ndarray, np.ndarray]] = None
    best_diff = float("inf")
    for train_idx, test_idx in GroupKFold(n_splits=effective_splits).split(dummy_x, groups=groups):
        frac = len(test_idx) / float(len(groups))
        diff = abs(frac - target_test_fraction)
        if diff < best_diff:
            best_diff = diff
            best_split = (train_idx, test_idx)

    assert best_split is not None
    train_idx, test_idx = best_split
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx])), (
        "Cluster leakage detected between train and test splits!"
    )
    return train_idx, test_idx


def _make_default_xgb_regressor(n_jobs: int = 4) -> Any:
    """
    Instantiates out-of-the-box :class:`xgboost.XGBRegressor` WITHOUT hyperparameter tuning.
    """
    from xgboost import XGBRegressor

    return XGBRegressor(random_state=RANDOM_STATE, n_jobs=n_jobs)


def train_single_cohort(
    cohort: Dict[str, Any],
    feature_table: pd.DataFrame,
    cluster_map: Dict[str, int],
    grouping_mechanism: str,
    *,
    n_jobs: int = 4,
    n_bootstrap: int = 500,
    n_y_randomizations: int = 20,
    n_cv_folds: int = 5,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Trains and validates one default XGBoost regression model for a single
    ``(target_organism, metric, unit)`` cohort.

    :returns: ``(pickle_payload, dataset_record)`` or ``None`` if the cohort has too few clusters
        or zero target variance.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sample.ml_models import (
        RegressionQualityGate,
        _applicability_domain,
        _bootstrap_samples,
        _compare_to_null,
        _score,
        assess_quality,
    )

    regression_gate = RegressionQualityGate(
        min_holdout_r2=MIN_HOLDOUT_R2,
        min_ci_lower_r2=0.10,
        max_y_random_r2=0.10,
        max_null_pvalue=0.05,
    )

    records = cohort["records"]
    seqs = [r["sequence"] for r in records]
    entry_ids = np.array([r["entry_id"] for r in records])
    y = np.array([r["y"] for r in records], dtype=np.float64)
    groups = np.array([cluster_map[s] for s in seqs], dtype=np.int64)

    n_clusters = int(len(np.unique(groups)))
    if n_clusters < MIN_CLUSTERS:
        logger.info("Skipping %s: only %d sequence cluster(s) (< %d).",
                    cohort["model_id"], n_clusters, MIN_CLUSTERS)
        return None

    if float(np.std(y)) < 1e-8:
        logger.info("Skipping %s: zero target variance.", cohort["model_id"])
        return None

    columns = list(feature_table.columns)
    X = feature_table.loc[seqs].to_numpy(dtype=np.float32)

    train_idx, test_idx = cluster_aware_train_test_split(groups, n_splits=5, target_test_fraction=0.20)
    X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    if float(np.std(y_train)) < 1e-8 or float(np.std(y_test)) < 1e-8:
        logger.info("Skipping %s: zero variance in train or test split.", cohort["model_id"])
        return None

    # 1. Fit default XGBoost regressor (NO hyperparameter tuning) strictly on X_train
    t0 = time.time()
    model = _make_default_xgb_regressor(n_jobs=n_jobs)
    model.fit(X_train, y_train)
    fit_seconds = round(time.time() - t0, 3)

    # 2. Evaluate once on the untouched cluster-isolated holdout set
    preds = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    holdout = _score(y_test, preds, is_regression=True)
    holdout["ccc"] = _concordance_cc(y_test, preds)

    # 3. Bootstrap 95% confidence intervals on holdout (including CCC)
    boot_samples = _bootstrap_samples(
        y_test, preds, n_resamples=n_bootstrap, is_regression=True
    )
    rng_boot = np.random.default_rng(RANDOM_STATE)
    ccc_boot: List[float] = []
    n_test_len = len(y_test)
    for _ in range(n_bootstrap):
        b_idx = rng_boot.integers(0, n_test_len, n_test_len)
        if float(np.var(y_test[b_idx])) == 0.0:
            continue
        val_ccc = _concordance_cc(y_test[b_idx], preds[b_idx])
        if np.isfinite(val_ccc):
            ccc_boot.append(val_ccc)
    if ccc_boot:
        boot_samples["ccc"] = ccc_boot

    holdout_ci95: Dict[str, List[float]] = {}
    for metric_name, vals in boot_samples.items():
        finite = [v for v in vals if np.isfinite(v)]
        if finite:
            lo, hi = np.percentile(finite, [2.5, 97.5])
            holdout_ci95[metric_name] = [float(lo), float(hi)]

    # 4. y-randomization null control (refit default XGBoost on shuffled y_train, score on X_test)
    rng = np.random.default_rng(RANDOM_STATE)
    null_per_repeat: List[Dict[str, float]] = []
    for _ in range(n_y_randomizations):
        y_shuf = rng.permutation(y_train)
        null_model = _make_default_xgb_regressor(n_jobs=n_jobs)
        null_model.fit(X_train, y_shuf)
        null_preds = np.asarray(null_model.predict(X_test), dtype=np.float64).ravel()
        rep_scores = _score(y_test, null_preds, is_regression=True)
        rep_scores["ccc"] = _concordance_cc(y_test, null_preds)
        null_per_repeat.append(rep_scores)

    null_r2_vals = [d["r2"] for d in null_per_repeat if np.isfinite(d.get("r2", float("nan")))]
    null_sp_vals = [d["spearman_r"] for d in null_per_repeat if np.isfinite(d.get("spearman_r", float("nan")))]
    null_rmse_vals = [d["rmse"] for d in null_per_repeat if np.isfinite(d.get("rmse", float("nan")))]
    y_randomization = {
        "n_repeats": int(n_y_randomizations),
        "mean_r2": float(np.mean(null_r2_vals)) if null_r2_vals else float("nan"),
        "std_r2": float(np.std(null_r2_vals)) if null_r2_vals else float("nan"),
        "max_r2": float(np.max(null_r2_vals)) if null_r2_vals else float("nan"),
        "mean_spearman_r": float(np.mean(null_sp_vals)) if null_sp_vals else float("nan"),
        "mean_rmse": float(np.mean(null_rmse_vals)) if null_rmse_vals else float("nan"),
    }
    null_comparison = _compare_to_null(boot_samples, null_per_repeat)

    # 5. Cluster-aware GroupKFold CV diagnostic on X_train (reporting only, never for tuning)
    train_unique_clusters = int(len(np.unique(g_train)))
    eff_cv = min(n_cv_folds, train_unique_clusters)
    cv_scores: Dict[str, List[float]] = defaultdict(list)
    if eff_cv >= 2:
        for f_tr, f_va in GroupKFold(n_splits=eff_cv).split(X_train, y_train, g_train):
            if float(np.std(y_train[f_va])) < 1e-8 or float(np.std(y_train[f_tr])) < 1e-8:
                continue
            cv_model = _make_default_xgb_regressor(n_jobs=n_jobs)
            cv_model.fit(X_train[f_tr], y_train[f_tr])
            cv_preds = np.asarray(cv_model.predict(X_train[f_va]), dtype=np.float64).ravel()
            fold_sc = _score(y_train[f_va], cv_preds, is_regression=True)
            fold_sc["ccc"] = _concordance_cc(y_train[f_va], cv_preds)
            for m_name, m_val in fold_sc.items():
                if np.isfinite(m_val):
                    cv_scores[m_name].append(float(m_val))

    cv_summary = {
        f"{m_name}_mean": float(np.mean(vals))
        for m_name, vals in cv_scores.items()
        if vals
    }
    cv_summary.update({
        f"{m_name}_std": float(np.std(vals))
        for m_name, vals in cv_scores.items()
        if vals
    })

    # 6. Applicability domain on standardized training feature space
    scaler = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train_scaled = scaler.fit_transform(X_train)
    ad = _applicability_domain(X_train_scaled)
    ad_summary = {
        "k": int(ad["k"]),
        "threshold": float(ad["threshold"]),
        "training_mean_distance": float(ad["training_mean_distance"]),
        "training_std_distance": float(ad["training_std_distance"]),
    }

    dataset_record: Dict[str, Any] = {
        "model_id": cohort["model_id"],
        "namespace": cohort["namespace"],
        "feature_block": FEATURE_BLOCK_NAME,
        "algorithm": "XGBRegressor (default hyperparameters, no tuning)",
        "learning_task": "regression",
        "target": cohort["target"],
        "target_slug": cohort["target_slug"],
        "metric": cohort["metric"],
        "unit": cohort["unit"],
        "target_scale": cohort["target_scale"],
        "n_samples": int(len(y)),
        "n_measurements": int(cohort["n_measurements"]),
        "n_clusters": n_clusters,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_train_clusters": int(len(np.unique(groups[train_idx]))),
        "n_test_clusters": int(len(np.unique(groups[test_idx]))),
        "n_positives": None,
        "n_negatives": None,
        "grouping_mechanism": grouping_mechanism,
        "cluster_identity": CLUSTER_IDENTITY,
        "split_strategy": "GroupKFold cluster-aware 80/20 holdout (zero cluster overlap)",
        "fit_seconds": fit_seconds,
        "holdout": holdout,
        "holdout_ci95": holdout_ci95,
        "cv": cv_summary,
        "y_randomization": y_randomization,
        "null_comparison": null_comparison,
        "applicability_domain": ad_summary,
        "quality_gate": regression_gate._asdict(),
        "train_entry_ids": entry_ids[train_idx].tolist(),
        "test_entry_ids": entry_ids[test_idx].tolist(),
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    passed, reasons = assess_quality(
        dataset_record, regression_gate=regression_gate
    )
    dataset_record["quality_passed"] = bool(passed)
    dataset_record["quality_failures"] = list(reasons)

    pickle_payload: Dict[str, Any] = {
        "model": model,
        "columns": columns,
        "namespace": cohort["namespace"],
        "feature_block": FEATURE_BLOCK_NAME,
        "learning_task": "regression",
        "target": cohort["target"],
        "metric": cohort["metric"],
        "unit": cohort["unit"],
        "target_scale": cohort["target_scale"],
        "metrics": {
            "n_samples": int(len(y)),
            "holdout": holdout,
            "holdout_ci95": holdout_ci95,
            "cv": cv_summary,
            "learning_task": "regression",
            "unit": cohort["unit"],
            "metric": cohort["metric"],
            "target_scale": cohort["target_scale"],
            "quality_passed": bool(passed),
        },
        "scaler": scaler,
        "applicability_domain": ad,
    }
    return pickle_payload, dataset_record


def _sanitize_json(obj: Any) -> Any:
    """Converts NaN/Inf floats and numpy scalars for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def run_organism_regression_training(
    *,
    db_path: str,
    model_dir: str,
    dataset_csv: Optional[str] = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    exclude_anomalies: bool = False,
    n_jobs: int = 8,
    n_bootstrap: int = 500,
    n_y_randomizations: int = 20,
    n_cv_folds: int = 5,
    max_cohorts: Optional[int] = None,
) -> Dict[str, Any]:
    """
    End-to-end training of cluster-aware, unit-pure, metric-pure XGBoost regression models
    for all eligible organisms in ``db_path``.

    Writes every trained model pickle + ``.dataset.json`` sidecar under
    ``<model_dir>/organism_regression/<target_slug>/<metric_slug>__<unit_slug>/regression/xgb_default.*``
    and writes the aggregate report ``organism_regression_report.json`` beside ``model_dir``.
    """
    t_start = time.time()
    cohorts = discover_regression_cohorts(
        db_path, min_samples=min_samples, exclude_anomalies=exclude_anomalies
    )
    if max_cohorts is not None:
        cohorts = cohorts[: int(max_cohorts)]
    logger.info(
        "Discovered %d eligible (organism, metric, unit) cohorts (min_samples=%d, exclude_anomalies=%s).",
        len(cohorts), min_samples, exclude_anomalies,
    )
    if not cohorts:
        return {"total_cohorts": 0, "trained": 0, "passed": 0, "models": {}}

    all_seqs = sorted({r["sequence"] for c in cohorts for r in c["records"]})
    logger.info("Clustering %d unique sequences at %.0f%% identity via CD-HIT...",
                len(all_seqs), CLUSTER_IDENTITY * 100)
    cluster_map, grouping_mechanism = cluster_sequences(all_seqs, identity=CLUSTER_IDENTITY)
    logger.info("Assigned %d unique sequences into %d clusters (%s).",
                len(all_seqs), len(set(cluster_map.values())), grouping_mechanism)

    logger.info("Building 586-column sequence feature table...")
    feature_table = build_sequence_feature_table(all_seqs, dataset_csv=dataset_csv)
    logger.info("Feature table ready: shape=%s.", feature_table.shape)

    models_summary: Dict[str, Dict[str, Any]] = {}
    trained_count = 0
    passed_count = 0

    for idx, cohort in enumerate(cohorts, start=1):
        res = train_single_cohort(
            cohort,
            feature_table,
            cluster_map,
            grouping_mechanism,
            n_jobs=n_jobs,
            n_bootstrap=n_bootstrap,
            n_y_randomizations=n_y_randomizations,
            n_cv_folds=n_cv_folds,
        )
        if res is None:
            continue

        pickle_payload, dataset_record = res
        trained_count += 1
        if dataset_record["quality_passed"]:
            passed_count += 1
            out_dir = os.path.join(model_dir, *cohort["namespace"].split("/"))
            os.makedirs(out_dir, exist_ok=True)
            pkl_path = os.path.join(out_dir, f"{FEATURE_BLOCK_NAME}.pkl")
            ds_path = os.path.join(out_dir, f"{FEATURE_BLOCK_NAME}.dataset.json")

            with open(pkl_path, "wb") as fh:
                pickle.dump(pickle_payload, fh)
            with open(ds_path, "w", encoding="utf-8") as fh:
                json.dump(_sanitize_json(dataset_record), fh, indent=2)

        # Compact entry for the aggregate report (excludes bulky entry-id lists)
        summary_entry = {
            k: v for k, v in dataset_record.items()
            if k not in ("train_entry_ids", "test_entry_ids")
        }
        models_summary[cohort["model_id"]] = _sanitize_json(summary_entry)

        h = dataset_record["holdout"]
        logger.info(
            "[%d/%d] %s | %s (%s) n=%d clusters=%d | R2=%.3f Spearman=%.3f RMSE=%.3f | %s",
            idx, len(cohorts), cohort["target"], cohort["metric"], cohort["unit"],
            dataset_record["n_samples"], dataset_record["n_clusters"],
            h["r2"], h["spearman_r"], h["rmse"],
            "PASSED" if dataset_record["quality_passed"] else "gate_failed",
        )

    # Mark preferred unit per (target, metric) among passing models (preferring uM).
    unit_rank = {u: idx for idx, u in enumerate(UNIT_PREFERENCE_ORDER)}
    best_by_target_metric: Dict[Tuple[str, str], Tuple[int, float, str]] = {}
    for mid, rec in models_summary.items():
        if not rec.get("quality_passed"):
            continue
        tm_key = (str(rec.get("target") or ""), str(rec.get("metric") or ""))
        rank = unit_rank.get(str(rec.get("unit") or ""), 99)
        r2 = float((rec.get("holdout") or {}).get("r2") or -999.0)
        cand = (rank, -r2, mid)
        if tm_key not in best_by_target_metric or cand < best_by_target_metric[tm_key]:
            best_by_target_metric[tm_key] = cand

    preferred_ids = {v[2] for v in best_by_target_metric.values()}
    for mid, rec in models_summary.items():
        rec["is_preferred_unit"] = mid in preferred_ids

    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "algorithm": "xgboost.XGBRegressor (default hyperparameters, no tuning)",
        "grouping_mechanism": grouping_mechanism,
        "cluster_identity": CLUSTER_IDENTITY,
        "min_samples": int(min_samples),
        "min_holdout_r2": MIN_HOLDOUT_R2,
        "exclude_anomalies": bool(exclude_anomalies),
        "feature_count": int(feature_table.shape[1]),
        "total_cohorts": len(cohorts),
        "trained": trained_count,
        "passed": passed_count,
        "models": models_summary,
    }

    report_path = os.path.join(os.path.dirname(os.path.abspath(model_dir.rstrip(os.sep))), REPORT_FILENAME)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(report), fh, indent=2)

    logger.info(
        "Completed organism regression training in %.1fs: %d trained, %d passed quality gate. Report: %s",
        report["elapsed_seconds"], trained_count, passed_count, report_path,
    )
    return report


def export_to_sample_amp_pred(
    *,
    model_dir: str = "data/sample_final_release/models",
    dest_repo: str = "/home/lab-bioinfo-pc-08/Documentos/sample-amp-pred",
) -> Dict[str, Any]:
    """
    Exports every reliable (``quality_passed=True``, ``R² >= 0.50``) organism-metric-unit
    XGBoost regression model into the standalone ``sample-amp-pred`` repository as plain-dict
    pickles with zero dependency on the ``sample`` package, plus ``regression_manifest.json``.
    """
    report_path = os.path.join(
        os.path.dirname(os.path.abspath(model_dir.rstrip(os.sep))), REPORT_FILENAME
    )
    if not os.path.isfile(report_path):
        raise FileNotFoundError(f"Organism regression report not found at {report_path}")

    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)

    data_dir = os.path.join(dest_repo, "src", "sample_amp_pred", "data")
    reg_dir = os.path.join(data_dir, "regression")
    os.makedirs(reg_dir, exist_ok=True)

    # Clear previously exported regression pickles so retired/failed models never linger
    for old_name in os.listdir(reg_dir):
        if old_name.endswith(".pkl"):
            os.remove(os.path.join(reg_dir, old_name))

    manifest_models: List[Dict[str, Any]] = []
    unit_rank = {u: idx for idx, u in enumerate(UNIT_PREFERENCE_ORDER)}

    for mid, rec in (report.get("models") or {}).items():
        if not isinstance(rec, dict) or not rec.get("quality_passed"):
            continue
        src_pkl = os.path.join(model_dir, *(mid.split("/"))) + ".pkl"
        if not os.path.isfile(src_pkl):
            continue
        with open(src_pkl, "rb") as fh:
            src_payload = pickle.load(fh)

        model_key = f"{rec['target_slug']}__{_slugify(rec['metric'])}__{_slugify(rec['unit'])}"
        out_name = f"{model_key}.pkl"
        out_pkl = os.path.join(reg_dir, out_name)
        standalone_bundle = {
            "estimator": src_payload["model"],
            "columns": list(src_payload["columns"]),
            "model_key": model_key,
            "model_id": mid,
            "target": rec["target"],
            "metric": rec["metric"],
            "unit": rec["unit"],
            "target_scale": rec["target_scale"],
            "holdout_metrics": dict(rec.get("holdout") or {}),
            "holdout_ci95": dict(rec.get("holdout_ci95") or {}),
            "y_randomization": dict(rec.get("y_randomization") or {}),
            "null_comparison": dict(rec.get("null_comparison") or {}),
            "scaler": src_payload.get("scaler"),
            "applicability_domain": src_payload.get("applicability_domain"),
        }
        with open(out_pkl, "wb") as fh:
            pickle.dump(standalone_bundle, fh)

        manifest_models.append({
            "model_key": model_key,
            "model_id": mid,
            "filename": out_name,
            "target": rec["target"],
            "metric": rec["metric"],
            "unit": rec["unit"],
            "target_scale": rec["target_scale"],
            "is_preferred_unit": bool(rec.get("is_preferred_unit")),
            "n_samples": rec.get("n_samples"),
            "n_train": rec.get("n_train"),
            "n_test": rec.get("n_test"),
            "n_clusters": rec.get("n_clusters"),
            "grouping_mechanism": rec.get("grouping_mechanism"),
            "holdout": rec.get("holdout") or {},
            "holdout_ci95": rec.get("holdout_ci95") or {},
            "cv": rec.get("cv") or {},
            "y_randomization": rec.get("y_randomization") or {},
            "null_comparison": rec.get("null_comparison") or {},
            "applicability_domain": rec.get("applicability_domain") or {},
        })

    manifest_models.sort(
        key=lambda m: (
            0 if m.get("is_preferred_unit") else 1,
            unit_rank.get(str(m.get("unit") or ""), 99),
            -float((m.get("holdout") or {}).get("r2") or -999.0),
            str(m.get("target") or "").lower(),
        )
    )

    manifest = {
        "generated_at": report.get("generated_at"),
        "algorithm": report.get("algorithm"),
        "grouping_mechanism": report.get("grouping_mechanism"),
        "min_holdout_r2": report.get("min_holdout_r2", MIN_HOLDOUT_R2),
        "total_evaluated": report.get("trained", 0),
        "published_count": len(manifest_models),
        "models": manifest_models,
    }
    manifest_path = os.path.join(data_dir, "regression_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(manifest), fh, indent=2)

    logger.info("Exported %d reliable organism regression model(s) to %s", len(manifest_models), dest_repo)
    return manifest


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train cluster-aware, unit-pure, metric-pure default XGBoost regression models per organism."
    )
    parser.add_argument("--db", default="data/sample.db", help="Path to sample.db SQLite database.")
    parser.add_argument("--model-dir", default="data/sample_final_release/models", help="Model registry root.")
    parser.add_argument("--dataset-csv", default="data/sample_final_release/final_dataset.csv",
                        help="Optional enriched dataset CSV to reuse precomputed descriptors.")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES,
                        help="Minimum unique standard sequences per (organism, metric, unit) cohort.")
    parser.add_argument("--exclude-anomalies", action="store_true",
                        help="Exclude Isolation Forest anomaly-flagged sequences before training.")
    parser.add_argument("--n-jobs", type=int, default=8, help="XGBoost threads per fit.")
    parser.add_argument("--n-bootstrap", type=int, default=500, help="Holdout bootstrap resamples.")
    parser.add_argument("--n-y-randomizations", type=int, default=20, help="y-randomization repeats.")
    parser.add_argument("--max-cohorts", type=int, default=None, help="Optional cap for diagnostics.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_organism_regression_training(
        db_path=args.db,
        model_dir=args.model_dir,
        dataset_csv=args.dataset_csv if os.path.isfile(args.dataset_csv) else None,
        min_samples=args.min_samples,
        exclude_anomalies=args.exclude_anomalies,
        n_jobs=args.n_jobs,
        n_bootstrap=args.n_bootstrap,
        n_y_randomizations=args.n_y_randomizations,
        max_cohorts=args.max_cohorts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
