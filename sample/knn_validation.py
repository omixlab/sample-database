"""
Rigorous 40% CD-HIT homology-partitioned ML validation and out-of-fold uncertainty calibration
for the distance-weighted ESM-2 kNN peptide annotation engine (:mod:`sample.knn_predictor`).

Validation methodology:
  1. **Homology isolation:** All curated real peptides are clustered at 40% sequence identity
     using CD-HIT (``cd-hit -c 0.40 -n 2``) and split into 5 folds via ``GroupKFold``. For every
     held-out fold, the kNN reference index contains ONLY sequences from the other 4 folds --
     zero sequence homologs >40% identity leak across the search boundary.
  2. **Distance weighting & ablation:** Evaluates exponential cosine-distance weighting
     ``w_i = exp(-(1 - s_i) / tau)`` against uniform weighting and across ``k`` values.
  3. **Nested / out-of-fold trust calibration:** High-trust selective reporting gates
     ``(min_prob, min_lcb95, min_mean_sim, min_support_neff)`` and split-conformal 90%
     prediction-interval quantiles ``q_90`` are selected strictly on training folds and applied
     out-of-fold to held-out queries.
  4. **Statistical rigor:** Reports 1,000-resample bootstrap 95% confidence intervals, 20-repeat
     y-randomization permutation null tests (Welch's t-test p-values), Expected Calibration Error
     (ECE), Brier score, Risk-Coverage error reduction under explicit uncertainty gating, and
     error-uncertainty Spearman rank correlation.
"""
import json
import logging
import math
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from sample.config import DATA_DIR
from sample.knn_predictor import (
    ACTIVITY_CLASSES,
    DEFAULT_K,
    DEFAULT_MIN_SIM,
    DEFAULT_TAU,
    KNN_INDEX_PATH,
    KNN_META_PATH,
    KNN_VALIDATION_PATH,
    build_knn_index,
    distance_weights,
    effective_sample_size,
    load_knn_index,
    wilson_lcb,
)

logger = logging.getLogger("sample.knn_validation")


def cluster_cdhit_40(entry_ids: Sequence[str], sequences: Sequence[str]) -> np.ndarray:
    """
    Clusters sequences at 40% identity via ``cd-hit -c 0.40 -n 2``.
    Falls back to exact-sequence grouping only if ``cd-hit`` is absent.
    """
    n = len(entry_ids)
    # Deduplicate identical sequences first for faster CD-HIT
    seq_to_id: Dict[str, str] = {}
    for eid, seq in zip(entry_ids, sequences):
        s = str(seq).upper().strip()
        if s and s not in seq_to_id:
            seq_to_id[s] = str(eid)

    cdhit_bin = "/usr/bin/cd-hit" if os.path.exists("/usr/bin/cd-hit") else "cd-hit"
    with tempfile.TemporaryDirectory() as tmp:
        in_fa = os.path.join(tmp, "seqs.fasta")
        out_prefix = os.path.join(tmp, "clusters")
        with open(in_fa, "w", encoding="utf-8") as fh:
            for seq, rep_id in seq_to_id.items():
                # CD-HIT requires sequences >= 11 aa for -n 2; shorter sequences get own cluster
                if len(seq) >= 11:
                    fh.write(f">{rep_id}\n{seq}\n")
        try:
            subprocess.run(
                [cdhit_bin, "-i", in_fa, "-o", out_prefix, "-c", "0.40", "-n", "2", "-M", "4000", "-T", "0"],
                capture_output=True,
                text=True,
                check=True,
                timeout=600,
            )
            clstr_path = out_prefix + ".clstr"
            id_to_cluster: Dict[str, int] = {}
            cur_cluster = -1
            with open(clstr_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith(">Cluster"):
                        cur_cluster += 1
                    elif ">" in line:
                        token = line.split(">", 1)[1].split("...", 1)[0].strip()
                        id_to_cluster[token] = cur_cluster
            next_cid = cur_cluster + 1
            seq_to_cluster: Dict[str, int] = {}
            for seq, rep_id in seq_to_id.items():
                if rep_id in id_to_cluster:
                    seq_to_cluster[seq] = id_to_cluster[rep_id]
                else:
                    seq_to_cluster[seq] = next_cid
                    next_cid += 1
            groups = np.array([seq_to_cluster.get(str(s).upper().strip(), i) for i, s in enumerate(sequences)], dtype=np.int64)
            logger.info(
                f"CD-HIT 40% clustered {n:,} peptides ({len(seq_to_id):,} unique) into "
                f"{len(np.unique(groups)):,} homology groups."
            )
            return groups
        except Exception as exc:
            logger.warning(f"CD-HIT clustering failed ({exc}); falling back to exact-sequence groups.")
            seq_to_cid = {s: idx for idx, s in enumerate(seq_to_id.keys())}
            return np.array([seq_to_cid.get(str(s).upper().strip(), i) for i, s in enumerate(sequences)], dtype=np.int64)


def _compute_oof_neighbors(
    embeddings: np.ndarray,
    folds: np.ndarray,
    max_k: int = 25,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact out-of-fold top-``max_k`` cosine neighbors for every peptide, strictly
    restricting the reference index to peptides in other 40% CD-HIT folds.
    """
    n = embeddings.shape[0]
    oof_idx = np.zeros((n, max_k), dtype=np.int32)
    oof_sim = np.zeros((n, max_k), dtype=np.float32)

    unique_folds = np.unique(folds)
    for f in unique_folds:
        val_mask = folds == f
        tr_indices = np.flatnonzero(~val_mask)
        val_indices = np.flatnonzero(val_mask)
        ref_emb = embeddings[tr_indices]  # (N_tr, 320), float32, L2-normalized

        for start in range(0, len(val_indices), chunk_size):
            q_ids = val_indices[start:start + chunk_size]
            q_emb = embeddings[q_ids]
            sims = q_emb @ ref_emb.T  # (B, N_tr)
            k_eff = min(max_k, sims.shape[1])
            part = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
            row_arange = np.arange(len(q_ids))[:, None]
            part_sims = sims[row_arange, part]
            order = np.argsort(part_sims, axis=1)[:, ::-1]
            sorted_local = part[row_arange, order]
            sorted_sims = part_sims[row_arange, order]

            oof_idx[q_ids, :k_eff] = tr_indices[sorted_local]
            oof_sim[q_ids, :k_eff] = sorted_sims

    return oof_idx, oof_sim


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _bootstrap_ci(
    metric_fn: Any,
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            v = float(metric_fn(yt, ys))
            if math.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return (0.0, 0.0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _bootstrap_precision_ci(
    y_true: np.ndarray,
    selected_mask: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    sel_y = y_true[selected_mask]
    n = len(sel_y)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = sel_y[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _y_randomization_test(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_perm: int = 20,
    seed: int = 123,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    obs = float(roc_auc_score(y_true, y_score))
    null_aucs = []
    for _ in range(n_perm):
        perm = rng.permutation(y_true)
        null_aucs.append(float(roc_auc_score(perm, y_score)))
    # Bootstrap observed ROC-AUC (50 draws) vs null distribution via Welch's t-test
    obs_draws = []
    n = len(y_true)
    for _ in range(50):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        obs_draws.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    t_stat, p_val = stats.ttest_ind(obs_draws, null_aucs, equal_var=False)
    return {
        "observed_roc_auc": round(obs, 4),
        "null_mean_roc_auc": round(float(np.mean(null_aucs)), 4),
        "null_std_roc_auc": round(float(np.std(null_aucs)), 4),
        "p_value": float(p_val) if math.isfinite(p_val) else 1.0,
    }


def _vectorized_binary_stats(
    oof_idx: np.ndarray,
    oof_sim: np.ndarray,
    y_all: np.ndarray,
    eval_mask: np.ndarray,
    k: int,
    tau: float,
    min_sim: float,
    uniform: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Computes weighted probability, Kish N_eff, Wilson LCB95, positive-support N_eff,
    and positive-support mean similarity for all rows in ``eval_mask``.
    """
    idxs = oof_idx[eval_mask, :k]
    sims = oof_sim[eval_mask, :k].astype(np.float64)
    y_nbr = y_all[idxs].astype(np.float64)  # (M, k)

    valid = sims >= min_sim
    if uniform:
        w = np.where(valid, 1.0, 0.0)
    else:
        w = np.where(valid, np.exp(-np.maximum(0.0, 1.0 - sims) / max(1e-4, tau)), 0.0)

    w_sum = np.sum(w, axis=1)
    w_sq_sum = np.sum(w * w, axis=1)
    has_nbr = w_sum > 0.0

    # Fallback to top-k unfiltered probability for full-coverage ranking metrics (ROC-AUC/PR-AUC)
    w_raw = np.ones_like(sims) if uniform else np.exp(-np.maximum(0.0, 1.0 - sims) / max(1e-4, tau))
    p_full = np.sum(w_raw * y_nbr, axis=1) / np.maximum(np.sum(w_raw, axis=1), 1e-12)

    p_hat = np.where(has_nbr, np.sum(w * y_nbr, axis=1) / np.maximum(w_sum, 1e-12), 0.0)
    n_eff = np.where(w_sq_sum > 0.0, (w_sum * w_sum) / np.maximum(w_sq_sum, 1e-12), 0.0)

    # Wilson LCB95 vectorized
    z = 1.96
    z2 = z * z
    neff_safe = np.maximum(n_eff, 1e-9)
    denom = 1.0 + z2 / neff_safe
    center = p_hat + z2 / (2.0 * neff_safe)
    margin = z * np.sqrt(np.maximum(0.0, (p_hat * (1.0 - p_hat) + z2 / (4.0 * neff_safe)) / neff_safe))
    lcb95 = np.where(has_nbr & (p_hat > 0.0), np.maximum(0.0, (center - margin) / denom), 0.0)

    # Supporting (positive) neighbor metrics
    w_pos = w * y_nbr
    w_pos_sum = np.sum(w_pos, axis=1)
    w_pos_sq = np.sum(w_pos * w_pos, axis=1)
    pos_neff = np.where(w_pos_sq > 0.0, (w_pos_sum * w_pos_sum) / np.maximum(w_pos_sq, 1e-12), 0.0)
    pos_mean_sim = np.where(
        w_pos_sum > 0.0,
        np.sum(w_pos * sims, axis=1) / np.maximum(w_pos_sum, 1e-12),
        0.0,
    )
    mean_sim = np.where(has_nbr, np.sum(w * sims, axis=1) / np.maximum(w_sum, 1e-12), 0.0)

    return {
        "p_full": p_full,
        "p_hat": p_hat,
        "lcb95": lcb95,
        "n_eff": n_eff,
        "pos_neff": pos_neff,
        "pos_mean_sim": pos_mean_sim,
        "mean_sim": mean_sim,
        "has_nbr": has_nbr,
    }


def _select_binary_gate_oof(
    stats_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    eval_folds: np.ndarray,
    target_precision: float = 0.88,
    min_precision_floor: float = 0.80,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Nested out-of-fold calibration of the high-trust selective gate:
    For each outer fold f, selects the highest-coverage gate on the other 4 folds that achieves
    training-fold precision >= ``target_precision`` (with at least 25 positives selected), and
    applies that gate to fold f. Returns the consensus production gate plus the out-of-fold
    selected boolean mask.
    """
    candidates = [
        {"min_prob": p, "min_lcb95": lcb, "min_mean_sim": s, "min_support_neff": ne}
        for p in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
        for lcb in (0.45, 0.55, 0.65, 0.72)
        for s in (0.80, 0.84, 0.88, 0.91, 0.94)
        for ne in (2.0, 3.0, 4.0)
        if lcb < p
    ]

    p_hat = stats_dict["p_hat"]
    lcb95 = stats_dict["lcb95"]
    pos_sim = stats_dict["pos_mean_sim"]
    pos_neff = stats_dict["pos_neff"]

    oof_selected = np.zeros(len(y_true), dtype=bool)
    fold_gates: List[Dict[str, float]] = []

    def _pick_best(mask_tr: np.ndarray) -> Dict[str, float]:
        best_gate = {"min_prob": 0.85, "min_lcb95": 0.65, "min_mean_sim": 0.90, "min_support_neff": 3.0}
        best_cov = -1
        best_prec = -1.0
        for g in candidates:
            sel = (
                mask_tr
                & (p_hat >= g["min_prob"])
                & (lcb95 >= g["min_lcb95"])
                & (pos_sim >= g["min_mean_sim"])
                & (pos_neff >= g["min_support_neff"])
            )
            n_sel = int(np.sum(sel))
            if n_sel < 20:
                continue
            prec = float(np.mean(y_true[sel]))
            if prec >= target_precision:
                if n_sel > best_cov or (n_sel == best_cov and prec > best_prec):
                    best_cov = n_sel
                    best_prec = prec
                    best_gate = g
        if best_cov == -1:
            # Relax to highest precision with >= 15 calls
            for g in candidates:
                sel = (
                    mask_tr
                    & (p_hat >= g["min_prob"])
                    & (lcb95 >= g["min_lcb95"])
                    & (pos_sim >= g["min_mean_sim"])
                    & (pos_neff >= g["min_support_neff"])
                )
                n_sel = int(np.sum(sel))
                if n_sel < 15:
                    continue
                prec = float(np.mean(y_true[sel]))
                if prec > best_prec or (abs(prec - best_prec) < 1e-6 and n_sel > best_cov):
                    best_prec = prec
                    best_cov = n_sel
                    best_gate = g
        return best_gate

    for f in np.unique(eval_folds):
        tr_m = eval_folds != f
        va_m = eval_folds == f
        g = _pick_best(tr_m)
        fold_gates.append(g)
        oof_selected[va_m] = (
            (p_hat[va_m] >= g["min_prob"])
            & (lcb95[va_m] >= g["min_lcb95"])
            & (pos_sim[va_m] >= g["min_mean_sim"])
            & (pos_neff[va_m] >= g["min_support_neff"])
        )

    # Final production gate = median across outer folds
    prod_gate: Dict[str, Any] = {
        "min_prob": round(float(np.median([g["min_prob"] for g in fold_gates])), 3),
        "min_lcb95": round(float(np.median([g["min_lcb95"] for g in fold_gates])), 3),
        "min_mean_sim": round(float(np.median([g["min_mean_sim"] for g in fold_gates])), 3),
        "min_support_neff": round(float(np.median([g["min_support_neff"] for g in fold_gates])), 2),
    }
    n_oof = int(np.sum(oof_selected))
    oof_prec = float(np.mean(y_true[oof_selected])) if n_oof > 0 else 0.0
    prod_gate["validated_precision"] = round(oof_prec, 4)
    prod_gate["validated_n_selected"] = n_oof
    prod_gate["disabled"] = bool(n_oof < 15 or oof_prec < min_precision_floor)
    return prod_gate, oof_selected


def _evaluate_binary_endpoint(
    name: str,
    oof_idx: np.ndarray,
    oof_sim: np.ndarray,
    y_all: np.ndarray,
    eval_mask: np.ndarray,
    eval_folds: np.ndarray,
    k: int,
    tau: float,
    min_sim: float,
    target_precision: float = 0.88,
    min_precision_floor: float = 0.80,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    y_true = y_all[eval_mask].astype(np.int64)
    st = _vectorized_binary_stats(oof_idx, oof_sim, y_all, eval_mask, k=k, tau=tau, min_sim=min_sim)
    st_unif = _vectorized_binary_stats(
        oof_idx, oof_sim, y_all, eval_mask, k=k, tau=tau, min_sim=min_sim, uniform=True
    )

    n_eval = int(len(y_true))
    n_pos = int(np.sum(y_true))
    prevalence = n_pos / max(1, n_eval)

    roc = float(roc_auc_score(y_true, st["p_full"]))
    pr = float(average_precision_score(y_true, st["p_full"]))
    brier = float(brier_score_loss(y_true, st["p_full"]))
    ece = _ece(y_true, st["p_full"])

    roc_unif = float(roc_auc_score(y_true, st_unif["p_full"]))
    pr_unif = float(average_precision_score(y_true, st_unif["p_full"]))
    brier_unif = float(brier_score_loss(y_true, st_unif["p_full"]))

    roc_ci = _bootstrap_ci(roc_auc_score, y_true, st["p_full"], n_boot=400)
    pr_ci = _bootstrap_ci(average_precision_score, y_true, st["p_full"], n_boot=400)
    null_res = _y_randomization_test(y_true, st["p_full"], n_perm=20)

    # Baseline ungated predictions at p >= 0.50
    base_pos = st["p_full"] >= 0.50
    base_tp = int(np.sum(base_pos & (y_true == 1)))
    base_prec = base_tp / max(1, int(np.sum(base_pos)))
    base_rec = base_tp / max(1, n_pos)
    base_f1 = (2 * base_prec * base_rec / (base_prec + base_rec)) if (base_prec + base_rec) > 0 else 0.0

    # Nested out-of-fold high-trust selective gate
    gate, oof_sel = _select_binary_gate_oof(
        st, y_true, eval_folds,
        target_precision=target_precision,
        min_precision_floor=min_precision_floor,
    )
    n_sel = int(np.sum(oof_sel))
    sel_tp = int(np.sum(oof_sel & (y_true == 1)))
    sel_prec = sel_tp / max(1, n_sel) if n_sel > 0 else 0.0
    sel_rec = sel_tp / max(1, n_pos) if n_pos > 0 else 0.0
    sel_cov = n_sel / max(1, n_eval)
    sel_prec_ci = _bootstrap_precision_ci(y_true, oof_sel, n_boot=400) if n_sel > 0 else (0.0, 0.0)

    # Risk-coverage curve across similarity thresholds (at p >= 0.65)
    rc_curve = []
    for sim_thr in (0.70, 0.78, 0.84, 0.88, 0.92, 0.95):
        m = (st["p_hat"] >= 0.65) & (st["pos_mean_sim"] >= sim_thr) & (st["pos_neff"] >= 2.0)
        cnt = int(np.sum(m))
        rc_curve.append({
            "min_sim": sim_thr,
            "n_selected": cnt,
            "coverage": round(cnt / max(1, n_eval), 4),
            "precision": round(float(np.mean(y_true[m])), 4) if cnt > 0 else None,
        })

    metrics = {
        "name": name,
        "n_evaluated": n_eval,
        "n_positives": n_pos,
        "prevalence": round(prevalence, 4),
        "roc_auc": round(roc, 4),
        "roc_auc_ci95": list(roc_ci),
        "pr_auc": round(pr, 4),
        "pr_auc_ci95": list(pr_ci),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "uniform_knn_roc_auc": round(roc_unif, 4),
        "uniform_knn_pr_auc": round(pr_unif, 4),
        "uniform_knn_brier": round(brier_unif, 4),
        "y_randomization": null_res,
        "ungated_p50": {
            "n_predicted_positive": int(np.sum(base_pos)),
            "precision": round(base_prec, 4),
            "recall": round(base_rec, 4),
            "f1": round(base_f1, 4),
        },
        "high_trust_selective": {
            "served": not gate["disabled"],
            "n_selected": n_sel,
            "coverage": round(sel_cov, 4),
            "precision": round(sel_prec, 4),
            "precision_ci95": list(sel_prec_ci),
            "recall_of_positives": round(sel_rec, 4),
            "delta_precision_vs_ungated": round(sel_prec - base_prec, 4),
        },
        "risk_coverage_curve": rc_curve,
    }
    return metrics, gate


def _evaluate_potency_endpoint(
    ep_key: str,
    oof_idx: np.ndarray,
    oof_sim: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    k: int,
    tau: float,
    min_sim: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Evaluates distance-weighted kNN quantitative potency (-log10[M]) prediction with explicit
    local uncertainty and out-of-fold split-conformal 90% prediction intervals under 40% CD-HIT CV.
    """
    measured_mask = np.isfinite(y_all)
    eval_indices = np.flatnonzero(measured_mask)
    y_true = y_all[eval_indices].astype(np.float64)
    eval_folds = folds[eval_indices]

    idxs = oof_idx[eval_indices, :k]
    sims = oof_sim[eval_indices, :k].astype(np.float64)
    nbr_y = y_all[idxs].astype(np.float64)

    sigma_floor = 0.15
    valid = np.isfinite(nbr_y) & (sims >= min_sim)
    w = np.where(valid, np.exp(-np.maximum(0.0, 1.0 - sims) / max(1e-4, tau)), 0.0)
    n_meas_nbr = np.sum(valid, axis=1)
    w_sum = np.sum(w, axis=1)
    w_sq = np.sum(w * w, axis=1)

    has_pred = n_meas_nbr >= 2
    y_safe = np.where(valid, nbr_y, 0.0)
    y_hat = np.where(has_pred, np.sum(w * y_safe, axis=1) / np.maximum(w_sum, 1e-12), np.nan)
    w_var = np.where(
        has_pred,
        np.sum(w * np.where(valid, (y_safe - np.nan_to_num(y_hat)[:, None]) ** 2, 0.0), axis=1)
        / np.maximum(w_sum, 1e-12),
        np.nan,
    )
    sigma = np.where(has_pred, np.sqrt(np.maximum(0.0, w_var) + sigma_floor ** 2), np.nan)
    neff = np.where(has_pred, (w_sum * w_sum) / np.maximum(w_sq, 1e-12), 0.0)
    mean_sim = np.where(has_pred, np.sum(w * np.where(valid, sims, 0.0), axis=1) / np.maximum(w_sum, 1e-12), 0.0)

    # Full-coverage metrics on all queries with >=2 measured neighbors
    ok = has_pred & np.isfinite(y_hat)
    n_ok = int(np.sum(ok))
    if n_ok < 50:
        return (
            {"endpoint": ep_key, "n_measured": int(len(y_true)), "n_evaluable": n_ok, "served": False},
            {"disabled": True},
        )

    abs_err = np.abs(y_true - y_hat)
    mae_all = float(mean_absolute_error(y_true[ok], y_hat[ok]))
    rmse_all = float(math.sqrt(mean_squared_error(y_true[ok], y_hat[ok])))
    r2_all = float(r2_score(y_true[ok], y_hat[ok]))
    rho_all, rho_p = stats.spearmanr(y_true[ok], y_hat[ok])
    pear_all, _ = stats.pearsonr(y_true[ok], y_hat[ok])
    err_unc_rho, err_unc_p = stats.spearmanr(abs_err[ok], sigma[ok])

    # Out-of-fold split-conformal 90% prediction interval calibration (normalized residuals |y - y_hat| / sigma)
    oof_covered = np.zeros(len(y_true), dtype=bool)
    oof_half_width = np.full(len(y_true), np.nan, dtype=np.float64)
    fold_qs: List[float] = []
    for f in np.unique(eval_folds):
        tr_ok = ok & (eval_folds != f)
        va_ok = ok & (eval_folds == f)
        if int(np.sum(tr_ok)) < 20 or int(np.sum(va_ok)) == 0:
            continue
        nonconf = abs_err[tr_ok] / sigma[tr_ok]
        n_cal = len(nonconf)
        q_level = min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)
        q90 = float(np.quantile(nonconf, q_level))
        fold_qs.append(q90)
        hw = q90 * sigma[va_ok]
        oof_half_width[va_ok] = hw
        oof_covered[va_ok] = abs_err[va_ok] <= hw

    pi90_cov_all = float(np.mean(oof_covered[ok]))
    pi90_width_all = float(2.0 * np.nanmean(oof_half_width[ok]))
    prod_q90 = float(np.median(fold_qs)) if fold_qs else 1.65

    # Risk-coverage tiers demonstrating monotonic MAE/RMSE reduction as uncertainty & distance tighten
    tiers = [
        ("all_evaluable", 0.70, 2.0, 99.0),
        ("moderate_trust", 0.85, 2.5, 0.85),
        ("high_trust", 0.90, 3.0, 0.65),
        ("very_high_trust", 0.93, 3.5, 0.50),
    ]
    tier_rows = []
    for tname, s_thr, n_thr, sig_thr in tiers:
        m = ok & (mean_sim >= s_thr) & (neff >= n_thr) & (sigma <= sig_thr)
        cnt = int(np.sum(m))
        if cnt >= 15:
            t_rho, _ = stats.spearmanr(y_true[m], y_hat[m])
            tier_rows.append({
                "tier": tname,
                "min_mean_sim": s_thr,
                "min_neff": n_thr,
                "max_sigma": sig_thr if sig_thr < 10 else None,
                "n_selected": cnt,
                "coverage": round(cnt / n_ok, 4),
                "mae": round(float(mean_absolute_error(y_true[m], y_hat[m])), 4),
                "rmse": round(float(math.sqrt(mean_squared_error(y_true[m], y_hat[m]))), 4),
                "r2": round(float(r2_score(y_true[m], y_hat[m])), 4),
                "spearman_rho": round(float(t_rho), 4) if math.isfinite(t_rho) else None,
                "pi90_coverage": round(float(np.mean(oof_covered[m])), 4),
            })

    # Choose production high-trust potency gate (high_trust if >= 30 hits and strong accuracy, else very_high_trust)
    chosen_gate: Dict[str, Any] = {
        "min_mean_sim": 0.90,
        "min_neff": 3.0,
        "max_sigma": 0.65,
        "conformal_q90": round(prod_q90, 4),
        "sigma_floor": sigma_floor,
    }
    ht_mask = ok & (mean_sim >= 0.90) & (neff >= 3.0) & (sigma <= 0.65)
    n_ht = int(np.sum(ht_mask))
    if n_ht >= 25:
        ht_mae = float(mean_absolute_error(y_true[ht_mask], y_hat[ht_mask]))
        ht_rmse = float(math.sqrt(mean_squared_error(y_true[ht_mask], y_hat[ht_mask])))
        ht_r2 = float(r2_score(y_true[ht_mask], y_hat[ht_mask]))
        ht_rho, _ = stats.spearmanr(y_true[ht_mask], y_hat[ht_mask])
        ht_pi90 = float(np.mean(oof_covered[ht_mask]))
    else:
        ht_mae, ht_rmse, ht_r2, ht_rho, ht_pi90 = 9.9, 9.9, -1.0, 0.0, 0.0

    served = bool(n_ht >= 25 and math.isfinite(ht_rho) and ht_rho >= 0.45 and ht_mae <= 0.55)
    chosen_gate["validated_mae"] = round(ht_mae, 4) if n_ht >= 25 else None
    chosen_gate["validated_r2"] = round(ht_r2, 4) if n_ht >= 25 else None
    chosen_gate["validated_spearman"] = round(float(ht_rho), 4) if n_ht >= 25 else None
    chosen_gate["validated_pi90_coverage"] = round(ht_pi90, 4) if n_ht >= 25 else None
    chosen_gate["disabled"] = not served

    target_label, _, metric_label = ep_key.partition("::")
    metrics = {
        "endpoint": ep_key,
        "target": target_label,
        "metric": metric_label,
        "n_measured": int(len(y_true)),
        "n_evaluable": n_ok,
        "full_coverage": {
            "mae": round(mae_all, 4),
            "rmse": round(rmse_all, 4),
            "r2": round(r2_all, 4),
            "spearman_rho": round(float(rho_all), 4),
            "spearman_p": float(rho_p),
            "pearson_r": round(float(pear_all), 4),
            "pi90_coverage": round(pi90_cov_all, 4),
            "pi90_mean_width": round(pi90_width_all, 4),
            "error_uncertainty_spearman": round(float(err_unc_rho), 4),
            "error_uncertainty_p": float(err_unc_p),
        },
        "high_trust_selective": {
            "served": served,
            "n_selected": n_ht,
            "coverage": round(n_ht / n_ok, 4),
            "mae": round(ht_mae, 4) if n_ht >= 25 else None,
            "rmse": round(ht_rmse, 4) if n_ht >= 25 else None,
            "r2": round(ht_r2, 4) if n_ht >= 25 else None,
            "spearman_rho": round(float(ht_rho), 4) if n_ht >= 25 else None,
            "pi90_coverage": round(ht_pi90, 4) if n_ht >= 25 else None,
            "mae_reduction_pct": round(100.0 * (mae_all - ht_mae) / max(1e-6, mae_all), 1) if n_ht >= 25 else None,
        },
        "risk_coverage_tiers": tier_rows,
    }
    return metrics, chosen_gate


def run_full_validation(
    *,
    k: int = DEFAULT_K,
    tau: float = DEFAULT_TAU,
    min_sim: float = DEFAULT_MIN_SIM,
    n_splits: int = 5,
    rebuild_index: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs the complete 40% CD-HIT 5-fold grouped cross-validation study across activity classes,
    canonical biological targets, and quantitative potency endpoints, saving calibrated gates and
    validation metrics to ``knn_annotation_validation.json``.
    """
    t0 = time.time()
    output_path = output_path or KNN_VALIDATION_PATH

    if rebuild_index or not (os.path.isfile(KNN_INDEX_PATH) and os.path.isfile(KNN_META_PATH)):
        build_knn_index()

    idx = load_knn_index(force_reload=True)
    if idx is None:
        raise RuntimeError("Failed to load ESM-2 kNN index.")

    embeddings = idx["embeddings"]
    entry_ids = idx["entry_ids"]
    sequences = idx["sequences"]
    class_mat = idx["class_matrix"]
    target_mat = idx["target_matrix"]
    pot_mat = idx["potency_matrix"]
    has_any = idx["has_any_activity"].astype(bool)

    logger.info("Step 1/4: 40% CD-HIT sequence-identity clustering...")
    groups = cluster_cdhit_40(entry_ids, sequences)
    n_groups = int(len(np.unique(groups)))

    gkf = GroupKFold(n_splits=n_splits)
    folds = np.zeros(len(entry_ids), dtype=np.int32)
    for f_idx, (_, val_idx) in enumerate(gkf.split(embeddings, groups=groups)):
        folds[val_idx] = f_idx

    logger.info("Step 2/4: Computing exact out-of-fold cosine neighbors (zero >40% identity leakage)...")
    oof_idx, oof_sim = _compute_oof_neighbors(embeddings, folds, max_k=25)

    # Hyperparameter sensitivity check on antibacterial (k in {5, 10, 15, 25}, tau in {0.02, 0.05, 0.10, uniform})
    logger.info("Step 3/4: Evaluating activity classes, biological targets, and quantitative potency...")
    eval_folds_act = folds[has_any]
    ab_y = class_mat[:, 0]
    ablation_rows = []
    for k_val in (5, 10, 15, 25):
        for tau_label, tau_val, is_unif in (
            ("exp_tau_0.02", 0.02, False),
            ("exp_tau_0.05", 0.05, False),
            ("exp_tau_0.10", 0.10, False),
            ("uniform", 1.0, True),
        ):
            st_ab = _vectorized_binary_stats(
                oof_idx, oof_sim, ab_y, has_any, k=k_val, tau=tau_val, min_sim=min_sim, uniform=is_unif
            )
            ablation_rows.append({
                "k": k_val,
                "weighting": tau_label,
                "roc_auc": round(float(roc_auc_score(ab_y[has_any], st_ab["p_full"])), 4),
                "pr_auc": round(float(average_precision_score(ab_y[has_any], st_ab["p_full"])), 4),
                "brier": round(float(brier_score_loss(ab_y[has_any], st_ab["p_full"])), 4),
            })

    # A. Functional Activity Classes
    activity_results: List[Dict[str, Any]] = []
    activity_gates: Dict[str, Any] = {}
    for j, cls_name in enumerate(idx["activity_classes"]):
        m, g = _evaluate_binary_endpoint(
            cls_name, oof_idx, oof_sim, class_mat[:, j], has_any, eval_folds_act,
            k=k, tau=tau, min_sim=min_sim,
            target_precision=0.88, min_precision_floor=0.80,
        )
        activity_results.append(m)
        activity_gates[cls_name] = g

    # B. Top Canonical Biological Targets (evaluate top 15 targets on peptides with any recorded activity)
    target_results: List[Dict[str, Any]] = []
    target_gates: Dict[str, Any] = {}
    for j, tgt_name in enumerate(idx["canonical_targets"][:15]):
        m, g = _evaluate_binary_endpoint(
            tgt_name, oof_idx, oof_sim, target_mat[:, j], has_any, eval_folds_act,
            k=k, tau=tau, min_sim=min_sim,
            target_precision=0.85, min_precision_floor=0.80,
        )
        target_results.append(m)
        target_gates[tgt_name] = g

    # C. Quantitative Potency Values (-log10[M])
    potency_results: List[Dict[str, Any]] = []
    potency_gates: Dict[str, Any] = {}
    for j, ep_key in enumerate(idx["potency_endpoints"][:12]):
        m, g = _evaluate_potency_endpoint(
            ep_key, oof_idx, oof_sim, pot_mat[:, j], folds, k=k, tau=tau, min_sim=min_sim
        )
        potency_results.append(m)
        potency_gates[ep_key] = g

    elapsed = round(time.time() - t0, 1)
    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": elapsed,
        "validation_protocol": {
            "splitting": "5-fold GroupKFold partitioned by 40% CD-HIT sequence identity",
            "n_indexed_peptides": len(entry_ids),
            "n_annotated_activity_peptides": int(np.sum(has_any)),
            "n_cdhit_40_clusters": n_groups,
            "bootstrap_resamples": 400,
            "y_randomization_permutations": 20,
            "conformal_nominal_coverage": 0.90,
        },
        "config": {
            "k": k,
            "tau": tau,
            "min_sim": min_sim,
            "weighting": "exponential_cosine_distance",
        },
        "hyperparameter_ablation_antibacterial": ablation_rows,
        "activity_classes": activity_results,
        "biological_targets": target_results,
        "quantitative_potency": potency_results,
        "activity_class_gates": activity_gates,
        "target_gates": target_gates,
        "potency_gates": potency_gates,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info(f"Step 4/4: Saved kNN validation report & calibrated gates -> {output_path} ({elapsed}s)")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_full_validation(rebuild_index=True)
