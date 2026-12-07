"""
Distance-weighted, uncertainty-aware ESM-2 kNN predictor for peptide bioactivity classes,
canonical biological targets, and quantitative potency (-log10[M]).

Design principles:
  1. **Exact cosine kNN over curated real peptides only** (decoys strictly excluded).
  2. **Smooth exponential distance weighting** ``w_i = exp(-(1 - s_i) / tau)`` over top-k neighbors
     exceeding a minimum cosine similarity floor ``s_min``, so distant sequence-space neighbors
     cannot swamp close functional analogues.
  3. **Explicit epistemic and aleatoric uncertainty**:
     - Effective weighted sample size (Kish's ``N_eff = (sum w)^2 / sum(w^2)``).
     - Weighted cosine proximity ``mean_sim`` and nearest-neighbor similarity ``max_sim``.
     - For binary activity classes and biological targets: weighted consensus ``p_hat``, binary
       predictive entropy ``H(p_hat)``, and 95% lower confidence bound ``LCB_95`` parameterized by
       ``N_eff`` (Wilson-style conservative bound).
     - For quantitative potency (``-log10[M]`` MIC / IC50): distance-weighted mean ``y_hat``,
       weighted neighbor dispersion ``sigma_local``, and split-conformalized 90% prediction
       interval ``[y_hat - q_90 * sigma, y_hat + q_90 * sigma]``.
  4. **High-trust selective reporting**: activities, biological targets, and quantitative potency
     values are reported ONLY when they clear out-of-fold calibrated high-trust gates loaded from
     ``data/sample_final_release/knn_annotation_validation.json`` (calibrated strictly under 40%
     CD-HIT sequence-identity grouped cross-validation). Low-support or out-of-domain queries
     explicitly abstain rather than emitting weakly supported guesses.
"""
import functools
import json
import logging
import math
import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sample.config import DATA_DIR

logger = logging.getLogger("sample.knn_predictor")

KNN_INDEX_PATH = os.path.join(str(DATA_DIR), "embeddings", "esm2_knn_index.npz")
KNN_META_PATH = os.path.join(str(DATA_DIR), "embeddings", "esm2_knn_meta.json")
KNN_VALIDATION_PATH = os.path.join(
    str(DATA_DIR), "sample_final_release", "knn_annotation_validation.json"
)

#: Canonical functional activity classes evaluated and predicted.
ACTIVITY_CLASSES: Tuple[str, ...] = (
    "antibacterial",
    "antifungal",
    "anticancer",
    "antiviral",
    "antiparasitic",
)

#: Default kernel and conservative selective-gating parameters (overridden per endpoint when
#: ``knn_annotation_validation.json`` is present).
DEFAULT_K = 15
DEFAULT_TAU = 0.05
DEFAULT_MIN_SIM = 0.70

DEFAULT_BINARY_GATE: Dict[str, float] = {
    "min_prob": 0.75,
    "min_lcb95": 0.55,
    "min_mean_sim": 0.85,
    "min_support_neff": 2.5,
}

DEFAULT_POTENCY_GATE: Dict[str, float] = {
    "min_mean_sim": 0.86,
    "min_neff": 3.0,
    "max_sigma": 0.80,
    "conformal_q90": 1.65,
    "sigma_floor": 0.15,
}

_INDEX_LOCK = threading.Lock()
_CACHED_INDEX: Optional[Dict[str, Any]] = None


def wilson_lcb(p: float, n_eff: float, z: float = 1.96) -> float:
    """
    Conservative Wilson score lower bound using Kish's effective sample size ``n_eff``.

    Returns 0.0 when ``n_eff <= 0``.
    """
    if n_eff <= 0.0 or p <= 0.0:
        return 0.0
    p_c = min(1.0, max(0.0, float(p)))
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    center = p_c + z2 / (2.0 * n_eff)
    margin = z * math.sqrt((p_c * (1.0 - p_c) + z2 / (4.0 * n_eff)) / n_eff)
    return max(0.0, (center - margin) / denom)


def binary_entropy(p: float) -> float:
    """Shannon entropy (in bits, [0, 1]) for a Bernoulli probability."""
    p_c = min(1.0 - 1e-12, max(1e-12, float(p)))
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


def distance_weights(similarities: np.ndarray, tau: float = DEFAULT_TAU) -> np.ndarray:
    """
    Computes smooth exponential weights from cosine similarities ``s in [-1, 1]``:
    ``w_i = exp(-(1 - s_i) / tau)``.
    """
    dists = np.maximum(0.0, 1.0 - np.asarray(similarities, dtype=np.float64))
    scale = max(1e-4, float(tau))
    return np.exp(-dists / scale)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish's effective sample size ``(sum w)^2 / sum(w^2)``."""
    w = np.asarray(weights, dtype=np.float64)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def fold_target_names(raw_targets: Sequence[str]) -> Dict[str, str]:
    """
    Replicates :func:`sample.db._target_rollup`'s binomial strain-folding rule so named strains
    (e.g. ``Escherichia coli ATCC 25922``) collapse cleanly onto their canonical species
    (``Escherichia coli``) while human cancer cell lines (e.g. ``HeLa``, ``MCF-7``) remain
    distinct.
    """
    clean_set = sorted({str(t).strip() for t in raw_targets if t and str(t).strip()}, key=len)
    # Binomial parents: at least two whitespace-separated words (so bare genus names never fold).
    binomials = [t for t in clean_set if len(t.split()) >= 2]
    mapping: Dict[str, str] = {}
    for name in clean_set:
        parent = name
        for cand in binomials:
            if len(cand) >= len(name):
                break
            if name.startswith(cand + " "):
                parent = cand
                break
        mapping[name] = parent
    return mapping


def potency_to_uM(potency_neg_log10_M: float) -> float:
    """Converts ``-log10[M]`` potency back to micromolar (uM) concentration."""
    return float(10.0 ** (6.0 - float(potency_neg_log10_M)))


def build_knn_index(
    dataset_csv: Optional[str] = None,
    db_path: Optional[str] = None,
    index_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    top_targets: int = 25,
) -> Dict[str, Any]:
    """
    Builds the compact exact cosine-kNN index (``esm2_knn_index.npz`` + ``esm2_knn_meta.json``)
    over all curated real (non-decoy) peptides carrying ESM-2 320-D embeddings in
    ``final_dataset.csv`` and bioactivity annotations in ``sample.db``.
    """
    import pandas as pd

    dataset_csv = dataset_csv or os.path.join(
        str(DATA_DIR), "sample_final_release", "final_dataset.csv"
    )
    db_path = db_path or os.environ.get("SAMPLE_DB") or os.path.join(str(DATA_DIR), "sample.db")
    index_path = index_path or KNN_INDEX_PATH
    meta_path = meta_path or KNN_META_PATH

    if not os.path.isfile(dataset_csv):
        raise FileNotFoundError(f"Missing final_dataset.csv at {dataset_csv}")
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Missing sample.db at {db_path}")

    esm_cols = [f"esm2_dim_{i}" for i in range(320)]
    usecols = ["entry_id", "sequence", "is_decoy"] + esm_cols
    logger.info(f"Loading ESM-2 embeddings from {dataset_csv}...")
    df = pd.read_csv(dataset_csv, usecols=usecols, low_memory=False)
    df = df[df["is_decoy"].fillna(0).astype(int) == 0].copy()
    df = df.dropna(subset=["entry_id", "sequence"] + esm_cols)
    df = df.drop_duplicates(subset=["entry_id"], keep="first").reset_index(drop=True)

    entry_ids = df["entry_id"].astype(str).tolist()
    sequences = df["sequence"].astype(str).tolist()
    emb = df[esm_cols].to_numpy(dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    valid_mask = norms.squeeze(-1) > 1e-8
    if not np.all(valid_mask):
        entry_ids = [eid for eid, ok in zip(entry_ids, valid_mask) if ok]
        sequences = [seq for seq, ok in zip(sequences, valid_mask) if ok]
        emb = emb[valid_mask]
        norms = norms[valid_mask]
    emb_norm = (emb / norms).astype(np.float16)

    id_to_idx = {eid: i for i, eid in enumerate(entry_ids)}
    n_peptides = len(entry_ids)

    # Read activities and names from SQLite (real peptides only)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        raw_targets = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT target_organism FROM activities "
                "WHERE target_organism IS NOT NULL AND target_organism != ''"
            ).fetchall()
        ]
        target_map = fold_target_names(raw_targets)

        # Preferred peptide name per entry
        name_map: Dict[str, str] = {}
        for eid, pname in conn.execute(
            "SELECT entry_id, name FROM peptide_names WHERE name IS NOT NULL AND name != ''"
        ):
            if eid in id_to_idx and eid not in name_map:
                name_map[eid] = str(pname).strip()

        # Activity class multi-label matrix & target multi-label counts & quantitative potencies
        class_idx_map = {c: j for j, c in enumerate(ACTIVITY_CLASSES)}
        class_matrix = np.zeros((n_peptides, len(ACTIVITY_CLASSES)), dtype=np.uint8)
        has_any_activity = np.zeros(n_peptides, dtype=np.uint8)

        # Canonical target -> set of peptide indices (potent or active measurements)
        target_peptides: Dict[str, set] = {}
        # (canonical_target, metric_upper) -> {pep_idx: [potency_values]}
        potency_buckets: Dict[Tuple[str, str], Dict[int, List[float]]] = {}

        query = """
            SELECT a.entry_id, lower(a.activity_group), a.target_organism,
                   upper(a.activity_type), a.potency, a.value_mM
            FROM activities a
            JOIN peptides p ON p.entry_id = a.entry_id
            WHERE p.is_decoy = 0
        """
        for eid, grp, raw_t, metric, pot, val_mm in conn.execute(query):
            idx = id_to_idx.get(eid)
            if idx is None:
                continue
            has_any_activity[idx] = 1
            if grp in class_idx_map:
                class_matrix[idx, class_idx_map[grp]] = 1
            canon_t = target_map.get(str(raw_t).strip(), "") if raw_t else ""
            if canon_t:
                # Count as active against this target unless explicitly confirmed inactive (>100 uM)
                is_inactive = (val_mm is not None and float(val_mm) > 0.1)
                if not is_inactive:
                    target_peptides.setdefault(canon_t, set()).add(idx)
                # Quantitative potency bucket: valid finite potency (-log10[M] in [2.0, 10.0])
                if metric in ("MIC", "IC50", "MBC", "EC50", "HC50") and pot is not None:
                    try:
                        pval = float(pot)
                    except (TypeError, ValueError):
                        pval = float("nan")
                    if math.isfinite(pval) and 2.0 <= pval <= 10.0:
                        potency_buckets.setdefault((canon_t, metric), {}).setdefault(idx, []).append(pval)
    finally:
        conn.close()

    # Keep top canonical biological targets with >= 250 distinct active peptides
    ranked_targets = sorted(
        [(t, len(s)) for t, s in target_peptides.items() if len(s) >= 250],
        key=lambda x: x[1],
        reverse=True,
    )[:top_targets]
    canonical_targets = [t for t, _ in ranked_targets]
    target_matrix = np.zeros((n_peptides, len(canonical_targets)), dtype=np.uint8)
    for j, t in enumerate(canonical_targets):
        for idx in target_peptides[t]:
            target_matrix[idx, j] = 1

    # Keep quantitative (target, metric) endpoints with >= 200 distinct measured peptides
    potency_endpoints: List[str] = []
    potency_rows: List[np.ndarray] = []
    for (t, metric), pep_vals in sorted(
        potency_buckets.items(), key=lambda kv: len(kv[1]), reverse=True
    ):
        if len(pep_vals) < 200:
            continue
        if len(potency_endpoints) >= 20:
            break
        key = f"{t}::{metric}"
        potency_endpoints.append(key)
        arr = np.full(n_peptides, np.nan, dtype=np.float32)
        for idx, vals in pep_vals.items():
            arr[idx] = float(np.median(vals))
        potency_rows.append(arr)

    potency_matrix = (
        np.stack(potency_rows, axis=1)
        if potency_rows
        else np.zeros((n_peptides, 0), dtype=np.float32)
    )

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    np.savez_compressed(
        index_path,
        embeddings=emb_norm,
        class_matrix=class_matrix,
        target_matrix=target_matrix,
        potency_matrix=potency_matrix,
        has_any_activity=has_any_activity,
    )
    meta = {
        "n_peptides": n_peptides,
        "embedding_dim": int(emb_norm.shape[1]),
        "entry_ids": entry_ids,
        "sequences": sequences,
        "names": [name_map.get(eid, "") for eid in entry_ids],
        "activity_classes": list(ACTIVITY_CLASSES),
        "canonical_targets": canonical_targets,
        "potency_endpoints": potency_endpoints,
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    logger.info(
        f"Built ESM-2 kNN index: {n_peptides:,} peptides, {len(ACTIVITY_CLASSES)} activity classes, "
        f"{len(canonical_targets)} canonical targets, {len(potency_endpoints)} potency endpoints -> {index_path}"
    )
    return {
        "index_path": index_path,
        "meta_path": meta_path,
        "n_peptides": n_peptides,
        "n_targets": len(canonical_targets),
        "n_potency_endpoints": len(potency_endpoints),
    }


def load_validation_calibration(path: Optional[str] = None) -> Dict[str, Any]:
    """Loads calibrated high-trust gates and validation metrics if available."""
    p = path or KNN_VALIDATION_PATH
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning(f"Could not read kNN validation calibration at {p}: {exc}")
        return {}


def knn_index_available() -> bool:
    return os.path.isfile(KNN_INDEX_PATH) and os.path.isfile(KNN_META_PATH)


def load_knn_index(force_reload: bool = False) -> Optional[Dict[str, Any]]:
    """Loads and caches the in-memory exact cosine-kNN index and calibration gates."""
    global _CACHED_INDEX
    if _CACHED_INDEX is not None and not force_reload:
        return _CACHED_INDEX
    with _INDEX_LOCK:
        if _CACHED_INDEX is not None and not force_reload:
            return _CACHED_INDEX
        if not knn_index_available():
            return None
        npz = np.load(KNN_INDEX_PATH)
        with open(KNN_META_PATH, encoding="utf-8") as fh:
            meta = json.load(fh)
        calib = load_validation_calibration()
        _CACHED_INDEX = {
            "embeddings": np.asarray(npz["embeddings"], dtype=np.float32),
            "class_matrix": np.asarray(npz["class_matrix"], dtype=np.uint8),
            "target_matrix": np.asarray(npz["target_matrix"], dtype=np.uint8),
            "potency_matrix": np.asarray(npz["potency_matrix"], dtype=np.float32),
            "has_any_activity": np.asarray(npz["has_any_activity"], dtype=np.uint8),
            "entry_ids": meta["entry_ids"],
            "sequences": meta["sequences"],
            "names": meta["names"],
            "activity_classes": meta["activity_classes"],
            "canonical_targets": meta["canonical_targets"],
            "potency_endpoints": meta["potency_endpoints"],
            "calibration": calib,
        }
        return _CACHED_INDEX


def predict_from_neighbor_arrays(
    neighbor_indices: np.ndarray,
    neighbor_sims: np.ndarray,
    index: Dict[str, Any],
    *,
    tau: float = DEFAULT_TAU,
    min_sim: float = DEFAULT_MIN_SIM,
    top_neighbors_report: int = 10,
) -> Dict[str, Any]:
    """
    Given top-k neighbor indices and cosine similarities for a single query peptide, computes:
      - Similar entry hits (for provenance & inspection),
      - High-trust supported activity classes (with weighted probability, 95% LCB, mean similarity,
        effective neighbor support ``N_eff``, and entropy),
      - High-trust supported biological targets,
      - High-trust supported quantitative potency values (``-log10[M]`` and ``uM`` with calibrated
        90% conformal prediction intervals and explicit local uncertainty),
      - Transparent abstention summary when neighbor support or similarity is insufficient.
    """
    calib = index.get("calibration") or {}
    cfg = calib.get("config") or {}
    tau = float(cfg.get("tau", tau))
    min_sim = float(cfg.get("min_sim", min_sim))

def _format_similar_entries(
    neighbor_indices: np.ndarray,
    neighbor_sims: np.ndarray,
    index: Dict[str, Any],
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Formats top cosine-neighbor corpus hits for provenance and inspection."""
    class_names = index["activity_classes"]
    target_names = index["canonical_targets"]
    class_mat = index["class_matrix"]
    target_mat = index["target_matrix"]
    entry_ids = index["entry_ids"]
    sequences = index["sequences"]
    names = index["names"]

    similar_entries: List[Dict[str, Any]] = []
    for idx, sim in zip(neighbor_indices[:limit], neighbor_sims[:limit]):
        i = int(idx)
        acts = [class_names[j] for j in range(len(class_names)) if class_mat[i, j]]
        tgts = [target_names[j] for j in range(len(target_names)) if target_mat[i, j]][:5]
        similar_entries.append({
            "entry_id": entry_ids[i],
            "name": names[i] or None,
            "sequence": sequences[i],
            "similarity": round(float(sim), 4),
            "distance": round(float(max(0.0, 1.0 - float(sim))), 4),
            "activities": acts,
            "targets": tgts,
        })
    return similar_entries


def _evaluate_binary_endpoint(
    idxs: np.ndarray,
    sims: np.ndarray,
    weights: np.ndarray,
    w_sum: float,
    n_eff: float,
    mean_sim: float,
    y_col: np.ndarray,
    name: str,
    gate: Dict[str, Any],
    *,
    key_name: str,
    include_entropy: bool = False,
) -> Tuple[Dict[str, Any], bool, bool, bool]:
    """
    Evaluates one binary activity-class or biological-target endpoint from in-domain neighbors.

    Returns ``(row, has_positive_support, passes_pos_gate, passes_neg_gate_and_domain)``.
    """
    y = y_col[idxs].astype(np.float64)
    pos_mask = y > 0.5
    has_pos = bool(np.any(pos_mask))
    if has_pos:
        w_pos = weights[pos_mask]
        p_hat = float(np.sum(w_pos) / w_sum)
        pos_neff = effective_sample_size(w_pos)
        pos_mean_sim = float(np.sum(w_pos * sims[pos_mask]) / np.sum(w_pos))
    else:
        p_hat = 0.0
        pos_neff = 0.0
        pos_mean_sim = 0.0

    lcb = wilson_lcb(p_hat, n_eff)
    neg_lcb = wilson_lcb(1.0 - p_hat, n_eff)

    min_prob = float(gate.get("min_prob", DEFAULT_BINARY_GATE["min_prob"]))
    min_lcb95 = float(gate.get("min_lcb95", DEFAULT_BINARY_GATE["min_lcb95"]))
    min_mean_sim = float(gate.get("min_mean_sim", DEFAULT_BINARY_GATE["min_mean_sim"]))
    min_support_neff = float(gate.get("min_support_neff", DEFAULT_BINARY_GATE["min_support_neff"]))

    passes_pos = bool(
        has_pos
        and p_hat >= min_prob
        and lcb >= min_lcb95
        and pos_mean_sim >= min_mean_sim
        and pos_neff >= min_support_neff
    )
    in_calibrated_neighborhood = bool(mean_sim >= min_mean_sim and n_eff >= min_support_neff)
    passes_neg = bool(in_calibrated_neighborhood and p_hat < 0.5 and neg_lcb >= min_lcb95)

    row: Dict[str, Any] = {
        key_name: name,
        "probability": round(p_hat, 4),
        "lcb95": round(lcb, 4),
        "supporting_neighbors": int(np.sum(pos_mask)),
        "support_neff": round(pos_neff, 2),
        "mean_similarity": round(pos_mean_sim if has_pos else mean_sim, 4),
        "validated_precision": gate.get("validated_precision"),
    }
    if include_entropy:
        row["entropy_bits"] = round(binary_entropy(p_hat), 4)
    if passes_pos:
        row["trust_level"] = "high" if (lcb >= 0.70 and pos_mean_sim >= 0.90) else "strong"
    return row, has_pos, passes_pos, (in_calibrated_neighborhood and passes_neg)


def _evaluate_potency_endpoint(
    idxs: np.ndarray,
    sims: np.ndarray,
    weights: np.ndarray,
    pot_col: np.ndarray,
    ep_key: str,
    gate: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """
    Evaluates one quantitative potency endpoint (``-log10[M]``) with split-conformal 90% PI.

    Returns ``(row_or_none, passes_gate, abstained_reason)``.
    """
    vals = pot_col[idxs].astype(np.float64)
    measured = np.isfinite(vals)
    if int(np.sum(measured)) < 2:
        return (
            None,
            False,
            "Fewer than 2 in-domain neighbors have measured potency for this endpoint.",
        )

    w_m = weights[measured]
    v_m = vals[measured]
    s_m = sims[measured]
    wm_sum = float(np.sum(w_m))
    m_neff = effective_sample_size(w_m)
    m_sim = float(np.sum(w_m * s_m) / wm_sum)
    y_hat = float(np.sum(w_m * v_m) / wm_sum)
    w_var = float(np.sum(w_m * ((v_m - y_hat) ** 2)) / wm_sum)
    sigma_floor = float(gate.get("sigma_floor", DEFAULT_POTENCY_GATE["sigma_floor"]))
    sigma = math.sqrt(max(0.0, w_var) + sigma_floor * sigma_floor)
    q90 = float(gate.get("conformal_q90", DEFAULT_POTENCY_GATE["conformal_q90"]))
    half_width = q90 * sigma

    min_mean_sim = float(gate.get("min_mean_sim", DEFAULT_POTENCY_GATE["min_mean_sim"]))
    min_neff = float(gate.get("min_neff", DEFAULT_POTENCY_GATE["min_neff"]))
    max_sigma = float(gate.get("max_sigma", DEFAULT_POTENCY_GATE["max_sigma"]))
    passes_gate = bool(m_sim >= min_mean_sim and m_neff >= min_neff and sigma <= max_sigma)

    target_label, _, metric_label = ep_key.partition("::")
    pi_low = y_hat - half_width
    pi_high = y_hat + half_width
    row: Dict[str, Any] = {
        "target": target_label,
        "metric": metric_label,
        "predicted_potency_pM": round(y_hat, 3),
        "pi90_potency_low": round(pi_low, 3),
        "pi90_potency_high": round(pi_high, 3),
        "predicted_uM": round(potency_to_uM(y_hat), 3),
        "pi90_uM_low": round(potency_to_uM(pi_high), 3),
        "pi90_uM_high": round(potency_to_uM(pi_low), 3),
        "uncertainty_sigma": round(sigma, 3),
        "supporting_neighbors": int(np.sum(measured)),
        "support_neff": round(m_neff, 2),
        "mean_similarity": round(m_sim, 4),
        "validated_mae": gate.get("validated_mae"),
        "validated_pi90_coverage": gate.get("validated_pi90_coverage"),
        "trust_level": "high" if (m_sim >= 0.92 and sigma <= 0.45) else "strong",
    }
    abstained_reason = None
    if not passes_gate:
        abstained_reason = (
            f"Potency estimate withheld: neighbor support did not clear calibrated high-trust gates "
            f"(mean_sim={m_sim:.3f} vs {min_mean_sim:.2f}, N_eff={m_neff:.2f} vs {min_neff:.1f}, "
            f"sigma={sigma:.2f} vs {max_sigma:.2f})."
        )
    return row, passes_gate, abstained_reason


def predict_from_neighbor_arrays(
    neighbor_indices: np.ndarray,
    neighbor_sims: np.ndarray,
    index: Dict[str, Any],
    *,
    tau: float = DEFAULT_TAU,
    min_sim: float = DEFAULT_MIN_SIM,
    top_neighbors_report: int = 10,
) -> Dict[str, Any]:
    """
    Given top-k neighbor indices and cosine similarities for a single query peptide, computes:
      - Similar entry hits (for provenance & inspection),
      - High-trust supported activity classes (with weighted probability, 95% LCB, mean similarity,
        effective neighbor support ``N_eff``, and entropy),
      - High-trust supported biological targets,
      - High-trust supported quantitative potency values (``-log10[M]`` and ``uM`` with calibrated
        90% conformal prediction intervals and explicit local uncertainty),
      - Transparent abstention summary when neighbor support or similarity is insufficient.
    """
    calib = index.get("calibration") or {}
    cfg = calib.get("config") or {}
    tau = float(cfg.get("tau", tau))
    min_sim = float(cfg.get("min_sim", min_sim))

    sims_all = np.clip(np.asarray(neighbor_sims, dtype=np.float64), -1.0, 1.0)
    idxs_all = np.asarray(neighbor_indices, dtype=np.int64)

    # Format top similar entries regardless of trust gate so user always sees the nearest corpus hits
    class_names = index["activity_classes"]
    target_names = index["canonical_targets"]
    class_mat = index["class_matrix"]
    target_mat = index["target_matrix"]
    pot_mat = index["potency_matrix"]
    pot_endpoints = index["potency_endpoints"]
    similar_entries = _format_similar_entries(
        idxs_all, sims_all, index, limit=top_neighbors_report
    )

    # Filter neighbors to in-domain minimum similarity
    keep = sims_all >= min_sim
    if not np.any(keep):
        return {
            "trust_tier": "out_of_domain",
            "max_similarity": round(float(sims_all[0]), 4) if len(sims_all) else 0.0,
            "mean_similarity": 0.0,
            "n_eff_neighbors": 0.0,
            "epistemic_uncertainty": 1.0,
            "similar_entries": similar_entries,
            "supported_activities": [],
            "supported_targets": [],
            "supported_potencies": [],
            "abstained_reason": (
                f"Nearest curated peptide similarity ({float(sims_all[0]) if len(sims_all) else 0.0:.3f}) "
                f"is below the in-domain threshold ({min_sim:.2f}); all activity and target predictions withheld."
            ),
        }

    idxs = idxs_all[keep]
    sims = sims_all[keep]
    weights = distance_weights(sims, tau=tau)
    w_sum = float(np.sum(weights))
    n_eff = effective_sample_size(weights)
    mean_sim = float(np.sum(weights * sims) / w_sum)
    max_sim = float(np.max(sims))
    epistemic_unc = round(float(max(0.0, 1.0 - mean_sim)), 4)

    # 1. Functional Activity Classes (high-trust gated)
    class_gates = calib.get("activity_class_gates") or {}
    supported_activities: List[Dict[str, Any]] = []
    for j, cls_name in enumerate(class_names):
        gate = class_gates.get(cls_name, DEFAULT_BINARY_GATE)
        if gate.get("disabled"):
            continue
        row, has_pos, passes_pos, _ = _evaluate_binary_endpoint(
            idxs, sims, weights, w_sum, n_eff, mean_sim,
            class_mat[:, j], cls_name, gate,
            key_name="activity_class", include_entropy=True,
        )
        if has_pos and passes_pos:
            supported_activities.append(row)
    supported_activities.sort(key=lambda r: (r["lcb95"], r["probability"]), reverse=True)

    # 2. Canonical Biological Targets (high-trust gated)
    target_gates = calib.get("target_gates") or {}
    supported_targets: List[Dict[str, Any]] = []
    for j, tgt_name in enumerate(target_names):
        gate = target_gates.get(tgt_name, DEFAULT_BINARY_GATE)
        if gate.get("disabled"):
            continue
        row, has_pos, passes_pos, _ = _evaluate_binary_endpoint(
            idxs, sims, weights, w_sum, n_eff, mean_sim,
            target_mat[:, j], tgt_name, gate,
            key_name="target", include_entropy=False,
        )
        if has_pos and passes_pos:
            supported_targets.append(row)
    supported_targets.sort(key=lambda r: (r["lcb95"], r["probability"]), reverse=True)

    # 3. Quantitative Bioactivity Values (-log10[M] with conformal 90% PI, high-trust gated)
    pot_gates = calib.get("potency_gates") or {}
    supported_potencies: List[Dict[str, Any]] = []
    for j, ep_key in enumerate(pot_endpoints):
        gate = pot_gates.get(ep_key, DEFAULT_POTENCY_GATE)
        if gate.get("disabled"):
            continue
        row, passes_gate, _ = _evaluate_potency_endpoint(
            idxs, sims, weights, pot_mat[:, j], ep_key, gate
        )
        if row is not None and passes_gate:
            supported_potencies.append(row)
    supported_potencies.sort(key=lambda r: (r["uncertainty_sigma"], -r["mean_similarity"]))

    any_supported = bool(supported_activities or supported_targets or supported_potencies)
    if any_supported:
        trust_tier = "high_trust" if (mean_sim >= 0.90 and n_eff >= 4.0) else "strong_support"
        abstained_reason = None
    else:
        trust_tier = "abstained_low_support"
        abstained_reason = (
            "No activity class, biological target, or potency estimate cleared the calibrated "
            "high-trust support and uncertainty thresholds; predictions withheld to avoid low-confidence calls."
        )

    return {
        "trust_tier": trust_tier,
        "max_similarity": round(max_sim, 4),
        "mean_similarity": round(mean_sim, 4),
        "n_eff_neighbors": round(n_eff, 2),
        "epistemic_uncertainty": epistemic_unc,
        "similar_entries": similar_entries,
        "supported_activities": supported_activities,
        "supported_targets": supported_targets,
        "supported_potencies": supported_potencies,
        "abstained_reason": abstained_reason,
    }


def _embed_and_search(
    sequences: Sequence[str],
    *,
    k: int = DEFAULT_K,
    index: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Tuple[np.ndarray, np.ndarray]], Optional[str]]:
    """
    Loads the kNN index, embeds sequences with ESM-2, and returns top-k cosine neighbors per query.
    """
    idx_data = index if index is not None else load_knn_index()
    if idx_data is None:
        return None, [], "ESM-2 kNN index is not built on this server."

    from sample.esm_enrichment import compute_esm2_embeddings

    calib_k = int(((idx_data.get("calibration") or {}).get("config") or {}).get("k", k))
    k_eff = max(1, min(calib_k, len(idx_data["entry_ids"])))

    q_emb = compute_esm2_embeddings(list(sequences), batch_size=min(32, max(1, len(sequences))))
    if q_emb is None:
        return idx_data, [], "ESM-2 embedding model is unavailable on this server."

    q_mat = np.asarray(q_emb, dtype=np.float32)
    q_norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
    q_mat = q_mat / np.maximum(q_norms, 1e-8)

    # Exact cosine similarity matrix via single BLAS GEMM: (B, 320) @ (320, N) -> (B, N)
    ref_mat = idx_data["embeddings"]
    sim_mat = q_mat @ ref_mat.T

    neighbors: List[Tuple[np.ndarray, np.ndarray]] = []
    for row_idx in range(sim_mat.shape[0]):
        sims_row = sim_mat[row_idx]
        if k_eff < sims_row.shape[0]:
            part = np.argpartition(sims_row, -k_eff)[-k_eff:]
            order = part[np.argsort(sims_row[part])[::-1]]
        else:
            order = np.argsort(sims_row)[::-1]
        neighbors.append((order, sims_row[order]))
    return idx_data, neighbors, None


def predict_batch(
    sequences: Sequence[str],
    *,
    k: int = DEFAULT_K,
    index: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Embeds one or more query sequences with ESM-2 (``facebook/esm2_t6_8M_UR50D``) and runs exact
    distance-weighted, uncertainty-gated kNN prediction over the curated sAMPle corpus.
    """
    idx_data, neighbors, err_reason = _embed_and_search(sequences, k=k, index=index)
    if err_reason is not None or idx_data is None:
        return [
            {
                "trust_tier": "unavailable",
                "max_similarity": 0.0,
                "mean_similarity": 0.0,
                "n_eff_neighbors": 0.0,
                "epistemic_uncertainty": 1.0,
                "similar_entries": [],
                "supported_activities": [],
                "supported_targets": [],
                "supported_potencies": [],
                "abstained_reason": err_reason or "ESM-2 kNN predictor unavailable.",
            }
            for _ in sequences
        ]

    return [
        predict_from_neighbor_arrays(order, sims, idx_data)
        for order, sims in neighbors
    ]


def predict_endpoint_from_neighbor_arrays(
    neighbor_indices: np.ndarray,
    neighbor_sims: np.ndarray,
    index: Dict[str, Any],
    *,
    kind: str,
    endpoint: str,
    tau: float = DEFAULT_TAU,
    min_sim: float = DEFAULT_MIN_SIM,
    top_neighbors_report: int = 5,
) -> Dict[str, Any]:
    """
    Evaluates a single calibrated kNN endpoint (activity class, biological target, or quantitative
    potency) from precomputed top-k neighbor indices and cosine similarities.
    """
    calib = index.get("calibration") or {}
    cfg = calib.get("config") or {}
    tau = float(cfg.get("tau", tau))
    min_sim = float(cfg.get("min_sim", min_sim))

    sims_all = np.clip(np.asarray(neighbor_sims, dtype=np.float64), -1.0, 1.0)
    idxs_all = np.asarray(neighbor_indices, dtype=np.int64)
    similar_entries = _format_similar_entries(
        idxs_all, sims_all, index, limit=top_neighbors_report
    )
    max_sim_all = round(float(sims_all[0]), 4) if len(sims_all) else 0.0

    keep = sims_all >= min_sim
    if not np.any(keep):
        reason = (
            f"Nearest curated peptide similarity ({max_sim_all:.3f}) is below the in-domain "
            f"threshold ({min_sim:.2f}); prediction withheld."
        )
        return {
            "trust_tier": "out_of_domain",
            "in_domain": False,
            "probability": None,
            "predicted_label": None if kind == "quantitative_potency" else "abstained",
            "value": None,
            "predicted_uM": None,
            "details": {
                "trust_tier": "out_of_domain",
                "max_similarity": max_sim_all,
                "mean_similarity": 0.0,
                "n_eff_neighbors": 0.0,
                "epistemic_uncertainty": 1.0,
                "abstained_reason": reason,
                "similar_entries": similar_entries,
            },
        }

    idxs = idxs_all[keep]
    sims = sims_all[keep]
    weights = distance_weights(sims, tau=tau)
    w_sum = float(np.sum(weights))
    n_eff = effective_sample_size(weights)
    mean_sim = float(np.sum(weights * sims) / w_sum)
    max_sim = float(np.max(sims))
    epistemic_unc = round(float(max(0.0, 1.0 - mean_sim)), 4)

    if kind in ("activity_class", "biological_target"):
        if kind == "activity_class":
            names = index["activity_classes"]
            mat = index["class_matrix"]
            gates = calib.get("activity_class_gates") or {}
            key_name = "activity_class"
        else:
            names = index["canonical_targets"]
            mat = index["target_matrix"]
            gates = calib.get("target_gates") or {}
            key_name = "target"

        if endpoint not in names:
            raise ValueError(f"Unknown kNN {kind} endpoint {endpoint!r}.")
        col_idx = names.index(endpoint)
        gate = gates.get(endpoint, DEFAULT_BINARY_GATE)
        if gate.get("disabled"):
            raise ValueError(f"kNN {kind} endpoint {endpoint!r} is disabled by calibration gates.")

        row, _, passes_pos, passes_neg_in_domain = _evaluate_binary_endpoint(
            idxs, sims, weights, w_sum, n_eff, mean_sim,
            mat[:, col_idx], endpoint, gate,
            key_name=key_name, include_entropy=(kind == "activity_class"),
        )
        min_mean_sim = float(gate.get("min_mean_sim", DEFAULT_BINARY_GATE["min_mean_sim"]))
        min_support_neff = float(gate.get("min_support_neff", DEFAULT_BINARY_GATE["min_support_neff"]))
        in_calibrated_domain = bool(mean_sim >= min_mean_sim and n_eff >= min_support_neff)

        if passes_pos:
            predicted_label = "active"
            in_domain = True
            trust_tier = "high_trust" if (mean_sim >= 0.90 and n_eff >= 4.0) else "strong_support"
            abstained_reason = None
        elif passes_neg_in_domain:
            predicted_label = "inactive"
            in_domain = True
            trust_tier = "high_trust" if (mean_sim >= 0.90 and n_eff >= 4.0) else "strong_support"
            abstained_reason = None
        else:
            predicted_label = "abstained"
            in_domain = in_calibrated_domain
            trust_tier = "abstained_low_support"
            if not in_calibrated_domain:
                abstained_reason = (
                    f"Neighbor support did not clear calibrated domain thresholds "
                    f"(mean_sim={mean_sim:.3f} vs {min_mean_sim:.2f}, N_eff={n_eff:.2f} vs {min_support_neff:.1f})."
                )
            else:
                abstained_reason = (
                    f"Neighbor consensus (prob={row['probability']:.3f}, LCB95={row['lcb95']:.3f}) "
                    f"did not clear the high-trust gate; prediction withheld."
                )

        return {
            "trust_tier": trust_tier,
            "in_domain": in_domain,
            "probability": row["probability"],
            "predicted_label": predicted_label,
            "value": None,
            "predicted_uM": None,
            "details": {
                "trust_tier": trust_tier,
                "max_similarity": round(max_sim, 4),
                "mean_similarity": round(mean_sim, 4),
                "n_eff_neighbors": round(n_eff, 2),
                "epistemic_uncertainty": epistemic_unc,
                "lcb95": row["lcb95"],
                "supporting_neighbors": row["supporting_neighbors"],
                "support_neff": row["support_neff"],
                "validated_precision": row["validated_precision"],
                "abstained_reason": abstained_reason,
                "similar_entries": similar_entries,
            },
        }

    if kind == "quantitative_potency":
        endpoints = index["potency_endpoints"]
        if endpoint not in endpoints:
            raise ValueError(f"Unknown kNN quantitative_potency endpoint {endpoint!r}.")
        col_idx = endpoints.index(endpoint)
        gate = (calib.get("potency_gates") or {}).get(endpoint, DEFAULT_POTENCY_GATE)
        if gate.get("disabled"):
            raise ValueError(f"kNN potency endpoint {endpoint!r} is disabled by calibration gates.")

        row, passes_gate, abstained_reason = _evaluate_potency_endpoint(
            idxs, sims, weights, index["potency_matrix"][:, col_idx], endpoint, gate
        )
        if row is None or not passes_gate:
            details: Dict[str, Any] = {
                "trust_tier": "abstained_low_support",
                "max_similarity": round(max_sim, 4),
                "mean_similarity": round(mean_sim, 4),
                "n_eff_neighbors": round(n_eff, 2),
                "epistemic_uncertainty": epistemic_unc,
                "abstained_reason": abstained_reason,
                "similar_entries": similar_entries,
            }
            if row is not None:
                details.update({
                    "uncertainty_sigma": row["uncertainty_sigma"],
                    "supporting_neighbors": row["supporting_neighbors"],
                    "support_neff": row["support_neff"],
                })
            return {
                "trust_tier": "abstained_low_support",
                "in_domain": False,
                "probability": None,
                "predicted_label": None,
                "value": None,
                "predicted_uM": None,
                "details": details,
            }

        trust_tier = "high_trust" if (row["mean_similarity"] >= 0.92 and row["uncertainty_sigma"] <= 0.45) else "strong_support"
        return {
            "trust_tier": trust_tier,
            "in_domain": True,
            "probability": None,
            "predicted_label": None,
            "value": row["predicted_potency_pM"],
            "predicted_uM": row["predicted_uM"],
            "details": {
                "trust_tier": trust_tier,
                "max_similarity": round(max_sim, 4),
                "mean_similarity": row["mean_similarity"],
                "n_eff_neighbors": row["support_neff"],
                "epistemic_uncertainty": epistemic_unc,
                "predicted_uM": row["predicted_uM"],
                "pi90_potency_low": row["pi90_potency_low"],
                "pi90_potency_high": row["pi90_potency_high"],
                "pi90_uM_low": row["pi90_uM_low"],
                "pi90_uM_high": row["pi90_uM_high"],
                "uncertainty_sigma": row["uncertainty_sigma"],
                "supporting_neighbors": row["supporting_neighbors"],
                "support_neff": row["support_neff"],
                "validated_mae": row["validated_mae"],
                "validated_pi90_coverage": row["validated_pi90_coverage"],
                "abstained_reason": None,
                "similar_entries": similar_entries,
            },
        }

    raise ValueError(f"Unsupported kNN endpoint kind {kind!r}.")


def predict_endpoint_batch(
    sequences: Sequence[str],
    *,
    kind: str,
    endpoint: str,
    k: int = DEFAULT_K,
    index: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Embeds one or more query sequences with ESM-2 and runs exact distance-weighted,
    uncertainty-gated kNN prediction for a single registered kNN endpoint.
    """
    idx_data, neighbors, err_reason = _embed_and_search(sequences, k=k, index=index)
    if err_reason is not None or idx_data is None:
        return [
            {
                "trust_tier": "unavailable",
                "in_domain": None,
                "probability": None,
                "predicted_label": None,
                "value": None,
                "predicted_uM": None,
                "abstained_reason": err_reason or "ESM-2 kNN predictor unavailable.",
                "details": {
                    "trust_tier": "unavailable",
                    "abstained_reason": err_reason or "ESM-2 kNN predictor unavailable.",
                },
            }
            for _ in sequences
        ]

    return [
        predict_endpoint_from_neighbor_arrays(
            order, sims, idx_data, kind=kind, endpoint=endpoint
        )
        for order, sims in neighbors
    ]


def export_knn_to_sample_amp_pred(
    *,
    validation_path: Optional[str] = None,
    index_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    dest_repo: str = "/home/lab-bioinfo-pc-08/Documentos/sample-amp-pred",
) -> Dict[str, Any]:
    """
    Exports the ESM-2 kNN reference index, metadata, and calibrated served-model manifest into the
    standalone ``sample-amp-pred`` repository with zero dependency on the ``sample`` package.
    """
    import shutil
    from sample.model_registry import _knn_models_from_report, _knn_slug

    val_src = validation_path or KNN_VALIDATION_PATH
    idx_src = index_path or KNN_INDEX_PATH
    meta_src = meta_path or KNN_META_PATH
    for p in (val_src, idx_src, meta_src):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required kNN artifact missing at {p}")

    report = load_validation_calibration(val_src)
    registry_entries = _knn_models_from_report(report)

    knn_dir = os.path.join(dest_repo, "src", "sample_amp_pred", "data", "knn")
    os.makedirs(knn_dir, exist_ok=True)
    shutil.copy2(idx_src, os.path.join(knn_dir, "esm2_knn_index.npz"))
    shutil.copy2(meta_src, os.path.join(knn_dir, "esm2_knn_meta.json"))

    manifest_models: List[Dict[str, Any]] = []
    for entry in registry_entries:
        kind = entry["knn_kind"]
        endpoint = entry["knn_endpoint"]
        if kind == "quantitative_potency":
            model_key = f"knn_{_knn_slug(entry['target'])}__{_knn_slug(entry['metric_name'])}"
        else:
            model_key = f"knn_{_knn_slug(endpoint)}"
        m_metrics = entry.get("metrics") or {}
        manifest_models.append({
            "model_key": model_key,
            "model_id": entry["model_id"],
            "knn_kind": kind,
            "knn_endpoint": endpoint,
            "target": entry.get("target") or endpoint,
            "metric": entry.get("metric_name") or ("binary" if entry["learning_task"] == "classification" else ""),
            "learning_task": entry["learning_task"],
            "label": entry["label"],
            "n_samples": m_metrics.get("n_samples"),
            "n_positives": m_metrics.get("n_positives"),
            "holdout": m_metrics.get("holdout") or {},
            "holdout_ci95": m_metrics.get("holdout_ci95") or {},
            "high_trust_selective": m_metrics.get("high_trust_selective") or {},
            "full_coverage": m_metrics.get("full_coverage") or {},
            "gate": m_metrics.get("gate") or {},
        })

    manifest = {
        "generated_at": report.get("generated_at"),
        "algorithm": "Distance-weighted ESM-2 cosine kNN (facebook/esm2_t6_8M_UR50D)",
        "validation_protocol": report.get("validation_protocol") or {},
        "config": report.get("config") or {"k": DEFAULT_K, "tau": DEFAULT_TAU, "min_sim": DEFAULT_MIN_SIM},
        "activity_class_gates": report.get("activity_class_gates") or {},
        "target_gates": report.get("target_gates") or {},
        "potency_gates": report.get("potency_gates") or {},
        "published_count": len(manifest_models),
        "models": manifest_models,
    }
    manifest_path = os.path.join(knn_dir, "knn_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info("Exported %d kNN model(s) and ESM-2 index to %s", len(manifest_models), knn_dir)
    return manifest
