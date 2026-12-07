"""
Multi-peptide annotation module combining:
  1. Physicochemical descriptors & secondary-structure propensity,
  2. Pfam-A family/domain search (batched ``hmmsearch --cut_ga``),
  3. sAMPle derived HMM profile search (batched ``hmmscan``), and
  4. Distance-weighted, uncertainty-aware ESM-2 kNN similarity search predicting strongly
     supported biological activity classes, canonical biological targets, and quantitative
     potency values (``-log10[M]`` / ``uM`` with calibrated 90% conformal intervals).

Only high-trust, strongly supported predictions clearing out-of-fold 40% CD-HIT calibrated gates
are reported; low-support or out-of-domain queries explicitly abstain.
"""
import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sample.config import DATA_DIR
from sample.knn_predictor import (
    knn_index_available,
    load_validation_calibration,
    predict_batch,
)

logger = logging.getLogger("sample.peptide_annotation")

PFAM_HMM_PATH = os.path.join(str(DATA_DIR), "pfam", "Pfam-A.hmm")
SAMPLE_FAMILY_HMM_PATH = os.path.join(str(DATA_DIR), "families", "hmms", "all_families.hmm")
_UNRELIABLE_FAMILY_HMMS = frozenset({"SAMPLE_FAM_000001"})

MAX_BATCH_PEPTIDES = 50
_VALID_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def parse_peptide_batch(raw_input: str, max_peptides: int = MAX_BATCH_PEPTIDES) -> List[Dict[str, str]]:
    """
    Parses plain-line or FASTA-formatted input into ``[{"name", "sequence", "error"}]``.
    Supports 1 or more peptides cleanly.
    """
    text = str(raw_input or "").strip()
    if not text:
        return []

    records: List[Tuple[str, str]] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    if any(ln.startswith(">") for ln in lines):
        cur_name: Optional[str] = None
        cur_chunks: List[str] = []
        for ln in lines:
            if ln.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(cur_chunks)))
                cur_name = ln[1:].strip() or f"peptide_{len(records) + 1}"
                cur_chunks = []
            else:
                if cur_name is None:
                    cur_name = f"peptide_{len(records) + 1}"
                cur_chunks.append(ln)
        if cur_name is not None:
            records.append((cur_name, "".join(cur_chunks)))
    else:
        for i, ln in enumerate(lines, start=1):
            parts = ln.split()
            if len(parts) == 2 and _VALID_AA_RE.match(parts[1].upper()):
                records.append((parts[0], parts[1]))
            else:
                records.append((f"peptide_{i}", "".join(parts)))

    parsed: List[Dict[str, str]] = []
    for i, (name, raw_seq) in enumerate(records[:max_peptides], start=1):
        seq = re.sub(r"\s+", "", raw_seq).upper()
        err = ""
        if len(seq) < 3:
            err = "Sequence must be at least 3 amino acid residues."
        elif len(seq) > 400:
            err = "Sequence exceeds maximum length (400 residues)."
        elif not _VALID_AA_RE.match(seq):
            bad = sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWY"))
            err = f"Non-canonical amino acid characters: {', '.join(bad)}"
        parsed.append({"id": f"q{i}", "name": name[:120], "sequence": seq, "error": err})
    return parsed


def compute_physicochemical_features(sequence: str) -> Dict[str, Any]:
    """
    Computes sequence-derived physicochemical descriptors and secondary-structure propensities
    matching sAMPle's core enrichment definitions.
    """
    seq = str(sequence).upper().strip()
    features: Dict[str, Any] = {
        "sequence_length": len(seq),
        "molecular_weight": None,
        "net_charge_ph74": None,
        "isoelectric_point": None,
        "hydrophobicity_gravy": None,
        "boman_index": None,
        "aliphatic_index": None,
        "instability_index": None,
        "hydrophobic_moment_alpha": None,
        "hydrophobic_moment_beta": None,
        "hydrophobic_fraction": None,
        "cationic_fraction": None,
        "anionic_fraction": None,
        "logp": None,
        "tpsa": None,
        "h_bond_donors": None,
        "h_bond_acceptors": None,
        "secondary_structure": None,
    }
    if not seq:
        return features

    from sample.cache import cache_get, cache_set, sha256_json

    phys_checksum = sha256_json({"v": 1, "seq": seq})
    cached_phys = cache_get("peptide_physicochemical", phys_checksum)
    if isinstance(cached_phys, dict):
        return cached_phys

    n = len(seq)
    hydrophobic = sum(1 for c in seq if c in "AILMFWV")
    cationic = sum(1 for c in seq if c in "KRH")
    anionic = sum(1 for c in seq if c in "DE")
    features["hydrophobic_fraction"] = round(hydrophobic / n, 4)
    features["cationic_fraction"] = round(cationic / n, 4)
    features["anionic_fraction"] = round(anionic / n, 4)

    try:
        import peptides as pep_lib

        p = pep_lib.Peptide(seq)
        features["molecular_weight"] = round(float(p.molecular_weight()), 2)
        features["net_charge_ph74"] = round(float(p.charge(pH=7.4)), 3)
        features["isoelectric_point"] = round(float(p.isoelectric_point()), 3)
        features["hydrophobicity_gravy"] = round(float(p.hydrophobicity(scale="KyteDoolittle")), 4)
        features["boman_index"] = round(float(p.boman()), 4)
        features["aliphatic_index"] = round(float(p.aliphatic_index()), 2)
        features["instability_index"] = round(float(p.instability_index()), 2)
        features["hydrophobic_moment_alpha"] = round(float(p.hydrophobic_moment(window=min(11, n), angle=100)), 4)
        features["hydrophobic_moment_beta"] = round(float(p.hydrophobic_moment(window=min(11, n), angle=160)), 4)
    except Exception:
        try:
            from Bio.SeqUtils.ProtParam import ProteinAnalysis

            pa = ProteinAnalysis(seq)
            features["molecular_weight"] = round(float(pa.molecular_weight()), 2)
            features["net_charge_ph74"] = round(float(pa.charge_at_pH(7.4)), 3)
            features["isoelectric_point"] = round(float(pa.isoelectric_point()), 3)
            features["hydrophobicity_gravy"] = round(float(pa.gravy()), 4)
            features["instability_index"] = round(float(pa.instability_index()), 2)
        except Exception as exc:
            logger.debug(f"Sequence physicochemical computation failed: {exc}")

    # RDKit molecular descriptors (fast for peptides <= 120 aa)
    if n <= 120:
        try:
            from rdkit import Chem
            from rdkit.Chem import Crippen, Descriptors, Lipinski

            mol = Chem.MolFromSequence(seq)
            if mol is not None:
                features["logp"] = round(float(Crippen.MolLogP(mol)), 3)
                features["tpsa"] = round(float(Descriptors.TPSA(mol)), 2)
                features["h_bond_donors"] = int(Lipinski.NumHDonors(mol))
                features["h_bond_acceptors"] = int(Lipinski.NumHAcceptors(mol))
        except Exception as exc:
            logger.debug(f"RDKit descriptor computation skipped: {exc}")

    try:
        from sample.secondary_structure import summarize

        features["secondary_structure"] = summarize(seq)
    except Exception:
        pass

    cache_set("peptide_physicochemical", phys_checksum, features)
    return features


def batch_pfam_scan(
    items: Sequence[Tuple[str, str]],
    *,
    hmm_path: Optional[str] = None,
    max_hits_per_seq: int = 10,
) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
    """
    Runs a single batched ``hmmsearch --cut_ga`` against Pfam-A across all submitted sequences.

    :returns: ``(hits_by_id, ran_successfully)``.
    """
    hits_by_id: Dict[str, List[Dict[str, Any]]] = {qid: [] for qid, _ in items}
    path = hmm_path or PFAM_HMM_PATH
    if not items or not os.path.isfile(path):
        return hits_by_id, False

    with tempfile.TemporaryDirectory() as tmp:
        fasta_path = os.path.join(tmp, "batch.fasta")
        domtbl_path = os.path.join(tmp, "pfam.domtbl")
        with open(fasta_path, "w", encoding="utf-8") as fh:
            for qid, seq in items:
                fh.write(f">{qid}\n{seq}\n")
        try:
            subprocess.run(
                ["hmmsearch", "--cut_ga", "--domtblout", domtbl_path, path, fasta_path],
                capture_output=True,
                text=True,
                check=True,
                timeout=180,
            )
            with open(domtbl_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    fields = line.split()
                    if len(fields) < 19:
                        continue
                    qid = fields[0]
                    if qid not in hits_by_id:
                        continue
                    family = fields[3]
                    accession = fields[4].split(".")[0]
                    try:
                        evalue = float(fields[6])
                        score = float(fields[7])
                        env_from = int(fields[19]) if len(fields) > 20 else None
                        env_to = int(fields[20]) if len(fields) > 20 else None
                    except ValueError:
                        continue
                    hits_by_id[qid].append({
                        "family": family,
                        "accession": accession,
                        "evalue": evalue,
                        "score": round(score, 2),
                        "env_from": env_from,
                        "env_to": env_to,
                        "pfam_url": f"https://www.ebi.ac.uk/interpro/entry/pfam/{accession}/",
                    })
            for qid in hits_by_id:
                # Deduplicate by accession keeping best E-value
                best: Dict[str, Dict[str, Any]] = {}
                for h in sorted(hits_by_id[qid], key=lambda x: x["evalue"]):
                    if h["accession"] not in best:
                        best[h["accession"]] = h
                hits_by_id[qid] = list(best.values())[:max_hits_per_seq]
            return hits_by_id, True
        except Exception as exc:
            logger.error(f"Batched Pfam scan failed: {exc}")
            return hits_by_id, False


def batch_sample_hmm_scan(
    items: Sequence[Tuple[str, str]],
    *,
    hmm_path: Optional[str] = None,
    max_hits_per_seq: int = 10,
) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
    """
    Runs a single batched ``hmmscan`` against sAMPle's pressed derived family HMM profiles
    (``data/families/hmms/all_families.hmm``), excluding unreliable ``SAMPLE_FAM_000001``.
    """
    hits_by_id: Dict[str, List[Dict[str, Any]]] = {qid: [] for qid, _ in items}
    path = hmm_path or SAMPLE_FAMILY_HMM_PATH
    if not items or not os.path.isfile(path + ".h3p"):
        return hits_by_id, False

    with tempfile.TemporaryDirectory() as tmp:
        fasta_path = os.path.join(tmp, "batch.fasta")
        tblout_path = os.path.join(tmp, "sample_hmm.tblout")
        with open(fasta_path, "w", encoding="utf-8") as fh:
            for qid, seq in items:
                fh.write(f">{qid}\n{seq}\n")
        try:
            subprocess.run(
                ["hmmscan", "--tblout", tblout_path, "--noali", path, fasta_path],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            with open(tblout_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = line.split(None, 18)
                    if len(parts) < 7:
                        continue
                    family_id = parts[0]
                    qid = parts[2]
                    if qid not in hits_by_id or family_id in _UNRELIABLE_FAMILY_HMMS:
                        continue
                    try:
                        evalue = float(parts[4])
                        score = float(parts[5])
                        bias = float(parts[6])
                    except ValueError:
                        continue
                    if evalue > 1e-2:
                        continue
                    hits_by_id[qid].append({
                        "family_id": family_id,
                        "evalue": evalue,
                        "score": round(score, 2),
                        "bias": round(bias, 2),
                        "family_url": f"/search?family={family_id}",
                    })
            for qid in hits_by_id:
                hits_by_id[qid].sort(key=lambda h: h["evalue"])
                hits_by_id[qid] = hits_by_id[qid][:max_hits_per_seq]
            return hits_by_id, True
        except Exception as exc:
            logger.error(f"Batched sAMPle HMM scan failed: {exc}")
            return hits_by_id, False


def annotate_peptides(
    raw_input: str,
    *,
    include_pfam: bool = True,
    include_sample_hmms: bool = True,
    include_knn: bool = True,
    max_peptides: int = MAX_BATCH_PEPTIDES,
) -> Dict[str, Any]:
    """
    Annotates 1 or more peptide sequences (plain lines or multi-FASTA) end-to-end:
      - Physicochemical descriptors & secondary-structure propensities
      - Pfam-A family/domain hits (``hmmsearch --cut_ga``)
      - sAMPle derived HMM profile hits (``hmmscan``)
      - Distance-weighted, uncertainty-gated ESM-2 kNN predictions for biological activity classes,
        canonical biological targets, and quantitative potency values (``-log10[M]`` / ``uM``)
    """
    parsed = parse_peptide_batch(raw_input, max_peptides=max_peptides)
    if not parsed:
        raise ValueError("Please supply at least one peptide sequence (plain text or FASTA).")

    from sample.cache import cache_get, cache_set, sha256_json

    valid_items = [(p["id"], p["sequence"]) for p in parsed if not p["error"]]

    # Check Redis SHA-256 cache per valid peptide (sequence + selected tool flags).
    checksum_by_id: Dict[str, str] = {}
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    uncached_unique_by_checksum: Dict[str, Tuple[str, str]] = {}
    for qid, seq in valid_items:
        cs = sha256_json({
            "v": 1,
            "seq": seq,
            "include_pfam": bool(include_pfam),
            "include_sample_hmms": bool(include_sample_hmms),
            "include_knn": bool(include_knn),
        })
        checksum_by_id[qid] = cs
        hit = cache_get("peptide_annotation", cs)
        if isinstance(hit, dict):
            cached_by_id[qid] = hit
        elif cs not in uncached_unique_by_checksum:
            uncached_unique_by_checksum[cs] = (qid, seq)

    uncached_items: List[Tuple[str, str]] = list(uncached_unique_by_checksum.values())

    # 1. Batched Pfam-A scan (uncached sequences only)
    pfam_hits: Dict[str, List[Dict[str, Any]]] = {qid: [] for qid, _ in uncached_items}
    pfam_ran = False
    if include_pfam and uncached_items:
        pfam_hits, pfam_ran = batch_pfam_scan(uncached_items)

    # 2. Batched sAMPle HMM scan (uncached sequences only)
    sample_hmm_hits: Dict[str, List[Dict[str, Any]]] = {qid: [] for qid, _ in uncached_items}
    sample_hmm_ran = False
    if include_sample_hmms and uncached_items:
        sample_hmm_hits, sample_hmm_ran = batch_sample_hmm_scan(uncached_items)

    # 3. Batched ESM-2 distance-weighted uncertainty-aware kNN prediction (uncached sequences only)
    knn_by_id: Dict[str, Dict[str, Any]] = {}
    if include_knn and uncached_items:
        preds = predict_batch([seq for _, seq in uncached_items])
        for (qid, _), pred in zip(uncached_items, preds):
            knn_by_id[qid] = pred

    # Store each newly computed peptide annotation in Redis (no TTL; reset on app restart).
    computed_by_checksum: Dict[str, Dict[str, Any]] = {}
    for cs, (rep_qid, seq) in uncached_unique_by_checksum.items():
        payload = {
            "physicochemical": compute_physicochemical_features(seq),
            "pfam_hits": pfam_hits.get(rep_qid, []),
            "sample_hmm_hits": sample_hmm_hits.get(rep_qid, []),
            "knn_prediction": knn_by_id.get(rep_qid),
            "pfam_ran": bool(pfam_ran),
            "sample_hmm_ran": bool(sample_hmm_ran),
        }
        computed_by_checksum[cs] = payload
        cache_set("peptide_annotation", cs, payload)

    any_pfam_ran = bool(pfam_ran) or any(bool(v.get("pfam_ran")) for v in cached_by_id.values())
    any_sample_hmm_ran = bool(sample_hmm_ran) or any(
        bool(v.get("sample_hmm_ran")) for v in cached_by_id.values()
    )

    # 4. Assemble per-peptide results in original submission order
    results: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    for p in parsed:
        qid = p["id"]
        if p["error"]:
            results.append({
                "id": qid,
                "name": p["name"],
                "sequence": p["sequence"],
                "error": p["error"],
                "physicochemical": None,
                "pfam_hits": [],
                "sample_hmm_hits": [],
                "knn_prediction": None,
                "cached": False,
            })
            continue

        cs = checksum_by_id[qid]
        if qid in cached_by_id:
            entry = cached_by_id[qid]
            is_cached = True
            cache_hits += 1
        else:
            entry = computed_by_checksum[cs]
            is_cached = False
            cache_misses += 1

        results.append({
            "id": qid,
            "name": p["name"],
            "sequence": p["sequence"],
            "error": None,
            "physicochemical": entry.get("physicochemical"),
            "pfam_hits": entry.get("pfam_hits") or [],
            "sample_hmm_hits": entry.get("sample_hmm_hits") or [],
            "knn_prediction": entry.get("knn_prediction"),
            "cached": is_cached,
        })

    calib = load_validation_calibration()
    return {
        "count": len(results),
        "valid_count": len(valid_items),
        "tools_status": {
            "pfam_requested": bool(include_pfam),
            "pfam_available": os.path.isfile(PFAM_HMM_PATH),
            "pfam_ran": any_pfam_ran,
            "sample_hmms_available": os.path.isfile(SAMPLE_FAMILY_HMM_PATH + ".h3p"),
            "sample_hmms_ran": any_sample_hmm_ran,
            "knn_index_available": knn_index_available(),
            "validation_calibrated": bool(calib),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
        },
        "validation_summary": calib.get("validation_protocol") if calib else None,
        "results": results,
    }
