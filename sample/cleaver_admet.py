"""
Integration adapter for `sample-cleaver` (Cleaver v3.0 — Peptide Proteolytic Half-Life,
ExPASy PeptideCutter & MEROPS Cleavage, OECD Applicability Domain, and ADMET Prediction Suite;
https://github.com/omixlab/sample-cleaver).

Caches per-(sequence, environment) results in Redis by canonical SHA-256 checksum (no TTL;
reset strictly on application restart via `sample.cache`). Degrades gracefully to
`sample.admet.admet_profile` if the optional `cleaver` package is unavailable.
"""
from __future__ import annotations

import logging
import threading
import warnings
from typing import Any, Dict, List, Optional

logger = logging.getLogger("sample.cleaver_admet")

ENVIRONMENTS: List[str] = [
    "Human Plasma",
    "Human Serum",
    "Mammalian Plasma",
    "Mammalian Serum",
    "Whole Blood",
    "Simulated Intestinal Fluid (SIF)",
]

MAX_ADMET_PEPTIDES: int = 50

_lock = threading.RLock()
_predictor: Any = None
_predictor_loaded: bool = False
_predictor_error: Optional[str] = None


def _get_cleaver_predictor() -> Any:
    """Lazily loads the bundled Cleaver v3.0 SVR-RBF predictor singleton."""
    global _predictor, _predictor_loaded, _predictor_error
    with _lock:
        if _predictor_loaded:
            return _predictor
        _predictor_loaded = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from cleaver.deployment.predictor import CleaverPredictor, DEFAULT_MODEL_PATH

                _predictor = CleaverPredictor.from_file(DEFAULT_MODEL_PATH)
                _predictor_error = None
                logger.info("Loaded sample-cleaver v3.0 predictor from %s", DEFAULT_MODEL_PATH)
        except Exception as exc:
            _predictor = None
            _predictor_error = str(exc)
            logger.warning("sample-cleaver predictor unavailable (%s); falling back to sample.admet.", exc)
        return _predictor


def cleaver_available() -> bool:
    """Returns True when the bundled sample-cleaver v3.0 SVR-RBF predictor is loadable."""
    return _get_cleaver_predictor() is not None


def _summarize_cleaver_output(raw: Dict[str, Any], name: str, cached: bool) -> Dict[str, Any]:
    """Extracts a compact, JSON-safe summary from CleaverPredictor.predict()."""
    ad = raw.get("applicability_domain") or {}
    admet = raw.get("admet") or {}
    pc = raw.get("peptidecutter") or {}
    cleavage_sites = raw.get("cleavage_sites") or []
    rational_mods = raw.get("rational_modifications") or []
    drivers = raw.get("degradation_drivers") or []

    # Summarize ExPASy PeptideCutter hits (top enzymes by cut count)
    pc_summary: List[Dict[str, Any]] = []
    if isinstance(pc, dict):
        enzymes = pc.get("enzymes") or pc.get("rules") or pc
        if isinstance(enzymes, dict):
            for enz_name, enz_val in enzymes.items():
                if isinstance(enz_val, dict):
                    sites = enz_val.get("sites") or enz_val.get("positions") or []
                    cnt = enz_val.get("count", len(sites) if isinstance(sites, list) else 0)
                    if cnt:
                        pc_summary.append({"enzyme": str(enz_name), "count": int(cnt), "sites": list(sites)[:15]})
                elif isinstance(enz_val, list) and enz_val:
                    pc_summary.append({"enzyme": str(enz_name), "count": len(enz_val), "sites": enz_val[:15]})
            pc_summary.sort(key=lambda x: -x["count"])

    env_preds: Dict[str, Any] = {}
    for env_name, ev in (raw.get("predictions") or {}).items():
        if isinstance(ev, dict):
            env_preds[env_name] = {
                "display_value": ev.get("display_value"),
                "display_95_ci": ev.get("display_95_ci"),
                "t_half_seconds": ev.get("t_half_seconds"),
                "t_half_minutes": ev.get("t_half_minutes"),
                "stability_class": ev.get("stability_class"),
            }

    return {
        "peptide_name": name,
        "sequence": raw.get("clean_sequence") or raw.get("sequence"),
        "length": raw.get("length"),
        "engine": "sample-cleaver v3.0 (SVR-RBF)",
        "primary_environment": raw.get("primary_environment"),
        "display_value": raw.get("display_value"),
        "display_95_ci": raw.get("display_95_ci"),
        "t_half_seconds": raw.get("t_half_seconds"),
        "t_half_minutes": raw.get("t_half_minutes"),
        "t_half_hours": raw.get("t_half_hours"),
        "stability_class": raw.get("stability_class"),
        "predictions": env_preds,
        "admet": admet,
        "applicability_domain": {
            "status": ad.get("status") or ad.get("domain_status"),
            "in_domain": ad.get("in_domain"),
            "explicit_user_message": ad.get("explicit_user_message"),
            "leverage_ratio": (ad.get("leverage") or {}).get("ratio") if isinstance(ad.get("leverage"), dict) else ad.get("h_ratio"),
            "mahalanobis_ratio": (ad.get("mahalanobis") or {}).get("ratio_95") if isinstance(ad.get("mahalanobis"), dict) else ad.get("d_ratio_95"),
        },
        "cleavage_sites": cleavage_sites[:20] if isinstance(cleavage_sites, list) else [],
        "peptidecutter_top": pc_summary[:12],
        "degradation_drivers": drivers[:8] if isinstance(drivers, list) else [],
        "rational_modifications": rational_mods[:8] if isinstance(rational_mods, list) else [],
        "cached": cached,
        "error": None,
    }


def _fallback_admet_result(name: str, seq: str, environment: str) -> Dict[str, Any]:
    """Fallback using sAMPle's built-in sequence-only ADMET-lite profile if cleaver is absent."""
    from sample.admet import admet_profile

    prof = admet_profile(seq)
    phys = prof.get("physicochemical") or {}
    flags = prof.get("flags") or {}
    return {
        "peptide_name": name,
        "sequence": seq,
        "length": len(seq),
        "engine": "sample.admet fallback (install sample-cleaver for SVR-RBF half-life & cleavage)",
        "primary_environment": environment,
        "display_value": None,
        "display_95_ci": None,
        "t_half_seconds": None,
        "t_half_minutes": None,
        "t_half_hours": None,
        "stability_class": (flags.get("half_life") or {}).get("label"),
        "predictions": {},
        "admet": {
            "molecular_weight": phys.get("molecular_weight"),
            "net_charge_ph7": phys.get("net_charge_ph7"),
            "isoelectric_point": phys.get("isoelectric_point"),
            "gravy": phys.get("gravy"),
            "instability_index": phys.get("instability_index"),
            "aliphatic_index": phys.get("aliphatic_index"),
        },
        "applicability_domain": {
            "status": "FALLBACK",
            "in_domain": None,
            "explicit_user_message": "Built-in ADMET-lite fallback active; install sample-cleaver for OECD AD & half-life.",
        },
        "cleavage_sites": [],
        "peptidecutter_top": [],
        "degradation_drivers": [],
        "rational_modifications": [],
        "cached": False,
        "error": None,
    }


def predict_admet_batch(
    raw_input: str,
    *,
    primary_environment: str = "Human Plasma",
    max_peptides: int = MAX_ADMET_PEPTIDES,
) -> Dict[str, Any]:
    """
    Runs sample-cleaver v3.0 proteolytic half-life, cleavage, OECD AD, and ADMET profiling
    for 1 to ``max_peptides`` sequences (plain lines or multi-FASTA), caching each unique
    ``(sequence, primary_environment)`` in Redis by SHA-256 checksum until app restart.
    """
    from sample.cache import cache_get, cache_set, sha256_json
    from sample.inference import parse_peptide_input, validate_sequence

    env = primary_environment if primary_environment in ENVIRONMENTS else "Human Plasma"
    parsed = parse_peptide_input(raw_input)
    if not parsed:
        raise ValueError("Please provide at least one peptide sequence (plain text or FASTA).")
    if len(parsed) > max_peptides:
        raise ValueError(f"Maximum {max_peptides} peptides per interactive ADMET request.")

    predictor = _get_cleaver_predictor()
    results: List[Dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    for item in parsed:
        name = item["peptide_name"]
        seq = item["sequence"]
        err = validate_sequence(seq)
        if err:
            results.append({
                "peptide_name": name,
                "sequence": seq,
                "length": len(seq),
                "error": err,
                "cached": False,
            })
            continue

        cs = sha256_json({
            "v": 1,
            "engine": "cleaver" if predictor is not None else "fallback",
            "seq": seq,
            "env": env,
        })
        hit = cache_get("cleaver_admet", cs)
        if isinstance(hit, dict):
            row = dict(hit)
            row["peptide_name"] = name
            row["cached"] = True
            results.append(row)
            cache_hits += 1
            continue

        cache_misses += 1
        if predictor is not None:
            raw_pred = predictor.predict(seq=seq, primary_environment=env)
            row = _summarize_cleaver_output(raw_pred, name=name, cached=False)
        else:
            row = _fallback_admet_result(name=name, seq=seq, environment=env)

        cache_set("cleaver_admet", cs, row)
        results.append(row)

    return {
        "count": len(results),
        "primary_environment": env,
        "cleaver_available": predictor is not None,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "results": results,
    }
