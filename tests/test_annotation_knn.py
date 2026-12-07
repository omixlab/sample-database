"""
Tests for:
  1. Removal of PepMatch from the webserver UI and REST API.
  2. Distance-weighted, uncertainty-aware kNN predictor (math, high-trust selective gating,
     split-conformal intervals, and out-of-domain / low-support abstention).
  3. Multi-peptide annotation module (1 or more peptides: physicochemical features, batched
     Pfam-A / sAMPle HMM scans, and kNN predictions) via web UI (/annotate, /annotate/run)
     and REST API (/api/v1/annotate/batch, /api/v1/annotate/validation).
"""
from typing import Any, Dict
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _synthetic_knn_index() -> Dict[str, Any]:
    """Builds a small deterministic in-memory kNN index for unit testing."""
    rng = np.random.default_rng(7)
    dim = 16
    base = np.zeros(dim, dtype=np.float32)
    base[0] = 1.0

    # 6 close antibacterial/E. coli neighbors around `base` with consistent MIC ~ 6.0 (-log10 M = 1 uM)
    embs = []
    class_mat = []
    target_mat = []
    pot_mat = []
    entry_ids = []
    seqs = []
    names = []

    for i in range(6):
        v = base.copy()
        v[1 + (i % 5)] = 0.12
        v /= np.linalg.norm(v)
        embs.append(v)
        class_mat.append([1, 0, 0, 0, 0])
        target_mat.append([1, 0])
        pot_mat.append([5.9 + 0.05 * i])
        entry_ids.append(f"SAMPLE_POS_{i}")
        seqs.append("GIGKFLHSAKKFGKAFVGEIMNS")
        names.append(f"Magainin-{i}")

    # 6 distant unrelated neighbors orthogonal to `base`
    for i in range(6):
        v = np.zeros(dim, dtype=np.float32)
        v[10 + (i % 5)] = 1.0
        embs.append(v)
        class_mat.append([0, 1, 0, 0, 0])
        target_mat.append([0, 1])
        pot_mat.append([np.nan])
        entry_ids.append(f"SAMPLE_NEG_{i}")
        seqs.append("ACDEFGHIKLMNPQ")
        names.append(f"Other-{i}")

    return {
        "embeddings": np.stack(embs, axis=0),
        "class_matrix": np.array(class_mat, dtype=np.uint8),
        "target_matrix": np.array(target_mat, dtype=np.uint8),
        "potency_matrix": np.array(pot_mat, dtype=np.float32),
        "has_any_activity": np.ones(len(entry_ids), dtype=np.uint8),
        "entry_ids": entry_ids,
        "sequences": seqs,
        "names": names,
        "activity_classes": ["antibacterial", "antifungal", "anticancer", "antiviral", "antiparasitic"],
        "canonical_targets": ["Escherichia coli", "Candida albicans"],
        "potency_endpoints": ["Escherichia coli::MIC"],
        "calibration": {
            "config": {"k": 10, "tau": 0.05, "min_sim": 0.70},
            "activity_class_gates": {
                "antibacterial": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5, "validated_precision": 0.953, "disabled": False},
                "antifungal": {"disabled": True},
            },
            "target_gates": {
                "Escherichia coli": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5, "validated_precision": 0.854, "disabled": False},
                "Candida albicans": {"disabled": True},
            },
            "potency_gates": {
                "Escherichia coli::MIC": {"min_mean_sim": 0.88, "min_neff": 2.5, "max_sigma": 0.65, "conformal_q90": 1.65, "sigma_floor": 0.15, "validated_mae": 0.402, "validated_pi90_coverage": 0.909, "disabled": False},
            },
        },
    }


def test_pepmatch_removed_from_webserver_and_api(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample.api.app import app
    from sample.engine import dispose_engines, get_engine
    from sample.models import Base

    db_file = tmp_path / "pepmatch_check.db"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")
    dispose_engines()
    Base.metadata.create_all(get_engine(read_only=False))

    try:
        client = TestClient(app)
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "PepMatch" not in r_index.text
        assert 'value="similar"' not in r_index.text
        assert 'href="/annotate"' in r_index.text

        # Removed REST API route
        r_sim = client.get("/api/v1/search/similar?sequence=GIGKFLHSAKKFGKAFVGEIMNS")
        assert r_sim.status_code == 404

        schema = client.get("/api/v1/openapi.json").json()
        assert "/api/v1/search/similar" not in schema["paths"]
        assert "/api/v1/annotate/batch" in schema["paths"]
        assert "/api/v1/annotate/validation" in schema["paths"]
    finally:
        dispose_engines()


def test_knn_distance_weighting_uncertainty_and_selective_gating() -> None:
    from sample.knn_predictor import (
        distance_weights,
        effective_sample_size,
        fold_target_names,
        predict_from_neighbor_arrays,
        wilson_lcb,
    )

    # Distance weights strictly decay with cosine distance
    w = distance_weights(np.array([0.99, 0.90, 0.75]), tau=0.05)
    assert w[0] > w[1] > w[2] > 0.0
    assert effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert wilson_lcb(0.95, 10.0) > wilson_lcb(0.95, 2.0) > 0.0

    # Strain folding collapses named strains onto binomial species but keeps cell lines distinct
    folded = fold_target_names([
        "Escherichia coli",
        "Escherichia coli ATCC 25922",
        "HeLa",
        "Staphylococcus",
        "Staphylococcus aureus",
    ])
    assert folded["Escherichia coli ATCC 25922"] == "Escherichia coli"
    assert folded["Staphylococcus aureus"] == "Staphylococcus aureus"
    assert folded["HeLa"] == "HeLa"

    idx = _synthetic_knn_index()

    # 1. High-trust in-domain query: 6 close concordant neighbors -> reports activity, target & potency
    res_high = predict_from_neighbor_arrays(
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([0.98, 0.97, 0.96, 0.95, 0.94, 0.93]),
        idx,
    )
    assert res_high["trust_tier"] == "high_trust"
    assert res_high["abstained_reason"] is None
    assert len(res_high["supported_activities"]) == 1
    assert res_high["supported_activities"][0]["activity_class"] == "antibacterial"
    assert len(res_high["supported_targets"]) == 1
    assert res_high["supported_targets"][0]["target"] == "Escherichia coli"
    assert len(res_high["supported_potencies"]) == 1
    pot = res_high["supported_potencies"][0]
    assert pot["metric"] == "MIC"
    assert pot["pi90_potency_low"] < pot["predicted_potency_pM"] < pot["pi90_potency_high"]

    # 2. Out-of-domain query (all sims < 0.70) -> strictly abstains
    res_ood = predict_from_neighbor_arrays(
        np.array([0, 1, 2]),
        np.array([0.55, 0.52, 0.49]),
        idx,
    )
    assert res_ood["trust_tier"] == "out_of_domain"
    assert res_ood["supported_activities"] == []
    assert res_ood["supported_targets"] == []
    assert res_ood["supported_potencies"] == []
    assert res_ood["abstained_reason"]

    # 3. Low-support / conflicted neighbors -> abstains (never reports disabled/low-trust endpoints)
    res_low = predict_from_neighbor_arrays(
        np.array([0, 6, 7, 8, 9]),
        np.array([0.76, 0.75, 0.74, 0.73, 0.72]),
        idx,
    )
    assert res_low["trust_tier"] == "abstained_low_support"
    assert res_low["supported_activities"] == []
    assert res_low["supported_targets"] == []


def test_multi_peptide_annotation_web_and_api(monkeypatch: pytest.MonkeyPatch) -> None:
    from sample import peptide_annotation as pa
    from sample.api.app import app

    # Mock heavy external calls (hmmsearch/hmmscan/ESM-2) so unit test runs offline in <1s
    monkeypatch.setattr(
        pa,
        "batch_pfam_scan",
        lambda items, **kw: (
            {
                qid: [
                    {
                        "family": "Magainin",
                        "accession": "PF02041",
                        "evalue": 1.2e-10,
                        "score": 42.5,
                        "env_from": 1,
                        "env_to": 23,
                        "pfam_url": "https://www.ebi.ac.uk/interpro/entry/pfam/PF02041/",
                    }
                ]
                for qid, _ in items
            },
            True,
        ),
    )
    monkeypatch.setattr(
        pa,
        "batch_sample_hmm_scan",
        lambda items, **kw: (
            {
                qid: [
                    {
                        "family_id": "SAMPLE_FAM_000012",
                        "evalue": 3.4e-8,
                        "score": 35.1,
                        "bias": 0.2,
                        "family_url": "/search?family=SAMPLE_FAM_000012",
                    }
                ]
                for qid, _ in items
            },
            True,
        ),
    )
    monkeypatch.setattr(
        pa,
        "predict_batch",
        lambda seqs, **kw: [
            {
                "trust_tier": "high_trust",
                "max_similarity": 0.96,
                "mean_similarity": 0.94,
                "n_eff_neighbors": 8.4,
                "epistemic_uncertainty": 0.06,
                "similar_entries": [{"entry_id": "SAMPLE0000000122", "name": "Magainin-2", "sequence": "GIGKFLHSAKKFGKAFVGEIMNS", "similarity": 0.96, "distance": 0.04, "activities": ["antibacterial"], "targets": ["Escherichia coli"]}],
                "supported_activities": [{"activity_class": "antibacterial", "probability": 0.97, "lcb95": 0.78, "entropy_bits": 0.19, "supporting_neighbors": 12, "support_neff": 8.1, "mean_similarity": 0.94, "validated_precision": 0.953, "trust_level": "high"}],
                "supported_targets": [{"target": "Escherichia coli", "probability": 0.91, "lcb95": 0.68, "supporting_neighbors": 10, "support_neff": 7.2, "mean_similarity": 0.94, "validated_precision": 0.854, "trust_level": "strong"}],
                "supported_potencies": [],
                "abstained_reason": None,
            }
            for _ in seqs
        ],
    )

    client = TestClient(app)

    # HTML page renders
    r_page = client.get("/annotate")
    assert r_page.status_code == 200
    assert "Peptide Annotation Suite" in r_page.text

    # Batch of 2 valid peptides + 1 invalid peptide via /annotate/run
    fasta = ">Magainin-2\nGIGKFLHSAKKFGKAFVGEIMNS\n>Cecropin\nKWKLFKKIGAVLKVL\n>BadSeq\nGIGK1234"
    r_web = client.post("/annotate/run", json={"sequences": fasta})
    assert r_web.status_code == 200
    d = r_web.json()
    assert d["count"] == 3
    assert d["valid_count"] == 2
    assert d["results"][0]["physicochemical"]["sequence_length"] == 23
    assert d["results"][0]["pfam_hits"][0]["accession"] == "PF02041"
    assert d["results"][0]["sample_hmm_hits"][0]["family_id"] == "SAMPLE_FAM_000012"
    assert d["results"][0]["knn_prediction"]["supported_activities"][0]["activity_class"] == "antibacterial"
    assert d["results"][2]["error"] is not None

    # REST API batch endpoint works identically
    r_api = client.post("/api/v1/annotate/batch", json={"sequences": fasta})
    assert r_api.status_code == 200
    assert r_api.json()["valid_count"] == 2
