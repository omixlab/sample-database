"""
Tests for exposing the annotation suite's calibrated ESM-2 kNN models in the AMP Prediction
module (/models, /predict, /api/v1/models, /api/v1/predict, model_registry, inference).
"""
import json
import os
from typing import Any, Dict
import numpy as np
import pytest
from fastapi.testclient import TestClient

def _synthetic_knn_index() -> Dict[str, Any]:
    """Builds a small deterministic in-memory kNN index for unit testing."""
    dim = 16
    base = np.zeros(dim, dtype=np.float32)
    base[0] = 1.0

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


def _write_knn_validation_fixture(release_dir: str) -> None:
    """Writes a minimal knn_annotation_validation.json beside ``models/`` for registry tests."""
    report = {
        "validation_protocol": {
            "splitting": "5-fold GroupKFold partitioned by 40% CD-HIT sequence identity",
            "n_indexed_peptides": 12,
            "n_cdhit_40_clusters": 6,
            "conformal_nominal_coverage": 0.9,
        },
        "config": {"k": 10, "tau": 0.05, "min_sim": 0.70},
        "activity_classes": [
            {
                "name": "antibacterial",
                "n_evaluated": 12,
                "n_positives": 6,
                "roc_auc": 0.91,
                "roc_auc_ci95": [0.85, 0.96],
                "pr_auc": 0.92,
                "pr_auc_ci95": [0.86, 0.97],
                "brier_score": 0.11,
                "ece": 0.05,
                "y_randomization": {
                    "observed_roc_auc": 0.91,
                    "null_mean_roc_auc": 0.50,
                    "null_std_roc_auc": 0.02,
                    "p_value": 1e-12,
                },
                "high_trust_selective": {"served": True, "precision": 0.953, "coverage": 0.40, "n_selected": 5},
            },
            {
                "name": "antifungal",
                "n_evaluated": 12,
                "n_positives": 6,
                "roc_auc": 0.70,
                "high_trust_selective": {"served": False, "precision": 0.65, "coverage": 0.10, "n_selected": 1},
            },
        ],
        "biological_targets": [
            {
                "name": "Escherichia coli",
                "n_evaluated": 12,
                "n_positives": 6,
                "roc_auc": 0.88,
                "roc_auc_ci95": [0.81, 0.94],
                "pr_auc": 0.87,
                "pr_auc_ci95": [0.80, 0.93],
                "brier_score": 0.13,
                "ece": 0.06,
                "y_randomization": {
                    "observed_roc_auc": 0.88,
                    "null_mean_roc_auc": 0.50,
                    "null_std_roc_auc": 0.02,
                    "p_value": 1e-10,
                },
                "high_trust_selective": {"served": True, "precision": 0.854, "coverage": 0.25, "n_selected": 3},
            },
            {
                "name": "Candida albicans",
                "n_evaluated": 12,
                "n_positives": 6,
                "roc_auc": 0.72,
                "high_trust_selective": {"served": False, "precision": 0.60, "coverage": 0.08, "n_selected": 1},
            },
        ],
        "quantitative_potency": [
            {
                "endpoint": "Escherichia coli::MIC",
                "target": "Escherichia coli",
                "metric": "MIC",
                "n_measured": 6,
                "n_evaluable": 6,
                "full_coverage": {"mae": 0.45, "rmse": 0.58, "r2": 0.36, "spearman_rho": 0.58, "pi90_coverage": 0.90},
                "high_trust_selective": {"served": True, "mae": 0.38, "rmse": 0.49, "r2": 0.55, "spearman_rho": 0.70, "pi90_coverage": 0.91, "coverage": 0.70, "n_selected": 4},
            },
        ],
        "activity_class_gates": {
            "antibacterial": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5, "validated_precision": 0.953, "disabled": False},
            "antifungal": {"disabled": True},
        },
        "target_gates": {
            "Escherichia coli": {"min_prob": 0.75, "min_lcb95": 0.50, "min_mean_sim": 0.85, "min_support_neff": 2.5, "validated_precision": 0.854, "disabled": False},
            "Candida albicans": {"disabled": True},
        },
        "potency_gates": {
            "Escherichia coli::MIC": {"min_mean_sim": 0.88, "min_neff": 2.5, "max_sigma": 0.65, "conformal_q90": 1.65, "sigma_floor": 0.15, "validated_mae": 0.38, "validated_pi90_coverage": 0.91, "disabled": False},
        },
    }
    os.makedirs(release_dir, exist_ok=True)
    with open(os.path.join(release_dir, "knn_annotation_validation.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh)


def test_single_endpoint_knn_prediction_paths() -> None:
    from sample.knn_predictor import predict_endpoint_from_neighbor_arrays

    idx = _synthetic_knn_index()

    # 1. Activity class: high-trust active
    res_act = predict_endpoint_from_neighbor_arrays(
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([0.98, 0.97, 0.96, 0.95, 0.94, 0.93]),
        idx,
        kind="activity_class",
        endpoint="antibacterial",
    )
    assert res_act["in_domain"] is True
    assert res_act["predicted_label"] == "active"
    assert res_act["probability"] == pytest.approx(1.0)
    assert res_act["details"]["lcb95"] > 0.5

    # 2. Activity class: confidently inactive (close neighbors are all non-antibacterial)
    res_inact = predict_endpoint_from_neighbor_arrays(
        np.array([6, 7, 8, 9, 10, 11]),
        np.array([0.98, 0.97, 0.96, 0.95, 0.94, 0.93]),
        idx,
        kind="activity_class",
        endpoint="antibacterial",
    )
    assert res_inact["in_domain"] is True
    assert res_inact["predicted_label"] == "inactive"
    assert res_inact["probability"] == pytest.approx(0.0)

    # 3. Activity class: out of domain -> abstains
    res_ood = predict_endpoint_from_neighbor_arrays(
        np.array([0, 1, 2]),
        np.array([0.55, 0.52, 0.49]),
        idx,
        kind="activity_class",
        endpoint="antibacterial",
    )
    assert res_ood["in_domain"] is False
    assert res_ood["predicted_label"] == "abstained"
    assert res_ood["probability"] is None
    assert res_ood["details"]["abstained_reason"]

    # 4. Quantitative potency: high-trust estimate with 90% conformal interval
    res_pot = predict_endpoint_from_neighbor_arrays(
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([0.98, 0.97, 0.96, 0.95, 0.94, 0.93]),
        idx,
        kind="quantitative_potency",
        endpoint="Escherichia coli::MIC",
    )
    assert res_pot["in_domain"] is True
    assert res_pot["predicted_label"] is None
    assert res_pot["value"] is not None
    assert res_pot["predicted_uM"] is not None
    assert res_pot["details"]["pi90_potency_low"] < res_pot["value"] < res_pot["details"]["pi90_potency_high"]

    # 5. Quantitative potency: low similarity -> abstains
    res_pot_low = predict_endpoint_from_neighbor_arrays(
        np.array([0, 1, 2, 3]),
        np.array([0.80, 0.79, 0.78, 0.77]),
        idx,
        kind="quantitative_potency",
        endpoint="Escherichia coli::MIC",
    )
    assert res_pot_low["in_domain"] is False
    assert res_pot_low["value"] is None
    assert res_pot_low["details"]["abstained_reason"]

    # 6. Disabled endpoint raises ValueError
    with pytest.raises(ValueError, match="disabled"):
        predict_endpoint_from_neighbor_arrays(
            np.array([0, 1, 2]),
            np.array([0.98, 0.97, 0.96]),
            idx,
            kind="activity_class",
            endpoint="antifungal",
        )


def test_registry_inference_and_api_for_knn_models(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample import benchmark, inference, knn_predictor, model_registry, prediction_store, tasks
    from sample.api.app import app

    release_dir = tmp_path / "release"
    model_dir = release_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    _write_knn_validation_fixture(str(release_dir))

    monkeypatch.setenv("SAMPLE_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(model_registry, "default_model_dir", lambda: str(model_dir))
    predictions_db = str(tmp_path / "predictions.db")
    prediction_store.init_db(predictions_db)
    monkeypatch.setenv("SAMPLE_PREDICTIONS_DB", predictions_db)
    monkeypatch.setitem(tasks.celery_app.conf, "task_always_eager", True)
    monkeypatch.setattr(tasks, "broker_available", lambda: True)

    # 1. Only served kNN models appear in list_models(), never withheld ones or organism_regression
    models = model_registry.list_models(str(model_dir))
    ids = [m["model_id"] for m in models]
    assert ids == [
        "knn/activity_class/antibacterial/classification/esm2_knn",
        "knn/target/escherichia_coli/classification/esm2_knn",
        "knn/potency/escherichia_coli/mic/regression/esm2_knn",
    ]
    assert model_registry.list_organism_regression_models(str(model_dir)) == []
    assert benchmark.reference_tools_for(ids[0]) == []

    # Dataset metadata is available for kNN models, while load_model refuses pickle loading
    ds = model_registry.get_model_dataset(ids[0], str(model_dir))
    assert ds is not None and ds["holdout"]["roc_auc"] == pytest.approx(0.91)
    with pytest.raises(ValueError, match="ESM-2 kNN"):
        model_registry.load_model(ids[0], str(model_dir))

    # 2. Wire synthetic kNN index + deterministic ESM-2 embedding mock
    idx = _synthetic_knn_index()
    monkeypatch.setattr(knn_predictor, "load_knn_index", lambda force_reload=False: idx)

    def fake_esm2(seqs: Any, batch_size: int = 32) -> np.ndarray:
        out = []
        for s in seqs:
            if s.startswith("GIGK"):
                v = idx["embeddings"][0].copy()
            else:
                # Orthogonal to all indexed vectors -> out of domain
                v = np.zeros(16, dtype=np.float32)
                v[9] = 1.0
            out.append(v)
        return np.stack(out, axis=0)

    import sample.esm_enrichment as esm_mod
    monkeypatch.setattr(esm_mod, "compute_esm2_embeddings", fake_esm2)

    # Direct inference.predict works for classification & potency regression
    cls_res = inference.predict(["GIGKFLHSAKK", "MMMMMMMMMM"], ids[0], model_dir=str(model_dir))
    assert cls_res[0]["predicted_label"] == "active"
    assert cls_res[0]["in_domain"] is True
    assert cls_res[1]["predicted_label"] == "abstained"
    assert cls_res[1]["in_domain"] is False

    pot_res = inference.predict(["GIGKFLHSAKK", "MMMMMMMMMM"], ids[2], model_dir=str(model_dir))
    assert pot_res[0]["in_domain"] is True
    assert pot_res[0]["predicted_label"] is None
    assert pot_res[0]["value"] == pytest.approx(6.0, abs=0.25)
    assert pot_res[0]["details"]["pi90_potency_low"] < pot_res[0]["value"]
    assert pot_res[1]["in_domain"] is False
    assert pot_res[1]["value"] is None

    # 3. Web UI & REST API end-to-end
    client = TestClient(app)

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert "ESM-2 kNN" in r_models.text
    assert ids[0] in r_models.text
    assert ids[2] in r_models.text

    r_api_models = client.get("/api/v1/models")
    assert r_api_models.status_code == 200
    assert [m["model_id"] for m in r_api_models.json()] == ids

    for mid in ids:
        assert client.get(f"/models/{mid}/dataset").status_code == 200
        assert client.get(f"/api/v1/models/{mid}/dataset").status_code == 200

    # Submit potency prediction via /predict and verify HTML + JSON job results
    r_sub = client.post("/predict", json={
        "model_id": ids[2],
        "sequences": ">Mag\nGIGKFLHSAKK\n>OOD\nMMMMMMMMMM",
    })
    assert r_sub.status_code == 202
    job_id = r_sub.json()["job_id"]

    r_job_html = client.get(f"/predict/{job_id}")
    assert r_job_html.status_code == 200
    assert "90% PI" in r_job_html.text
    assert "Abstained" in r_job_html.text

    r_job_json = client.get(f"/predict/{job_id}/json").json()
    assert len(r_job_json["results"]) == 2
    assert r_job_json["results"][0]["in_domain"] is True
    assert r_job_json["results"][1]["in_domain"] is False

    # Submit classification prediction via /api/v1/predict
    r_v1 = client.post("/api/v1/predict", json={
        "model_id": ids[1],
        "peptides": ["GIGKFLHSAKK"],
    })
    assert r_v1.status_code == 202
    v1_job_id = r_v1.json()["job_id"]
    v1_res = client.get(f"/api/v1/jobs/{v1_job_id}/results").json()["results"]
    assert v1_res[0]["predicted_label"] == "active"
    assert v1_res[0]["details"]["lcb95"] > 0.5
