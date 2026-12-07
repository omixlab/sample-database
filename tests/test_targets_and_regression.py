"""
Unit tests for:
  1. Biological Targets anomaly filtering (db, SAR, HTML views, exports, and REST API).
  2. Cluster-aware, unit-pure, metric-pure default XGBoost organism regression models,
     strict R² >= 0.50 publication gate, bootstrap CIs, y-randomization, Domain of Applicability,
     raw value + molar potency (-log10[M]) outputs, Analysis -> Target Potency Models UI,
     and organism-specific buttons on Biological Targets.
"""
from __future__ import annotations

import json
import os
import pickle
import sqlite3
from typing import Any, Dict

import numpy as np
import pytest


def _create_targets_test_db(path: str) -> None:
    """Builds a minimal SQLite DB with normal and anomaly-flagged peptides against two targets."""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE peptides (
            entry_id TEXT PRIMARY KEY,
            sequence TEXT,
            SMILES TEXT,
            source TEXT,
            is_decoy INTEGER DEFAULT 0,
            LITERATURE TEXT,
            PATENT TEXT,
            Reference TEXT,
            Biological_Activity TEXT,
            source_organism TEXT,
            cross_references TEXT
        );
        CREATE TABLE descriptors (
            entry_id TEXT PRIMARY KEY,
            molecular_weight REAL,
            logp REAL,
            hydrogen_bond_donors INTEGER,
            hydrogen_bond_acceptors INTEGER,
            charge REAL,
            sequence_length INTEGER,
            is_anomaly INTEGER DEFAULT 0,
            anomaly_score REAL DEFAULT 0.0
        );
        CREATE TABLE activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id TEXT,
            activity_group TEXT,
            value REAL,
            unit TEXT,
            value_mM REAL,
            value_ug_ml REAL,
            potency REAL,
            target_organism TEXT,
            target_taxid INTEGER,
            activity_type TEXT,
            mechanism_of_action TEXT,
            source_accession TEXT,
            source_reference_index INTEGER
        );
        """
    )

    # 12 normal peptides + 2 anomalous peptides tested against Escherichia coli (MIC in uM)
    normal_seqs = [
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "KWKLFKKIGAVLKVL",
        "ILPWKWPWWPWRR",
        "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "AKRHHGYKRKFH",
        "KLAKLAKKLAKLAK",
        "RLCRIVVIRVCR",
        "RRWQWRMKKLG",
        "FLPLIGRVLSGIL",
        "GWGSFFKKAAHVGKHVGKAALTHYL",
        "KRFKKFFKKVKKSVKKRLKKIFKKPMVIGVTIPF",
        "GLFDIVKKVVGALGSL",
    ]
    for idx, seq in enumerate(normal_seqs, start=1):
        eid = f"SAMPLE{idx:010d}"
        val = float(2.0 * idx)
        pot = float(-np.log10(val * 1e-6))
        conn.execute(
            "INSERT INTO peptides (entry_id, sequence, is_decoy) VALUES (?, ?, 0)",
            (eid, seq),
        )
        conn.execute(
            "INSERT INTO descriptors (entry_id, molecular_weight, logp, charge, sequence_length, is_anomaly) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (eid, 120.0 * len(seq), -1.0 + 0.1 * idx, float(idx % 6 + 1), len(seq)),
        )
        conn.execute(
            "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
            "target_organism, target_taxid, activity_type) VALUES (?, 'antibacterial', ?, 'µM', ?, ?, "
            "'Escherichia coli', 562, 'MIC')",
            (eid, val, val / 1000.0, pot),
        )

    # 2 anomaly-flagged peptides against Escherichia coli (plus 1 strain)
    for j, (seq, org) in enumerate(
        [("CCCCCCCCCCCCCCCCCCCC", "Escherichia coli"), ("PPPPPPPPPPPPPPPPPPPP", "Escherichia coli ATCC 25922")],
        start=100,
    ):
        eid = f"SAMPLE{j:010d}"
        conn.execute(
            "INSERT INTO peptides (entry_id, sequence, is_decoy) VALUES (?, ?, 0)",
            (eid, seq),
        )
        conn.execute(
            "INSERT INTO descriptors (entry_id, molecular_weight, logp, charge, sequence_length, is_anomaly) "
            "VALUES (?, 2400.0, 5.0, 0.0, 20, 1)",
            (eid,),
        )
        conn.execute(
            "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
            "target_organism, target_taxid, activity_type) VALUES (?, 'antibacterial', 0.5, 'uM', 0.0005, 6.3, "
            "?, 562, 'MIC')",
            (eid, org),
        )

    conn.commit()
    conn.close()


def test_biological_targets_exclude_anomalies_end_to_end(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from sample import db, sar
    from sample.api.app import app

    db_file = str(tmp_path / "targets_anom.db")
    _create_targets_test_db(db_file)
    monkeypatch.setenv("SAMPLE_DB", db_file)
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")
    db._target_rollup.cache_clear()
    sar.clear_cache()

    # 1. DB layer: all vs exclude_anomalies=True
    all_targets, _ = db.list_targets(db_path=db_file, exclude_anomalies=False)
    clean_targets, _ = db.list_targets(db_path=db_file, exclude_anomalies=True)
    assert all_targets[0]["n_peptides"] == 14
    assert clean_targets[0]["n_peptides"] == 12

    rows_all, tot_all, npep_all = db.target_activities("Escherichia coli", db_path=db_file, exclude_anomalies=False)
    rows_clean, tot_clean, npep_clean = db.target_activities("Escherichia coli", db_path=db_file, exclude_anomalies=True)
    assert (tot_all, npep_all) == (14, 14)
    assert (tot_clean, npep_clean) == (12, 12)
    assert sum(1 for r in rows_all if r["is_anomaly"]) == 2
    assert all(not r["is_anomaly"] for r in rows_clean)

    # 2. SAR layer respects exclude_anomalies
    rep_all = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", exclude_anomalies=False, db_path=db_file)
    rep_clean = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", exclude_anomalies=True, db_path=db_file)
    assert rep_all["ready"] is True and rep_all["n_peptides"] == 14
    assert rep_clean["ready"] is True and rep_clean["n_peptides"] == 12
    assert rep_clean["exclude_anomalies"] is True

    # 3. Web UI and REST API
    client = TestClient(app)
    r_idx = client.get("/targets?exclude_anomalies=1")
    assert r_idx.status_code == 200
    assert "Exclude anomalies" in r_idx.text

    r_det = client.get("/targets/detail?target=Escherichia+coli&exclude_anomalies=1")
    assert r_det.status_code == 200
    assert "Anomalies excluded" in r_det.text
    assert "SAMPLE0000000100" not in r_det.text

    r_api = client.get("/api/v1/targets/Escherichia%20coli/activities?exclude_anomalies=true")
    assert r_api.status_code == 200
    assert r_api.json()["total"] == 12

    r_sar_api = client.get("/api/v1/targets/Escherichia%20coli/sar?metric=MIC&unit=uM&exclude_anomalies=true")
    assert r_sar_api.status_code == 200
    assert r_sar_api.json()["n_peptides"] == 12
    assert r_sar_api.json()["exclude_anomalies"] is True


def test_organism_regression_no_unit_or_metric_mixing_and_potency_conversion(
    tmp_path: Any,
) -> None:
    from sample.organism_regression import (
        cluster_aware_train_test_split,
        compute_raw_and_potency,
        discover_regression_cohorts,
    )

    db_file = str(tmp_path / "mix_check.db")
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE peptides (entry_id TEXT PRIMARY KEY, sequence TEXT, is_decoy INTEGER DEFAULT 0);
        CREATE TABLE descriptors (entry_id TEXT PRIMARY KEY, is_anomaly INTEGER DEFAULT 0);
        CREATE TABLE activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id TEXT, value REAL, unit TEXT,
            target_organism TEXT, activity_type TEXT
        );
        """
    )
    # 12 seqs in MIC µM, 12 seqs in MIC µg/ml, 12 seqs in IC50 uM
    aas = "ACDEFGHIKLMNPQRSTVWY"
    for i in range(12):
        seq_u = f"GIGK{aas[i]}FLHSAKKF"
        seq_g = f"KWKL{aas[i]}FKKIGAVL"
        seq_i = f"ILPW{aas[i]}KWPWWPWR"
        for tag, seq, metric, unit in (
            (f"U{i}", seq_u, "MIC", "µM" if i % 2 == 0 else "uM"),
            (f"G{i}", seq_g, "MIC", "µg/ml" if i % 2 == 0 else "ug/mL"),
            (f"I{i}", seq_i, "IC50", "uM"),
        ):
            conn.execute("INSERT INTO peptides VALUES (?, ?, 0)", (tag, seq))
            conn.execute("INSERT INTO descriptors VALUES (?, 0)", (tag,))
            conn.execute(
                "INSERT INTO activities (entry_id, value, unit, target_organism, activity_type) "
                "VALUES (?, ?, ?, 'Escherichia coli', ?)",
                (tag, float(i + 1), unit, metric),
            )
    conn.commit()
    conn.close()

    cohorts = discover_regression_cohorts(db_file, min_samples=10)
    keys = [(c["target"], c["metric"], c["unit"], c["n_samples"]) for c in cohorts]
    # Strictly separated into 3 cohorts; uM preferred ahead of ug/mL
    assert len(keys) == 3
    assert ("Escherichia coli", "MIC", "uM", 12) in keys
    assert ("Escherichia coli", "MIC", "ug/mL", 12) in keys
    assert ("Escherichia coli", "IC50", "uM", 12) in keys
    assert cohorts[0]["unit"] == "uM"

    # Cluster-aware split guarantees zero cluster overlap
    groups = np.array([i // 3 for i in range(30)])
    tr, te = cluster_aware_train_test_split(groups, n_splits=5)
    assert set(groups[tr]).isdisjoint(set(groups[te]))

    # Raw value and molar potency (-log10[M]) exact check for uM
    conv_um = compute_raw_and_potency(-np.log10(4.0), "uM", "GIGKFLHSAKKFGKAFVGEIMNS")
    assert conv_um["raw_value"] == pytest.approx(4.0, rel=1e-6)
    assert conv_um["potency"] == pytest.approx(-np.log10(4e-6), rel=1e-6)
    assert conv_um["potency_note"] == "exact"

    # Mass-to-molar MW-derived potency check for ug/mL
    conv_ug = compute_raw_and_potency(-np.log10(10.0), "ug/mL", "GIGKFLHSAKKFGKAFVGEIMNS")
    assert conv_ug["raw_value"] == pytest.approx(10.0, rel=1e-6)
    assert conv_ug["potency"] is not None and 4.0 < conv_ug["potency"] < 7.0
    assert conv_ug["potency_note"] == "mw_derived"


class _MockXGBRegressor:
    """Lightweight deterministic regressor stub for fast registry/UI/AD tests."""

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), -0.60206, dtype=float)  # -log10(4.0 uM)


def test_target_models_registry_gate_and_ui_with_domain_of_applicability(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sample import cache, db, model_registry
    from sample.api.app import app
    from sample.ml_models import _applicability_domain

    db_file = str(tmp_path / "ui_reg.db")
    _create_targets_test_db(db_file)
    monkeypatch.setenv("SAMPLE_DB", db_file)
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")
    db._target_rollup.cache_clear()

    model_root = tmp_path / "release" / "models"
    good_dir = model_root / "organism_regression" / "escherichia_coli" / "mic__um" / "regression"
    bad_dir = model_root / "organism_regression" / "staphylococcus_aureus" / "mic__um" / "regression"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)

    # Fit real scaler + real applicability domain matching AMP prediction's method
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(30, 2))
    scaler = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_scaled = scaler.fit_transform(X_train)
    ad = _applicability_domain(X_scaled, k=5)

    good_id = "organism_regression/escherichia_coli/mic__um/regression/xgb_default"
    bad_id = "organism_regression/staphylococcus_aureus/mic__um/regression/xgb_default"

    with open(good_dir / "xgb_default.pkl", "wb") as fh:
        pickle.dump(
            {
                "model": _MockXGBRegressor(),
                "columns": ["aa_freq_A", "aa_freq_K"],
                "namespace": "organism_regression/escherichia_coli/mic__um/regression",
                "feature_block": "xgb_default",
                "learning_task": "regression",
                "target": "Escherichia coli",
                "metric": "MIC",
                "unit": "uM",
                "target_scale": "-log10(uM)",
                "scaler": scaler,
                "applicability_domain": ad,
            },
            fh,
        )
    with open(bad_dir / "xgb_default.pkl", "wb") as fh:
        pickle.dump(
            {
                "model": _MockXGBRegressor(),
                "columns": ["aa_freq_A", "aa_freq_K"],
                "namespace": "organism_regression/staphylococcus_aureus/mic__um/regression",
                "feature_block": "xgb_default",
                "learning_task": "regression",
                "target": "Staphylococcus aureus",
                "metric": "MIC",
                "unit": "uM",
                "scaler": scaler,
                "applicability_domain": ad,
            },
            fh,
        )

    report = {
        "trained": 2,
        "passed": 1,
        "grouping_mechanism": "cdhit_40",
        "models": {
            good_id: {
                "model_id": good_id,
                "target": "Escherichia coli",
                "metric": "MIC",
                "unit": "uM",
                "target_scale": "-log10(uM)",
                "n_samples": 120,
                "n_train": 96,
                "n_test": 24,
                "n_clusters": 40,
                "grouping_mechanism": "cdhit_40",
                "holdout": {"r2": 0.62, "spearman_r": 0.78, "pearson_r": 0.79, "rmse": 0.35, "mae": 0.25, "ccc": 0.75},
                "holdout_ci95": {"r2": [0.45, 0.76], "spearman_r": [0.64, 0.88]},
                "cv": {"r2_mean": 0.58, "r2_std": 0.06},
                "y_randomization": {"mean_r2": -0.18, "std_r2": 0.09},
                "null_comparison": {"r2": {"primary_test": "kruskal", "primary_pvalue": 1e-9}},
                "applicability_domain": {
                    "k": int(ad["k"]),
                    "threshold": float(ad["threshold"]),
                    "training_mean_distance": float(ad["training_mean_distance"]),
                    "training_std_distance": float(ad["training_std_distance"]),
                },
                "quality_passed": True,
                "is_preferred_unit": True,
            },
            bad_id: {
                "model_id": bad_id,
                "target": "Staphylococcus aureus",
                "metric": "MIC",
                "unit": "uM",
                "n_samples": 120,
                "holdout": {"r2": 0.28, "spearman_r": 0.45, "rmse": 0.61},
                "quality_passed": False,
                "is_preferred_unit": False,
            },
        },
    }
    with open(tmp_path / "release" / "organism_regression_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh)

    monkeypatch.setenv("SAMPLE_MODEL_DIR", str(model_root))
    cache.reset_client_state()

    # Only R² >= 0.50 passing model is exposed!
    exposed = model_registry.list_organism_regression_models(str(model_root))
    assert [m["model_id"] for m in exposed] == [good_id]

    client = TestClient(app)

    # Biological Targets list shows Predict button for Escherichia coli
    r_targets = client.get("/targets")
    assert r_targets.status_code == 200
    assert f"/targets/models?model_id=" in r_targets.text

    # Target detail page shows Organism-Specific Potency Regression Model panel
    r_detail = client.get("/targets/detail?target=Escherichia+coli")
    assert r_detail.status_code == 200
    assert "Organism-Specific Potency Regression Model" in r_detail.text

    # Dedicated Analysis -> Target Potency Models page
    r_page = client.get("/targets/models")
    assert r_page.status_code == 200
    assert "Escherichia coli" in r_page.text
    assert "Staphylococcus aureus" not in r_page.text  # R² < 0.50 hidden!

    # Interactive prediction returns raw value, potency (-log10[M]), AND AD distance/threshold
    r_pred = client.post(
        "/targets/models/predict",
        json={"model_id": good_id, "sequences": ">magainin2\nGIGKFLHSAKKFGKAFVGEIMNS"},
    )
    assert r_pred.status_code == 200
    row = r_pred.json()["results"][0]
    assert row["raw_value"] == pytest.approx(4.0, rel=1e-4)
    assert row["unit"] == "uM"
    assert row["potency"] == pytest.approx(-np.log10(4e-6), rel=1e-4)
    assert row["in_domain"] in (True, False)
    assert row["ad_distance"] is not None and row["ad_threshold"] is not None

    # Failing R² < 0.50 model is refused on prediction endpoint
    r_bad = client.post(
        "/targets/models/predict",
        json={"model_id": bad_id, "sequences": "GIGKFLHSAKKFGKAFVGEIMNS"},
    )
    assert r_bad.status_code == 404

    # REST API lists only reliable models
    r_v1 = client.get("/api/v1/targets/models")
    assert r_v1.status_code == 200
    assert r_v1.json()["count"] == 1
    assert r_v1.json()["items"][0]["model_id"] == good_id
