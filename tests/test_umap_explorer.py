"""
Tests for the interactive Plotly.js UMAP Explorer on ``/analytics``.
"""
import sqlite3
from typing import Any

import pytest


@pytest.fixture
def umap_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    db_file = tmp_path / "umap.db"
    csv_file = tmp_path / "umap_embedding.csv"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("SAMPLE_UMAP_CSV", str(csv_file))

    from sample import umap_explorer
    from sample.engine import dispose_engines

    dispose_engines()
    umap_explorer._CACHE.update({"path": None, "mtime": None, "coords": {}})

    csv_file.write_text(
        "entry_id,umap_x,umap_y\n"
        "SAMPLE0000000001,1.5,2.5\n"
        "SAMPLE0000000002,-3.0,4.0\n"
        "SAMPLE0000000003,0.5,-1.5\n"
        "DECOY0000000001,9.0,9.0\n",
        encoding="utf-8",
    )

    conn = sqlite3.connect(str(db_file))
    try:
        conn.executescript("""
            CREATE TABLE peptides (
                entry_id TEXT PRIMARY KEY,
                sequence TEXT NOT NULL,
                is_decoy INTEGER DEFAULT 0
            );
            CREATE TABLE descriptors (
                entry_id TEXT PRIMARY KEY,
                sequence_length INTEGER,
                charge REAL,
                molecular_weight REAL,
                logp REAL,
                anomaly_score REAL,
                is_anomaly INTEGER
            );
            CREATE TABLE peptide_names (
                entry_id TEXT NOT NULL,
                name TEXT NOT NULL,
                name_kind TEXT,
                source_db TEXT,
                PRIMARY KEY (entry_id, name)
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
                activity_type TEXT
            );
        """)
        conn.executemany(
            "INSERT INTO peptides (entry_id, sequence, is_decoy) VALUES (?, ?, ?)",
            [
                ("SAMPLE0000000001", "GIGKFLHSAKKF", 0),
                ("SAMPLE0000000002", "ILPWKWPWWPWRR", 0),
                ("SAMPLE0000000003", "KWCFRVCYRGICYRRCR", 0),
                ("DECOY0000000001", "AAAAAAAAAAAA", 1),
            ],
        )
        conn.executemany(
            "INSERT INTO descriptors (entry_id, sequence_length, charge, molecular_weight, logp, anomaly_score, is_anomaly) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("SAMPLE0000000001", 12, 3.0, 1320.5, -1.2, 0.12, 0),
                ("SAMPLE0000000002", 13, 4.0, 1906.3, 0.4, 0.08, 0),
                ("SAMPLE0000000003", 17, 6.0, 2140.1, -0.5, -0.11, 1),
                ("DECOY0000000001", 12, 0.0, 870.2, 0.1, 0.15, 0),
            ],
        )
        conn.execute(
            "INSERT INTO peptide_names (entry_id, name, source_db) VALUES ('SAMPLE0000000001', 'Magainin 2', 'DBAASP')"
        )
        conn.executemany(
            "INSERT INTO activities (entry_id, activity_group, value, unit, potency, target_organism, activity_type) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("SAMPLE0000000001", "antibacterial", 2.0, "uM", 5.70, "Escherichia coli", "MIC"),
                ("SAMPLE0000000001", "antibacterial", 6.0, "uM", 5.22, "Escherichia coli", "MIC"),
                ("SAMPLE0000000002", "anticancer", 10.0, "ug/mL", 4.95, "HeLa", "IC50"),
                ("SAMPLE0000000003", "antifungal", 4.0, "uM", 5.40, "Candida albicans", "MIC"),
                ("DECOY0000000001", "antibacterial", 1.0, "uM", 6.00, "Escherichia coli", "MIC"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    yield str(db_file)
    dispose_engines()
    umap_explorer._CACHE.update({"path": None, "mtime": None, "coords": {}})


@pytest.fixture
def client(umap_env: str) -> Any:
    from fastapi.testclient import TestClient
    from sample.api.app import app

    return TestClient(app)


def test_analytics_page_renders_plotly_umap_explorer(client: Any) -> None:
    resp = client.get("/analytics")
    assert resp.status_code == 200
    assert "Interactive UMAP Explorer" in resp.text
    assert "cdn.plot.ly/plotly" in resp.text
    assert "jspdf" in resp.text
    assert "umapClickTooltip" in resp.text
    assert "umapColorBy" in resp.text
    assert "edaLengthPlot" in resp.text
    assert "edaChargePlot" in resp.text
    assert "edaAaPlot" in resp.text
    assert "edaOrgPlot" in resp.text
    assert "edaPhysChemPlot" in resp.text
    assert 'data-format="png"' in resp.text
    assert 'data-format="svg"' in resp.text
    assert 'data-format="pdf"' in resp.text
    assert "Escherichia coli" in resp.text


def test_eda_data_endpoint_returns_distributions_and_anomaly_scores(client: Any) -> None:
    from sample import umap_explorer

    umap_explorer._EDA_CACHE.update({"path": None, "mtime": None, "data": None})
    resp = client.get("/analytics/eda/data")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert data["total_amp"] == 3
    assert data["total_decoy"] == 1
    assert sum(data["length_dist"]["amp"]) == 3
    assert sum(data["length_dist"]["decoy"]) == 1
    assert len(data["aa_composition"]["amino_acids"]) == 20
    assert abs(sum(data["aa_composition"]["amp"]) - 100.0) < 0.5
    assert data["top_organisms"]["organisms"][0] == "Escherichia coli"
    assert data["anomaly_scores"]["available"] is True
    assert sum(data["anomaly_scores"]["anomalous"]) == 1


def test_umap_filters_exclude_decoys(client: Any) -> None:
    resp = client.get("/analytics/umap/filters")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    org_counts = {o["value"]: o["count"] for o in data["top_organisms"]}
    # Only SAMPLE0000000001 is real for E. coli; DECOY0000000001 must not be counted.
    assert org_counts["Escherichia coli"] == 1
    assert {g["value"] for g in data["activity_groups"]} == {
        "antibacterial", "anticancer", "antifungal"
    }


def test_umap_data_by_activity_group_excludes_decoys(client: Any) -> None:
    resp = client.get("/analytics/umap/data?color_by=activity_group")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert data["total_peptides"] == 3
    all_ids = [eid for tr in data["traces"] for eid in tr["id"]]
    assert set(all_ids) == {"SAMPLE0000000001", "SAMPLE0000000002", "SAMPLE0000000003"}
    assert "DECOY0000000001" not in all_ids


def test_umap_data_by_activity_value_with_filters_and_scales(client: Any) -> None:
    # Linear median for SAMPLE0000000001 on E. coli MIC uM: median(2.0, 6.0) = 4.0
    resp = client.get(
        "/analytics/umap/data?color_by=activity_value&target_organism=Escherichia+coli"
        "&activity_type=MIC&unit=uM&value_scale=linear&show_background=1"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["matched_count"] == 1
    assert data["background_count"] == 2
    assert data["points"]["id"] == ["SAMPLE0000000001"]
    assert data["points"]["val"] == [pytest.approx(4.0)]
    assert data["points"]["n"] == [2]
    assert data["points"]["name"] == ["Magainin 2"]
    assert data["unit_warning"] is None

    # Mixing uM and ug/mL in linear mode without a unit filter triggers unit_warning
    resp_mix = client.get("/analytics/umap/data?color_by=activity_value&value_scale=linear")
    assert resp_mix.status_code == 200
    mix = resp_mix.json()
    assert mix["matched_count"] == 3
    assert mix["unit_warning"] is not None

    # Molar potency scale across all peptides needs no unit warning
    resp_pot = client.get("/analytics/umap/data?color_by=activity_value&value_scale=potency")
    assert resp_pot.status_code == 200
    pot = resp_pot.json()
    assert pot["matched_count"] == 3
    assert pot["unit_warning"] is None


def test_explore_route_and_user_peptide_umap_projection(client: Any) -> None:
    # /explore alias renders the Explore UMAP page with custom peptide upload overlay controls
    exp = client.get("/explore")
    assert exp.status_code == 200
    assert "Explore Peptide Space" in exp.text
    assert "umapProjectForm" in exp.text
    assert "umapUserFile" in exp.text

    # Project both an exact database sequence and a novel query sequence via JSON
    resp = client.post(
        "/explore/umap/project",
        json={
            "sequences": (
                ">ExactMagainin\nGIGKFLHSAKKF\n"
                ">NovelCationic\nGIGKFLHSAKKFGKAF\n"
            )
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert data["count"] == 2
    by_name = {p["name"]: p for p in data["peptides"]}
    assert by_name["ExactMagainin"]["exact_match"] is True
    assert by_name["ExactMagainin"]["x"] == pytest.approx(1.5)
    assert by_name["ExactMagainin"]["y"] == pytest.approx(2.5)
    assert by_name["ExactMagainin"]["nearest_entry_id"] == "SAMPLE0000000001"
    assert by_name["NovelCationic"]["exact_match"] is False
    assert isinstance(by_name["NovelCationic"]["x"], float)
    assert isinstance(by_name["NovelCationic"]["y"], float)
    assert by_name["NovelCationic"]["nearest_entry_id"] in {
        "SAMPLE0000000001", "SAMPLE0000000002", "SAMPLE0000000003"
    }

    # Upload via multipart FASTA file
    fasta_bytes = b">UploadedPep\nILPWKWPWWPWRR\n"
    up = client.post(
        "/explore/umap/project",
        files={"fasta_file": ("query.fasta", fasta_bytes, "text/plain")},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["count"] == 1
    assert up_data["peptides"][0]["nearest_entry_id"] == "SAMPLE0000000002"
    assert up_data["peptides"][0]["x"] == pytest.approx(-3.0)
    assert up_data["peptides"][0]["y"] == pytest.approx(4.0)
