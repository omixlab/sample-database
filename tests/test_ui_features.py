"""
Tests for peptide detail analysis tool buttons + SAMPLE_ID prefill, /annotate validation metrics,
and /admin + /admin/users listing all registered users and administrators.
"""
import sqlite3
from typing import Any, Tuple

import pytest
from bs4 import BeautifulSoup


@pytest.fixture
def ui_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Tuple[str, str]:
    db_file = tmp_path / "ui_test.db"
    url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", url)
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "fixed-secret-ui-test")
    monkeypatch.setenv("SAMPLE_TURNSTILE_BYPASS", "1")

    from sample import admin as admin_mod, users as users_mod
    from sample.engine import dispose_engines, get_engine, session_scope
    from sample.models import Base, Descriptor, Peptide

    dispose_engines()
    Base.metadata.create_all(get_engine(read_only=False))

    raw = sqlite3.connect(str(db_file))
    try:
        for ddl in (
            "ALTER TABLE activities ADD COLUMN value_mM REAL",
            "ALTER TABLE activities ADD COLUMN value_ug_ml REAL",
            "ALTER TABLE activities ADD COLUMN potency REAL",
        ):
            raw.execute(ddl)
        raw.commit()
    finally:
        raw.close()

    with session_scope() as session:
        session.add(
            Peptide(
                entry_id="SAMPLE0000000099",
                sequence="GIGKFLHSAKKFGKAFVGEIMNS",
                source="DBAASP",
                is_decoy=0,
            )
        )
        session.flush()
        session.add(Descriptor(entry_id="SAMPLE0000000099", molecular_weight=2466.9, sequence_length=23))
        admin_mod.create_admin(session, "alice_admin", "alice-very-long-password", email="alice@ufpel.edu.br")

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        users_mod.register_user(
            session,
            username="bruno_contrib",
            password="bruno-very-long-password",
            full_name="Dr. Bruno Costa",
            institution="UFPel",
            email="bruno@ufpel.edu.br",
        )
        users_mod.approve_user(session, "bruno_contrib", "alice_admin")
        users_mod.register_user(
            session,
            username="carol_admin",
            password="carol-very-long-password",
            full_name="Dra. Carol Dias",
            institution="USP",
            email="carol@usp.br",
        )
        users_mod.approve_user(session, "carol_admin", "alice_admin")
        users_mod.update_user(session, "carol_admin", admin_username="alice_admin", role="admin")

    yield str(db_file), "alice_admin"
    dispose_engines()


@pytest.fixture
def client(ui_env: Tuple[str, str]) -> Any:
    from fastapi.testclient import TestClient
    from sample.api.app import app

    return TestClient(app, follow_redirects=False)


def test_peptide_entry_links_to_tools_and_sample_id_prefills_textareas(client: Any) -> None:
    detail = client.get("/search/peptide/SAMPLE0000000099")
    assert detail.status_code == 200
    for expected_href in (
        "/targets/models?SAMPLE_ID=SAMPLE0000000099",
        "/annotate?SAMPLE_ID=SAMPLE0000000099",
        "/admet?SAMPLE_ID=SAMPLE0000000099",
        "/express?SAMPLE_ID=SAMPLE0000000099",
    ):
        assert expected_href in detail.text

    expected_seq = "GIGKFLHSAKKFGKAFVGEIMNS"
    for tool_path in ("/targets/models", "/annotate", "/admet", "/express"):
        resp = client.get(f"{tool_path}?SAMPLE_ID=SAMPLE0000000099")
        assert resp.status_code == 200
        soup = BeautifulSoup(resp.text, "html.parser")
        textareas = [ta.get_text() for ta in soup.find_all("textarea")]
        assert any(expected_seq in content for content in textareas), f"{tool_path} textarea missing {expected_seq}"


def test_annotate_renders_validation_metrics_table(client: Any) -> None:
    resp = client.get("/annotate")
    assert resp.status_code == 200
    assert "Model Validation Metrics" in resp.text
    assert "Activity Class" in resp.text or "Quantitative Potency" in resp.text
    assert "ROC-AUC" in resp.text


def test_admin_pages_display_registered_users_and_administrators(client: Any) -> None:
    login = client.post("/admin/login", data={"username": "alice_admin", "password": "alice-very-long-password"})
    assert login.status_code == 303

    dash = client.get("/admin")
    assert dash.status_code == 200
    assert "Registered Users &amp; Administrators" in dash.text
    assert "alice_admin" in dash.text
    assert "carol_admin" in dash.text
    assert "bruno_contrib" in dash.text

    users_page = client.get("/admin/users")
    assert users_page.status_code == 200
    assert "Built-in Administrator Accounts" in users_page.text
    assert "alice_admin" in users_page.text
    assert "carol_admin" in users_page.text
    assert "bruno_contrib" in users_page.text


def test_navbar_has_explore_under_analysis_and_docs_tab_and_target_models_visible(client: Any) -> None:
    home = client.get("/")
    assert home.status_code == 200
    soup = BeautifulSoup(home.text, "html.parser")
    nav_links = [a.get_text(strip=True) for a in soup.select(".navbar-nav > .nav-item > a.nav-link")]
    assert "Docs" in nav_links
    assert "REST API" not in nav_links
    assert "Explore" not in nav_links

    analysis_items = [
        a.get_text(strip=True)
        for a in soup.select('ul[aria-labelledby="analysisNavDropdown"] a.dropdown-item')
    ]
    assert "Explore" in analysis_items

    tm = client.get("/targets/models")
    assert tm.status_code == 200
    assert "No Organism Regression Models Currently Meet" not in tm.text
    assert "Candida albicans" in tm.text

