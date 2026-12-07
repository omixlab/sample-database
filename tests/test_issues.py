"""
Tests for user-reported issues and administrator inspection / correction workflows.

Covers the full lifecycle:
  1. Visitors reporting issues on a peptide record, metadata, or a specific biological activity.
  2. Validation (decoys, missing entries, cross-peptide activity ids, empty descriptions, honeypot).
  3. Admin authentication gates, queue filtering, and detail inspection.
  4. Inline corrections to peptide fields (durable PeptideOverride), activity rows (durable
     ActivityOverride + concentration recomputation), activity deletions, and peptide names.
  5. Reapplication of activity overrides during SQLite rebuilds (`sample.serialize`).
"""
import sqlite3
from typing import Any, Tuple

import pytest


@pytest.fixture
def issue_db(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """Throwaway SQLite database populated with real peptides, a decoy, names, and activities."""
    db_file = tmp_path / "issues.db"
    url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", url)
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "fixed-test-secret-for-issues")
    monkeypatch.setenv("SAMPLE_TURNSTILE_BYPASS", "1")

    from sample.engine import dispose_engines, get_engine, session_scope
    from sample.models import Activity, Base, Descriptor, Peptide, PeptideName

    dispose_engines()
    Base.metadata.create_all(get_engine(read_only=False))

    # Production `serialize.py` materialises derived concentration columns on `activities` and
    # anomaly columns on `descriptors`; add them so the public peptide page renders identically.
    raw = sqlite3.connect(str(db_file))
    try:
        for ddl in (
            "ALTER TABLE activities ADD COLUMN value_mM REAL",
            "ALTER TABLE activities ADD COLUMN value_ug_ml REAL",
            "ALTER TABLE activities ADD COLUMN potency REAL",
            "ALTER TABLE descriptors ADD COLUMN is_anomaly INTEGER",
            "ALTER TABLE descriptors ADD COLUMN anomaly_score REAL",
        ):
            raw.execute(ddl)
        raw.commit()
    finally:
        raw.close()

    with session_scope() as session:
        p1 = Peptide(
            entry_id="SAMPLE0000000001",
            sequence="GIGKFLHSAKKFGKAFVGEIMNS",
            SMILES="CCCC",
            source="DBAASP",
            source_organism="Xenopus laevis",
            Biological_Activity="Antibacterial",
            Reference="Original ref",
            is_decoy=0,
        )
        p2 = Peptide(
            entry_id="SAMPLE0000000002",
            sequence="ILPWKWPWWPWRR",
            source="SAMPLE",
            LITERATURE="PMID:12345678",
            is_decoy=0,
        )
        decoy = Peptide(
            entry_id="DECOY0000000001",
            sequence="AAAAAAAAAAAA",
            is_decoy=1,
        )
        session.add_all([p1, p2, decoy])
        session.flush()

        session.add(Descriptor(entry_id=p1.entry_id, molecular_weight=2466.9, sequence_length=23))
        session.add(PeptideName(entry_id=p1.entry_id, name="Magainin 2", source_db="DBAASP"))
        session.add_all([
            Activity(
                entry_id=p1.entry_id,
                activity_group="antibacterial",
                target_organism="Escherichia coli",
                activity_type="MIC",
                value=40.0,
                unit="uM",
            ),
            Activity(
                entry_id=p1.entry_id,
                activity_group="antibacterial",
                target_organism="Staphylococcus aureus",
                activity_type="MIC",
                value=16.0,
                unit="ug/mL",
            ),
            Activity(
                entry_id=p2.entry_id,
                activity_group="antifungal",
                target_organism="Candida albicans",
                activity_type="MIC",
                value=8.0,
                unit="uM",
            ),
        ])
    yield str(db_file)
    dispose_engines()


@pytest.fixture
def client(issue_db: str) -> Any:
    from fastapi.testclient import TestClient
    from sample.api.app import app

    return TestClient(app, follow_redirects=False)


@pytest.fixture
def admin_user(issue_db: str) -> Tuple[str, str]:
    from sample import admin as admin_mod
    from sample.engine import session_scope

    with session_scope() as session:
        admin_mod.create_admin(session, "alice", "a-very-long-password")
    return ("alice", "a-very-long-password")


def _sign_in(client: Any, creds: Tuple[str, str]) -> None:
    resp = client.post("/admin/login", data={"username": creds[0], "password": creds[1]})
    assert resp.status_code == 303


def _first_activity_id(entry_id: str) -> int:
    from sqlalchemy import select
    from sample.engine import session_scope
    from sample.models import Activity

    with session_scope() as session:
        act = session.scalars(
            select(Activity).where(Activity.entry_id == entry_id).order_by(Activity.id.asc())
        ).first()
        assert act is not None
        return int(act.id)


class TestPublicIssueReporting:
    def test_submit_record_metadata_and_activity_issues_via_json(self, client: Any) -> None:
        act_id = _first_activity_id("SAMPLE0000000001")

        # 1. Record issue
        r1 = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "record",
                "field_name": "sequence",
                "description": "Sequence appears truncated at C-terminus.",
                "suggested_value": "GIGKFLHSAKKFGKAFVGEIMNSK",
                "reporter_name": "Dr. Jane",
                "reporter_email": "jane@example.org",
            },
        )
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["status"] == "open"
        assert d1["id"] >= 1

        # 2. Metadata issue
        r2 = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "metadata",
                "field_name": "source_organism",
                "description": "Source organism should be Xenopus tropicalis.",
            },
        )
        assert r2.status_code == 201

        # 3. Activity issue pointing to specific activity row
        r3 = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "activity",
                "activity_id": act_id,
                "field_name": "value",
                "description": "Table 2 reports 4.0 uM, not 40.0 uM.",
                "suggested_value": "4.0 uM",
            },
        )
        assert r3.status_code == 201

        from sample import issues as issues_mod
        from sample.engine import session_scope

        with session_scope() as session:
            counts = issues_mod.count_issues(session)
            assert counts == {"open": 3, "resolved": 0, "dismissed": 0, "total": 3}
            act_issue = issues_mod.get_issue(session, r3.json()["id"])
            assert act_issue is not None
            assert act_issue.activity_id == act_id
            assert "Escherichia coli" in (act_issue.target_summary or "")
            assert "40" in (act_issue.target_summary or "")

    def test_form_post_redirects_with_confirmation(self, client: Any) -> None:
        resp = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            data={
                "scope": "metadata",
                "field_name": "SMILES",
                "description": "SMILES is a placeholder string.",
            },
        )
        assert resp.status_code == 303
        assert "/search/peptide/SAMPLE0000000001?issue_reported=" in resp.headers["location"]

    def test_validation_rejects_bad_inputs(self, client: Any) -> None:
        other_act_id = _first_activity_id("SAMPLE0000000002")

        # Decoy entry
        r_decoy = client.post(
            "/search/peptide/DECOY0000000001/report-issue",
            json={"scope": "record", "description": "Should not accept decoys."},
        )
        assert r_decoy.status_code == 400

        # Unknown entry
        r_missing = client.post(
            "/search/peptide/SAMPLE9999999999/report-issue",
            json={"scope": "record", "description": "Does not exist."},
        )
        assert r_missing.status_code == 400

        # Empty description
        r_empty = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "record", "description": "   "},
        )
        assert r_empty.status_code == 400

        # Cross-peptide activity id
        r_wrong_act = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "activity",
                "activity_id": other_act_id,
                "description": "Wrong peptide.",
            },
        )
        assert r_wrong_act.status_code == 400

        # Invalid email
        r_email = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "record",
                "description": "Bad email test.",
                "reporter_email": "not-an-email",
            },
        )
        assert r_email.status_code == 400

    def test_honeypot_silently_drops_spam(self, client: Any) -> None:
        resp = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "record",
                "description": "Buy cheap peptides!",
                "website": "http://spam.example.com",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["id"] == 0

        from sample import issues as issues_mod
        from sample.engine import session_scope
        from sample.models import IssueReport
        from sample.engine import create_table

        create_table(IssueReport)
        with session_scope() as session:
            assert issues_mod.count_issues(session)["total"] == 0


class TestAdminIssueReviewAndCorrections:
    def test_admin_issue_routes_require_login(self, client: Any) -> None:
        for method, path in (
            ("get", "/admin/issues"),
            ("get", "/admin/issues/1"),
            ("post", "/admin/issues/1/status"),
            ("post", "/admin/issues/1/fix-peptide"),
            ("post", "/admin/issues/1/fix-activity"),
            ("post", "/admin/issues/1/delete-activity"),
            ("post", "/admin/issues/1/add-name"),
            ("post", "/admin/issues/1/delete-name"),
        ):
            resp = getattr(client, method)(path)
            assert resp.status_code == 303, f"{method.upper()} {path} should redirect when signed out"
            assert resp.headers["location"] in ("/admin/login", "/login?next=/admin")

    def test_admin_dashboard_and_queue_filtering(
        self, client: Any, admin_user: Tuple[str, str]
    ) -> None:
        act_id = _first_activity_id("SAMPLE0000000001")
        r1 = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "metadata", "field_name": "source_organism", "description": "Typo in species"},
        )
        r2 = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "activity", "activity_id": act_id, "description": "MIC should be 4.0"},
        )
        assert r1.status_code == 201 and r2.status_code == 201

        _sign_in(client, admin_user)

        dash = client.get("/admin")
        assert dash.status_code == 200
        assert "User-Reported Issues" in dash.text
        assert "2 open" in dash.text
        assert "/admin/issues" in dash.text

        queue_all = client.get("/admin/issues?status=open")
        assert queue_all.status_code == 200
        assert "Typo in species" in queue_all.text
        assert "MIC should be 4.0" in queue_all.text

        queue_act = client.get("/admin/issues?status=open&scope=activity")
        assert queue_act.status_code == 200
        assert "MIC should be 4.0" in queue_act.text
        assert "Typo in species" not in queue_act.text

        queue_search = client.get("/admin/issues?status=open&q=species")
        assert queue_search.status_code == 200
        assert "Typo in species" in queue_search.text
        assert "MIC should be 4.0" not in queue_search.text

    def test_admin_fixes_peptide_metadata_and_resolves_issue(
        self, client: Any, admin_user: Tuple[str, str]
    ) -> None:
        r = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "metadata",
                "field_name": "source_organism",
                "description": "Should be Xenopus tropicalis.",
                "suggested_value": "Xenopus tropicalis",
                "reporter_email": "curator@lab.org",
            },
        )
        issue_id = r.json()["id"]
        _sign_in(client, admin_user)

        detail = client.get(f"/admin/issues/{issue_id}")
        assert detail.status_code == 200
        assert "Should be Xenopus tropicalis." in detail.text
        assert "curator@lab.org" in detail.text

        fix = client.post(
            f"/admin/issues/{issue_id}/fix-peptide",
            data={
                "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
                "source_organism": "Xenopus tropicalis",
                "mark_resolved": "1",
                "resolution_note": "Verified against UniProt and updated source organism.",
            },
        )
        assert fix.status_code == 303

        from sqlalchemy import select
        from sample import issues as issues_mod
        from sample.engine import session_scope
        from sample.models import Peptide, PeptideOverride

        with session_scope() as session:
            pep = session.scalars(
                select(Peptide).where(Peptide.entry_id == "SAMPLE0000000001")
            ).first()
            assert pep is not None and pep.source_organism == "Xenopus tropicalis"

            ov = session.scalars(
                select(PeptideOverride).where(
                    PeptideOverride.entry_id == "SAMPLE0000000001",
                    PeptideOverride.field == "source_organism",
                )
            ).first()
            assert ov is not None
            assert ov.value == "Xenopus tropicalis"
            assert ov.admin_username == "alice"

            issue = issues_mod.get_issue(session, issue_id)
            assert issue is not None
            assert issue.status == "resolved"
            assert issue.resolved_by == "alice"
            assert "UniProt" in (issue.resolution_note or "")

    def test_admin_fixes_and_deletes_activity_and_reopens_or_dismisses(
        self, client: Any, admin_user: Tuple[str, str]
    ) -> None:
        act_id = _first_activity_id("SAMPLE0000000001")
        r = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "activity",
                "activity_id": act_id,
                "field_name": "value",
                "description": "MIC is 4.0 uM, not 40.0 uM.",
            },
        )
        issue_id = r.json()["id"]
        _sign_in(client, admin_user)

        detail = client.get(f"/admin/issues/{issue_id}")
        assert detail.status_code == 200
        assert f"Activity #{act_id}" in detail.text
        assert "Targeted by this issue" in detail.text

        fix = client.post(
            f"/admin/issues/{issue_id}/fix-activity",
            data={
                "activity_id": str(act_id),
                "activity_group": "antibacterial",
                "target_organism": "Escherichia coli",
                "activity_type": "MIC",
                "value": "4.0",
                "unit": "uM",
                "mark_resolved": "1",
            },
        )
        assert fix.status_code == 303

        from sqlalchemy import select
        from sample import issues as issues_mod
        from sample.engine import session_scope
        from sample.models import Activity, ActivityOverride

        with session_scope() as session:
            act = session.scalars(select(Activity).where(Activity.id == act_id)).first()
            assert act is not None and act.value == 4.0
            ov = session.scalars(
                select(ActivityOverride).where(
                    ActivityOverride.activity_id == act_id,
                    ActivityOverride.field == "value",
                )
            ).first()
            assert ov is not None and ov.value == "4"
            assert issues_mod.get_issue(session, issue_id).status == "resolved"

        # Reopen, then dismiss with note
        reopen = client.post(
            f"/admin/issues/{issue_id}/status",
            data={"status": "open", "resolution_note": "Rechecking table 3."},
        )
        assert reopen.status_code == 303
        with session_scope() as session:
            assert issues_mod.get_issue(session, issue_id).status == "open"

        dismiss = client.post(
            f"/admin/issues/{issue_id}/status",
            data={"status": "dismissed", "resolution_note": "Confirmed duplicate report."},
        )
        assert dismiss.status_code == 303
        with session_scope() as session:
            item = issues_mod.get_issue(session, issue_id)
            assert item.status == "dismissed"
            assert item.resolved_by == "alice"

        # Delete activity and verify durable deletion override
        delete_resp = client.post(
            f"/admin/issues/{issue_id}/delete-activity",
            data={"activity_id": str(act_id), "mark_resolved": "1"},
        )
        assert delete_resp.status_code == 303
        with session_scope() as session:
            assert session.scalars(select(Activity).where(Activity.id == act_id)).first() is None
            del_ov = session.scalars(
                select(ActivityOverride).where(
                    ActivityOverride.activity_id == act_id,
                    ActivityOverride.field == "__deleted__",
                )
            ).first()
            assert del_ov is not None and del_ov.value == "1"

    def test_admin_adds_and_deletes_peptide_name(
        self, client: Any, admin_user: Tuple[str, str]
    ) -> None:
        r = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "metadata", "field_name": "peptide_name", "description": "Missing alias PGS"},
        )
        issue_id = r.json()["id"]
        _sign_in(client, admin_user)

        add_resp = client.post(
            f"/admin/issues/{issue_id}/add-name",
            data={"name": "PGS", "source_db": "Admin curation"},
        )
        assert add_resp.status_code == 303

        from sqlalchemy import select
        from sample.engine import session_scope
        from sample.models import PeptideName

        with session_scope() as session:
            row = session.scalars(
                select(PeptideName).where(
                    PeptideName.entry_id == "SAMPLE0000000001",
                    PeptideName.name == "PGS",
                )
            ).first()
            assert row is not None

        del_resp = client.post(
            f"/admin/issues/{issue_id}/delete-name",
            data={"name": "PGS"},
        )
        assert del_resp.status_code == 303
        with session_scope() as session:
            assert session.scalars(
                select(PeptideName).where(
                    PeptideName.entry_id == "SAMPLE0000000001",
                    PeptideName.name == "PGS",
                )
            ).first() is None

    def test_public_peptide_page_renders_report_issue_buttons_and_modal(self, client: Any) -> None:
        resp = client.get("/search/peptide/SAMPLE0000000001")
        assert resp.status_code == 200
        assert "Comment / Report Issue" in resp.text
        assert "Suggest Removal" in resp.text
        assert "reportIssueModal" in resp.text
        assert "/search/peptide/SAMPLE0000000001/report-issue" in resp.text
        assert 'data-scope="activity"' in resp.text
        assert 'data-scope="metadata"' in resp.text
        assert 'value="remove_activity"' in resp.text
        assert 'value="remove_peptide"' in resp.text

    def test_activity_comment_and_peptide_removal_workflow(
        self, client: Any, admin_user: Tuple[str, str]
    ) -> None:
        act_id = _first_activity_id("SAMPLE0000000001")

        # 1. Comment on a specific activity
        r_comment = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "activity",
                "action_type": "comment",
                "activity_id": act_id,
                "description": "Note: tested in high-salt buffer per original paper.",
            },
        )
        assert r_comment.status_code == 201
        assert r_comment.json()["action_type"] == "comment"

        # 2. Suggest removal of a peptide
        r_rem = client.post(
            "/search/peptide/SAMPLE0000000002/report-issue",
            json={
                "scope": "record",
                "action_type": "remove_peptide",
                "description": "Entry is a duplicate artifact and should be removed.",
            },
        )
        assert r_rem.status_code == 201
        rem_id = r_rem.json()["id"]
        assert r_rem.json()["action_type"] == "remove_peptide"

        _sign_in(client, admin_user)

        # Queue filters by action_type
        q_comment = client.get("/admin/issues?status=open&action_type=comment")
        assert q_comment.status_code == 200
        assert "high-salt buffer" in q_comment.text
        assert "duplicate artifact" not in q_comment.text

        q_rem = client.get("/admin/issues?status=open&action_type=remove_peptide")
        assert q_rem.status_code == 200
        assert "duplicate artifact" in q_rem.text

        # Detail page surfaces dedicated Remove Peptide card
        detail = client.get(f"/admin/issues/{rem_id}")
        assert detail.status_code == 200
        assert "Requested Action: Remove Peptide Record" in detail.text

        # Admin executes durable peptide deletion
        del_resp = client.post(
            f"/admin/issues/{rem_id}/delete-peptide",
            data={"mark_resolved": "1", "resolution_note": "Confirmed duplicate and removed."},
        )
        assert del_resp.status_code == 303

        from sqlalchemy import select
        from sample import issues as issues_mod
        from sample.engine import session_scope
        from sample.models import Peptide, PeptideOverride

        with session_scope() as session:
            assert session.scalars(
                select(Peptide).where(Peptide.entry_id == "SAMPLE0000000002")
            ).first() is None
            ov = session.scalars(
                select(PeptideOverride).where(
                    PeptideOverride.entry_id == "SAMPLE0000000002",
                    PeptideOverride.field == "__deleted__",
                )
            ).first()
            assert ov is not None and ov.value == "1"
            assert issues_mod.get_issue(session, rem_id).status == "resolved"


class TestTurnstileEnforcement:
    def test_fails_closed_when_secret_missing_or_token_empty(
        self, client: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SAMPLE_TURNSTILE_BYPASS", raising=False)
        monkeypatch.delenv("CLOUDFLARE_TURNSTILE_SECRET", raising=False)
        monkeypatch.delenv("CLOUDFLARE_TURNSTILE_KEY", raising=False)
        monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
        monkeypatch.delenv("TURNSTILE_SITE_KEY", raising=False)
        # Prevent reading the workspace's real .env during this negative test
        from sample import issues as issues_mod
        monkeypatch.setattr(issues_mod, "_env_var", lambda name: "")

        # Missing server secret fails closed
        r_no_cfg = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "record", "action_type": "comment", "description": "Hello"},
        )
        assert r_no_cfg.status_code == 400
        assert "Turnstile" in r_no_cfg.json()["detail"]

        # Configured keys but empty token rejected
        fake_env = {
            "CLOUDFLARE_TURNSTILE_KEY": "test-site-key",
            "CLOUDFLARE_TURNSTILE_SECRET": "test-secret-key",
        }
        monkeypatch.setattr(issues_mod, "_env_var", lambda name: fake_env.get(name, ""))
        r_no_tok = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={"scope": "record", "action_type": "comment", "description": "Hello"},
        )
        assert r_no_tok.status_code == 400
        assert "complete the Cloudflare Turnstile" in r_no_tok.json()["detail"]

        # Public page renders Turnstile widget when site key is configured
        page = client.get("/search/peptide/SAMPLE0000000001")
        assert page.status_code == 200
        assert 'data-sitekey="test-site-key"' in page.text
        assert "challenges.cloudflare.com/turnstile/v0/api.js" in page.text

    def test_verifies_token_against_cloudflare_siteverify(
        self, client: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json as _json
        import urllib.request
        from sample import issues as issues_mod

        fake_env = {
            "CLOUDFLARE_TURNSTILE_KEY": "test-site-key",
            "CLOUDFLARE_TURNSTILE_SECRET": "test-secret-key",
        }
        monkeypatch.setattr(issues_mod, "_env_var", lambda name: fake_env.get(name, ""))

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._raw = _json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        # Rejected token -> 400
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda req, timeout=10: _FakeResp({"success": False, "error-codes": ["invalid-input-response"]}),
        )
        r_bad = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "record",
                "action_type": "comment",
                "description": "Comment with bad turnstile",
                "cf-turnstile-response": "bad-token",
            },
        )
        assert r_bad.status_code == 400
        assert "verification failed" in r_bad.json()["detail"]

        # Accepted token -> 201
        monkeypatch.setattr(
            urllib.request, "urlopen",
            lambda req, timeout=10: _FakeResp({"success": True}),
        )
        r_ok = client.post(
            "/search/peptide/SAMPLE0000000001/report-issue",
            json={
                "scope": "record",
                "action_type": "comment",
                "description": "Comment with valid turnstile",
                "cf-turnstile-response": "valid-token",
            },
        )
        assert r_ok.status_code == 201
        assert r_ok.json()["action_type"] == "comment"


class TestSerializeActivityOverrideReplay:
    def test_apply_activity_overrides_reapplies_edits_recomputes_conc_and_deletes(self) -> None:
        from sample.serialize import _apply_activity_overrides

        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE descriptors (entry_id TEXT PRIMARY KEY, molecular_weight REAL);
            CREATE TABLE activities (
                id INTEGER PRIMARY KEY,
                entry_id TEXT,
                activity_group TEXT,
                value REAL,
                unit TEXT,
                value_mM REAL,
                value_ug_ml REAL,
                potency REAL,
                target_organism TEXT,
                activity_type TEXT,
                mechanism_of_action TEXT
            );
            CREATE TABLE activity_overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_id TEXT NOT NULL,
                activity_id INTEGER NOT NULL,
                field TEXT NOT NULL,
                value TEXT,
                admin_username TEXT,
                changed_at TEXT,
                UNIQUE(activity_id, field)
            );
        """)
        cur.execute("INSERT INTO descriptors VALUES ('SAMPLE0000000001', 2000.0)")
        cur.execute(
            "INSERT INTO activities VALUES (10, 'SAMPLE0000000001', 'antibacterial', 40.0, 'uM', 0.04, 80.0, 4.4, 'E. coli', 'MIC', NULL)"
        )
        cur.execute(
            "INSERT INTO activities VALUES (11, 'SAMPLE0000000001', 'antibacterial', 99.0, 'uM', 0.099, 198.0, 4.0, 'S. aureus', 'MIC', NULL)"
        )
        cur.execute(
            "INSERT INTO activities VALUES (12, 'SAMPLE0000000099', 'antibacterial', 5.0, 'uM', 0.005, 10.0, 5.3, 'E. coli', 'MIC', NULL)"
        )
        # Override value on row 10, delete row 11, and include mismatched entry_id on row 12
        cur.execute(
            "INSERT INTO activity_overrides (entry_id, activity_id, field, value, admin_username, changed_at) "
            "VALUES ('SAMPLE0000000001', 10, 'value', '4.0', 'alice', '2026-12-01T10:00:00')"
        )
        cur.execute(
            "INSERT INTO activity_overrides (entry_id, activity_id, field, value, admin_username, changed_at) "
            "VALUES ('SAMPLE0000000001', 11, '__deleted__', '1', 'alice', '2026-12-01T10:00:00')"
        )
        cur.execute(
            "INSERT INTO activity_overrides (entry_id, activity_id, field, value, admin_username, changed_at) "
            "VALUES ('SAMPLE0000000001', 12, 'value', '999.0', 'alice', '2026-12-01T10:00:00')"
        )

        applied = _apply_activity_overrides(cur)
        assert applied == 2

        row10 = cur.execute(
            "SELECT value, value_mM, value_ug_ml FROM activities WHERE id = 10"
        ).fetchone()
        assert row10[0] == pytest.approx(4.0)
        assert row10[1] == pytest.approx(0.004)
        assert row10[2] == pytest.approx(8.0)

        assert cur.execute("SELECT 1 FROM activities WHERE id = 11").fetchone() is None
        # Row 12 belongs to a different peptide, so the mismatched override must not touch it.
        assert cur.execute("SELECT value FROM activities WHERE id = 12").fetchone()[0] == pytest.approx(5.0)
