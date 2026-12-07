"""
Tests for community submissions (new peptides and new activities for existing peptides),
mandatory provenance fields (reference, name, institution), reCAPTCHA enforcement, and
administrator review / approval / rejection workflows.
"""
import sqlite3
from typing import Any, Tuple

import pytest


@pytest.fixture
def sub_db(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    db_file = tmp_path / "submissions.db"
    url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", url)
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "fixed-secret-for-submissions")
    monkeypatch.setenv("SAMPLE_TURNSTILE_BYPASS", "1")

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
        session.add_all([
            Peptide(
                entry_id="SAMPLE0000000010",
                sequence="GIGKFLHSAKKFGKAFVGEIMNS",
                source="DBAASP",
                is_decoy=0,
            ),
            Peptide(
                entry_id="SAMPLE_DECOY_00000001",
                sequence="AAAAAAAAAAAA",
                is_decoy=1,
            ),
        ])
        session.flush()
        session.add(Descriptor(entry_id="SAMPLE0000000010", molecular_weight=2466.9, sequence_length=23))

    yield str(db_file)
    dispose_engines()


@pytest.fixture
def client(sub_db: str) -> Any:
    from fastapi.testclient import TestClient
    from sample.api.app import app

    return TestClient(app, follow_redirects=False)


@pytest.fixture
def admin_creds(sub_db: str) -> Tuple[str, str]:
    from sample import admin as admin_mod
    from sample.engine import session_scope

    with session_scope() as session:
        admin_mod.create_admin(session, "alice", "a-very-long-password")
    return ("alice", "a-very-long-password")


def _sign_in(client: Any, creds: Tuple[str, str]) -> None:
    resp = client.post("/admin/login", data={"username": creds[0], "password": creds[1]})
    assert resp.status_code == 303


def _create_and_login_contributor(client: Any) -> Tuple[str, str]:
    from sample import users as users_mod
    from sample.engine import session_scope

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        if users_mod.get_user(session, "researcher1") is None:
            users_mod.register_user(
                session,
                username="researcher1",
                password="a-very-long-contributor-pass",
                full_name="Dr. Ana Silva",
                institution="Federal University of Pelotas",
                email="ana@ufpel.edu.br",
            )
            users_mod.approve_user(session, "researcher1", "alice")
    resp = client.post(
        "/login",
        data={"username": "researcher1", "password": "a-very-long-contributor-pass"},
    )
    assert resp.status_code == 303
    return ("researcher1", "a-very-long-contributor-pass")


class TestCommunitySubmissions:
    def test_submit_page_requires_login_then_renders_and_prefills_existing_peptide(
        self, client: Any
    ) -> None:
        # Anonymous visitor sees login gate and cannot POST
        anon = client.get("/submit")
        assert anon.status_code == 200
        assert "Contributor Sign-In Required" in anon.text
        blocked = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1000/xyz",
            "submitter_name": "Anon",
            "submitter_institution": "Nowhere",
        })
        assert blocked.status_code == 401

        _create_and_login_contributor(client)

        r1 = client.get("/submit")
        assert r1.status_code == 200
        assert "Submit a Peptide, Activity, or Research PDF" in r1.text
        assert "Institution / Affiliation" in r1.text

        r2 = client.get("/submit?type=new_activity&entry_id=SAMPLE0000000010")
        assert r2.status_code == 200
        assert "SAMPLE0000000010" in r2.text

    def test_requires_reference_name_institution_and_recaptcha(
        self, client: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _create_and_login_contributor(client)

        # Missing reference
        r_ref = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "submitter_name": "Dr. Ana",
            "submitter_institution": "UFPel",
        })
        assert r_ref.status_code == 400
        assert "reference" in r_ref.json()["detail"].lower()

        # Missing submitter name
        r_name = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1000/xyz",
            "submitter_institution": "UFPel",
        })
        assert r_name.status_code == 400
        assert "name" in r_name.json()["detail"].lower()

        # Missing institution
        r_inst = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1000/xyz",
            "submitter_name": "Dr. Ana",
        })
        assert r_inst.status_code == 400
        assert "institution" in r_inst.json()["detail"].lower()

        # Turnstile fails closed when bypass is off
        from sample import issues as issues_mod
        monkeypatch.setattr(
            issues_mod, "_env_var",
            lambda name: "test-secret" if name == "CLOUDFLARE_TURNSTILE_SECRET" else "",
        )
        r_cap = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1000/xyz",
            "submitter_name": "Dr. Ana",
            "submitter_institution": "UFPel",
        })
        assert r_cap.status_code == 400
        assert "Turnstile" in r_cap.json()["detail"]

    def test_submit_and_approve_new_peptide_creates_entry_name_descriptor_and_activity(
        self, client: Any, admin_creds: Tuple[str, str]
    ) -> None:
        _create_and_login_contributor(client)
        resp = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "kwklfkkigavlkvl",
            "peptide_name": "Cecropin-Melittin Hybrid",
            "source_organism": "Synthetic",
            "activity_group": "antibacterial",
            "target_organism": "Escherichia coli",
            "activity_type": "MIC",
            "value": "2.5",
            "unit": "uM",
            "reference": "DOI: 10.1021/test.2026",
            "submitter_name": "Dr. Ana Silva",
            "submitter_institution": "Federal University of Pelotas",
            "submitter_email": "ana@ufpel.edu.br",
        })
        assert resp.status_code == 201
        sub_id = resp.json()["id"]

        # Unauthenticated admin route redirects
        assert client.get("/admin/submissions").status_code == 303

        _sign_in(client, admin_creds)

        dash = client.get("/admin")
        assert dash.status_code == 200
        assert "Community Submissions" in dash.text
        assert "1 forms" in dash.text

        queue = client.get("/admin/submissions?status=pending")
        assert queue.status_code == 200
        assert "Dr. Ana Silva" in queue.text
        assert "Federal University of Pelotas" in queue.text

        detail = client.get(f"/admin/submissions/{sub_id}")
        assert detail.status_code == 200
        assert "DOI: 10.1021/test.2026" in detail.text

        approve = client.post(
            f"/admin/submissions/{sub_id}/approve",
            data={"review_note": "Verified DOI and MIC table."},
        )
        assert approve.status_code == 303

        from sqlalchemy import select
        from sample import submissions as sub_mod
        from sample.engine import session_scope
        from sample.models import Activity, Descriptor, Peptide, PeptideName

        with session_scope() as session:
            sub = sub_mod.get_submission(session, sub_id)
            assert sub is not None
            assert sub.status == "approved"
            assert sub.entry_id == "SAMPLE0000000011"  # next after 0000000010, ignoring decoy

            pep = session.scalars(select(Peptide).where(Peptide.entry_id == "SAMPLE0000000011")).first()
            assert pep is not None
            assert pep.sequence == "KWKLFKKIGAVLKVL"
            assert pep.source_organism == "Synthetic"
            assert "Dr. Ana Silva" in (pep.Reference or "")

            desc = session.scalars(select(Descriptor).where(Descriptor.entry_id == "SAMPLE0000000011")).first()
            assert desc is not None and desc.sequence_length == 15

            name = session.scalars(select(PeptideName).where(PeptideName.entry_id == "SAMPLE0000000011")).first()
            assert name is not None and name.name == "Cecropin-Melittin Hybrid"

            act = session.scalars(select(Activity).where(Activity.entry_id == "SAMPLE0000000011")).first()
            assert act is not None and act.value == pytest.approx(2.5) and act.unit == "uM"

    def test_submit_approve_and_reject_new_activity_for_existing_peptide(
        self, client: Any, admin_creds: Tuple[str, str]
    ) -> None:
        _create_and_login_contributor(client)
        r1 = client.post("/submit", json={
            "submission_type": "new_activity",
            "entry_id": "SAMPLE0000000010",
            "activity_group": "antifungal",
            "target_organism": "Candida albicans",
            "activity_type": "MIC",
            "value": "8.0",
            "unit": "uM",
            "reference": "PMID: 99887766",
            "submitter_name": "Prof. Carlos",
            "submitter_institution": "USP",
        })
        assert r1.status_code == 201
        id1 = r1.json()["id"]

        r2 = client.post("/submit", json={
            "submission_type": "new_activity",
            "entry_id": "SAMPLE0000000010",
            "activity_group": "antibacterial",
            "target_organism": "Staphylococcus aureus",
            "activity_type": "MIC",
            "value": "128",
            "unit": "uM",
            "reference": "Unverified preprint",
            "submitter_name": "Test User",
            "submitter_institution": "Lab X",
        })
        assert r2.status_code == 201
        id2 = r2.json()["id"]

        _sign_in(client, admin_creds)
        assert client.post(f"/admin/submissions/{id1}/approve", data={}).status_code == 303
        assert client.post(
            f"/admin/submissions/{id2}/reject",
            data={"review_note": "Could not confirm measurement."},
        ).status_code == 303

        from sqlalchemy import select
        from sample import submissions as sub_mod
        from sample.engine import session_scope
        from sample.models import Activity

        with session_scope() as session:
            acts = list(session.scalars(
                select(Activity).where(Activity.entry_id == "SAMPLE0000000010")
            ))
            assert len(acts) == 1
            assert acts[0].target_organism == "Candida albicans"
            assert acts[0].value == pytest.approx(8.0)
            assert sub_mod.get_submission(session, id1).status == "approved"
            assert sub_mod.get_submission(session, id2).status == "rejected"

    def test_multi_activity_new_peptide_links_every_activity_and_reference_lookup(
        self, client: Any, admin_creds: Tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sample import crossref as crossref_mod

        monkeypatch.setattr(
            crossref_mod,
            "lookup_identifier_pair",
            lambda doi=None, pmid=None, query=None, allow_network=True, timeout=5.0, session=None: {
                "doi": "10.1021/jacs.2026.001" if (doi or pmid == "40001234") else doi,
                "pmid": "40001234" if (pmid or doi == "10.1021/jacs.2026.001") else pmid,
                "title": "Broad-spectrum frog peptides",
                "authors": ["Doe J."],
                "journal": "JACS",
                "year": 2026,
                "apa": "Doe J. et al. JACS 2026.",
                "url": "https://doi.org/10.1021/jacs.2026.001",
                "reference": "Broad-spectrum frog peptides., DOI: 10.1021/jacs.2026.001, PMID: 40001234",
                "found": True,
            },
        )
        lk_page = client.get("/submissions/reference-lookup?doi=10.1021/jacs.2026.001")
        assert lk_page.status_code == 200
        assert lk_page.json()["pmid"] == "40001234"

        lk_api = client.get("/api/v1/references/lookup?pmid=40001234")
        assert lk_api.status_code == 200
        assert lk_api.json()["doi"] == "10.1021/jacs.2026.001"

        _create_and_login_contributor(client)

        # Missing activity reference is rejected
        bad = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "ILPWKWPWWPWRR",
            "peptide_name": "Indolicidin Analog",
            "submitter_name": "Dr. Ana Silva",
            "submitter_institution": "UFPel",
            "activities": [
                {
                    "activity_group": "antibacterial",
                    "target_organism": "Escherichia coli",
                    "activity_type": "MIC",
                    "value": "2",
                    "unit": "uM",
                }
            ],
        })
        assert bad.status_code == 400
        assert "reference" in bad.json()["detail"].lower()

        ok = client.post("/submit", json={
            "submission_type": "new_peptide",
            "sequence": "ILPWKWPWWPWRR",
            "peptide_name": "Indolicidin Analog",
            "source_organism": "Synthetic",
            "doi": "10.1021/jacs.2026.001",
            "pmid": "40001234",
            "reference": "DOI: 10.1021/jacs.2026.001; PMID: 40001234",
            "submitter_name": "Dr. Ana Silva",
            "submitter_institution": "UFPel",
            "activities": [
                {
                    "activity_group": "antibacterial",
                    "target_organism": "Escherichia coli",
                    "activity_type": "MIC",
                    "value": "2.0",
                    "unit": "uM",
                    "doi": "10.1021/jacs.2026.001",
                    "pmid": "40001234",
                },
                {
                    "activity_group": "antifungal",
                    "target_organism": "Candida albicans",
                    "activity_type": "MIC",
                    "value": "8.0",
                    "unit": "uM",
                    "doi": "10.1021/jacs.2026.002",
                    "pmid": "40005678",
                },
            ],
        })
        assert ok.status_code == 201
        sub_id = ok.json()["id"]

        _sign_in(client, admin_creds)
        assert client.post(f"/admin/submissions/{sub_id}/approve", data={}).status_code == 303

        from sqlalchemy import select
        from sample.engine import session_scope
        from sample.models import Activity, ActivityReference, BibliographyEntry

        with session_scope() as session:
            acts = list(session.scalars(select(Activity).where(Activity.entry_id == "SAMPLE0000000011")))
            assert len(acts) == 2
            refs = list(session.scalars(
                select(ActivityReference).where(ActivityReference.activity_id.in_([a.id for a in acts]))
            ))
            assert len(refs) == 2
            dois = {
                session.scalars(select(BibliographyEntry.doi).where(BibliographyEntry.id == r.reference_id)).first()
                for r in refs
            }
            assert dois == {"10.1021/jacs.2026.001", "10.1021/jacs.2026.002"}

