"""
Tests for the PDF upload -> background extraction & refinement -> shareable job status link ->
administrator review & response -> existing/new SAMPLE entry assignment -> post-approval
enrichment (descriptors, 3D structure, domains & family) workflow.
"""
import json
import sqlite3
from typing import Any, Tuple

import pytest


@pytest.fixture
def pdf_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    db_file = tmp_path / "pdf_jobs.db"
    up_dir = tmp_path / "uploads"
    url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", url)
    monkeypatch.setenv("SAMPLE_UPLOAD_DIR", str(up_dir))
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "fixed-secret-pdf-jobs")
    monkeypatch.setenv("SAMPLE_TURNSTILE_BYPASS", "1")
    monkeypatch.setenv("SAMPLE_PDF_NO_BACKGROUND", "1")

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
                entry_id="SAMPLE0000000050",
                sequence="GIGKFLHSAKKFGKAFVGEIMNS",
                source="DBAASP",
                is_decoy=0,
            )
        )
        session.flush()
        session.add(Descriptor(entry_id="SAMPLE0000000050", molecular_weight=2466.9, sequence_length=23))

    yield str(db_file)
    dispose_engines()


@pytest.fixture
def client(pdf_env: str) -> Any:
    from fastapi.testclient import TestClient
    from sample.api.app import app

    return TestClient(app, follow_redirects=False)


@pytest.fixture
def admin_creds(pdf_env: str) -> Tuple[str, str]:
    from sample import admin as admin_mod
    from sample.engine import session_scope

    with session_scope() as session:
        admin_mod.create_admin(session, "alice", "a-very-long-password")
    return ("alice", "a-very-long-password")


def _sign_in(client: Any, creds: Tuple[str, str]) -> None:
    resp = client.post("/admin/login", data={"username": creds[0], "password": creds[1]})
    assert resp.status_code == 303


def _login_contributor(client: Any) -> None:
    from sample import users as users_mod
    from sample.engine import session_scope

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        if users_mod.get_user(session, "maria") is None:
            users_mod.register_user(
                session,
                username="maria",
                password="a-very-long-contributor-pass",
                full_name="Dr. Maria",
                institution="Federal University of Pelotas",
                email="maria@ufpel.edu.br",
            )
            users_mod.approve_user(session, "maria", "alice")
    resp = client.post(
        "/login",
        data={"username": "maria", "password": "a-very-long-contributor-pass"},
    )
    assert resp.status_code == 303


def test_pdf_upload_extraction_admin_approval_and_enrichment(
    client: Any,
    admin_creds: Tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sample import pdf_submissions as pdf_mod

    # 0. Unauthenticated upload is rejected
    unauth = client.post(
        "/submit/pdf",
        data={
            "reference": "DOI: 10.1000/unauth",
            "submitter_name": "Anon",
            "submitter_institution": "None",
        },
        files={"pdf_file": ("paper.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        headers={"Accept": "application/json"},
    )
    assert unauth.status_code == 401

    _login_contributor(client)

    # 1. Reject non-PDF bytes
    bad = client.post(
        "/submit/pdf",
        data={
            "reference": "DOI: 10.1000/bad",
            "submitter_name": "Dr. Test",
            "submitter_institution": "UFPel",
        },
        files={"pdf_file": ("not_a_pdf.txt", b"plain text", "text/plain")},
        headers={"Accept": "application/json"},
    )
    assert bad.status_code == 400
    assert "valid PDF" in bad.json()["detail"]

    # 2. Upload valid PDF -> returns job_id and status_url
    fake_pdf = b"%PDF-1.4\n1 0 obj <<>> endobj\n%%EOF\n"
    up = client.post(
        "/submit/pdf",
        data={
            "reference": "DOI: 10.1021/novel.amp.2026",
            "submitter_name": "Dr. Maria",
            "submitter_institution": "Federal University of Pelotas",
            "submitter_email": "maria@ufpel.edu.br",
            "notes": "See Table 2 for MIC values.",
        },
        files={"pdf_file": ("novel_amp_2026.pdf", fake_pdf, "application/pdf")},
        headers={"Accept": "application/json"},
    )
    assert up.status_code == 202
    payload = up.json()
    job_id = payload["job_id"]
    assert payload["status_url"] == f"/submissions/job/{job_id}"

    # 3. Run the extraction & refinement pipeline with mocked heavy parsers so it runs fast & offline
    import sample.pipeline_runner as pr
    import sample.docling_tables as dt
    import sample.extractor as ext
    import sample.langextract_records as lx
    import sample.revision as rev

    monkeypatch.setattr(pr, "extract_text_from_pdf", lambda path: "Magainin 2 GIGKFLHSAKKFGKAFVGEIMNS MIC 4 uM against E. coli; NovelP1 KWKLFKKIGAVLKVL MIC 2 uM against S. aureus.")
    monkeypatch.setattr(dt, "extract_tables_from_pdf", lambda path: [])
    monkeypatch.setattr(
        ext, "extract_peptides_from_text",
        lambda text, doc_id="": [
            {
                "peptide_sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
                "peptide_name": "Magainin 2",
                "biological_activities": [
                    {"activity_group": "antibacterial", "target_organism": "Escherichia coli", "activity_type": "MIC", "value_lower": 4.0, "activity_unit": "uM"}
                ],
            },
            {
                "peptide_sequence": "KWKLFKKIGAVLKVL",
                "peptide_name": "NovelP1",
                "source_organism": "Synthetic",
                "biological_activities": [
                    {"activity_group": "antibacterial", "target_organism": "Staphylococcus aureus", "activity_type": "MIC", "value_lower": 2.0, "activity_unit": "uM"}
                ],
            },
        ],
    )
    monkeypatch.setattr(lx, "available", lambda: False)
    monkeypatch.setattr(rev, "revise_document", lambda doc, doc_id="", use_llm=True: (doc, {}))

    pdf_mod.run_pdf_extraction_pipeline(job_id)

    # 4. Public job status link shows completed stages + matched existing vs novel candidate
    st = client.get(f"/submissions/job/{job_id}/status")
    assert st.status_code == 200
    st_data = st.json()
    assert st_data["pipeline_status"] == "awaiting_admin"
    assert len(st_data["extracted"]) == 2
    by_seq = {c["peptide_sequence"]: c for c in st_data["extracted"]}
    assert by_seq["GIGKFLHSAKKFGKAFVGEIMNS"]["matched_entry_id"] == "SAMPLE0000000050"
    assert by_seq["KWKLFKKIGAVLKVL"]["matched_entry_id"] is None

    page = client.get(f"/submissions/job/{job_id}")
    assert page.status_code == 200
    assert job_id in page.text
    assert "novel_amp_2026.pdf" in page.text

    # 5. Admin inspects queue, PDF, and approves both candidates with a response
    _sign_in(client, admin_creds)
    assert client.get("/admin/pdf-jobs").status_code == 200
    assert job_id in client.get("/admin/pdf-jobs").text
    assert client.get(f"/admin/pdf-jobs/{job_id}").status_code == 200
    pdf_resp = client.get(f"/admin/pdf-jobs/{job_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"

    approve = client.post(
        f"/admin/pdf-jobs/{job_id}/approve",
        data={
            "candidates_json": json.dumps(st_data["extracted"]),
            "admin_response": "Verified against Table 2. Merged Magainin 2 activity and created new entry for NovelP1.",
        },
    )
    assert approve.status_code == 303

    # 6. Run post-approval enrichment (mocking external ColabFold/hmmsearch so test is fast)
    import sample.folding as fold_mod
    monkeypatch.setattr(fold_mod, "colabfold_available", lambda: False)
    monkeypatch.setattr(
        fold_mod, "derive_sdf_and_smiles",
        lambda entry_id, sequence="", structure_dir=None: {"sdf": f"{entry_id}.sdf", "smiles": "CC(=O)N"},
    )
    monkeypatch.setattr(pdf_mod, "_scan_pfam_domain", lambda eid, seq, root: ("PF00323", "Defensin_2"))

    pdf_mod.run_post_approval_enrichment(job_id)

    # 7. Verify public status page now reflects admin response, dispositions, and enrichment
    final = client.get(f"/submissions/job/{job_id}/status").json()
    assert final["admin_status"] == "completed"
    assert final["enrichment_status"] == "completed"
    assert "Verified against Table 2" in final["admin_response"]

    outcomes = {o["sequence"]: o for o in final["outcomes"]}
    assert outcomes["GIGKFLHSAKKFGKAFVGEIMNS"]["disposition"] == "existing_entry"
    assert outcomes["GIGKFLHSAKKFGKAFVGEIMNS"]["entry_id"] == "SAMPLE0000000050"
    assert outcomes["KWKLFKKIGAVLKVL"]["disposition"] == "new_entry"
    assert outcomes["KWKLFKKIGAVLKVL"]["entry_id"] == "SAMPLE0000000051"
    assert outcomes["KWKLFKKIGAVLKVL"]["enrichment"]["descriptors"] == "done"
    assert "3D SDF" in outcomes["KWKLFKKIGAVLKVL"]["enrichment"]["structure"]
    assert "PF00323" in outcomes["KWKLFKKIGAVLKVL"]["enrichment"]["domains_family"]

    # Verify DB rows created
    from sqlalchemy import select
    from sample.engine import session_scope
    from sample.models import Activity, Descriptor, Peptide, PeptideFamily

    with session_scope() as session:
        new_pep = session.scalars(select(Peptide).where(Peptide.entry_id == "SAMPLE0000000051")).first()
        assert new_pep is not None and new_pep.SMILES == "CC(=O)N"
        new_desc = session.scalars(select(Descriptor).where(Descriptor.entry_id == "SAMPLE0000000051")).first()
        assert new_desc is not None and new_desc.sequence_length == 15
        new_fam = session.scalars(select(PeptideFamily).where(PeptideFamily.entry_id == "SAMPLE0000000051")).first()
        assert new_fam is not None and new_fam.family_id == "PF00323"
        acts_existing = list(session.scalars(select(Activity).where(Activity.entry_id == "SAMPLE0000000050")))
        assert len(acts_existing) == 1 and acts_existing[0].value == pytest.approx(4.0)


def test_admin_can_decline_pdf_job_and_user_sees_response(
    client: Any, admin_creds: Tuple[str, str]
) -> None:
    _login_contributor(client)
    up = client.post(
        "/submit/pdf",
        data={
            "reference": "Unpublished draft",
            "submitter_name": "User",
            "submitter_institution": "Lab",
        },
        files={"pdf_file": ("draft.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        headers={"Accept": "application/json"},
    )
    job_id = up.json()["job_id"]
    _sign_in(client, admin_creds)
    rej = client.post(
        f"/admin/pdf-jobs/{job_id}/reject",
        data={"admin_response": "Please submit a peer-reviewed DOI or patent number."},
    )
    assert rej.status_code == 303

    status = client.get(f"/submissions/job/{job_id}/status").json()
    assert status["admin_status"] == "rejected"
    assert "peer-reviewed DOI" in status["admin_response"]


def test_spawn_pipeline_subprocess_defines_repo_root_and_surfaces_failure(
    pdf_env: str,
    client: Any,
    admin_creds: Tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sys
    import time
    from sample import pdf_submissions as pdf_mod

    # Ensure _repo_root() is defined and points to the repo containing sample/
    root = pdf_mod._repo_root()
    assert os.path.isdir(os.path.join(root, "sample"))

    _login_contributor(client)
    up = client.post(
        "/submit/pdf",
        data={
            "reference": "DOI: 10.1000/spawn-test",
            "submitter_name": "Dr. Maria",
            "submitter_institution": "UFPel",
        },
        files={"pdf_file": ("spawn.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        headers={"Accept": "application/json"},
    )
    assert up.status_code == 202
    job_id = up.json()["job_id"]

    # Force a failing subprocess exit via a non-zero exit script to confirm watcher marks job failed
    pdf_mod.resolve_pipeline_python.cache_clear()
    monkeypatch.setattr(pdf_mod, "resolve_pipeline_python", lambda purpose="extraction": sys.executable)

    import subprocess
    real_popen = subprocess.Popen

    def _failing_popen(cmd, **kwargs):
        # Verify SAMPLE_DB and SAMPLE_UPLOAD_DIR are explicitly propagated to the child env
        assert kwargs["env"]["SAMPLE_DB"] == os.path.abspath(pdf_env)
        assert kwargs["env"]["SAMPLE_UPLOAD_DIR"]
        return real_popen(
            [sys.executable, "-c", "import sys; print('Simulated worker crash'); sys.exit(2)"],
            **kwargs,
        )

    monkeypatch.setattr(pdf_mod.subprocess, "Popen", _failing_popen)
    pdf_mod._spawn_pipeline_subprocess("extract", job_id)

    # Wait briefly for the watcher daemon thread to record the non-zero exit status
    for _ in range(40):
        st = client.get(f"/submissions/job/{job_id}/status").json()
        if st["pipeline_status"] == "failed":
            break
        time.sleep(0.05)

    assert st["pipeline_status"] == "failed"
    assert "exited with code 2" in (st["error"] or "")
    assert "Simulated worker crash" in (st["error"] or "")
    assert "Simulated worker crash" in pdf_mod.read_job_log_tail(job_id, "extract")


def test_pdf_mxn_extraction_joins_names_preserves_zero_and_links_references(
    client: Any,
    admin_creds: Tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sample import pdf_submissions as pdf_mod

    _login_contributor(client)
    up = client.post(
        "/submit/pdf",
        data={
            "doi": "10.1021/mxn.paper.2026",
            "pmid": "41234567",
            "reference": "DOI: 10.1021/mxn.paper.2026; PMID: 41234567",
            "submitter_name": "Dr. Maria",
            "submitter_institution": "UFPel",
        },
        files={"pdf_file": ("mxn_paper.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        headers={"Accept": "application/json"},
    )
    assert up.status_code == 202
    job_id = up.json()["job_id"]

    import sample.pipeline_runner as pr
    import sample.docling_tables as dt
    import sample.extractor as ext
    import sample.langextract_records as lx
    import sample.revision as rev

    monkeypatch.setattr(pr, "extract_text_from_pdf", lambda path: "DOI: 10.1021/mxn.paper.2026\nPeptide Alpha and Beta")
    monkeypatch.setattr(dt, "extract_tables_from_pdf", lambda path: [])
    monkeypatch.setattr(
        ext, "extract_peptides_from_text",
        lambda text, doc_id="": [
            {
                "peptide_sequence": "KWKLFKKIGAVLKVL",
                "peptide_name": "AlphaPep",
                "biological_activities": [
                    {"activity_group": "antibacterial", "target_organism": "Escherichia coli", "activity_type": "MIC", "value_lower": 0.0, "activity_unit": "uM"},
                    {"activity_group": "antibacterial", "target_organism": "Staphylococcus aureus", "activity_type": "MIC", "value_lower": 4.0, "activity_unit": "uM"},
                ],
            },
            {
                "peptide_sequence": "GLFDIVKKVVGALGSL",
                "peptide_name": "BetaPep",
                "biological_activities": [
                    {"activity_group": "antifungal", "target_organism": "Candida albicans", "activity_type": "MIC", "value_lower": 8.0, "activity_unit": "uM"},
                    {"activity_group": "antibacterial", "target_organism": "Pseudomonas aeruginosa", "activity_type": "MIC", "value_lower": 16.0, "activity_unit": "uM"},
                ],
            },
        ],
    )
    # Also simulate LangExtract returning a name-only row for AlphaPep without repeating sequence
    monkeypatch.setattr(lx, "available", lambda: True)
    monkeypatch.setattr(lx, "worth_running", lambda text: True)
    monkeypatch.setattr(
        lx, "extract_records_from_text",
        lambda text_path, **kwargs: [
            {
                "peptide_sequence": None,
                "peptide_name": "AlphaPep",
                "biological_activities": [
                    {"activity_group": "antibacterial", "target_organism": "Bacillus subtilis", "activity_type": "MIC", "value_lower": 12.0, "activity_unit": "uM"},
                ],
            }
        ],
    )
    monkeypatch.setattr(rev, "revise_document", lambda doc, doc_id="", use_llm=True: (doc, {}))

    pdf_mod.run_pdf_extraction_pipeline(job_id)

    st = client.get(f"/submissions/job/{job_id}/status").json()
    assert st["pipeline_status"] == "awaiting_admin"
    assert st["doi"] == "10.1021/mxn.paper.2026"
    assert st["pmid"] == "41234567"
    by_seq = {c["peptide_sequence"]: c for c in st["extracted"]}
    assert len(by_seq) == 2
    assert len(by_seq["KWKLFKKIGAVLKVL"]["biological_activities"]) == 3
    assert len(by_seq["GLFDIVKKVVGALGSL"]["biological_activities"]) == 2
    zero_acts = [a for a in by_seq["KWKLFKKIGAVLKVL"]["biological_activities"] if a["target_organism"] == "Escherichia coli"]
    assert len(zero_acts) == 1 and zero_acts[0]["value_lower"] == 0.0
    for cand in st["extracted"]:
        for act in cand["biological_activities"]:
            assert act["doi"] == "10.1021/mxn.paper.2026"
            assert act["pmid"] == "41234567"

    _sign_in(client, admin_creds)
    detail_page = client.get(f"/admin/pdf-jobs/{job_id}")
    assert detail_page.status_code == 200
    assert "AlphaPep" in detail_page.text and "BetaPep" in detail_page.text
    assert "10.1021/mxn.paper.2026" in detail_page.text

    approve = client.post(
        f"/admin/pdf-jobs/{job_id}/approve",
        data={
            "candidates_json": json.dumps(st["extracted"]),
            "admin_response": "Approved M x N table.",
        },
    )
    assert approve.status_code == 303

    from sqlalchemy import select
    from sample.engine import session_scope
    from sample.models import Activity, ActivityReference, BibliographyEntry, PeptideBibliography

    with session_scope() as session:
        acts = list(session.scalars(select(Activity).where(Activity.source_accession == f"PDF submission {job_id}")))
        assert len(acts) == 5
        act_ids = {a.id for a in acts}
        refs = list(session.scalars(select(ActivityReference).where(ActivityReference.activity_id.in_(act_ids))))
        assert len(refs) == 5
        bib_ids = {r.reference_id for r in refs}
        bibs = list(session.scalars(select(BibliographyEntry).where(BibliographyEntry.id.in_(bib_ids))))
        assert any(b.doi == "10.1021/mxn.paper.2026" and b.pmid == "41234567" for b in bibs)
        pep_bibs = list(session.scalars(select(PeptideBibliography).where(PeptideBibliography.reference_id.in_(bib_ids))))
        assert len({pb.peptide_id for pb in pep_bibs}) == 2

