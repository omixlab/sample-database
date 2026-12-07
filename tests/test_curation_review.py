"""
Tests for human curation: the staging store, the event log's undo semantics, the commit that
writes corrections into the release, and the attribution the public site reads back.

The fixture builds a release database with one extracted peptide (reviewable) and one imported
peptide (not), because the scope rule -- only what sAMPle extracted is reviewed -- is the thing
most likely to be broken by a later change.
"""
import os
import sqlite3
from typing import Any, Tuple

import pytest

from sample import curation_review as curation


@pytest.fixture
def databases(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Tuple[str, str]:
    """
    :returns: ``(release_path, staging_path)`` for a miniature release.
    """
    release = str(tmp_path / "release.db")
    staging = str(tmp_path / "curation.db")
    conn = sqlite3.connect(release)
    conn.executescript("""
        CREATE TABLE peptides (entry_id TEXT PRIMARY KEY, sequence TEXT NOT NULL,
            source_organism TEXT, is_decoy INTEGER DEFAULT 0, LITERATURE TEXT, PATENT TEXT,
            source TEXT);
        CREATE TABLE activities (id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id TEXT,
            activity_group TEXT, activity_type TEXT, value REAL, unit TEXT,
            target_organism TEXT, target_taxid INTEGER, source_accession TEXT);
        CREATE TABLE peptide_names (entry_id TEXT, name TEXT);
    """)
    conn.execute("INSERT INTO peptides (entry_id, sequence, source_organism, LITERATURE) "
                 "VALUES ('SAMPLE0000000001', 'GIGKFLHSAKKFGKAFVGEIMNS', 'Xenopus laevis', "
                 "'pubmed:doc-a.json | scopus:doc-b.json')")
    # Imported from a precursor database: carries that database's curation, not ours.
    conn.execute("INSERT INTO peptides (entry_id, sequence, source) "
                 "VALUES ('SAMPLE0000000002', 'ILPWKWPWWPWRR', 'DRAMP')")
    conn.execute("INSERT INTO peptides (entry_id, sequence, is_decoy, LITERATURE) "
                 "VALUES ('SAMPLE_DECOY_1', 'MFGLGGAAPQ', 1, 'pubmed:doc-c.json')")
    conn.execute("INSERT INTO peptide_names (entry_id, name) "
                 "VALUES ('SAMPLE0000000001', 'Magainin-2')")
    conn.executemany(
        "INSERT INTO activities (entry_id, activity_group, activity_type, value, unit, "
        "target_organism) VALUES (?, ?, ?, ?, ?, ?)",
        [("SAMPLE0000000001", "antibacterial", "MIC", 16.0, "uM", "Escherichia coli"),
         ("SAMPLE0000000001", "antibacterial", "MIC", 32.0, "uM", "Bos taurus")])
    conn.commit()
    conn.close()
    monkeypatch.setenv("SAMPLE_CURATION_DB", staging)
    return release, staging


@pytest.fixture
def conn(databases: Tuple[str, str]) -> Any:
    """:returns: An open connection with the staging database attached."""
    release, staging = databases
    connection = curation.connect(release, staging)
    yield connection
    connection.close()


class TestScope:
    """Only what sAMPle extracted is reviewable."""

    def test_an_extracted_peptide_is_reviewable(self, conn: Any) -> None:
        assert curation.is_reviewable(conn, "SAMPLE0000000001")

    def test_an_imported_peptide_is_not(self, conn: Any) -> None:
        # It carries its source database's own curation, and this interface has no document to
        # show a reviewer for it.
        assert not curation.is_reviewable(conn, "SAMPLE0000000002")
        assert curation.record(conn, "SAMPLE0000000002") is None

    def test_a_decoy_is_not(self, conn: Any) -> None:
        assert not curation.is_reviewable(conn, "SAMPLE_DECOY_1")

    def test_editing_an_out_of_scope_record_is_refused(self, conn: Any) -> None:
        with pytest.raises(curation.CurationError, match="not reviewable"):
            curation.record_edit(conn, "SAMPLE0000000002", curation.KIND_PEPTIDE,
                                 "SAMPLE0000000002", "sequence", "AAAA", "alice")

    def test_the_queue_covers_only_extracted_records(self, conn: Any) -> None:
        rows, total = curation.queue(conn, status="all")
        assert [r["entry_id"] for r in rows] == ["SAMPLE0000000001"]
        assert total == 1


class TestStaging:
    """Corrections are held outside the release database until they are committed."""

    def test_an_edit_does_not_touch_the_release(self, conn: Any,
                                               databases: Tuple[str, str]) -> None:
        release, _ = databases
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        assert curation.current_value(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                      "target_organism") == "Klebsiella pneumoniae"
        # A separate connection, with no staging database attached, sees the original.
        other = sqlite3.connect(release)
        try:
            assert other.execute(
                "SELECT target_organism FROM activities WHERE id = 1").fetchone()[0] \
                == "Escherichia coli"
            assert not other.execute(
                "SELECT name FROM sqlite_master WHERE name = 'curation_events'").fetchall()
        finally:
            other.close()

    def test_the_staging_file_is_written_where_asked(self, databases: Tuple[str, str]) -> None:
        release, staging = databases
        connection = curation.connect(release, staging)
        try:
            curation.record_note(connection, "SAMPLE0000000001", "alice", "a note")
        finally:
            connection.close()
        assert os.path.exists(staging)

    def test_commit_writes_the_corrections_across(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_PEPTIDE,
                             "SAMPLE0000000001", "source_organism", "Xenopus tropicalis", "bob")
        summary = curation.apply_to_database(conn)
        assert summary["applied"] == 2
        assert conn.execute(
            "SELECT target_organism FROM activities WHERE id = 1").fetchone()[0] \
            == "Klebsiella pneumoniae"
        assert conn.execute(
            "SELECT source_organism FROM peptides WHERE entry_id = 'SAMPLE0000000001'"
        ).fetchone()[0] == "Xenopus tropicalis"

    def test_a_numeric_field_lands_as_a_number(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "value", "8.5", "alice")
        curation.apply_to_database(conn)
        value = conn.execute("SELECT value FROM activities WHERE id = 1").fetchone()[0]
        assert isinstance(value, float) and value == pytest.approx(8.5)

    def test_an_unparseable_number_clears_rather_than_storing_text(self, conn: Any) -> None:
        # A string in a REAL column reads back as a silent type error in every consumer.
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "value", "about ten", "alice")
        curation.apply_to_database(conn)
        assert conn.execute("SELECT value FROM activities WHERE id = 1").fetchone()[0] is None

    def test_a_correction_survives_the_pipeline_rebuilding_its_table(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        curation.apply_to_database(conn)
        # Step 44 drops and repopulates activities from the CSVs; the review is in another file.
        conn.execute("UPDATE activities SET target_organism = 'Escherichia coli' WHERE id = 1")
        conn.commit()
        assert curation.apply_to_database(conn)["applied"] == 1
        assert conn.execute(
            "SELECT target_organism FROM activities WHERE id = 1").fetchone()[0] \
            == "Klebsiella pneumoniae"


class TestUndo:
    """The log is append-only, so history cannot be rewritten by editing."""

    def test_an_undo_restores_the_previous_value(self, conn: Any) -> None:
        first = curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                     "target_organism", "Klebsiella pneumoniae", "alice")
        curation.undo(conn, first, "bob")
        assert curation.current_value(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                      "target_organism") == "Escherichia coli"

    def test_undoing_an_undo_reinstates_the_change(self, conn: Any) -> None:
        first = curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                     "target_organism", "Klebsiella pneumoniae", "alice")
        reverted = curation.undo(conn, first, "bob")
        curation.undo(conn, reverted, "carol")
        assert curation.current_value(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                      "target_organism") == "Klebsiella pneumoniae"

    def test_an_undone_edit_is_not_committed(self, conn: Any) -> None:
        first = curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                     "target_organism", "Klebsiella pneumoniae", "alice")
        curation.undo(conn, first, "bob")
        curation.apply_to_database(conn)
        assert conn.execute(
            "SELECT target_organism FROM activities WHERE id = 1").fetchone()[0] \
            == "Escherichia coli"

    def test_an_event_cannot_be_undone_twice(self, conn: Any) -> None:
        first = curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                     "target_organism", "Klebsiella pneumoniae", "alice")
        curation.undo(conn, first, "bob")
        with pytest.raises(curation.CurationError, match="already been undone"):
            curation.undo(conn, first, "carol")

    def test_nothing_is_ever_deleted(self, conn: Any) -> None:
        first = curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                     "target_organism", "Klebsiella pneumoniae", "alice")
        curation.undo(conn, first, "bob")
        events = curation.history(conn, "SAMPLE0000000001")
        assert len(events) == 2
        assert [e["live"] for e in events] == [True, False]

    def test_re_saving_the_same_value_is_refused(self, conn: Any) -> None:
        with pytest.raises(curation.CurationError, match="already"):
            curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                 "target_organism", "Escherichia coli", "alice")


class TestFieldValidation:
    """A field name reaches raw SQL, so it is checked at write time and again at replay."""

    def test_an_unknown_field_is_refused(self, conn: Any) -> None:
        with pytest.raises(curation.CurationError, match="not editable"):
            curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                 "target_taxid; DROP TABLE peptides", "1", "alice")

    def test_a_peptide_field_is_not_editable_on_an_activity(self, conn: Any) -> None:
        with pytest.raises(curation.CurationError, match="not editable"):
            curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                                 "sequence", "AAAA", "alice")

    def test_an_unknown_target_kind_is_refused(self, conn: Any) -> None:
        with pytest.raises(curation.CurationError, match="not a curation target"):
            curation.record_edit(conn, "SAMPLE0000000001", "database", "1", "sequence",
                                 "AAAA", "alice")


class TestAttribution:
    """Who checked what, and how the public site reads it back."""

    def test_an_activity_is_verified_by_a_direct_review(self, conn: Any) -> None:
        curation.record_review(conn, "SAMPLE0000000001", "alice",
                               target_kind=curation.KIND_ACTIVITY, target_id="2")
        verified = curation.verified_activities(conn, "SAMPLE0000000001")
        assert verified["2"]["reviewers"] == ["alice"]
        assert "1" not in verified

    def test_correcting_a_field_also_verifies_the_activity(self, conn: Any) -> None:
        # A curator who changed a value had to read the source to do it.
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        verified = curation.verified_activities(conn, "SAMPLE0000000001")
        assert verified["1"]["reviewers"] == ["alice"]
        assert verified["1"]["n_edits"] == 1

    def test_several_reviewers_are_all_credited(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        curation.record_review(conn, "SAMPLE0000000001", "bob",
                               target_kind=curation.KIND_ACTIVITY, target_id="1")
        assert curation.verified_activities(
            conn, "SAMPLE0000000001")["1"]["reviewers"] == ["alice", "bob"]

    def test_publishing_puts_the_attribution_in_the_release(self, conn: Any,
                                                            databases: Tuple[str, str]) -> None:
        release, _ = databases
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        curation.record_note(conn, "SAMPLE0000000001", "bob", "Checked against Table 2.")
        curation.publish_reviews(conn)

        # Read with no staging database attached, the way a published copy is read.
        other = sqlite3.connect(release)
        try:
            published = curation.published_reviews(other, "SAMPLE0000000001")
        finally:
            other.close()
        assert published["1"]["reviewers"] == ["alice"]
        assert "Checked against Table 2." in published["SAMPLE0000000001"]["notes"][0]

    def test_publishing_drops_an_undone_review(self, conn: Any) -> None:
        event = curation.record_review(conn, "SAMPLE0000000001", "alice",
                                       target_kind=curation.KIND_ACTIVITY, target_id="2")
        curation.publish_reviews(conn)
        assert curation.published_reviews(conn, "SAMPLE0000000001").get("2")
        curation.undo(conn, event, "bob")
        curation.publish_reviews(conn)
        assert not curation.published_reviews(conn, "SAMPLE0000000001").get("2")

    def test_a_release_with_no_reviews_reads_as_empty(self,
                                                      databases: Tuple[str, str]) -> None:
        release, _ = databases
        other = sqlite3.connect(release)
        try:
            assert curation.published_reviews(other, "SAMPLE0000000001") == {}
        finally:
            other.close()


class TestRecordView:
    """What the review page is handed."""

    def test_it_shows_the_pipeline_value_beside_the_curated_one(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        activity = curation.record(conn, "SAMPLE0000000001")["activities"][0]
        field = next(f for f in activity["fields"] if f["field"] == "target_organism")
        assert field["pipeline_value"] == "Escherichia coli"
        assert field["curated_value"] == "Klebsiella pneumoniae"
        assert field["is_curated"]

    def test_provenance_is_parsed_into_documents(self, conn: Any) -> None:
        documents = curation.record(conn, "SAMPLE0000000001")["documents"]
        assert {(d["source"], d["doc_id"]) for d in documents} == {
            ("pubmed", "doc-a"), ("scopus", "doc-b")}

    def test_the_peptide_name_is_editable_through_its_own_table(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_PEPTIDE,
                             "SAMPLE0000000001", curation.PEPTIDE_NAME_FIELD,
                             "Magainin II", "alice")
        curation.apply_to_database(conn)
        names = [r[0] for r in conn.execute(
            "SELECT name FROM peptide_names WHERE entry_id = 'SAMPLE0000000001'")]
        assert names == ["Magainin II"]

    def test_pending_changes_shows_both_sides(self, conn: Any) -> None:
        curation.record_edit(conn, "SAMPLE0000000001", curation.KIND_ACTIVITY, "1",
                             "target_organism", "Klebsiella pneumoniae", "alice")
        pending = curation.pending_changes(conn)
        assert len(pending) == 1
        assert pending[0]["release_value"] == "Escherichia coli"
        assert pending[0]["staged_value"] == "Klebsiella pneumoniae"
        assert pending[0]["reviewer"] == "alice"


class TestProgress:
    """The queue's own counters."""

    def test_counts_move_as_records_are_reviewed(self, conn: Any) -> None:
        before = curation.stats(conn)
        assert before["reviewable"] == 1 and before["reviewed"] == 0
        curation.record_review(conn, "SAMPLE0000000001", "alice")
        after = curation.stats(conn)
        assert after["reviewed"] == 1 and after["remaining"] == 0 and after["reviews"] == 1

    def test_the_queue_filters_by_review_state(self, conn: Any) -> None:
        assert curation.queue(conn, status="pending")[1] == 1
        assert curation.queue(conn, status="reviewed")[1] == 0
        curation.record_review(conn, "SAMPLE0000000001", "alice")
        assert curation.queue(conn, status="pending")[1] == 0
        assert curation.queue(conn, status="reviewed")[1] == 1
        assert curation.queue(conn, status="edited")[1] == 0


class TestTheInterfaceIsPartOfThePlatform:
    """One application, one sign-in: curation is mounted under the admin area."""

    def test_the_routes_are_mounted_under_admin(self) -> None:
        from sample.api.app import app

        paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert "/admin/curation" in paths
        assert "/admin/curation/record/{entry_id}" in paths
        assert "/admin/curation/commit" in paths
        # The public site and the API are served by the same application.
        assert "/" in paths and "/api/v1/peptides" in paths

    def test_the_public_navigation_offers_a_way_in(self) -> None:
        source = open("sample/templates/base.html", encoding="utf-8").read()
        assert 'href="/admin"' in source

    def test_curation_has_no_sign_in_of_its_own(self) -> None:
        # Two sign-ins would mean two session cookies that could disagree about who you are.
        from sample.api import curation_app

        paths = {route.path for route in curation_app.router.routes
                 if hasattr(route, "path")}
        assert not [p for p in paths if p.endswith("/login") or p.endswith("/logout")]

    def test_every_curation_route_refuses_an_anonymous_caller(self) -> None:
        from fastapi.testclient import TestClient

        from sample.api.app import app

        client = TestClient(app, follow_redirects=False)
        for path in ("/admin/curation", "/admin/curation/record/SAMPLE0000000001",
                     "/admin/curation/commit"):
            response = client.get(path)
            assert response.status_code == 303, path
            assert response.headers["location"] == "/admin/login", path
        # The data endpoints answer with a status rather than a redirect, since a fetch() cannot
        # follow one usefully.
        for path in ("/admin/curation/commit/status", "/admin/curation/crop/x.png",
                     "/admin/curation/pdf/literature/pubmed/x"):
            assert client.get(path).status_code == 401, path


class TestEvidenceLookup:
    """Locating a claim in its source document."""

    def test_a_document_id_with_a_path_separator_is_refused(self) -> None:
        from sample import curation_evidence

        # Document ids reach the filesystem.
        assert curation_evidence.pdf_path("literature", "pubmed", "../../etc/passwd") is None
        assert curation_evidence.extraction_path("literature", "../pubmed", "doc") is None

    def test_an_absent_document_reports_why_rather_than_raising(self) -> None:
        from sample import curation_evidence

        found = curation_evidence.evidence_for("literature", "pubmed", "no-such-document",
                                               "GIGKFLHSAK")
        assert found["crop"] is None
        assert "not in this checkout" in found["reason"]

    def test_search_variants_fall_back_to_word_runs(self) -> None:
        from sample import curation_evidence

        # The extraction's sentence rarely matches the PDF byte for byte, so the search has to
        # degrade to fragments that survive spacing and unicode differences.
        variants = curation_evidence._search_variants("lower than MIC (64µg/mL)")
        assert variants[0] == "lower than MIC (64µg/mL)"
        assert any("μ" in v for v in variants)        # the other micro sign
        assert any(v == "lower than MIC" for v in variants)
