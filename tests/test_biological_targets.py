"""
Tests for the Biological Targets pages: the target listing, one target's activity cohort, its
rankings and exports, and the structure-activity report computed over it.

The fixture database carries sixteen peptides whose length rises with their potency, so the SAR
report has a relationship it must find (length, and the descriptors that track length) and the
report's own arithmetic can be checked against a known answer rather than only for plausibility.
"""
import sqlite3
from typing import Any

import pytest

from sample import db


@pytest.fixture
def targets_db(tmp_path: Any) -> str:
    """
    A release database with one organism, one cell line, a named strain and a decoy.

    :param tmp_path: pytest temporary directory.
    :returns: Path to the database.
    """
    path = str(tmp_path / "targets.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE peptides (entry_id TEXT PRIMARY KEY, sequence TEXT NOT NULL, SMILES TEXT,
            source TEXT, is_decoy INTEGER DEFAULT 0, LITERATURE TEXT, PATENT TEXT,
            Reference TEXT, Biological_Activity TEXT);
        CREATE TABLE descriptors (entry_id TEXT PRIMARY KEY, molecular_weight REAL, logp REAL,
            hydrogen_bond_donors INTEGER, hydrogen_bond_acceptors INTEGER, charge REAL,
            sequence_length INTEGER, is_anomaly INTEGER, anomaly_score REAL);
        CREATE TABLE activities (id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id TEXT,
            activity_group TEXT, value REAL, unit TEXT, value_mM REAL, value_ug_ml REAL,
            potency REAL, target_organism TEXT, target_taxid INTEGER, activity_type TEXT,
            mechanism_of_action TEXT, source_accession TEXT, source_reference_index TEXT);
        CREATE TABLE papers (id INTEGER PRIMARY KEY AUTOINCREMENT, source_type TEXT,
            source_id TEXT, UNIQUE(source_type, source_id));
        CREATE TABLE peptide_references (peptide_id TEXT, paper_id INTEGER,
            UNIQUE(peptide_id, paper_id));
    """)

    # Sixteen real peptides against one organism. Length rises from 8 to 23 residues and potency
    # rises with it, so length must come out positively correlated.
    for i in range(16):
        entry_id = f"SAMPLE{i + 1:010d}"
        sequence = "KWKLFKKI" + "GAVLKVL"[:i % 7] + "A" * (i - i % 7)
        conn.execute("INSERT INTO peptides (entry_id, sequence, is_decoy) VALUES (?, ?, 0)",
                     (entry_id, sequence))
        conn.execute(
            "INSERT INTO descriptors (entry_id, molecular_weight, logp, hydrogen_bond_donors, "
            "hydrogen_bond_acceptors, charge, sequence_length) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (entry_id, 900.0 + 100.0 * i, -3.0 - 0.1 * i, 10 + i, 9 + i, 2.0 + 0.2 * i,
             len(sequence)))
        conn.execute(
            "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
            "target_organism, target_taxid, activity_type) "
            "VALUES (?, 'antibacterial', ?, 'uM', ?, ?, 'Escherichia coli', 562, 'MIC')",
            (entry_id, 64.0 - 4.0 * i, (64.0 - 4.0 * i) / 1000.0, 4.0 + 0.1 * i))

    # A second measurement on one peptide, to prove repeats collapse to a median.
    conn.execute(
        "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
        "target_organism, target_taxid, activity_type) "
        "VALUES ('SAMPLE0000000001', 'antibacterial', 32.0, 'uM', 0.032, 4.5, "
        "'Escherichia coli', 562, 'MIC')")
    # A named strain, which the strain-inclusive filter must pick up and the exact one must not.
    conn.execute(
        "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
        "target_organism, target_taxid, activity_type) "
        "VALUES ('SAMPLE0000000002', 'antibacterial', 8.0, 'uM', 0.008, 5.1, "
        "'Escherichia coli ATCC 25922', 562, 'MBC')")
    # A cell line, to prove targets are not assumed to be organisms.
    conn.execute(
        "INSERT INTO activities (entry_id, activity_group, value, unit, value_mM, potency, "
        "target_organism, target_taxid, activity_type) "
        "VALUES ('SAMPLE0000000003', 'anticancer', 12.0, 'uM', 0.012, 4.9, "
        "'Human cervical carcinoma HeLa', 9606, 'IC50')")
    # A decoy with an activity: it must never reach a page or a count.
    conn.execute("INSERT INTO peptides (entry_id, sequence, is_decoy) "
                 "VALUES ('SAMPLE_DECOY_00000001', 'MFGLGGAAPQISSQQKLQAAEAELDMV', 1)")
    conn.execute(
        "INSERT INTO activities (entry_id, activity_group, value, unit, potency, "
        "target_organism, target_taxid, activity_type) "
        "VALUES ('SAMPLE_DECOY_00000001', 'antibacterial', 1.0, 'uM', 9.9, "
        "'Escherichia coli', 562, 'MIC')")
    conn.commit()
    conn.close()
    return path


class TestListTargets:
    """:func:`sample.db.list_targets`."""

    def test_strains_are_folded_into_the_organism(self, targets_db: str) -> None:
        # "Escherichia coli ATCC 25922" is stored as its own target name. Listed separately it
        # competed with "Escherichia coli" for a place in the index, and on the real corpus the
        # strain outranked the species it belongs to.
        rows, total = db.list_targets(db_path=targets_db)
        by_name = {r["target"]: r for r in rows}
        assert "Escherichia coli ATCC 25922" not in by_name
        coli = by_name["Escherichia coli"]
        assert coli["n_names"] == 2                  # the species plus its ATCC strain
        assert coli["n_activities"] == 18            # 17 on the species name plus the strain's
        assert coli["n_peptides"] == 16              # de-duplicated: the strain's peptide is one
        assert coli["taxid"] == 562
        assert total == 2                            # E. coli and the HeLa line

    def test_the_folded_counts_match_the_page_the_row_opens(self, targets_db: str) -> None:
        # The index and the detail page must agree, or one of them is lying about the cohort.
        row = next(r for r in db.list_targets(db_path=targets_db)[0]
                   if r["target"] == "Escherichia coli")
        _, activities, peptides = db.target_activities(
            "Escherichia coli", include_strains=True, db_path=targets_db)
        assert (row["n_activities"], row["n_peptides"]) == (activities, peptides)

    def test_a_cell_line_is_not_folded_into_its_host_species(self, targets_db: str) -> None:
        # Every human line shares taxid 9606, so folding by taxon would collapse HeLa, MCF-7 and
        # A549 into one "Homo sapiens" row. Folding by name keeps them the targets a reader wants.
        rows, _ = db.list_targets(query_str="hela", db_path=targets_db)
        assert [r["target"] for r in rows] == ["Human cervical carcinoma HeLa"]

    def test_like_wildcards_in_the_query_are_literals(self, targets_db: str) -> None:
        assert db.list_targets(query_str="%", db_path=targets_db)[1] == 0
        assert db.list_targets(query_str="_", db_path=targets_db)[1] == 0

    def test_ordering(self, targets_db: str) -> None:
        by_name, _ = db.list_targets(sort="name", db_path=targets_db)
        assert [r["target"] for r in by_name] == sorted(r["target"] for r in by_name)
        by_activities, _ = db.list_targets(sort="activities", db_path=targets_db)
        assert by_activities[0]["target"] == "Escherichia coli"


class TestTargetActivities:
    """:func:`sample.db.target_activities` and :func:`sample.db.target_facets`."""

    def test_strains_are_included_by_default_and_excludable(self, targets_db: str) -> None:
        _, total_with, peptides_with = db.target_activities(
            "Escherichia coli", include_strains=True, db_path=targets_db)
        _, total_exact, _ = db.target_activities(
            "Escherichia coli", include_strains=False, db_path=targets_db)
        assert total_with == 18
        assert total_exact == 17
        assert peptides_with == 16

    def test_a_strain_suffix_must_be_a_whole_word(self, targets_db: str) -> None:
        assert db.target_activities("Escherichia col", db_path=targets_db)[1] == 0

    def test_filters_narrow_the_cohort(self, targets_db: str) -> None:
        assert db.target_activities("Escherichia coli", metric="MBC",
                                    db_path=targets_db)[1] == 1
        assert db.target_activities("Escherichia coli", metric="MIC",
                                    db_path=targets_db)[1] == 17
        assert db.target_activities("Escherichia coli", activity_group="anticancer",
                                    db_path=targets_db)[1] == 0

    def test_a_unit_filter_covers_every_spelling_of_that_unit(self, targets_db: str) -> None:
        # The release stores "uM", "µM" and "umol/L" for one unit because its sources do.
        counts = {u: db.target_activities("Escherichia coli", unit=u, db_path=targets_db)[1]
                  for u in ("uM", "µM", "umol/L", "um")}
        assert len(set(counts.values())) == 1, counts
        assert counts["uM"] == 18

    def test_decoys_never_appear(self, targets_db: str) -> None:
        rows, _, _ = db.target_activities("Escherichia coli", limit=None, db_path=targets_db)
        assert not [r for r in rows if "DECOY" in r["entry_id"]]

    def test_ranking_by_each_sortable_column(self, targets_db: str) -> None:
        for key in db.TARGET_ACTIVITY_SORTS:
            desc, _, _ = db.target_activities("Escherichia coli", sort=key, descending=True,
                                              limit=None, db_path=targets_db)
            asc, _, _ = db.target_activities("Escherichia coli", sort=key, descending=False,
                                             limit=None, db_path=targets_db)
            assert len(desc) == len(asc) == 18, key
            assert desc[0]["entry_id"] != asc[0]["entry_id"] or len(set(
                r.get(key) for r in desc)) == 1, key

    def test_rows_without_a_sort_value_rank_last_either_way(self, targets_db: str) -> None:
        conn = sqlite3.connect(targets_db)
        conn.execute(
            "INSERT INTO activities (entry_id, activity_group, value, unit, potency, "
            "target_organism, activity_type) VALUES ('SAMPLE0000000004', 'antibacterial', "
            "50.0, '%', NULL, 'Escherichia coli', 'Hemolysis')")
        conn.commit()
        conn.close()
        for descending in (True, False):
            rows, _, _ = db.target_activities("Escherichia coli", sort="potency",
                                              descending=descending, limit=None,
                                              db_path=targets_db)
            assert rows[-1]["potency"] is None, descending

    def test_facets_count_what_the_filters_offer(self, targets_db: str) -> None:
        facets = db.target_facets("Escherichia coli", db_path=targets_db)
        assert dict(facets["activity_groups"]) == {"antibacterial": 18}
        assert dict(facets["metrics"]) == {"MIC": 17, "MBC": 1}
        assert dict(facets["units"]) == {"uM": 18}

    def test_the_unit_facet_follows_the_metric_selection(self, targets_db: str) -> None:
        # Offering a unit that yields nothing under the current metric is worse than not
        # offering it, so the unit facet is counted under that selection.
        assert dict(db.target_facets("Escherichia coli", metric="MBC",
                                     db_path=targets_db)["units"]) == {"uM": 1}

    def test_micromolar_is_derived_from_the_molar_column(self, targets_db: str) -> None:
        rows, _, _ = db.target_activities("Escherichia coli", metric="MBC", db_path=targets_db)
        assert rows[0]["value_uM"] == pytest.approx(8.0)


class TestSarReport:
    """:func:`sample.sar.sar_report`."""

    def test_both_a_metric_and_a_unit_are_required(self, targets_db: str) -> None:
        from sample import sar

        for kwargs in ({}, {"metric": "MIC"}, {"unit": "uM"}):
            report = sar.sar_report("Escherichia coli", db_path=targets_db, **kwargs)
            assert report["ready"] is False, kwargs
            assert report["rows"] == [], kwargs
            assert any("Select" in c for c in report["caveats"]), kwargs
        ready = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        assert ready["ready"] is True

    def test_a_planted_relationship_is_found(self, targets_db: str) -> None:
        from sample import sar

        report = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        assert report["n_peptides"] == 16
        by_key = {r["key"]: r for r in report["rows"]}
        # Length and activity were built to rise together, so this must be strongly positive.
        assert by_key["sequence_length"]["rho"] > 0.9
        assert by_key["sequence_length"]["significant"]
        quartiles = by_key["sequence_length"]["by_quartile"]
        assert quartiles == sorted(quartiles)

    def test_activity_is_built_from_the_reported_value_not_the_molar_conversion(
            self, targets_db: str) -> None:
        from sample import sar

        # The release's potency column divides a mass concentration by molecular weight, so on
        # ug/mL measurements it manufactures the molecular-weight correlation the report is
        # meant to test for. Ranking within one reported unit must not depend on that column at
        # all -- proved here by destroying it and getting the same answer.
        before = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        conn = sqlite3.connect(targets_db)
        conn.execute("UPDATE activities SET potency = NULL, value_mM = NULL")
        conn.commit()
        conn.close()
        sar.clear_cache()
        after = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        assert after["ready"] is True
        assert after["n_peptides"] == before["n_peptides"]
        assert ([(r["key"], r["rho"]) for r in after["rows"]]
                == [(r["key"], r["rho"]) for r in before["rows"]])

    def test_a_concentration_ranks_so_that_lower_is_more_active(self, targets_db: str) -> None:
        from sample import sar

        frame, context = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                           db_path=targets_db)
        assert context["unit_is_concentration"] is True
        strongest = frame.loc[frame["activity"].idxmax()]
        weakest = frame.loc[frame["activity"].idxmin()]
        assert strongest["value"] < weakest["value"]

    def test_a_response_unit_ranks_the_other_way(self, targets_db: str) -> None:
        from sample import sar

        # Percent inhibition rises with activity, where a concentration falls. Getting this
        # backwards would invert the sign of every correlation on such an assay.
        conn = sqlite3.connect(targets_db)
        for i, pct in enumerate((10.0, 90.0)):
            conn.execute(
                "INSERT INTO activities (entry_id, activity_group, value, unit, "
                "target_organism, activity_type) VALUES (?, 'antibacterial', ?, '%', "
                "'Escherichia coli', 'Growth Inhibition')",
                (f"SAMPLE{i + 1:010d}", pct))
        conn.commit()
        conn.close()
        sar.clear_cache()
        frame, context = sar.peptide_table("Escherichia coli", metric="Growth Inhibition",
                                           unit="%", db_path=targets_db)
        assert context["unit_is_concentration"] is False
        assert frame.loc[frame["activity"].idxmax()]["value"] == pytest.approx(90.0)

    def test_repeat_measurements_collapse_to_one_row_per_peptide(self, targets_db: str) -> None:
        from sample import sar

        frame, context = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                           db_path=targets_db)
        assert len(frame) == 16                       # not 17, though 17 measurements exist
        assert context["n_activities"] == 17
        first = frame[frame["entry_id"] == "SAMPLE0000000001"].iloc[0]
        assert first["n_measurements"] == 2
        # Repeats are averaged on the activity scale, so a concentration averages geometrically:
        # sqrt(64 * 32) = 45.25, not the arithmetic 48. Averaging the concentrations themselves
        # would let one weak repeat set the value, and on this corpus repeats of a sequence
        # disagree by a median of 3x and by as much as 678,441x.
        assert first["value"] == pytest.approx((64.0 * 32.0) ** 0.5)

    def test_a_cohort_too_small_reports_why_instead_of_a_coefficient(self,
                                                                    targets_db: str) -> None:
        from sample import sar

        report = sar.sar_report("Human cervical carcinoma HeLa", metric="IC50", unit="uM",
                                db_path=targets_db)
        assert report["rows"] == []
        assert any("1 peptide carries" in c for c in report["caveats"])

    def test_q_values_are_adjusted_upward_from_their_p_values(self, targets_db: str) -> None:
        from sample import sar

        report = sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        assert report["rows"]
        for row in report["rows"]:
            assert row["q_value"] >= row["p_value"] - 1e-12, row["key"]
            assert 0.0 <= row["q_value"] <= 1.0

    def test_every_filter_is_part_of_the_cache_key(self, targets_db: str) -> None:
        from sample import sar

        # A report cached on less than the full filter set would answer a changed selection
        # with the previous one's numbers. Asserted on the cache itself rather than on differing
        # counts, because two filter settings can legitimately select the same cohort.
        sar.clear_cache()
        selections = [
            {"metric": "MIC", "unit": "uM"},
            {"metric": "MBC", "unit": "uM"},
            {"metric": "MIC", "unit": "%"},
            {"metric": "MIC", "unit": "uM", "include_strains": False},
            {"metric": "MIC", "unit": "uM", "activity_group": "antibacterial"},
        ]
        for i, kwargs in enumerate(selections, start=1):
            sar.sar_report("Escherichia coli", db_path=targets_db, **kwargs)
            assert sar._sar_report.cache_info().misses == i, kwargs
        # Re-asking an earlier selection is served from its own slot, not recomputed.
        sar.sar_report("Escherichia coli", metric="MIC", unit="uM", db_path=targets_db)
        assert sar._sar_report.cache_info().misses == len(selections)
        assert sar._sar_report.cache_info().hits >= 1


class TestDescriptorSeries:
    """:func:`sample.sar.descriptor_series`, which backs the correlation plots."""

    def test_it_returns_the_points_and_the_statistics_together(self, targets_db: str) -> None:
        from sample import sar

        series = sar.descriptor_series("Escherichia coli", "sequence_length", metric="MIC",
                                       unit="uM", db_path=targets_db)
        assert series is not None
        assert len(series["x"]) == len(series["y"]) == len(series["entry_ids"]) == 16
        assert series["rho"] > 0.9
        assert len(series["quartiles"]) == len(series["by_quartile"]) == 4
        assert series["unit"] == "uM"

    def test_an_unknown_descriptor_is_none_rather_than_an_error(self, targets_db: str) -> None:
        from sample import sar

        assert sar.descriptor_series("Escherichia coli", "not_a_descriptor", metric="MIC",
                                     unit="uM", db_path=targets_db) is None

    def test_no_series_without_the_required_filters(self, targets_db: str) -> None:
        from sample import sar

        assert sar.descriptor_series("Escherichia coli", "sequence_length",
                                     db_path=targets_db) is None


class TestSarPlotRendering:
    """The figure the report's descriptor rows expand into."""

    def test_each_offered_format_renders_with_its_own_signature(self, targets_db: str) -> None:
        from sample import sar
        from sample.api.pages import SAR_PLOT_FORMATS, _render_sar_plot

        series = sar.descriptor_series("Escherichia coli", "sequence_length", metric="MIC",
                                       unit="uM", db_path=targets_db)
        signatures = {"png": b"\x89PNG", "svg": b"<?xml", "pdf": b"%PDF"}
        for fmt in SAR_PLOT_FORMATS:
            data = _render_sar_plot(series, fmt)
            assert len(data) > 1000, fmt
            if fmt in signatures:
                assert data.startswith(signatures[fmt]), fmt
            if fmt == "tiff":
                assert data[:2] in (b"II", b"MM"), fmt

    def test_rendering_does_not_import_pyplot(self, targets_db: str) -> None:
        import sys

        from sample import sar
        from sample.api.pages import _render_sar_plot

        # pyplot keeps a global figure registry that is not safe to share between request
        # threads and would leak a figure per view, which is why this path builds a Figure and
        # an Agg canvas directly.
        sys.modules.pop("matplotlib.pyplot", None)
        series = sar.descriptor_series("Escherichia coli", "sequence_length", metric="MIC",
                                       unit="uM", db_path=targets_db)
        _render_sar_plot(series, "png")
        assert "matplotlib.pyplot" not in sys.modules


class TestActivityStandardisation:
    """Z-scores, which say how unusual a peptide is within its own target's cohort."""

    def test_the_cohort_is_standardised(self, targets_db: str) -> None:
        from sample import sar

        frame, context = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                           db_path=targets_db)
        z = frame["activity_z"].astype(float)
        assert z.mean() == pytest.approx(0.0, abs=1e-9)
        assert z.std(ddof=0) == pytest.approx(1.0, abs=1e-9)
        # The spread the z-scores came from is reported, so a reader can get back to raw values.
        assert context["activity_sd"] > 0
        assert context["activity_mean"] == pytest.approx(frame["activity"].mean(), abs=1e-3)

    def test_a_cohort_with_no_spread_does_not_divide_by_zero(self, tmp_path: Any,
                                                             targets_db: str) -> None:
        from sample import sar

        conn = sqlite3.connect(targets_db)
        conn.execute("UPDATE activities SET value = 10.0 WHERE activity_type = 'MIC'")
        conn.commit()
        conn.close()
        sar.clear_cache()
        frame, _ = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                     db_path=targets_db)
        assert (frame["activity_z"] == 0).all()

    def test_the_plot_series_carries_the_trend_and_the_z_scores(self, targets_db: str) -> None:
        from sample import sar

        series = sar.descriptor_series("Escherichia coli", "sequence_length", metric="MIC",
                                       unit="uM", db_path=targets_db)
        assert series["slope"] is not None and series["intercept"] is not None
        assert len(series["z"]) == len(series["x"])
        # Residuals are what the trend line leaves, so they sum to about nothing by construction.
        assert sum(series["residuals"]) == pytest.approx(0.0, abs=1e-6)


class TestGroupingIsTheUsersChoice:
    """How repeats collapse into one row per peptide is selectable, not assumed."""

    @pytest.fixture
    def duplicated_db(self, targets_db: str) -> str:
        """
        :returns: The fixture database with one sequence registered under a second entry id,
            which is the only situation where the two groupings differ.
        """
        conn = sqlite3.connect(targets_db)
        sequence = conn.execute(
            "SELECT sequence FROM peptides WHERE entry_id = 'SAMPLE0000000001'").fetchone()[0]
        conn.execute("INSERT INTO peptides (entry_id, sequence, LITERATURE) "
                     "VALUES ('SAMPLE0000000099', ?, 'pubmed:doc-z.json')", (sequence,))
        conn.execute(
            "INSERT INTO activities (entry_id, activity_group, activity_type, value, unit, "
            "value_mM, potency, target_organism) VALUES ('SAMPLE0000000099', 'antibacterial', "
            "'MIC', 4.0, 'uM', 0.004, 5.4, 'Escherichia coli')")
        conn.commit()
        conn.close()
        return targets_db

    def test_the_two_groupings_agree_when_no_sequence_is_duplicated(self,
                                                                   targets_db: str) -> None:
        from sample import sar

        by_sequence = sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                                     group_by=sar.GROUP_BY_SEQUENCE, db_path=targets_db)
        by_entry = sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                                  group_by=sar.GROUP_BY_ENTRY, db_path=targets_db)
        assert by_sequence["n_peptides"] == by_entry["n_peptides"]
        assert by_sequence["n_merged"] == 0

    def test_grouping_by_sequence_merges_a_duplicated_peptide(self,
                                                              duplicated_db: str) -> None:
        from sample import sar

        sar.clear_cache()
        by_entry = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                     group_by=sar.GROUP_BY_ENTRY, db_path=duplicated_db)[1]
        by_sequence = sar.peptide_table("Escherichia coli", metric="MIC", unit="uM",
                                        group_by=sar.GROUP_BY_SEQUENCE,
                                        db_path=duplicated_db)[1]
        # The same molecule under two identifiers is one point in a correlation over peptides.
        assert by_entry["n_peptides"] == by_sequence["n_peptides"] + 1
        assert by_sequence["n_merged"] == 1
        assert by_entry["n_merged"] == 0

    def test_the_grouping_is_part_of_the_cache_key(self, targets_db: str) -> None:
        from sample import sar

        sar.clear_cache()
        sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                       group_by=sar.GROUP_BY_SEQUENCE, db_path=targets_db)
        assert sar._sar_report.cache_info().misses == 1
        sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                       group_by=sar.GROUP_BY_ENTRY, db_path=targets_db)
        assert sar._sar_report.cache_info().misses == 2

    def test_an_unrecognised_grouping_falls_back_to_the_record(self, targets_db: str) -> None:
        from sample import sar

        # Reaches the function from a query string, so it must not raise.
        report = sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                                group_by="nonsense", db_path=targets_db)
        assert report["ready"] is True

    def test_the_report_says_which_grouping_produced_it(self, targets_db: str) -> None:
        from sample import sar

        report = sar.sar_report("Escherichia coli", metric="MIC", unit="uM",
                                group_by=sar.GROUP_BY_ENTRY, db_path=targets_db)
        assert report["group_by"] == sar.GROUP_BY_ENTRY
        assert "record" in report["group_by_label"].lower()
