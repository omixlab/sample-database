"""
Tests for sample.logo — sequence logo calculations, alignment parsing and SVG generation.
"""
from typing import Any
import pytest

from sample.logo import (
    amino_acid_class,
    amino_acid_hex,
    compute_logo_data,
    generate_logo_svg,
    make_ruler,
    parse_alignment_file,
    GLYPHS,
    H_MAX_PROTEIN,
)


class TestAminoAcidClassification:
    def test_hydrophobic_residues(self) -> None:
        for aa in "AVLIPWFM":
            assert amino_acid_class(aa) == "hydrophobic"

    def test_acidic_residues(self) -> None:
        assert amino_acid_class("D") == "acidic"
        assert amino_acid_class("E") == "acidic"

    def test_basic_residues(self) -> None:
        for aa in "KRH":
            assert amino_acid_class(aa) == "basic"

    def test_polar_residues(self) -> None:
        for aa in "GSTYCNQ":
            assert amino_acid_class(aa) == "polar"

    def test_other_and_ambiguous(self) -> None:
        assert amino_acid_class("X") == "other"
        assert amino_acid_class("Z") == "other"


class TestMakeRuler:
    def test_empty_ruler(self) -> None:
        assert make_ruler(0) == ""

    def test_short_ruler(self) -> None:
        ruler = make_ruler(10)
        assert len(ruler) == 10
        assert ruler[0] == "1"
        assert ruler[4] == "5"
        assert ruler[9] == "1"  # '10' starts at index 9 (pos 10)

    def test_length_matches_aln_length(self) -> None:
        for L in (5, 21, 50, 97):
            assert len(make_ruler(L)) == L


class TestAlignmentParsing:
    def test_parse_simple_alignment(self, tmp_path: Any) -> None:
        aln_file = tmp_path / "test.aln"
        aln_file.write_text(
            ">SAMPLE001\n"
            "ACDEF\n"
            ">SAMPLE002\n"
            "AC--F\n"
        )
        records = parse_alignment_file(str(aln_file))
        assert len(records) == 2
        assert records[0] == ("SAMPLE001", "ACDEF")
        assert records[1] == ("SAMPLE002", "AC--F")

    def test_missing_file_returns_empty(self) -> None:
        assert parse_alignment_file("/nonexistent/file.aln") == []


class TestComputeLogoData:
    def test_empty_records(self) -> None:
        data = compute_logo_data([])
        assert data["num_sequences"] == 0
        assert data["aln_length"] == 0
        assert data["columns"] == []

    def test_perfectly_conserved_column(self) -> None:
        # 100 sequences all with 'A' at position 0
        records = [(f"ID_{i}", "A") for i in range(100)]
        data = compute_logo_data(records)
        assert data["aln_length"] == 1
        col = data["columns"][0]
        assert col["pos"] == 1
        # Shannon entropy is 0, so R is close to H_MAX_PROTEIN (minus small sample correction)
        assert col["total_bits"] > 4.0
        assert len(col["letters"]) == 1
        assert col["letters"][0]["letter"] == "A"
        assert col["letters"][0]["freq"] == 1.0

    def test_variable_column(self) -> None:
        # 50 A and 50 L
        records = [(f"A_{i}", "A") for i in range(50)] + [(f"L_{i}", "L") for i in range(50)]
        data = compute_logo_data(records)
        col = data["columns"][0]
        # Equal frequency of 2 amino acids => H = 1.0 bit
        # Total conservation R = H_max - 1.0 - e_n ≈ 4.32 - 1.0 ≈ 3.32 bits
        assert 3.0 < col["total_bits"] < 3.4
        assert len(col["letters"]) == 2

    def test_all_gaps_column(self) -> None:
        records = [(f"ID_{i}", "-") for i in range(10)]
        data = compute_logo_data(records)
        col = data["columns"][0]
        assert col["total_bits"] == 0.0
        assert col["letters"] == []
        assert col["non_gap_count"] == 0


class TestSvgGeneration:
    def test_svg_contains_defs_and_columns(self) -> None:
        records = [
            ("SEQ1", "ACDEFGHIKLMNPQRSTVWY"),
            ("SEQ2", "ACDEFGHIKLMNPQRSTVWY"),
        ]
        data = compute_logo_data(records)
        svg = generate_logo_svg(data)
        assert svg.startswith("<svg")
        assert svg.endswith("</svg>")
        assert "<defs>" in svg
        assert 'id="logo-A"' in svg
        assert 'class="sequence-logo-svg"' in svg
        assert 'class="logo-column"' in svg

    def test_svg_empty_data(self) -> None:
        data = compute_logo_data([])
        svg = generate_logo_svg(data)
        assert "<svg" in svg
        assert "No alignment data available" in svg
