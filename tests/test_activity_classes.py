"""
Tests for the four-class potency target.

The classes are the standard AMP activity bands -- highly active <=10 uM, active to 25 uM,
moderate 25-100 uM, inactive above 100 uM. The point of using them is the moderate band: under a
binary bar it is either discarded or asserted to be inactive, and it is the largest band in this
corpus. A class label keeps it as itself.

Two things here are easy to get wrong and are pinned hard: the encoding must be ordinal (a larger
label is always more potent, so the target can be read as a ranking), and a censored bound must be
used when it is conclusive and dropped when it is not.
"""
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from sample import ml_models as M


class _Row:
    def __init__(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


class TestClassBoundaries:
    @pytest.mark.parametrize("um,name", [
        (0.01, "highly_active"), (5.0, "highly_active"), (10.0, "highly_active"),
        (10.01, "active"), (25.0, "active"),
        (25.01, "moderate"), (100.0, "moderate"),
        (100.01, "inactive"), (512.0, "inactive"),
    ])
    def test_the_bands_match_the_literature_table(self, um: float, name: str) -> None:
        assert M.activity_class_name(M.activity_class_for(um)) == name

    def test_bounds_are_inclusive_at_the_potent_end(self) -> None:
        """The literature states them as "<= 10 uM", so 10.0 is highly active."""
        assert M.activity_class_for(10.0) > M.activity_class_for(10.01)

    def test_the_encoding_is_ordinal(self) -> None:
        """A larger label must always mean more potent, so the target can be read as a ranking."""
        concentrations = [1000.0, 200.0, 100.0, 50.0, 25.0, 15.0, 10.0, 1.0]
        labels = [M.activity_class_for(c) for c in concentrations]
        assert labels == sorted(labels), f"not monotone in potency: {labels}"

    def test_there_are_four_classes(self) -> None:
        assert len(M.ACTIVITY_CLASSES) == 4
        assert [n for n, _ in M.ACTIVITY_CLASSES] == [
            "inactive", "moderate", "active", "highly_active"]


class TestCensoredContributions:
    def test_a_point_estimate_contributes_its_class(self) -> None:
        row = _Row(value_operator="", value_raw="8")
        assert M._activity_class_contribution(row, 8.0) == M.activity_class_for(8.0)

    def test_a_point_estimate_above_the_analysis_window_contributes_nothing(self) -> None:
        """Above the window the number records where the assay stopped, not the peptide."""
        row = _Row(value_operator="", value_raw="900")
        assert M._activity_class_contribution(row, 900.0) is None

    @pytest.mark.parametrize("bound", [100.0, 128.0, 512.0])
    def test_a_greater_than_bound_above_the_inactive_bar_is_conclusive(self, bound: float) -> None:
        """">512 uM" is inactive whatever the true value is -- and these are most of the bounds."""
        row = _Row(value_operator=">", value_raw=f">{bound:g}")
        assert M._activity_class_contribution(row, bound) == 0

    @pytest.mark.parametrize("bound", [32.0, 50.0, 64.0, 99.0])
    def test_a_greater_than_bound_inside_the_bands_is_ambiguous(self, bound: float) -> None:
        """">64" could be moderate (64-100) or inactive (>100). It establishes nothing."""
        row = _Row(value_operator=">", value_raw=f">{bound:g}")
        assert M._activity_class_contribution(row, bound) is None

    @pytest.mark.parametrize("bound", [0.78, 5.0, 10.0])
    def test_a_less_than_bound_below_the_potent_bar_is_conclusive(self, bound: float) -> None:
        row = _Row(value_operator="<", value_raw=f"<{bound:g}")
        assert M._activity_class_contribution(row, bound) == 3

    @pytest.mark.parametrize("bound", [25.0, 50.0, 200.0])
    def test_a_less_than_bound_spanning_bands_is_ambiguous(self, bound: float) -> None:
        row = _Row(value_operator="<", value_raw=f"<{bound:g}")
        assert M._activity_class_contribution(row, bound) is None

    def test_the_operator_is_read_from_value_raw_when_the_column_is_empty(self) -> None:
        """The 34,598 DBAASP records that lost value_operator must still be usable."""
        row = _Row(value_operator="", value_raw=">512")
        assert M._activity_class_contribution(row, 512.0) == 0


@pytest.fixture
def labels(tmp_path: Any):
    def build(rows: List[Dict[str, Any]], mw: float = 1000.0) -> Dict[str, Any]:
        df = pd.DataFrame(rows)
        path = tmp_path / "activities.csv"
        df.to_csv(path, index=False)
        return M._label_lookup(str(path), mw_by_sequence={str(s).upper(): mw
                                                          for s in df["sequence"]})
    return build


def _row(value: float, raw: str = "", operator: str = "", unit: str = "uM") -> Dict[str, Any]:
    return {"sequence": "GIGKFLHSAKKFGKAFVGEIMNS", "activity_type": "MIC",
            "value_lower": value, "activity_unit": unit, "value_raw": raw or str(value),
            "value_operator": operator, "target_organism": "Escherichia coli",
            "target_cell_line": None}


class TestLabelReduction:
    def test_a_single_measurement_becomes_its_class(self, labels: Any) -> None:
        out = labels([_row(8.0)])
        pairs = out["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs.values())[0] == 3

    def test_repeats_reduce_to_their_median_class(self, labels: Any) -> None:
        # highly_active(3), active(2), moderate(1) -> median 2
        out = labels([_row(5.0), _row(20.0), _row(50.0)])
        pairs = out["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs.values())[0] == 2

    def test_a_tie_rounds_down_to_the_less_potent_band(self, labels: Any) -> None:
        """Conservatism: an evenly split peptide is not promoted."""
        out = labels([_row(5.0), _row(50.0)])     # classes 3 and 1 -> median 2.0
        pairs = out["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs.values())[0] == 2
        out2 = labels([_row(5.0), _row(20.0)])    # classes 3 and 2 -> median 2.5 -> floor 2
        pairs2 = out2["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs2.values())[0] == 2

    def test_a_conclusive_bound_contributes_to_the_reduction(self, labels: Any) -> None:
        out = labels([_row(512.0, raw=">512")])
        pairs = out["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs.values())[0] == 0, "an inactive bound must produce the inactive class"

    def test_an_ambiguous_bound_contributes_nothing(self, labels: Any) -> None:
        out = labels([_row(64.0, raw=">64")])
        assert not out["activity_class_organism_assay"]

    def test_the_class_is_applied_after_unit_conversion(self, labels: Any) -> None:
        """100 ug/mL of a 10 kDa peptide is 10 uM -- highly active, not moderate."""
        out = labels([_row(100.0, unit="ug/mL")], mw=10000.0)
        pairs = out["activity_class_organism_assay"]["GIGKFLHSAKKFGKAFVGEIMNS"]
        assert list(pairs.values())[0] == 3


class TestTaskGate:
    def test_minimum_per_class_is_enforced(self) -> None:
        assert M.MIN_PER_ACTIVITY_CLASS >= 2, "a class needs enough members to train AND validate"
