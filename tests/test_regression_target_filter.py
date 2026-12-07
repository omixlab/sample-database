"""
Tests for what enters a REGRESSION potency target.

Two filters, and both exist because of a specific way the training set was wrong:

* **Censoring.** ">512 ug/mL" means the peptide was inactive at the highest concentration tested.
  Stored as 512 it becomes a potency. Under a 100 uM cap the smaller bounds -- ">64", ">50",
  ">32" -- pass the cut and enter training as though they were potent measurements.
* **The cap.** A reported MIC far above any therapeutic range records where the assay stopped,
  not how potent the peptide is, so its magnitude reflects the plate layout.

Classification must keep both kinds of record: a peptide measured against a target and found weak
is exactly what a measured negative is. So the filters apply to a SEPARATE dict, and these tests
pin that separation.
"""
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from sample import ml_models as M


class _Row:
    """Stands in for an itertuples record."""

    def __init__(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


class TestIsCensored:
    @pytest.mark.parametrize("operator", [">", ">=", "<", "<="])
    def test_bounds_are_censored(self, operator: str) -> None:
        assert M._is_censored(_Row(value_operator=operator, value_raw="100")) is True

    @pytest.mark.parametrize("operator", ["", "=", "~", None])
    def test_point_estimates_are_not(self, operator: Any) -> None:
        assert M._is_censored(_Row(value_operator=operator, value_raw="100")) is False

    def test_falls_back_to_value_raw_when_the_operator_column_is_empty(self) -> None:
        """34,598 DBAASP records in v1.0.0 lost value_operator but kept it in value_raw."""
        assert M._is_censored(_Row(value_operator="", value_raw=">512")) is True
        assert M._is_censored(_Row(value_operator=None, value_raw="<0.78")) is True

    def test_absent_columns_do_not_crash(self) -> None:
        assert M._is_censored(_Row()) is False


@pytest.fixture
def labels(tmp_path: Any):
    """Writes rows to an activities.csv and returns the parsed label sets."""
    def build(rows: List[Dict[str, Any]], mw: float = 1000.0) -> Dict[str, Any]:
        df = pd.DataFrame(rows)
        path = tmp_path / "activities.csv"
        df.to_csv(path, index=False)
        seqs = {str(s).upper(): mw for s in df["sequence"]}
        return M._label_lookup(str(path), mw_by_sequence=seqs)
    return build


def _row(value: float, unit: str = "uM", raw: str = "", operator: str = "",
         seq: str = "GIGKFLHSAKKFGKAFVGEIMNS") -> Dict[str, Any]:
    return {"sequence": seq, "activity_type": "MIC", "value_lower": value,
            "activity_unit": unit, "value_raw": raw or str(value),
            "value_operator": operator, "target_organism": "Escherichia coli",
            "target_cell_line": None}


class TestRegressionDictIsFiltered:
    def test_a_potent_uncensored_measurement_is_kept(self, labels: Any) -> None:
        out = labels([_row(8.0)])
        assert out["reg_potency_organism_assay"], "8 uM must enter the regression target"

    def test_a_value_above_the_cap_is_excluded(self, labels: Any) -> None:
        out = labels([_row(600.0)])
        assert out["potency_organism_assay"], "the raw potency dict still records it"
        assert not out["reg_potency_organism_assay"], "600 uM must not be a regression target"

    def test_a_value_exactly_at_the_cap_is_kept(self, labels: Any) -> None:
        out = labels([_row(M.ANALYSIS_MAX_UM)])
        assert out["reg_potency_organism_assay"], "the bound is inclusive"

    def test_a_censored_bound_below_the_cap_is_excluded(self, labels: Any) -> None:
        """The dangerous case: >64 passes a numeric <=100 filter but means INACTIVE."""
        out = labels([_row(64.0, raw=">64")])
        assert out["potency_organism_assay"]
        assert not out["reg_potency_organism_assay"]

    def test_the_cap_is_applied_in_micromolar_after_unit_conversion(self, labels: Any) -> None:
        """100 ug/mL of a 1 kDa peptide is 100 uM; of a 10 kDa peptide, 10 uM."""
        light = labels([_row(100.0, unit="ug/mL")], mw=1000.0)   # -> 100 uM, at the cap
        heavy = labels([_row(500.0, unit="ug/mL")], mw=10000.0)  # -> 50 uM, under the cap
        assert light["reg_potency_organism_assay"], "exactly at the cap is kept"
        assert heavy["reg_potency_organism_assay"], \
            "a mass value far above the cap's number can still be under it in molar terms"

    def test_a_mass_value_over_the_cap_in_molar_terms_is_excluded(self, labels: Any) -> None:
        out = labels([_row(600.0, unit="ug/mL")], mw=1000.0)  # -> 600 uM
        assert not out["reg_potency_organism_assay"]

    def test_the_target_is_potency_not_micromolar(self, labels: Any) -> None:
        """-log10([M]): 8 uM -> ~5.1, so a more potent peptide has a HIGHER target."""
        out = labels([_row(8.0)])
        values = list(list(out["reg_potency_organism_assay"].values())[0].values())[0]
        assert values[0] == pytest.approx(-np.log10(8e-6), abs=1e-6)

    def test_repeat_measurements_all_contribute(self, labels: Any) -> None:
        """The task builder takes the median, so every repeat must reach the dict."""
        out = labels([_row(4.0), _row(8.0), _row(16.0)])
        values = list(list(out["reg_potency_organism_assay"].values())[0].values())[0]
        assert len(values) == 3


class TestAnalysisWindow:
    """The window governs the class-level task too, not only the regression target."""

    def test_a_peptide_inside_the_window_is_recorded(self, labels: Any) -> None:
        out = labels([_row(8.0)])
        assert out["analysis_window"], "an 8 uM measurement puts its peptide in the analysis"

    def test_a_peptide_only_measured_above_the_window_is_not(self, labels: Any) -> None:
        out = labels([_row(600.0)])
        assert not out["analysis_window"]

    def test_a_peptide_only_ever_bounded_is_not(self, labels: Any) -> None:
        """>512 says the assay found nothing, which is not a measurement inside the window."""
        out = labels([_row(512.0, raw=">512")])
        assert not out["analysis_window"]

    def test_one_measurement_inside_the_window_is_enough(self, labels: Any) -> None:
        out = labels([_row(600.0), _row(4.0)])
        assert out["analysis_window"]


class TestConstants:
    def test_cap_is_500_um(self) -> None:
        assert M.ANALYSIS_MAX_UM == 500.0

    def test_approximate_is_not_treated_as_a_bound(self) -> None:
        assert "~" not in M.CENSORING_OPERATORS
