"""
Tests that a censored database measurement keeps its operator.

DBAASP supplies both a parsed numeric ``value`` and the original string in ``raw_value``, e.g.
``value=512.0`` with ``raw_value=">512"``. ``_build_activity`` parsed the operator only when the
numeric field failed to parse, so for every DBAASP bound the operator was dropped and the bound
was stored as a point estimate: 34,598 records in the v1.0.0 release.

This is invisible in a classification label whose threshold the bound already exceeds -- ">512 uM"
and "512 uM" are both negative at a 5 uM cutoff -- which is why it survived. It is fatal to a
regression target, where "inactive at the highest concentration tested" would be fitted as a
potency of 512.
"""
from typing import Any, Dict, Optional

import pytest

from sample import database_activities as da


def _act(**kwargs: Any) -> Optional[Dict[str, Any]]:
    base = dict(activity_type="MIC", unit="ug/mL", organism="Escherichia coli",
                database="DBAASP", record_id="X1")
    base.update(kwargs)
    return da._build_activity(**base)


class TestCensoringSurvives:
    @pytest.mark.parametrize("raw,operator", [(">512", ">"), (">100", ">"), ("<0.78", "<"),
                                              ("~5", "~"), (">=64", ">="), ("<=32", "<=")])
    def test_operator_is_kept_when_value_is_already_numeric(self, raw: str,
                                                            operator: str) -> None:
        """The failing case: float(value) succeeds, so the raw_value branch never ran."""
        act = _act(value=float(raw.lstrip("<>~=")), raw_value=raw)
        assert act is not None
        assert act["value_operator"] == operator

    def test_an_exact_measurement_gets_no_operator(self) -> None:
        act = _act(value=8.0, raw_value="8")
        assert act is not None and act["value_operator"] == ""

    def test_the_numeric_value_is_unchanged_by_the_fix(self) -> None:
        """Only the operator was missing; value_lower was always right."""
        act = _act(value=512.0, raw_value=">512")
        assert act is not None and act["value_lower"] == 512.0

    def test_operator_still_parsed_when_value_is_a_string(self) -> None:
        """The path that already worked must keep working."""
        act = _act(value=">256", raw_value=">256")
        assert act is not None and act["value_operator"] == ">"

    def test_operator_parsed_from_raw_when_value_is_absent(self) -> None:
        act = _act(value="", raw_value=">128")
        assert act is not None and act["value_operator"] == ">"

    def test_a_bound_is_distinguishable_from_a_point_estimate(self) -> None:
        """The property the regression target depends on."""
        bound = _act(value=100.0, raw_value=">100")
        exact = _act(value=100.0, raw_value="100")
        assert bound is not None and exact is not None
        assert bound["value_lower"] == exact["value_lower"]
        assert bound["value_operator"] != exact["value_operator"]
