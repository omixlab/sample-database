"""
Tests for sample.nlp.reconcile_activity_group.

Added alongside the fix it covers: sample/serialize.py's LLM-extraction ingestion path used to
store an activity's raw, LLM-written `target_group` verbatim, unlike the DBAASP path beside it,
which always defers to infer_activity_group(). Measured directly against the shipped database:
11,729 of 204,370 stored activities were "other" purely because of that gap -- including plain
*Escherichia coli* MICs, which infer_activity_group resolves on its own without needing a fix.
"""
from sample.nlp import reconcile_activity_group


def test_upgrades_other_when_organism_resolves_it():
    assert reconcile_activity_group("other", "Escherichia coli", "MIC") == "antibacterial"


def test_upgrades_missing_group_from_organism_alone():
    assert reconcile_activity_group(None, "Candida albicans", "MIC") == "antifungal"


def test_upgrades_other_from_activity_type_alone_with_no_organism():
    # No organism at all -- infer_activity_group's metric-keyword fallback still recognizes "MIC".
    assert reconcile_activity_group("other", "", "MIC") == "antibacterial"


def test_keeps_a_specific_extracted_group_even_when_the_classifier_cannot_confirm_it():
    # The organism/metric strings here resolve to nothing infer_activity_group recognizes, so it
    # would itself answer "other" -- which must never overwrite a specific LLM answer.
    assert reconcile_activity_group(
        "anticancer", "an unresolvable organism blob", "a made-up assay name"
    ) == "anticancer"


def test_leaves_a_genuinely_unresolvable_row_as_other():
    assert reconcile_activity_group("other", "totally unknown xyz123", "totally-unknown-assay") \
        == "other"


def test_empty_group_with_nothing_to_infer_from_stays_empty():
    assert reconcile_activity_group(None, "", "") is None
    assert reconcile_activity_group("", "", "") == ""


def test_specific_group_with_empty_organism_and_type_is_kept_unchanged():
    assert reconcile_activity_group("antiviral", "", "") == "antiviral"
