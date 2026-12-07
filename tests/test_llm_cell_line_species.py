"""
Tests for :func:`sample.llm.verify_cell_line_species_llm`.

This is the LLM second opinion on sample.extractor._cell_line_species_word's regex guess for a
cell line's species of origin -- added after SAMPLE0000000030 (Plantaricin A) was extracted with
four Cytotoxicity/anticancer activities stamped target_organism="Bos taurus". The source sentence
named the cell line by a code and described the culture medium's fetal bovine serum; the regex
had no way to tell "bovine" the serum donor from "bovine" the cell line's own species, because it
takes the first species word anywhere in the sentence. These tests mock llm_call directly (the
same technique tests/test_llm_budget.py uses at the ollama boundary, one level up) so they check
this function's own id bookkeeping and fail-open behaviour without depending on a real model.
"""
import json

import sample.llm as L


def test_no_cases_returns_empty_without_calling_the_model(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("llm_call should not be invoked for an empty case list")
    monkeypatch.setattr(L, "llm_call", _boom)
    assert L.verify_cell_line_species_llm([]) == {}


def test_a_confirmed_species_resolves_back_to_the_caller_supplied_id(monkeypatch) -> None:
    # Caller ids need not be 0..n-1 or even integers in order -- the function must map its own
    # internal (subset) index back to whatever id the caller actually passed in.
    cases = [
        {"id": 101, "context_sentence": "Human MCF-7 cells were used.", "nlp_guess": "Human"},
        {"id": 202, "context_sentence": "bovine serum, murine P815 line", "nlp_guess": "bovine"},
    ]

    def _fake_call(messages, **kwargs):
        assert kwargs.get("layer") == "cell_line_species"
        return json.dumps({"cases": [
            {"id": 0, "species": "Human"},
            {"id": 1, "species": "murine"},
        ]})
    monkeypatch.setattr(L, "llm_call", _fake_call)

    result = L.verify_cell_line_species_llm(cases, doc_id="doc1")
    assert result == {101: "Human", 202: "murine"}


def test_an_explicit_empty_species_is_kept_not_dropped(monkeypatch) -> None:
    # The model answering "" (no real species stated) must be distinguishable from the model
    # never having answered this case at all -- the caller falls back to the regex guess only in
    # the latter situation, so collapsing the two would silently resurrect a reagent-donor guess.
    cases = [{"id": "a", "context_sentence": "fetal bovine serum only", "nlp_guess": "bovine"}]

    def _fake_call(messages, **kwargs):
        return json.dumps({"cases": [{"id": 0, "species": ""}]})
    monkeypatch.setattr(L, "llm_call", _fake_call)

    result = L.verify_cell_line_species_llm(cases)
    assert result == {"a": ""}
    assert "a" in result  # membership, not truthiness, is what the caller must check


def test_model_unavailable_fails_open_to_an_empty_dict(monkeypatch) -> None:
    def _fake_call(messages, **kwargs):
        raise RuntimeError("backend down")
    monkeypatch.setattr(L, "llm_call", _fake_call)

    cases = [{"id": 1, "context_sentence": "x", "nlp_guess": ""}]
    assert L.verify_cell_line_species_llm(cases, doc_id="doc1") == {}


def test_malformed_response_is_treated_as_no_answer(monkeypatch) -> None:
    def _fake_call(messages, **kwargs):
        return "not json at all"
    monkeypatch.setattr(L, "llm_call", _fake_call)

    cases = [{"id": 1, "context_sentence": "x", "nlp_guess": ""}]
    assert L.verify_cell_line_species_llm(cases) == {}


def test_an_id_outside_the_sent_subset_is_ignored(monkeypatch) -> None:
    cases = [{"id": "only", "context_sentence": "human HeLa cells", "nlp_guess": "human"}]

    def _fake_call(messages, **kwargs):
        # A hallucinated id (no case 5 was ever sent) must not raise or fabricate an entry.
        return json.dumps({"cases": [{"id": 0, "species": "human"}, {"id": 5, "species": "mouse"}]})
    monkeypatch.setattr(L, "llm_call", _fake_call)

    result = L.verify_cell_line_species_llm(cases)
    assert result == {"only": "human"}
