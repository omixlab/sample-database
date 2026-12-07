"""
Unit tests for Redis-backed SHA-256 checksum caching across:
  - Peptide-level annotations (ADMET & single-peptide annotator)
  - Multi-peptide batch annotations (Pfam-A, sAMPle HMMs, ESM-2 kNN, physicochemical)
  - ML predictions (per model + sequence)
  - PDF extractions (raw PDF byte checksum)
  - Startup-only cache reset (no TTL; cleared only on FastAPI app restart)
"""
from __future__ import annotations

import fnmatch
import os
import pickle
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest


class FakeRedis:
    """In-memory Redis double verifying key prefixing, no-TTL persistence, and SCAN/DELETE."""

    def __init__(self) -> None:
        self.store: Dict[str, str] = {}
        self.set_calls: List[Tuple[str, Dict[str, Any]]] = []

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> Optional[str]:
        return self.store.get(key)

    def set(self, key: str, value: str, **kwargs: Any) -> bool:
        self.store[key] = value
        self.set_calls.append((key, dict(kwargs)))
        return True

    def scan(self, cursor: int = 0, match: Optional[str] = None, count: int = 100) -> Tuple[int, List[str]]:
        keys = list(self.store.keys())
        if match:
            keys = [k for k in keys if fnmatch.fnmatch(k, match)]
        return 0, keys

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                removed += 1
        return removed


@pytest.fixture
def fake_redis() -> FakeRedis:
    from sample import cache

    r = FakeRedis()
    cache.set_redis_client(r)
    yield r
    cache.reset_client_state()


# ---------------------------------------------------------------------------
# Core cache contract: Redis storage, NO TTL, startup-only reset
# ---------------------------------------------------------------------------

def test_cache_stores_in_redis_with_no_ttl_and_resets_only_cache_prefix(
    fake_redis: FakeRedis,
) -> None:
    from sample import cache

    # Seed an unrelated Celery key that MUST NOT be touched on restart.
    fake_redis.store["celery-task-meta-abc"] = '{"status":"SUCCESS"}'

    cs = cache.sha256_json({"v": 1, "seq": "GIGKFLK"})
    assert cache.cache_get("peptide_annotation", cs) is None
    assert cache.cache_set("peptide_annotation", cs, {"score": 0.91}) is True

    # Stored in Redis under sample:cache:* with NO TTL kwargs (ex/px must not be set).
    assert len(fake_redis.set_calls) == 1
    key, kwargs = fake_redis.set_calls[0]
    assert key == f"sample:cache:peptide_annotation:{cs}"
    assert "ex" not in kwargs and "px" not in kwargs and "exat" not in kwargs

    assert cache.cache_get("peptide_annotation", cs) == {"score": 0.91}
    assert cache.cache_stats()["backend"] == "redis"
    assert cache.cache_stats()["keys"] == 1
    assert cache.cache_stats()["ttl"] is None

    # App restart clears ONLY sample:cache:* keys and preserves Celery/other keys.
    removed = cache.reset_cache_on_startup()
    assert removed == 1
    assert cache.cache_get("peptide_annotation", cs) is None
    assert fake_redis.store["celery-task-meta-abc"] == '{"status":"SUCCESS"}'


def test_cache_redis_url_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from sample import cache

    monkeypatch.delenv("SAMPLE_CACHE_REDIS_URL", raising=False)
    monkeypatch.setenv("SAMPLE_BROKER_URL", "redis://redis-host:6380/0")
    assert cache.cache_redis_url() == "redis://redis-host:6380/2"

    monkeypatch.setenv("SAMPLE_CACHE_REDIS_URL", "redis://custom:6379/5")
    assert cache.cache_redis_url() == "redis://custom:6379/5"


def test_fastapi_startup_resets_redis_cache(
    fake_redis: FakeRedis, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from sample import cache
    from sample.api.app import app

    db_file = tmp_path / "startup_cache.db"
    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")

    cache.cache_set("ml_prediction", cache.sha256_text("stale"), {"probability": 0.8})
    fake_redis.store["celery:unrelated"] = "keep-me"
    assert cache.cache_stats()["keys"] == 1

    # Entering TestClient triggers FastAPI's lifespan startup hook (simulating app restart).
    with TestClient(app):
        assert cache.cache_stats()["keys"] == 0
        assert fake_redis.store["celery:unrelated"] == "keep-me"


# ---------------------------------------------------------------------------
# 1. Peptide-level annotation caching (ADMET + single-peptide annotator)
# ---------------------------------------------------------------------------

def test_admet_profile_cached_by_checksum_and_mutation_safe(
    fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample import admet, cache

    calls = {"count": 0}
    real_phys = admet.physicochemical

    def counting_phys(seq: str) -> Dict[str, Any]:
        calls["count"] += 1
        return real_phys(seq)

    monkeypatch.setattr(admet, "physicochemical", counting_phys)

    p1 = admet.admet_profile("GIGKFLHSAKKFGKAFVGEIMNS")
    assert calls["count"] == 1

    # Mutate returned dict (like pages.py does) and verify cached copy is unharmed.
    p1["gaps"].append({"topic": "mutated", "note": "should not leak"})

    p2 = admet.admet_profile("gigkflhsakkfgkafvgeimns")
    assert calls["count"] == 1  # Served from Redis cache
    assert all(g.get("topic") != "mutated" for g in p2["gaps"])

    # App restart clears cache -> next call recomputes.
    cache.reset_cache_on_startup()
    admet.admet_profile("GIGKFLHSAKKFGKAFVGEIMNS")
    assert calls["count"] == 2


def test_single_peptide_annotator_cached_by_checksum(
    fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample import annotator, cache
    import sample.peptide_predictors as pp

    hemopi = next(p for p in pp.EXTERNAL_PREDICTORS if p.name == "hemopi2")
    monkeypatch.setattr(hemopi, "available", lambda: False)

    calls = {"pfam": 0, "sample": 0}

    def fake_pfam(seq: str) -> List[Dict[str, Any]]:
        calls["pfam"] += 1
        return [{"family": "Defensin", "accession": "PF00323", "evalue": 1e-6}]

    def fake_sample(seq: str) -> List[Dict[str, Any]]:
        calls["sample"] += 1
        return [{"entry_id": "SAMPLE0000000001", "identity": 100.0, "mismatches": 0,
                 "has_literature": True, "has_patent": False}]

    monkeypatch.setattr(annotator, "_pfam_scan", fake_pfam)
    monkeypatch.setattr(annotator, "_sample_hits", fake_sample)

    r1 = annotator.run_annotation(">pep1\nGIGKFLHSAKKFGKAFVGEIMNS\n")
    r2 = annotator.run_annotation("gigkflhsakkfgkafvgeimns")
    assert r1 == r2
    assert calls == {"pfam": 1, "sample": 1}

    # Restart resets cache.
    cache.reset_cache_on_startup()
    annotator.run_annotation("GIGKFLHSAKKFGKAFVGEIMNS")
    assert calls == {"pfam": 2, "sample": 2}


# ---------------------------------------------------------------------------
# 2. Multi-peptide batch annotation caching
# ---------------------------------------------------------------------------

def test_batch_peptide_annotation_caches_per_peptide_and_options(
    fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample import cache, peptide_annotation as pa

    pfam_batches: List[List[str]] = []
    hmm_batches: List[List[str]] = []
    knn_batches: List[List[str]] = []

    def fake_pfam(items: Any) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
        pfam_batches.append([seq for _, seq in items])
        return ({qid: [{"accession": "PF00001", "family": "AMP", "evalue": 1e-5}] for qid, _ in items}, True)

    def fake_hmm(items: Any) -> Tuple[Dict[str, List[Dict[str, Any]]], bool]:
        hmm_batches.append([seq for _, seq in items])
        return ({qid: [{"family": "Magainin", "evalue": 1e-8}] for qid, _ in items}, True)

    def fake_knn(seqs: Any) -> List[Dict[str, Any]]:
        knn_batches.append(list(seqs))
        return [{"nearest_neighbors": [], "activities": [{"label": "Antibacterial", "score": 0.9}]} for _ in seqs]

    monkeypatch.setattr(pa, "batch_pfam_scan", fake_pfam)
    monkeypatch.setattr(pa, "batch_sample_hmm_scan", fake_hmm)
    monkeypatch.setattr(pa, "predict_batch", fake_knn)

    seq_a = "GIGKFLHSAKKFGKAFVGEIMNS"
    seq_b = "KWKLFKKIGAVLKVL"

    # First run: seq_a is a miss.
    res1 = pa.annotate_peptides(f">Magainin2\n{seq_a}", include_pfam=True, include_sample_hmms=True, include_knn=True)
    assert res1["tools_status"]["cache_hits"] == 0
    assert res1["tools_status"]["cache_misses"] == 1
    assert res1["results"][0]["cached"] is False
    assert pfam_batches == [[seq_a]]
    assert hmm_batches == [[seq_a]]
    assert knn_batches == [[seq_a]]

    # Second run with seq_a (cached) + seq_b (new): ONLY seq_b should be scanned!
    res2 = pa.annotate_peptides(
        f">CustomNameA\n{seq_a}\n>NovelB\n{seq_b}",
        include_pfam=True,
        include_sample_hmms=True,
        include_knn=True,
    )
    assert res2["tools_status"]["cache_hits"] == 1
    assert res2["tools_status"]["cache_misses"] == 1
    assert res2["results"][0]["name"] == "CustomNameA"
    assert res2["results"][0]["cached"] is True
    assert res2["results"][1]["name"] == "NovelB"
    assert res2["results"][1]["cached"] is False
    assert pfam_batches == [[seq_a], [seq_b]]
    assert hmm_batches == [[seq_a], [seq_b]]
    assert knn_batches == [[seq_a], [seq_b]]

    # Third run with both cached: ZERO backend tool calls!
    res3 = pa.annotate_peptides(f"{seq_a}\n{seq_b}", include_pfam=True, include_sample_hmms=True, include_knn=True)
    assert res3["tools_status"]["cache_hits"] == 2
    assert res3["tools_status"]["cache_misses"] == 0
    assert res3["tools_status"]["pfam_ran"] is True
    assert len(pfam_batches) == 2

    # Different option flags -> different SHA-256 checksum -> cache miss.
    res4 = pa.annotate_peptides(seq_a, include_pfam=False, include_sample_hmms=True, include_knn=True)
    assert res4["tools_status"]["cache_misses"] == 1
    assert len(knn_batches) == 3

    # Restart resets cache -> full recomputation.
    cache.reset_cache_on_startup()
    res5 = pa.annotate_peptides(seq_a, include_pfam=True, include_sample_hmms=True, include_knn=True)
    assert res5["tools_status"]["cache_misses"] == 1
    assert len(pfam_batches) == 3


# ---------------------------------------------------------------------------
# 3. ML prediction caching
# ---------------------------------------------------------------------------

class _DummyClassifier:
    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        probs = np.linspace(0.2, 0.9, n) if n > 1 else np.array([0.85])
        return np.column_stack([1.0 - probs, probs])


def test_ml_predict_caches_per_model_and_sequence_until_restart(
    fake_redis: FakeRedis, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sample import cache, inference, model_registry

    model_root = tmp_path / "models"
    out_dir = model_root / "general" / "general" / "any" / "classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_a = out_dir / "composition.pkl"
    pkl_b = out_dir / "composition_v2.pkl"

    payload_a = {
        "model": _DummyClassifier(),
        "columns": ["aa_freq_A", "aa_freq_K"],
        "namespace": "general/general/any/classification",
        "feature_block": "composition",
        "metrics": {"threshold": 0.5},
    }
    payload_b = {
        "model": _DummyClassifier(),
        "columns": ["aa_freq_A", "aa_freq_K"],
        "namespace": "general/general/any/classification",
        "feature_block": "composition_v2",
        "metrics": {"threshold": 0.5},
    }
    with open(pkl_a, "wb") as fh:
        pickle.dump(payload_a, fh)
    with open(pkl_b, "wb") as fh:
        pickle.dump(payload_b, fh)

    load_calls: List[str] = []
    real_load = model_registry.load_model

    def counting_load(model_id: str, model_dir: Optional[str] = None) -> Any:
        load_calls.append(model_id)
        return real_load(model_id, model_dir)

    monkeypatch.setattr(model_registry, "load_model", counting_load)

    model_a = "general/general/any/classification/composition"
    model_b = "general/general/any/classification/composition_v2"
    seq1 = "GIGKFLHSAKKFGKAFVGEIMNS"
    seq2 = "KWKLFKKIGAVLKVL"

    # First call: miss, loads model_a once.
    out1 = inference.predict([seq1], model_a, model_dir=str(model_root))
    assert len(load_calls) == 1
    assert out1[0]["predicted_label"] == "active"
    assert out1[0]["probability"] == pytest.approx(0.85)

    # Exact repeat: full cache hit -> load_model is NOT called at all!
    out2 = inference.predict([seq1], model_a, model_dir=str(model_root))
    assert len(load_calls) == 1
    assert out2 == out1

    # Mixed batch (seq1 cached + seq2 uncached): preserves exact position ordering.
    out3 = inference.predict([seq1, seq2], model_a, model_dir=str(model_root))
    assert len(load_calls) == 2
    assert [r["position"] for r in out3] == [0, 1]
    assert [r["sequence"] for r in out3] == [seq1, seq2]

    # Different model_id on same sequence -> distinct checksum -> cache miss.
    inference.predict([seq1], model_b, model_dir=str(model_root))
    assert len(load_calls) == 3

    # Restart resets cache -> next call misses and reloads model_a.
    cache.reset_cache_on_startup()
    inference.predict([seq1], model_a, model_dir=str(model_root))
    assert len(load_calls) == 4


# ---------------------------------------------------------------------------
# 4. PDF extraction caching (keyed on raw PDF bytes SHA-256)
# ---------------------------------------------------------------------------

def test_pdf_extraction_caches_by_pdf_bytes_checksum_and_rechecks_live_db(
    fake_redis: FakeRedis, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    import sample.docling_tables as dt
    import sample.extractor as ext_mod
    import sample.langextract_records as lx
    import sample.pdf_submissions as pdf_mod
    import sample.pipeline_runner as pr
    import sample.revision as rev
    from sample import cache
    from sample.migrations import run_migrations

    db_file = tmp_path / "pdf_cache.db"
    up_dir = tmp_path / "uploads"
    up_dir.mkdir()

    monkeypatch.setenv("SAMPLE_DB", str(db_file))
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("SAMPLE_UPLOAD_DIR", str(up_dir))
    monkeypatch.setenv("SAMPLE_PDF_NO_BACKGROUND", "1")

    from sqlalchemy.orm import Session
    from sample.engine import get_engine
    from sample.models import Base, PdfSubmissionJob, Peptide

    Base.metadata.create_all(get_engine(read_only=False))
    run_migrations()

    extract_calls = {"text": 0, "nlp": 0, "revise": 0}

    def fake_extract_text(path: str) -> str:
        extract_calls["text"] += 1
        return "NovelAMP1 KWKLFKKIGAVLKVL MIC 2 uM against S. aureus"

    def fake_extract_peptides(text: str, doc_id: str = "") -> List[Dict[str, Any]]:
        extract_calls["nlp"] += 1
        return [{
            "peptide_name": "NovelAMP1",
            "peptide_sequence": "KWKLFKKIGAVLKVL",
            "activities": [{"target_organism": "Staphylococcus aureus", "activity_type": "MIC",
                            "value_lower": 2.0, "activity_unit": "uM"}],
        }]

    def fake_revise(doc: Dict[str, Any], doc_id: str = "", use_llm: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        extract_calls["revise"] += 1
        return doc, {}

    monkeypatch.setattr(pr, "extract_text_from_pdf", fake_extract_text)
    monkeypatch.setattr(dt, "extract_tables_from_pdf", lambda path: [])
    monkeypatch.setattr(ext_mod, "extract_peptides_from_text", fake_extract_peptides)
    monkeypatch.setattr(lx, "available", lambda: False)
    monkeypatch.setattr(rev, "revise_document", fake_revise)

    def _submit(fname: str, raw: bytes, user: str) -> str:
        with Session(get_engine(read_only=False)) as sess:
            job = pdf_mod.create_pdf_job(
                sess,
                filename=fname,
                pdf_bytes=raw,
                reference="10.1000/test-pdf",
                submitter_name=user.title(),
                submitter_institution="UFPel",
                submitter_email=f"{user}@example.org",
                submitted_by=user,
            )
            sess.commit()
            return job.job_id

    def _fetch(jid: str) -> Dict[str, Any]:
        with Session(get_engine(read_only=False)) as sess:
            job = sess.get(PdfSubmissionJob, jid)
            assert job is not None
            return pdf_mod.job_to_dict(job)

    pdf_bytes = b"%PDF-1.4\n1 0 obj << /Title (AMP Paper) >> endobj\n%%EOF\n"
    job1_id = _submit("paper.pdf", pdf_bytes, "alice")
    pdf_mod.run_pdf_extraction_pipeline(job1_id)
    assert extract_calls == {"text": 1, "nlp": 1, "revise": 1}

    j1_done = _fetch(job1_id)
    assert j1_done["pipeline_status"] == "awaiting_admin"
    assert j1_done["extracted"][0]["matched_entry_id"] is None

    # Now insert that peptide into the live DB before uploading the SAME PDF again.
    with Session(get_engine(read_only=False)) as sess:
        sess.add(Peptide(entry_id="SAMPLE0000099999", sequence="KWKLFKKIGAVLKVL", is_decoy=0))
        sess.commit()

    # Upload identical PDF bytes -> Redis cache HIT! Stages 1-5 skipped, stage 6 matches live DB!
    job2_id = _submit("paper_copy.pdf", pdf_bytes, "bob")
    pdf_mod.run_pdf_extraction_pipeline(job2_id)
    assert extract_calls == {"text": 1, "nlp": 1, "revise": 1}  # Zero re-extraction!

    j2_done = _fetch(job2_id)
    assert j2_done["pipeline_status"] == "awaiting_admin"
    assert j2_done["extracted"][0]["matched_entry_id"] == "SAMPLE0000099999"
    assert "Redis cache" in j2_done["stages"][0]["detail"]

    # Different PDF bytes -> different SHA-256 -> cache MISS!
    pdf_bytes_v2 = pdf_bytes + b"% updated revision\n"
    job3_id = _submit("paper_v2.pdf", pdf_bytes_v2, "bob")
    pdf_mod.run_pdf_extraction_pipeline(job3_id)
    assert extract_calls == {"text": 2, "nlp": 2, "revise": 2}

    # Restart resets Redis cache -> original PDF bytes now miss and re-run extraction.
    cache.reset_cache_on_startup()
    job4_id = _submit("paper_after_restart.pdf", pdf_bytes, "bob")
    pdf_mod.run_pdf_extraction_pipeline(job4_id)
    assert extract_calls == {"text": 3, "nlp": 3, "revise": 3}
