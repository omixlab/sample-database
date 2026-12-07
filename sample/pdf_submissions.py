"""
Background PDF upload extraction, refinement, admin review, and post-approval enrichment pipeline.

When a user uploads a research PDF via ``/submit``, this module:
  1. Persists the PDF and creates a :class:`~sample.models.PdfSubmissionJob` with a shareable
     ``job_id`` (tracked at ``/submissions/job/{job_id}``).
  2. Executes the same multi-stage extraction and refinement pipeline used on the core corpus in a
     background worker thread:
       - PDF text extraction (``sample.pipeline_runner.extract_text_from_pdf``)
       - PDF 2D table extraction (``sample.docling_tables`` -> ``sample.pdf_tables`` fallback)
       - Known-peptide search & NLP/regex extraction (``sample.extractor.extract_peptides_from_text``)
       - LangExtract structured extraction (``sample.langextract_records.extract_records_from_text``)
       - LLM refinement under the strict output contract (``sample.revision.revise_document``)
       - Live matching against existing ``peptides`` to flag already-cataloged vs. novel sequences
  3. Surfaces the refined candidates to administrators at ``/admin/pdf-jobs/{job_id}``, where an
     admin can inspect the PDF, edit/select candidates, write a response to the contributor, and
     approve or reject.
  4. Upon approval, assigns each entry to its existing ``SAMPLE...`` record or allocates a new
     ``SAMPLE0000XXXXXX`` identifier, and runs background metadata & structural enrichment:
       - Physicochemical descriptors (``descriptors`` table)
       - 3D structure generation (ColabFold PDB when available + RDKit 3D SDF & SMILES)
       - Pfam domain scan (``hmmsearch``) & incremental family placement (``peptide_families``)
"""
import functools
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from sample.models import (
        Descriptor,
        PdfSubmissionJob,
        Peptide,
        PeptideFamily,
        PeptideName,
    )
    from sample.submissions import (
        SubmissionError,
        _clean_sequence,
        _estimate_descriptors,
        _insert_activity_with_conversions,
        _next_entry_id,
        ensure_activity_reference,
        find_existing_sequence,
        resolve_reference_pair,
    )
    _HAS_SQLALCHEMY = True
except ImportError:  # pragma: no cover - e.g. sample-extraction / sample-chem envs without sqlalchemy
    func = None  # type: ignore[assignment]
    select = None  # type: ignore[assignment]
    Session = Any  # type: ignore[assignment,misc]
    Descriptor = PdfSubmissionJob = Peptide = PeptideFamily = PeptideName = Any  # type: ignore[assignment,misc]
    _HAS_SQLALCHEMY = False

    class SubmissionError(Exception):  # type: ignore[no-redef]
        """Fallback error class when sample.submissions cannot be imported."""

    def _clean_sequence(seq: str) -> str:  # type: ignore[no-redef]
        return re.sub(r"[^A-Za-z]", "", str(seq or "")).upper()

    def _estimate_descriptors(seq: str) -> Tuple[int, float, float]:  # type: ignore[no-redef]
        s = _clean_sequence(seq)
        length = len(s)
        mw = round(max(0.0, length * 110.0), 2)
        charge = float(s.count("K") + s.count("R") - s.count("D") - s.count("E"))
        return length, mw, charge

    _insert_activity_with_conversions = None  # type: ignore[assignment]
    _next_entry_id = None  # type: ignore[assignment]
    ensure_activity_reference = None  # type: ignore[assignment]
    find_existing_sequence = None  # type: ignore[assignment]
    resolve_reference_pair = None  # type: ignore[assignment]

logger = logging.getLogger("sample.pdf_submissions")

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZOUJ]{2,}$")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _repo_root() -> str:
    """Absolute path to the repository root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolved_sqlite_db_path() -> Optional[str]:
    """
    Resolves the active SQLite database file path (respecting ``SAMPLE_DATABASE_URL``,
    ``SAMPLE_DB``, and the default ``data/sample.db``). Returns ``None`` for non-SQLite URLs.
    """
    db_url = (os.environ.get("SAMPLE_DATABASE_URL") or "").strip()
    if db_url:
        if db_url.startswith("sqlite:///"):
            return os.path.abspath(db_url[len("sqlite:///"):])
        return None
    env_db = (os.environ.get("SAMPLE_DB") or "").strip()
    if env_db:
        return os.path.abspath(env_db)
    try:
        from sample.db import default_db_path

        return os.path.abspath(default_db_path())
    except Exception:
        return os.path.join(_repo_root(), "data", "sample.db")


def _sqlite_connect() -> sqlite3.Connection:
    db_path = _resolved_sqlite_db_path()
    if not db_path:
        raise RuntimeError(
            "SQLAlchemy is not installed in this environment and SAMPLE_DATABASE_URL is not SQLite."
        )
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def _read_job_row(job_id: str) -> Optional[Dict[str, Any]]:
    if _HAS_SQLALCHEMY:
        from sample.engine import session_scope

        with session_scope() as session:
            job = session.scalars(
                select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
            ).first()
            if job is None:
                return None
            return {
                "job_id": job.job_id,
                "filename": job.filename,
                "pdf_path": job.pdf_path,
                "reference": job.reference,
                "doi": getattr(job, "doi", None),
                "pmid": getattr(job, "pmid", None),
                "stages_json": job.stages_json,
                "outcomes_json": job.outcomes_json,
                "pipeline_status": job.pipeline_status,
                "enrichment_status": job.enrichment_status,
                "bypass_cache": int(getattr(job, "bypass_cache", 0) or 0),
            }
    conn = _sqlite_connect()
    try:
        # COALESCE / column probe so a database migrated a moment ago, or one predating
        # newer columns, reads cleanly rather than raising.
        cols = {
            r[1]
            for r in conn.execute("PRAGMA table_info(pdf_submission_jobs)").fetchall()
        }
        bypass_sql = "COALESCE(bypass_cache, 0)" if "bypass_cache" in cols else "0"
        doi_sql = "doi" if "doi" in cols else "NULL"
        pmid_sql = "pmid" if "pmid" in cols else "NULL"
        row = conn.execute(
            "SELECT job_id, filename, pdf_path, reference, "
            f"{doi_sql} AS doi, {pmid_sql} AS pmid, "
            "stages_json, outcomes_json, "
            f"pipeline_status, enrichment_status, {bypass_sql} AS bypass_cache "
            "FROM pdf_submission_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def _update_job_fields(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields.setdefault("updated_at", _now())
    if _HAS_SQLALCHEMY:
        from sample.engine import session_scope

        with session_scope() as session:
            job = session.scalars(
                select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
            ).first()
            if job is None:
                return
            for k, v in fields.items():
                setattr(job, k, v)
        return
    conn = _sqlite_connect()
    try:
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        conn.execute(f"UPDATE pdf_submission_jobs SET {cols} WHERE job_id = ?", vals)
        conn.commit()
    finally:
        conn.close()


def _find_existing_sequence_portable(seq: str) -> Optional[str]:
    clean = _clean_sequence(seq)
    if not clean:
        return None
    if _HAS_SQLALCHEMY and find_existing_sequence is not None:
        from sample.engine import session_scope

        with session_scope() as session:
            return find_existing_sequence(session, clean)
    conn = _sqlite_connect()
    try:
        row = conn.execute(
            "SELECT entry_id FROM peptides WHERE COALESCE(is_decoy, 0) = 0 AND UPPER(sequence) = ? LIMIT 1",
            (clean,),
        ).fetchone()
        return str(row[0]) if row is not None else None
    finally:
        conn.close()


def read_job_log_tail(job_id: str, mode: str = "extract", max_chars: int = 4000) -> str:
    """Returns the tail of the subprocess log file for ``job_id`` if present."""
    log_path = os.path.join(upload_dir(), f"{job_id}.{mode}.log")
    if not os.path.isfile(log_path):
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        return content[-max_chars:] if len(content) > max_chars else content
    except OSError:
        return ""


def upload_dir() -> str:
    """Directory holding user-uploaded PDFs and intermediate extraction text."""
    override = os.environ.get("SAMPLE_UPLOAD_DIR", "").strip()
    if override:
        os.makedirs(override, exist_ok=True)
        return os.path.abspath(override)
    path = os.path.join(_repo_root(), "data", "uploads", "pdfs")
    os.makedirs(path, exist_ok=True)
    return path


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "upload.pdf")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "upload.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:200]


def create_pdf_job(
    session: Session,
    *,
    filename: str,
    pdf_bytes: bytes,
    reference: str = "",
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    submitter_name: str,
    submitter_institution: str,
    submitter_email: Optional[str] = None,
    notes: Optional[str] = None,
    submitted_by: Optional[str] = None,
    bypass_cache: bool = False,
    allow_network_lookup: Optional[bool] = None,
) -> PdfSubmissionJob:
    """
    Validates an uploaded PDF and persists a queued :class:`PdfSubmissionJob`.

    :param bypass_cache: Re-run every extraction stage even when a cached result exists for this
        PDF's checksum. Useful when the pipeline itself has changed, since the cache is keyed on
        the PDF bytes alone and cannot know that the code producing the result is different.
    """
    if not pdf_bytes:
        raise SubmissionError("Please attach a PDF file.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise SubmissionError("PDF exceeds the 25 MB upload limit.")
    if not pdf_bytes[:1024].lstrip().startswith(b"%PDF-"):
        raise SubmissionError("Uploaded file does not appear to be a valid PDF document.")

    if resolve_reference_pair is not None:
        resolved = resolve_reference_pair(
            session,
            reference=reference,
            doi=doi,
            pmid=pmid,
            allow_network=allow_network_lookup,
        )
        clean_ref = (resolved["reference"] or "").strip()
        clean_doi = resolved["doi"]
        clean_pmid = resolved["pmid"]
    else:
        from sample.references import extract_reference_identifiers, format_reference_string

        clean_doi, clean_pmid = extract_reference_identifiers(reference, doi=doi, pmid=pmid)
        clean_ref = format_reference_string(reference, clean_doi, clean_pmid)

    if not clean_ref:
        raise SubmissionError("A literature or patent reference (DOI, PMID, or citation) is required.")
    clean_name = (submitter_name or "").strip()
    if not clean_name:
        raise SubmissionError("Your name is required.")
    clean_inst = (submitter_institution or "").strip()
    if not clean_inst:
        raise SubmissionError("Your institution / affiliation is required.")
    clean_email = (submitter_email or "").strip()[:255] or None
    if clean_email and ("@" not in clean_email or " " in clean_email):
        raise SubmissionError("Please enter a valid email address or leave it blank.")

    job_id = f"pdf_{uuid.uuid4().hex[:16]}"
    dest_path = os.path.join(upload_dir(), f"{job_id}.pdf")
    with open(dest_path, "wb") as fh:
        fh.write(pdf_bytes)

    now = _now()
    initial_stages = [
        {"stage": "pdf_text_parsing", "label": "PDF Text Parsing", "status": "pending", "detail": ""},
        {"stage": "pdf_table_parsing", "label": "PDF Table Parsing", "status": "pending", "detail": ""},
        {"stage": "known_peptide_search", "label": "Known-Peptide Search & NLP", "status": "pending", "detail": ""},
        {"stage": "langextract", "label": "LangExtract Structured Extraction", "status": "pending", "detail": ""},
        {"stage": "llm_refinement", "label": "LLM Refinement & Validation", "status": "pending", "detail": ""},
        {"stage": "database_matching", "label": "Database Sequence Matching", "status": "pending", "detail": ""},
    ]

    job = PdfSubmissionJob(
        job_id=job_id,
        filename=_safe_filename(filename),
        pdf_path=dest_path,
        reference=clean_ref[:2000],
        doi=clean_doi,
        pmid=clean_pmid,
        submitter_name=clean_name[:128],
        submitter_institution=clean_inst[:255],
        submitter_email=clean_email,
        submitted_by=(submitted_by or "").strip()[:64] or None,
        notes=(notes or "").strip()[:4000] or None,
        pipeline_status="queued",
        current_stage="Queued for extraction pipeline",
        stages_json=json.dumps(initial_stages),
        extracted_json="[]",
        admin_status="pending",
        outcomes_json="[]",
        enrichment_status="idle",
        bypass_cache=1 if bypass_cache else 0,
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    session.flush()
    logger.info(
        f"Created PDF submission job {job_id} ({job.filename}) from "
        f"{clean_name!r} ({clean_inst!r})."
    )
    return job


def _update_stage(
    job_id: str,
    stage_key: str,
    status: str,
    detail: str = "",
    *,
    current_stage: Optional[str] = None,
    pipeline_status: Optional[str] = None,
) -> None:
    row = _read_job_row(job_id)
    if row is None:
        return
    stages = json.loads(row.get("stages_json") or "[]")
    found = False
    for s in stages:
        if s.get("stage") == stage_key:
            s["status"] = status
            s["detail"] = detail
            s["updated_at"] = _now()
            found = True
            break
    if not found:
        stages.append({
            "stage": stage_key,
            "label": stage_key.replace("_", " ").title(),
            "status": status,
            "detail": detail,
            "updated_at": _now(),
        })
    updates: Dict[str, Any] = {"stages_json": json.dumps(stages)}
    if current_stage is not None:
        updates["current_stage"] = current_stage
    if pipeline_status is not None:
        updates["pipeline_status"] = pipeline_status
    _update_job_fields(job_id, **updates)


def _attach_reference_to_candidates(
    candidates: Sequence[Dict[str, Any]],
    *,
    doc_reference: str = "",
    doc_doi: Optional[str] = None,
    doc_pmid: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Ensures every activity across every candidate peptide carries reference provenance
    (``doi``, ``pmid``, ``reference``), inheriting the paper-level reference when not
    explicitly overridden on the activity.
    """
    out: List[Dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        copy_item = dict(item)
        acts: List[Dict[str, Any]] = []
        for act in item.get("biological_activities") or []:
            if not isinstance(act, dict):
                continue
            copy_act = dict(act)
            if not copy_act.get("doi") and doc_doi:
                copy_act["doi"] = doc_doi
            if not copy_act.get("pmid") and doc_pmid:
                copy_act["pmid"] = doc_pmid
            if not copy_act.get("reference") and doc_reference:
                copy_act["reference"] = doc_reference
            acts.append(copy_act)
        copy_item["biological_activities"] = acts
        out.append(copy_item)
    return out


def _normalize_candidate_list(
    raw_peptides: Sequence[Dict[str, Any]],
    *,
    doc_reference: str = "",
    doc_doi: Optional[str] = None,
    doc_pmid: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Merges and deduplicates extracted peptide candidates from NLP, table parsers, and LangExtract
    into a clean M x N normalized shape (multiple peptides x multiple activities) for revision
    and admin review, preserving strict-schema fields and per-activity reference provenance.
    """
    if isinstance(raw_peptides, dict):
        raw_peptides = raw_peptides.get("peptides") or [raw_peptides]

    # First pass: index known peptide_name -> sequence so name-only records from one extraction
    # pass (e.g. an assay table or LangExtract) merge into the sequence-bearing peptide record
    # from another pass instead of splitting one peptide into two entries.
    name_to_seq: Dict[str, str] = {}
    for item in raw_peptides:
        if not isinstance(item, dict):
            continue
        seq = _clean_sequence(str(item.get("peptide_sequence") or item.get("sequence") or ""))
        name = str(item.get("peptide_name") or item.get("name") or "").strip()
        if seq and name:
            name_to_seq.setdefault(name.lower(), seq)

    by_key: Dict[str, Dict[str, Any]] = {}
    for item in raw_peptides:
        if not isinstance(item, dict):
            continue
        seq = _clean_sequence(str(item.get("peptide_sequence") or item.get("sequence") or ""))
        name = str(item.get("peptide_name") or item.get("name") or "").strip()
        if not seq and name:
            seq = name_to_seq.get(name.lower(), "")
        if not seq and not name:
            continue
        key = seq if seq else f"name:{name.lower()}"
        entry = by_key.get(key)
        if entry is None:
            entry = {
                "peptide_sequence": seq,
                "peptide_name": name,
                "source_organism": str(item.get("source_organism") or "").strip(),
                "biological_activities": [],
            }
            if item.get("context"):
                entry["context"] = str(item["context"])
            if item.get("source_page") is not None:
                entry["source_page"] = item.get("source_page")
            by_key[key] = entry
        else:
            if not entry["peptide_name"] and name:
                entry["peptide_name"] = name
            if not entry["source_organism"] and item.get("source_organism"):
                entry["source_organism"] = str(item.get("source_organism")).strip()
            if not entry.get("context") and item.get("context"):
                entry["context"] = str(item["context"])

        raw_acts = item.get("biological_activities") or []
        if isinstance(raw_acts, dict):
            raw_acts = [raw_acts]
        seen_acts = {
            (
                str(a.get("target_organism") or "").lower(),
                str(a.get("target_cell_line") or "").lower(),
                str(a.get("activity_type") or "").lower(),
                "" if a.get("value_lower") is None else str(a.get("value_lower")),
                str(a.get("value_operator") or a.get("operator") or ""),
                str(a.get("activity_unit") or a.get("unit") or "").lower(),
                str(a.get("dose_raw") or ""),
            )
            for a in entry["biological_activities"]
        }
        for act in raw_acts:
            if not isinstance(act, dict):
                continue
            val = act.get("value_lower") if act.get("value_lower") is not None else act.get("value")
            unit = str(act.get("activity_unit") or act.get("unit") or "").strip()
            target_org = str(act.get("target_organism") or "").strip()
            target_cell = str(act.get("target_cell_line") or "").strip()
            target = target_org or target_cell
            metric = str(act.get("activity_type") or "").strip()
            group = str(
                act.get("activity_group") or act.get("target_group") or act.get("activity_category") or ""
            ).strip().lower()
            target_group = str(act.get("target_group") or group or "").strip().lower()
            op = str(act.get("value_operator") or act.get("operator") or "").strip()
            dose_raw = str(act.get("dose_raw") or "").strip()
            sig = (
                target_org.lower() or target_cell.lower(),
                target_cell.lower(),
                metric.lower(),
                "" if val is None else str(val),
                op,
                unit.lower(),
                dose_raw,
            )
            if sig in seen_acts or (not target and not metric and val is None):
                continue
            seen_acts.add(sig)

            act_doi = str(act.get("doi") or "").strip() or doc_doi
            act_pmid = str(act.get("pmid") or "").strip() or doc_pmid
            act_ref = str(act.get("reference") or "").strip() or doc_reference

            normalized_act: Dict[str, Any] = {
                "activity_group": group or "antimicrobial",
                "target_group": target_group or group or "antimicrobial",
                "target_organism": target,
                "activity_type": metric,
                "value_lower": val,
                "activity_unit": unit,
                "mechanism_of_action": str(act.get("mechanism_of_action") or "").strip(),
                "doi": act_doi,
                "pmid": act_pmid,
                "reference": act_ref,
            }
            if target_cell:
                normalized_act["target_cell_line"] = target_cell
            if act.get("value_upper") is not None:
                normalized_act["value_upper"] = act.get("value_upper")
            if act.get("value_raw") is not None:
                normalized_act["value_raw"] = act.get("value_raw")
            if op:
                normalized_act["value_operator"] = op
            if act.get("context_sentence"):
                normalized_act["context_sentence"] = act.get("context_sentence")
            if dose_raw:
                normalized_act["dose_raw"] = dose_raw
            if act.get("dose_unit"):
                normalized_act["dose_unit"] = act.get("dose_unit")
            entry["biological_activities"].append(normalized_act)
    return list(by_key.values())


def run_pdf_extraction_pipeline(job_id: str) -> None:
    """
    Executes the full PDF extraction & refinement pipeline synchronously (called by a background
    subprocess or directly in unit tests). Works with either SQLAlchemy or stdlib ``sqlite3``
    so it can run inside the ``sample-extraction`` conda environment too.
    """
    row = _read_job_row(job_id)
    if row is None:
        logger.error(f"PDF extraction job {job_id!r} not found in database.")
        return
    pdf_path = row["pdf_path"]
    filename = row["filename"]
    doc_reference = str(row.get("reference") or "").strip()
    doc_doi = str(row.get("doi") or "").strip() or None
    doc_pmid = str(row.get("pmid") or "").strip() or None
    try:
        from sample.references import extract_reference_identifiers, format_reference_string

        parsed_doi, parsed_pmid = extract_reference_identifiers(doc_reference, doi=doc_doi, pmid=doc_pmid)
        doc_doi = doc_doi or parsed_doi
        doc_pmid = doc_pmid or parsed_pmid
        if doc_doi or doc_pmid:
            doc_reference = format_reference_string(doc_reference, doc_doi, doc_pmid)
    except Exception:
        pass
    _update_job_fields(
        job_id,
        pipeline_status="running",
        current_stage="Parsing PDF text",
    )

    try:
        # Check Redis SHA-256 cache keyed on exact raw PDF bytes before running extraction stages.
        # The cache is keyed on the PDF alone, so it cannot tell that the pipeline producing a
        # stored result has since changed; `bypass_cache` is how a submitter forces a re-run.
        # The lookup is skipped, not the store: the fresh result still replaces the stale entry.
        bypass = bool(row["bypass_cache"]) if "bypass_cache" in row.keys() else False
        pdf_checksum: Optional[str] = None
        cached_refined: Optional[List[Dict[str, Any]]] = None
        try:
            from sample.cache import cache_get, cache_set, clone_cached, sha256_bytes

            with open(pdf_path, "rb") as _pdf_fh:
                pdf_checksum = sha256_bytes(_pdf_fh.read())
            if bypass:
                logger.info(f"Job {job_id}: cache bypass requested; re-running every stage.")
            else:
                cached_entry = cache_get("pdf_extraction", pdf_checksum)
                if isinstance(cached_entry, dict) and isinstance(cached_entry.get("refined_peptides"), list):
                    cached_refined = clone_cached(cached_entry["refined_peptides"])
        except Exception as cache_exc:
            logger.debug(f"Job {job_id}: PDF Redis cache lookup skipped ({cache_exc})")
            cache_set = None  # type: ignore[assignment]

        if cached_refined is not None and pdf_checksum is not None:
            short_hash = pdf_checksum[:12]
            cache_note = f"Loaded from Redis cache (SHA-256: {short_hash}...)."
            for stage_key in (
                "pdf_text_parsing",
                "pdf_table_parsing",
                "known_peptide_search",
                "langextract",
                "llm_refinement",
            ):
                _update_stage(job_id, stage_key, "done", cache_note)
            refined_peptides = _attach_reference_to_candidates(
                cached_refined,
                doc_reference=doc_reference,
                doc_doi=doc_doi,
                doc_pmid=doc_pmid,
            )
        else:
            # 1. PDF Text Parsing
            _update_stage(job_id, "pdf_text_parsing", "running", "Reading PDF text layer...",
                          current_stage="Parsing PDF text")
            from sample.pipeline_runner import extract_text_from_pdf

            extracted_text = extract_text_from_pdf(pdf_path) or ""
            text_path = os.path.splitext(pdf_path)[0] + ".txt"
            with open(text_path, "w", encoding="utf-8") as fh:
                fh.write(extracted_text)

            # Enrich missing DOI/PMID from the paper's header text when not already recorded.
            try:
                from sample.references import extract_reference_identifiers, format_reference_string

                if not doc_doi or not doc_pmid:
                    text_doi, text_pmid = extract_reference_identifiers(extracted_text[:6000])
                    if not doc_doi and text_doi:
                        doc_doi = text_doi
                    if not doc_pmid and text_pmid:
                        doc_pmid = text_pmid
                    if doc_doi or doc_pmid:
                        doc_reference = format_reference_string(doc_reference, doc_doi, doc_pmid)
                        _update_job_fields(
                            job_id,
                            doi=doc_doi,
                            pmid=doc_pmid,
                            reference=doc_reference[:2000],
                        )
            except Exception as ref_exc:
                logger.debug(f"Job {job_id}: header DOI/PMID extraction skipped ({ref_exc})")

            _update_stage(
                job_id, "pdf_text_parsing", "done",
                f"Extracted {len(extracted_text):,} characters of text.",
            )

            # 2. PDF Table Parsing (Docling TableFormer -> pdfplumber fallback)
            _update_stage(job_id, "pdf_table_parsing", "running", "Parsing structured PDF tables...",
                          current_stage="Parsing PDF tables")
            table_records: List[Dict[str, Any]] = []
            table_backend = "none"
            try:
                from sample.docling_tables import extract_tables_from_pdf as docling_tables

                table_records = docling_tables(pdf_path) or []
                if table_records:
                    table_backend = "docling"
            except Exception as exc:
                logger.debug(f"Job {job_id}: docling table extraction unavailable ({exc})")
            if not table_records:
                try:
                    from sample.pdf_tables import extract_tables_from_pdf as plumber_tables

                    table_records = plumber_tables(pdf_path) or []
                    if table_records:
                        table_backend = "pdfplumber"
                except Exception as exc:
                    logger.debug(f"Job {job_id}: pdfplumber table extraction failed ({exc})")
            _update_stage(
                job_id, "pdf_table_parsing", "done",
                f"Found {len(table_records)} table record(s) (backend: {table_backend}).",
            )

            # 3. Known-Peptide Search & NLP/Regex Extraction
            _update_stage(
                job_id, "known_peptide_search", "running",
                "Searching known peptides and syntactic sequence/activity patterns...",
                current_stage="Searching known peptides & NLP extraction",
            )
            from sample.extractor import extract_peptides_from_text

            nlp_peptides = extract_peptides_from_text(extracted_text, doc_id=job_id) or []
            combined_raw: List[Dict[str, Any]] = list(nlp_peptides) + list(table_records)
            _update_stage(
                job_id, "known_peptide_search", "done",
                f"Discovered {len(nlp_peptides)} NLP/known-peptide candidate(s).",
            )

            # 4. LangExtract Structured Extraction
            _update_stage(
                job_id, "langextract", "running",
                "Running LangExtract structured peptide/activity extraction...",
                current_stage="Running LangExtract",
            )
            lang_peptides: List[Dict[str, Any]] = []
            try:
                from sample import langextract_records

                if langextract_records.available() and langextract_records.worth_running(extracted_text):
                    lang_peptides = langextract_records.extract_records_from_text(text_path) or []
                    combined_raw.extend(lang_peptides)
                    _update_stage(
                        job_id, "langextract", "done",
                        f"Recovered {len(lang_peptides)} structured record(s) via LangExtract.",
                    )
                else:
                    reason = (
                        "LangExtract environment not active"
                        if not langextract_records.available()
                        else "Text did not require additional LangExtract pass"
                    )
                    _update_stage(job_id, "langextract", "skipped", reason)
            except Exception as exc:
                logger.warning(f"Job {job_id}: LangExtract pass skipped due to error: {exc}")
                _update_stage(job_id, "langextract", "skipped", f"Skipped ({exc})")

            candidates = _normalize_candidate_list(
                combined_raw,
                doc_reference=doc_reference,
                doc_doi=doc_doi,
                doc_pmid=doc_pmid,
            )

            # 5. LLM Refinement & Strict Output Contract
            _update_stage(
                job_id, "llm_refinement", "running",
                "Applying deterministic schema rules and LLM refinement...",
                current_stage="Running LLM refinement",
            )
            doc_payload = {"metadata": {"source_file": filename, "job_id": job_id}, "peptides": candidates}
            refined_peptides = candidates
            try:
                from sample.revision import revise_document

                try:
                    revised_doc, stats = revise_document(doc_payload, doc_id=job_id, use_llm=True)
                    mode_label = "strict rules + LLM"
                except Exception as llm_exc:
                    logger.info(f"Job {job_id}: LLM refinement unavailable ({llm_exc}); falling back to deterministic contract.")
                    revised_doc, stats = revise_document(doc_payload, doc_id=job_id, use_llm=False)
                    mode_label = "deterministic contract (LLM offline)"
                if isinstance(revised_doc, dict) and isinstance(revised_doc.get("peptides"), list):
                    refined_peptides = _normalize_candidate_list(
                        revised_doc["peptides"],
                        doc_reference=doc_reference,
                        doc_doi=doc_doi,
                        doc_pmid=doc_pmid,
                    )
                elif isinstance(revised_doc, list):
                    refined_peptides = _normalize_candidate_list(
                        revised_doc,
                        doc_reference=doc_reference,
                        doc_doi=doc_doi,
                        doc_pmid=doc_pmid,
                    )
                _update_stage(
                    job_id, "llm_refinement", "done",
                    f"Refined {len(refined_peptides)} peptide candidate(s) ({mode_label}).",
                )
            except Exception as exc:
                logger.warning(f"Job {job_id}: revision stage fell back to normalized candidates ({exc})")
                _update_stage(
                    job_id, "llm_refinement", "done",
                    f"Retained {len(refined_peptides)} normalized candidate(s).",
                )

            # Store clean extraction output in Redis by PDF SHA-256 (no TTL; resets on app restart).
            if pdf_checksum is not None and cache_set is not None:
                try:
                    clean_snapshot = [
                        {k: v for k, v in item.items() if k != "matched_entry_id"}
                        for item in refined_peptides
                    ]
                    cache_set("pdf_extraction", pdf_checksum, {
                        "sha256": pdf_checksum,
                        "refined_peptides": clean_snapshot,
                    })
                except Exception as cache_exc:
                    logger.debug(f"Job {job_id}: PDF Redis cache write skipped ({cache_exc})")

        # 6. Match extracted sequences against existing sAMPle entries
        _update_stage(
            job_id, "database_matching", "running",
            "Checking extracted sequences against existing sAMPle records...",
            current_stage="Matching against existing sAMPle records",
        )
        matched_existing = 0
        novel_count = 0
        for item in refined_peptides:
            seq = item.get("peptide_sequence") or ""
            existing_id = _find_existing_sequence_portable(seq) if seq else None
            item["matched_entry_id"] = existing_id
            if existing_id:
                matched_existing += 1
            else:
                novel_count += 1
        _update_job_fields(
            job_id,
            extracted_json=json.dumps(refined_peptides, ensure_ascii=False),
            pipeline_status="awaiting_admin",
            current_stage="Extraction complete — awaiting administrator review",
        )

        _update_stage(
            job_id, "database_matching", "done",
            f"{matched_existing} matched existing sAMPle entry(ies), {novel_count} novel candidate(s).",
            current_stage="Extraction complete — awaiting administrator review",
            pipeline_status="awaiting_admin",
        )
    except Exception as exc:
        logger.exception(f"PDF extraction pipeline failed for job {job_id}: {exc}")
        row = _read_job_row(job_id)
        if row is not None:
            stages = json.loads(row.get("stages_json") or "[]")
            for st in stages:
                if st.get("status") == "running":
                    st["status"] = "failed"
                    st["detail"] = str(exc)[:300]
            _update_job_fields(
                job_id,
                stages_json=json.dumps(stages),
                pipeline_status="failed",
                current_stage="Extraction failed",
                error=str(exc)[:1000],
            )


def _conda_env_roots() -> List[str]:
    """Candidate directories holding conda/mamba environments on any Linux/macOS host."""
    roots: List[str] = []

    def _add(p: Optional[str]) -> None:
        if p:
            ap = os.path.abspath(os.path.expanduser(p))
            if os.path.isdir(ap) and ap not in roots:
                roots.append(ap)

    # Sibling envs/ directory when running inside .../envs/<env_name>/bin/python (e.g. sample-web)
    exe_parts = os.path.abspath(sys.executable)
    parent_envs = os.path.dirname(os.path.dirname(os.path.dirname(exe_parts)))
    if os.path.basename(parent_envs) == "envs":
        _add(parent_envs)

    # CONDA_ENVS_PATH may list multiple directories separated by os.pathsep
    for entry in (os.environ.get("CONDA_ENVS_PATH") or "").split(os.pathsep):
        _add(entry.strip())

    # Active or base conda prefix
    for var in ("CONDA_PREFIX", "CONDA_PREFIX_1"):
        val = (os.environ.get(var) or "").strip()
        if val:
            _add(os.path.join(val, "envs"))
            parent = os.path.dirname(os.path.abspath(val))
            if os.path.basename(parent) == "envs":
                _add(parent)

    # Locate conda/mamba binary on PATH
    for bin_name in ("conda", "mamba", "micromamba"):
        exe = shutil.which(bin_name)
        if exe:
            base = os.path.dirname(os.path.dirname(os.path.realpath(exe)))
            _add(os.path.join(base, "envs"))

    home = os.path.expanduser("~")
    for env_root in (
        os.path.join(home, "miniconda3", "envs"),
        os.path.join(home, "miniforge3", "envs"),
        os.path.join(home, "mambaforge", "envs"),
        os.path.join(home, "anaconda3", "envs"),
        os.path.join(home, ".conda", "envs"),
        "/opt/conda/envs",
        "/opt/miniconda3/envs",
        "/opt/miniforge3/envs",
        "/usr/local/miniconda3/envs",
    ):
        _add(env_root)
    return roots


def _python_supports_imports(python_exe: str, modules: Sequence[str]) -> bool:
    """Probes whether ``python_exe`` can import every required module."""
    if not python_exe or not os.path.isfile(python_exe):
        return False
    code = "; ".join(f"import {m}" for m in modules)
    try:
        proc = subprocess.run(
            [python_exe, "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=4)
def resolve_pipeline_python(purpose: str = "extraction") -> str:
    """
    Resolves the Python interpreter carrying the extraction / enrichment dependencies on this host.

    Resolution order:
      1. ``SAMPLE_EXTRACTION_PYTHON`` / ``SAMPLE_ENRICHMENT_PYTHON`` or ``SAMPLE_PIPELINE_PYTHON``
      2. ``SAMPLE_EXTRACTION_ENV`` / ``SAMPLE_ENRICHMENT_ENV`` / ``SAMPLE_PIPELINE_ENV`` conda env
      3. ``sample`` conda environment (full monolithic environment with SQLAlchemy + fitz/rdkit)
      4. ``sample-extraction`` (for extraction; works with stdlib ``sqlite3`` even without
         SQLAlchemy!) or ``sample-chem`` (for enrichment)
      5. ``sys.executable`` fallback
    """
    purpose_key = "enrichment" if purpose == "enrichment" else "extraction"
    using_sqlite = _resolved_sqlite_db_path() is not None
    # ``ahocorasick`` is probed for extraction because the extraction subprocess imports
    # sample.nlp, which imports it at module level for the organism/cell-line/peptide-name
    # automata. Leaving it out of the probe let this function hand back an interpreter that
    # satisfied every tested import and then died with "No module named 'ahocorasick'" once the
    # subprocess actually started -- the probe has to cover what the job imports, not just what
    # the database layer needs.
    full_required = (
        ("sqlalchemy", "rdkit")
        if purpose_key == "enrichment"
        else ("sqlalchemy", "fitz", "ahocorasick")
    )
    # For SQLite deployments, extraction skips SQLAlchemy (stdlib sqlite3 handles DB updates),
    # but it still parses the PDF and still builds the automata.
    minimal_required = (
        ("sqlalchemy", "rdkit")
        if purpose_key == "enrichment"
        else (("fitz", "ahocorasick") if using_sqlite else ("sqlalchemy", "fitz", "ahocorasick"))
    )

    env_vars = (
        ("SAMPLE_ENRICHMENT_PYTHON", "SAMPLE_PIPELINE_PYTHON")
        if purpose_key == "enrichment"
        else ("SAMPLE_EXTRACTION_PYTHON", "SAMPLE_PIPELINE_PYTHON")
    )
    for var in env_vars:
        explicit = (os.environ.get(var) or "").strip()
        if explicit and os.path.isfile(explicit):
            return explicit

    preferred_envs: List[str] = []
    for var in (
        "SAMPLE_ENRICHMENT_ENV" if purpose_key == "enrichment" else "SAMPLE_EXTRACTION_ENV",
        "SAMPLE_PIPELINE_ENV",
    ):
        val = (os.environ.get(var) or "").strip()
        if val and val not in preferred_envs:
            preferred_envs.append(val)

    default_envs = ("sample", "sample-chem") if purpose_key == "enrichment" else ("sample", "sample-extraction")
    for name in default_envs:
        if name not in preferred_envs:
            preferred_envs.append(name)

    # First pass: prefer an environment that has both SQLAlchemy and the domain library.
    roots = _conda_env_roots()
    for env_name in preferred_envs:
        for root in roots:
            candidate = os.path.join(root, env_name, "bin", "python")
            if os.path.isfile(candidate) and _python_supports_imports(candidate, full_required):
                logger.info(f"Resolved {purpose_key} pipeline interpreter: {candidate}")
                return candidate

    # Second pass (SQLite extraction): accept sample-extraction with fitz even without SQLAlchemy.
    if minimal_required != full_required:
        for env_name in preferred_envs:
            for root in roots:
                candidate = os.path.join(root, env_name, "bin", "python")
                if os.path.isfile(candidate) and _python_supports_imports(candidate, minimal_required):
                    logger.info(
                        f"Resolved {purpose_key} pipeline interpreter (sqlite3 mode): {candidate}"
                    )
                    return candidate

    logger.warning(
        f"No dedicated conda environment with {minimal_required} found for {purpose_key}; "
        f"falling back to current interpreter {sys.executable}."
    )
    return sys.executable


def _watch_subprocess_exit(
    proc: subprocess.Popen,
    mode: str,
    job_id: str,
    log_path: str,
    python_exe: str,
) -> None:
    """
    Waits for a spawned pipeline subprocess and records a clear failure in the DB if the process
    exits non-zero while leaving the job stuck in ``queued`` / ``running``.
    """
    try:
        rc = proc.wait()
    except Exception:
        return
    if rc == 0:
        return

    tail = ""
    try:
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
                tail = fh.read()[-900:].strip()
    except OSError:
        pass
    err_msg = f"Pipeline subprocess ({python_exe}) exited with code {rc}."
    if tail:
        err_msg = f"{err_msg} Log tail: {tail}"
    logger.error(f"Job {job_id} ({mode}) failed: {err_msg}")
    try:
        row = _read_job_row(job_id)
        if row is None:
            return
        if mode == "extract" and row.get("pipeline_status") in ("queued", "running"):
            _update_job_fields(
                job_id,
                pipeline_status="failed",
                current_stage="Extraction subprocess exited with error",
                error=err_msg[:1000],
            )
        elif mode == "enrich" and row.get("enrichment_status") in ("idle", "running"):
            _update_job_fields(
                job_id,
                enrichment_status="failed",
                error=err_msg[:1000],
            )
    except Exception as exc:
        logger.warning(f"Could not record subprocess exit status for job {job_id}: {exc}")


def _spawn_pipeline_subprocess(mode: str, job_id: str) -> None:
    """
    Launches ``python -m sample.pdf_submissions <mode> <job_id>`` inside the resolved pipeline
    environment with explicit database/upload paths, dedicated logging, and an exit-status watcher.
    """
    purpose = "enrichment" if mode == "enrich" else "extraction"
    python_exe = resolve_pipeline_python(purpose)
    repo_root = _repo_root()

    env = os.environ.copy()
    env_bin = os.path.dirname(os.path.abspath(python_exe))
    env["PATH"] = f"{env_bin}{os.pathsep}{env.get('PATH', '')}"
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pypath}" if existing_pypath else repo_root
    )
    env["PYTHONUNBUFFERED"] = "1"
    # Propagate exact resolved database & upload locations so the child process always opens the
    # same database even when the server was launched from a different working directory.
    db_path = _resolved_sqlite_db_path()
    if db_path:
        env["SAMPLE_DB"] = db_path
    env["SAMPLE_UPLOAD_DIR"] = upload_dir()

    log_path = os.path.join(upload_dir(), f"{job_id}.{mode}.log")
    cmd = [python_exe, "-m", "sample.pdf_submissions", mode, job_id]
    logger.info(f"Spawning {mode} subprocess for job {job_id}: {cmd} (log: {log_path})")
    try:
        log_fh = open(log_path, "ab")
        proc = subprocess.Popen(
            cmd,
            cwd=repo_root,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_fh.close()
        logger.info(f"Started {mode} subprocess pid={proc.pid} for job {job_id}.")
        watcher = threading.Thread(
            target=_watch_subprocess_exit,
            args=(proc, mode, job_id, log_path, python_exe),
            name=f"pdf-watch-{job_id}",
            daemon=True,
        )
        watcher.start()
    except Exception as exc:
        logger.exception(f"Failed to spawn {mode} subprocess for job {job_id}: {exc}")
        updates: Dict[str, Any] = {
            "error": f"Could not launch pipeline subprocess ({python_exe}): {exc}"[:1000]
        }
        if mode == "extract":
            updates["pipeline_status"] = "failed"
            updates["current_stage"] = "Failed to launch extraction environment"
        else:
            updates["enrichment_status"] = "failed"
        _update_job_fields(job_id, **updates)


def launch_extraction_job(job_id: str) -> None:
    """
    Starts the PDF extraction & refinement pipeline in an isolated background subprocess running
    in the full pipeline conda environment (not the narrower ``sample-web`` webserver environment).
    """
    _spawn_pipeline_subprocess("extract", job_id)


def approve_pdf_job(
    session: Session,
    job_id: str,
    admin_username: str,
    *,
    candidates: List[Dict[str, Any]],
    admin_response: Optional[str] = None,
    reference: Optional[str] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
) -> Tuple[PdfSubmissionJob, List[Dict[str, Any]]]:
    """
    Publishes approved extracted peptides/activities (M x N) from a PDF job into ``peptides``
    and ``activities``, linking every activity to its reference (DOI/PMID) and recording whether
    each item merged into an existing sAMPle entry or created a new ``SAMPLE0000XXXXXX`` record.
    """
    job = session.scalars(
        select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
    ).first()
    if job is None:
        raise SubmissionError(f"PDF submission job {job_id!r} not found.")
    if not candidates:
        raise SubmissionError("Select or enter at least one peptide candidate to approve.")

    if reference is not None or doi is not None or pmid is not None:
        resolved_job_ref = resolve_reference_pair(
            session,
            reference=reference if reference is not None else job.reference,
            doi=doi if doi is not None else getattr(job, "doi", None),
            pmid=pmid if pmid is not None else getattr(job, "pmid", None),
            allow_network=False,
        )
        if resolved_job_ref["reference"]:
            job.reference = resolved_job_ref["reference"][:2000]
        job.doi = resolved_job_ref["doi"]
        job.pmid = resolved_job_ref["pmid"]

    job_doi = getattr(job, "doi", None)
    job_pmid = getattr(job, "pmid", None)
    if not job_doi and not job_pmid and job.reference:
        resolved_job_ref = resolve_reference_pair(
            session,
            reference=job.reference,
            allow_network=False,
        )
        job_doi = resolved_job_ref["doi"]
        job_pmid = resolved_job_ref["pmid"]
        if job_doi:
            job.doi = job_doi
        if job_pmid:
            job.pmid = job_pmid

    outcomes: List[Dict[str, Any]] = []
    source_tag = f"PDF submission {job.job_id}"
    attribution = f"{job.reference} (Submitted by {job.submitter_name}, {job.submitter_institution})"

    for item in candidates:
        seq = _clean_sequence(str(item.get("sequence") or item.get("peptide_sequence") or ""))
        if not seq or not _SEQ_RE.match(seq):
            raise SubmissionError(f"Invalid amino acid sequence: {seq!r}.")
        pep_name = str(item.get("peptide_name") or "").strip() or None
        src_org = str(item.get("source_organism") or "").strip() or None
        activities = item.get("biological_activities") or []

        existing_id = find_existing_sequence(session, seq)
        if existing_id:
            entry_id = existing_id
            disposition = "existing_entry"
        else:
            entry_id = _next_entry_id(session)
            disposition = "new_entry"
            first_group = None
            for a in activities:
                if a.get("activity_group"):
                    first_group = str(a["activity_group"]).capitalize()
                    break
            pep = Peptide(
                entry_id=entry_id,
                sequence=seq,
                source="Community PDF submission",
                is_decoy=0,
                Reference=attribution,
                Biological_Activity=first_group,
                source_organism=src_org,
            )
            session.add(pep)
            session.flush()
            length, mw, charge = _estimate_descriptors(seq)
            session.add(
                Descriptor(
                    entry_id=entry_id,
                    sequence_length=length,
                    molecular_weight=mw,
                    charge=charge,
                )
            )
            session.flush()

        if pep_name:
            exists_name = session.scalars(
                select(PeptideName).where(
                    PeptideName.entry_id == entry_id,
                    PeptideName.name == pep_name,
                )
            ).first()
            if exists_name is None:
                session.add(
                    PeptideName(entry_id=entry_id, name=pep_name, source_db=source_tag)
                )

        acts_added = 0
        for act in activities:
            target = str(act.get("target_organism") or act.get("target_cell_line") or "").strip()
            act_type = str(act.get("activity_type") or "").strip() or None
            val_raw = act.get("value_lower") if act.get("value_lower") is not None else act.get("value")
            val_num: Optional[float] = None
            if val_raw is not None and str(val_raw).strip() != "":
                try:
                    val_num = float(str(val_raw).strip())
                except ValueError:
                    val_num = None
            if not target and not act_type and val_num is None:
                continue

            act_ref = str(act.get("reference") or "").strip() or job.reference
            act_doi = str(act.get("doi") or "").strip() or job_doi
            act_pmid = str(act.get("pmid") or "").strip() or job_pmid
            if not (act_ref or act_doi or act_pmid):
                raise SubmissionError("Every activity must be linked to a reference (DOI/PMID).")

            _insert_activity_with_conversions(
                session,
                entry_id=entry_id,
                activity_group=str(act.get("activity_group") or act.get("target_group") or "").strip().lower() or None,
                target_organism=target or None,
                activity_type=act_type,
                value=val_num,
                unit=str(act.get("activity_unit") or act.get("unit") or "").strip() or None,
                mechanism_of_action=str(act.get("mechanism_of_action") or "").strip() or None,
                source_accession=source_tag,
                reference=act_ref,
                doi=act_doi,
                pmid=act_pmid,
                source_db=source_tag,
            )
            acts_added += 1

        if acts_added == 0 and (job.reference or job_doi or job_pmid):
            ensure_activity_reference(
                session,
                entry_id=entry_id,
                activity_id=None,
                reference=job.reference,
                doi=job_doi,
                pmid=job_pmid,
                source_db=source_tag,
            )

        outcomes.append({
            "entry_id": entry_id,
            "sequence": seq,
            "peptide_name": pep_name,
            "disposition": disposition,
            "activities_added": acts_added,
            "enrichment": {
                "descriptors": "queued",
                "structure": "queued",
                "domains_family": "queued",
            },
        })

    job.admin_status = "enriching"
    job.enrichment_status = "running"
    job.admin_response = (
        (admin_response or "").strip()[:2000]
        or f"Approved {len(outcomes)} peptide entry(ies) and queued metadata/structure enrichment."
    )
    job.reviewed_by = admin_username
    job.reviewed_at = _now()
    job.outcomes_json = json.dumps(outcomes, ensure_ascii=False)
    job.current_stage = "Computing descriptors, 3D structure, domains & family..."
    job.updated_at = _now()
    session.flush()
    return job, outcomes


def reject_pdf_job(
    session: Session,
    job_id: str,
    admin_username: str,
    admin_response: Optional[str] = None,
) -> PdfSubmissionJob:
    job = session.scalars(
        select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
    ).first()
    if job is None:
        raise SubmissionError(f"PDF submission job {job_id!r} not found.")
    job.admin_status = "rejected"
    job.enrichment_status = "idle"
    job.admin_response = (
        (admin_response or "").strip()[:2000]
        or "Submission was reviewed and declined by administrators."
    )
    job.reviewed_by = admin_username
    job.reviewed_at = _now()
    job.current_stage = "Reviewed by administrator (declined)"
    job.updated_at = _now()
    session.flush()
    return job


def _compute_rdkit_and_biophysical_descriptors(seq: str) -> Dict[str, Any]:
    length, mw, charge = _estimate_descriptors(seq)
    out: Dict[str, Any] = {
        "sequence_length": length,
        "molecular_weight": mw,
        "charge": charge,
        "logp": None,
        "hydrogen_bond_donors": None,
        "hydrogen_bond_acceptors": None,
    }
    try:
        from sample.descriptors import compute_all_descriptors

        bio = compute_all_descriptors(seq) or {}
        if bio.get("net_charge") is not None:
            out["charge"] = round(float(bio["net_charge"]), 3)
        if bio.get("molecular_weight") is not None:
            out["molecular_weight"] = round(float(bio["molecular_weight"]), 2)
    except Exception:
        pass
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors as RDDesc, Lipinski

        mol = Chem.MolFromSequence(seq)
        if mol is not None:
            out["molecular_weight"] = round(float(RDDesc.MolWt(mol)), 2)
            out["logp"] = round(float(RDDesc.MolLogP(mol)), 3)
            out["hydrogen_bond_donors"] = int(Lipinski.NumHDonors(mol))
            out["hydrogen_bond_acceptors"] = int(Lipinski.NumHAcceptors(mol))
    except Exception:
        pass
    return out


def _scan_pfam_domain(entry_id: str, seq: str, repo_root: str) -> Optional[Tuple[str, str]]:
    """Scans a single sequence against Pfam-A HMMs via hmmsearch when installed."""
    pfam_hmm = os.path.join(repo_root, "data", "pfam", "Pfam-A.hmm")
    if not os.path.isfile(pfam_hmm) or not shutil.which("hmmsearch"):
        return None
    with tempfile.TemporaryDirectory(prefix="sample_pfam_") as tmp:
        fa = os.path.join(tmp, "query.fasta")
        tbl = os.path.join(tmp, "hits.domtbl")
        with open(fa, "w", encoding="utf-8") as fh:
            fh.write(f">{entry_id}\n{seq}\n")
        try:
            subprocess.run(
                ["hmmsearch", "--cut_ga", "--domtblout", tbl, "-o", os.devnull, pfam_hmm, fa],
                check=False,
                timeout=120,
            )
            if os.path.isfile(tbl):
                with open(tbl, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("#") or not line.strip():
                            continue
                        parts = line.split()
                        if len(parts) >= 5:
                            return (parts[4].split(".")[0], parts[3])
        except Exception as exc:
            logger.debug(f"Pfam scan skipped for {entry_id}: {exc}")
    return None


def run_post_approval_enrichment(job_id: str) -> None:
    """
    Computes descriptors, 3D structures (ColabFold PDB + RDKit SDF/SMILES), Pfam domains, and
    family assignment for every approved entry of a PDF submission job.
    """
    from sample.engine import session_scope

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    structures_dir = os.path.join(repo_root, "data", "sample_enriched_release", "structures")

    with session_scope() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None:
            return
        outcomes = json.loads(job.outcomes_json or "[]")

    try:
        for outcome in outcomes:
            entry_id = outcome["entry_id"]
            seq = outcome["sequence"]
            enr = outcome.setdefault("enrichment", {})

            # 1. Descriptors
            try:
                desc_vals = _compute_rdkit_and_biophysical_descriptors(seq)
                with session_scope() as session:
                    desc = session.scalars(
                        select(Descriptor).where(Descriptor.entry_id == entry_id)
                    ).first()
                    if desc is None:
                        desc = Descriptor(entry_id=entry_id)
                        session.add(desc)
                    for k, v in desc_vals.items():
                        if v is not None:
                            setattr(desc, k, v)
                enr["descriptors"] = "done"
            except Exception as exc:
                logger.warning(f"Descriptor enrichment failed for {entry_id}: {exc}")
                enr["descriptors"] = f"error: {exc}"

            # 2. Structure (ColabFold PDB when available + RDKit 3D SDF & SMILES)
            try:
                from sample import folding

                struct_notes = []
                if folding.colabfold_available() and folding.is_foldable(seq):
                    try:
                        folding.fold_sequences([(entry_id, seq)], structure_dir=structures_dir)
                        if os.path.isfile(folding.pdb_path(entry_id, structures_dir)):
                            struct_notes.append("AlphaFold2 PDB")
                    except Exception as fold_exc:
                        logger.warning(f"ColabFold skipped for {entry_id}: {fold_exc}")

                res = folding.derive_sdf_and_smiles(
                    entry_id, sequence=seq, structure_dir=structures_dir
                )
                if res and res.get("sdf"):
                    struct_notes.append("3D SDF")
                if res and res.get("smiles"):
                    with session_scope() as session:
                        pep = session.scalars(
                            select(Peptide).where(Peptide.entry_id == entry_id)
                        ).first()
                        if pep is not None and not (pep.SMILES or "").strip():
                            pep.SMILES = res["smiles"]
                enr["structure"] = ", ".join(struct_notes) if struct_notes else "computed"
            except Exception as exc:
                logger.warning(f"Structure enrichment skipped for {entry_id}: {exc}")
                enr["structure"] = "skipped"

            # 3. Domains (Pfam) & Family Placement
            try:
                fam_id = None
                fam_name = None
                fam_source = None
                pfam_hit = _scan_pfam_domain(entry_id, seq, repo_root)
                if pfam_hit:
                    fam_id, fam_name = pfam_hit
                    fam_source = "Pfam"
                else:
                    families_json = os.path.join(repo_root, "data", "families", "families.json")
                    if os.path.isfile(families_json):
                        from sample import incremental

                        placed = incremental.update_families(
                            {entry_id: seq}, families_json=families_json
                        )
                        assigned = (placed or {}).get(entry_id)
                        if assigned and assigned.get("family_id"):
                            fam_id = assigned["family_id"]
                            fam_name = assigned.get("family_name") or fam_id
                            fam_source = assigned.get("source") or "near_identity"

                if fam_id:
                    with session_scope() as session:
                        existing_fam = session.scalars(
                            select(PeptideFamily).where(PeptideFamily.entry_id == entry_id)
                        ).first()
                        if existing_fam is None:
                            session.add(
                                PeptideFamily(
                                    entry_id=entry_id,
                                    family_id=fam_id,
                                    family_name=fam_name,
                                    source=fam_source,
                                )
                            )
                        else:
                            existing_fam.family_id = fam_id
                            existing_fam.family_name = fam_name
                            existing_fam.source = fam_source
                    enr["domains_family"] = f"{fam_id} ({fam_source})"
                else:
                    enr["domains_family"] = "no Pfam/family hit"
            except Exception as exc:
                logger.warning(f"Domain/family enrichment skipped for {entry_id}: {exc}")
                enr["domains_family"] = "skipped"

        with session_scope() as session:
            job = session.scalars(
                select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
            ).first()
            if job is not None:
                job.outcomes_json = json.dumps(outcomes, ensure_ascii=False)
                job.enrichment_status = "completed"
                job.admin_status = "completed"
                job.current_stage = "Completed — entries published and enriched"
                job.updated_at = _now()
        _update_stage(
            job_id, "enrichment", "done",
            f"Computed descriptors, structure, and domain/family metadata for {len(outcomes)} entry(ies).",
        )
    except Exception as exc:
        logger.exception(f"Post-approval enrichment failed for {job_id}: {exc}")
        with session_scope() as session:
            job = session.scalars(
                select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
            ).first()
            if job is not None:
                stages = json.loads(job.stages_json or "[]")
                for st in stages:
                    if st.get("status") == "running":
                        st["status"] = "failed"
                        st["detail"] = str(exc)[:300]
                job.stages_json = json.dumps(stages)
                job.enrichment_status = "failed"
                job.error = str(exc)[:1000]
                job.updated_at = _now()


def launch_enrichment_job(job_id: str) -> None:
    """
    Starts post-approval enrichment in an isolated background subprocess running in the full
    pipeline conda environment (carrying RDKit, Biopython, HMMER, and ColabFold dispatch).
    """
    _spawn_pipeline_subprocess("enrich", job_id)


def job_to_dict(job: PdfSubmissionJob, *, include_private: bool = False) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "job_id": job.job_id,
        "filename": job.filename,
        "reference": job.reference,
        "doi": getattr(job, "doi", None),
        "pmid": getattr(job, "pmid", None),
        "submitter_name": job.submitter_name,
        "submitter_institution": job.submitter_institution,
        "notes": job.notes,
        "pipeline_status": job.pipeline_status,
        "current_stage": job.current_stage,
        "stages": json.loads(job.stages_json or "[]"),
        "extracted": json.loads(job.extracted_json or "[]"),
        "admin_status": job.admin_status,
        "admin_response": job.admin_response,
        "reviewed_by": job.reviewed_by,
        "reviewed_at": job.reviewed_at,
        "outcomes": json.loads(job.outcomes_json or "[]"),
        "enrichment_status": job.enrichment_status,
        "bypass_cache": int(getattr(job, "bypass_cache", 0) or 0),
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }
    if include_private:
        data["submitter_email"] = job.submitter_email
        data["submitted_by"] = job.submitted_by
        data["pdf_path"] = job.pdf_path
    return data


def count_pdf_jobs(session: Session) -> Dict[str, int]:
    counts = {"pending": 0, "approved": 0, "completed": 0, "rejected": 0, "total": 0}
    rows = session.execute(
        select(PdfSubmissionJob.admin_status, func.count(PdfSubmissionJob.job_id))
        .group_by(PdfSubmissionJob.admin_status)
    ).all()
    for st, n in rows:
        if st in counts:
            counts[st] = int(n)
        counts["total"] += int(n)
    return counts


def list_pdf_jobs(
    session: Session,
    *,
    admin_status: str = "pending",
    query: str = "",
    limit: int = 200,
) -> List[PdfSubmissionJob]:
    stmt = select(PdfSubmissionJob)
    clean = (admin_status or "").strip().lower()
    if clean and clean != "all":
        if clean == "approved":
            stmt = stmt.where(PdfSubmissionJob.admin_status.in_(("approved", "enriching", "completed")))
        else:
            stmt = stmt.where(PdfSubmissionJob.admin_status == clean)
    clean_q = (query or "").strip()
    if clean_q:
        like = f"%{clean_q}%"
        stmt = stmt.where(
            PdfSubmissionJob.job_id.ilike(like)
            | PdfSubmissionJob.filename.ilike(like)
            | PdfSubmissionJob.submitter_name.ilike(like)
            | PdfSubmissionJob.submitter_institution.ilike(like)
            | PdfSubmissionJob.reference.ilike(like)
            | PdfSubmissionJob.doi.ilike(like)
            | PdfSubmissionJob.pmid.ilike(like)
        )
    stmt = stmt.order_by(PdfSubmissionJob.created_at.desc()).limit(max(1, min(int(limit), 500)))
    return list(session.scalars(stmt))


def _cli_main(argv: Sequence[str]) -> int:
    """Subprocess entrypoint: ``python -m sample.pdf_submissions <extract|enrich> <job_id>``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    if len(argv) < 2 or argv[0] not in ("extract", "enrich"):
        sys.stderr.write("Usage: python -m sample.pdf_submissions <extract|enrich> <job_id>\n")
        return 2
    mode, job_id = argv[0], argv[1]
    if mode == "extract":
        run_pdf_extraction_pipeline(job_id)
    else:
        run_post_approval_enrichment(job_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))
