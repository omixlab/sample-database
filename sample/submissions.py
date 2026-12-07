"""
Community data submissions: proposing new peptides (with one or many biological activities) or
new biological activities for existing peptides, staged in ``community_submissions`` for
administrator review and approval.

Every submission and every activity requires:
  * a verifiable literature/patent ``reference`` (DOI and/or PMID),
  * the contributor's ``submitter_name``, and
  * their ``submitter_institution``.

Submissions are never written directly to ``peptides`` or ``activities`` until an authenticated
administrator reviews and approves them via ``/admin/submissions``.
"""
import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from sample.models import (
    Activity,
    ActivityReference,
    BibliographyEntry,
    CommunitySubmission,
    Descriptor,
    Peptide,
    PeptideBibliography,
    PeptideName,
)
from sample.references import (
    Reference,
    extract_doi,
    extract_pmid_strict,
    extract_reference_identifiers,
    format_apa,
    format_reference_string,
)

logger = logging.getLogger("sample.submissions")

SUBMISSION_TYPES: Tuple[str, ...] = ("new_peptide", "new_activity")
SUBMISSION_LABELS: Dict[str, str] = {
    "new_peptide": "New Peptide",
    "new_activity": "New Activity",
}
SUBMISSION_STATUSES: Tuple[str, ...] = ("pending", "approved", "rejected")

_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZOUJ]+$")
_SAMPLE_ID_RE = re.compile(r"^SAMPLE(\d+)$")

# Standard monoisotopic-ish average residue masses (Da) for quick descriptor fill when BioPython
# or RDKit is absent in minimal test environments.
_AA_WEIGHTS: Dict[str, float] = {
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14,
    "E": 129.12, "Q": 128.13, "G": 57.05, "H": 137.14, "I": 113.16,
    "L": 113.16, "K": 128.17, "M": 131.20, "F": 147.18, "P": 97.12,
    "S": 87.08, "T": 101.11, "W": 186.21, "Y": 163.18, "V": 99.13,
}


class SubmissionError(Exception):
    """A rejected community submission or review action."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _clean_sequence(seq: str) -> str:
    return re.sub(r"\s+", "", (seq or "")).upper()


def _estimate_descriptors(sequence: str) -> Tuple[int, float, float]:
    """Computes (sequence_length, molecular_weight, net_charge_pH7) cleanly without heavy deps."""
    clean = _clean_sequence(sequence)
    length = len(clean)
    mw = 18.015 + sum(_AA_WEIGHTS.get(ch, 110.0) for ch in clean)
    pos = clean.count("K") + clean.count("R") + 0.1 * clean.count("H")
    neg = clean.count("D") + clean.count("E")
    charge = round(pos - neg, 2)
    return length, round(mw, 2), charge


def _next_entry_id(session: Session) -> str:
    """Allocates the next sequential ``SAMPLE0000XXXXXX`` identifier, ignoring decoy ids."""
    max_num = 0
    for (eid,) in session.execute(
        select(Peptide.entry_id).where(Peptide.entry_id.like("SAMPLE%"))
    ):
        m = _SAMPLE_ID_RE.match(str(eid or ""))
        if m:
            num = int(m.group(1))
            if num > max_num:
                max_num = num
    return f"SAMPLE{max_num + 1:010d}"


def resolve_reference_pair(
    session: Optional[Session],
    *,
    reference: Optional[str] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    allow_network: Optional[bool] = None,
) -> Dict[str, Optional[str]]:
    """
    Extracts and resolves ``doi``, ``pmid``, and canonical ``reference`` text.
    If only a DOI or only a PMID is supplied, checks local bibliography / cache (and, when
    permitted, NCBI/CrossRef) to fill the counterpart.
    """
    clean_doi, clean_pmid = extract_reference_identifiers(reference, doi=doi, pmid=pmid)
    clean_ref = (reference or "").strip()

    if allow_network is None:
        offline = os.environ.get("SAMPLE_REFERENCE_LOOKUP_OFFLINE", "").strip().lower()
        allow_network = offline not in ("1", "true", "yes")

    if (clean_doi and not clean_pmid) or (clean_pmid and not clean_doi):
        try:
            from sample.crossref import lookup_identifier_pair

            info = lookup_identifier_pair(
                doi=clean_doi,
                pmid=clean_pmid,
                query=clean_ref or None,
                allow_network=bool(allow_network),
                timeout=2.0,
                session=session,
            )
            clean_doi = info.get("doi") or clean_doi
            clean_pmid = info.get("pmid") or clean_pmid
            if not clean_ref and info.get("reference"):
                clean_ref = str(info["reference"])
        except Exception as exc:
            logger.debug(f"Reference pair lookup skipped: {exc}")

    formatted = format_reference_string(clean_ref, clean_doi, clean_pmid)
    return {
        "doi": clean_doi,
        "pmid": clean_pmid,
        "reference": formatted or clean_ref,
    }


def _normalize_activity_item(
    raw: Dict[str, Any],
    *,
    session: Optional[Session] = None,
    default_reference: str = "",
    default_doi: Optional[str] = None,
    default_pmid: Optional[str] = None,
    require_target: bool = False,
    allow_network: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """
    Validates and normalizes a single biological activity dict, ensuring it is linked to
    a reference (DOI / PMID / citation). Returns ``None`` if the row is completely empty.
    """
    group = str(raw.get("activity_group") or raw.get("activity_category") or "").strip().lower()[:64] or None
    target = str(raw.get("target_organism") or raw.get("target_cell_line") or "").strip()[:255] or None
    metric = str(raw.get("activity_type") or "").strip()[:64] or None
    unit = str(raw.get("unit") or raw.get("activity_unit") or "").strip()[:32] or None
    moa = str(raw.get("mechanism_of_action") or "").strip()[:2000] or None

    raw_val = raw.get("value") if raw.get("value") is not None else raw.get("value_lower")
    parsed_val: Optional[float] = None
    if raw_val is not None and str(raw_val).strip() != "":
        try:
            parsed_val = float(str(raw_val).strip())
        except ValueError as exc:
            raise SubmissionError(f"Activity value {raw_val!r} must be a valid number.") from exc

    has_measurement = any(v is not None for v in (group, target, metric, parsed_val, unit, moa))
    if not has_measurement:
        return None

    if require_target and not target:
        raise SubmissionError("Target organism / cell line is required for every activity.")
    if require_target and not group and not metric:
        raise SubmissionError("Please specify an activity group or assay metric (e.g., MIC, IC50).")

    act_ref_in = str(raw.get("reference") or "").strip()
    act_doi_in = str(raw.get("doi") or "").strip() or None
    act_pmid_in = str(raw.get("pmid") or "").strip() or None

    # Only call network resolution if this activity carries its own distinct identifier;
    # otherwise reuse the already-resolved submission-level reference.
    if act_ref_in or act_doi_in or act_pmid_in:
        resolved = resolve_reference_pair(
            session,
            reference=act_ref_in or default_reference,
            doi=act_doi_in or default_doi,
            pmid=act_pmid_in or default_pmid,
            allow_network=allow_network,
        )
    else:
        resolved = {
            "doi": default_doi,
            "pmid": default_pmid,
            "reference": default_reference,
        }

    if not (resolved["reference"] or resolved["doi"] or resolved["pmid"]):
        raise SubmissionError(
            "Every activity must be linked to a reference (DOI, PMID, or citation)."
        )

    return {
        "activity_group": group,
        "target_organism": target,
        "activity_type": metric,
        "value": parsed_val,
        "unit": unit,
        "mechanism_of_action": moa,
        "doi": resolved["doi"],
        "pmid": resolved["pmid"],
        "reference": resolved["reference"],
    }


def _parse_activities_input(
    activities: Optional[Sequence[Dict[str, Any]]] = None,
    activities_json: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    if activities is not None:
        if not isinstance(activities, (list, tuple)):
            raise SubmissionError("Activities payload must be a list.")
        return [dict(a) for a in activities if isinstance(a, dict)]
    if activities_json is not None and str(activities_json).strip():
        try:
            parsed = json.loads(str(activities_json))
        except ValueError as exc:
            raise SubmissionError(f"Invalid activities JSON: {exc}") from exc
        if not isinstance(parsed, list):
            raise SubmissionError("activities_json must be a JSON array.")
        return [dict(a) for a in parsed if isinstance(a, dict)]
    return None


def get_submission_activities(sub: CommunitySubmission) -> List[Dict[str, Any]]:
    """
    Returns the normalized list of activity dicts for a :class:`CommunitySubmission`,
    falling back to its legacy single-activity columns when ``activities_json`` is absent.
    """
    raw_json = getattr(sub, "activities_json", None)
    if raw_json:
        try:
            items = json.loads(raw_json)
            if isinstance(items, list):
                out: List[Dict[str, Any]] = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    item_doi = it.get("doi") or getattr(sub, "doi", None)
                    item_pmid = it.get("pmid") or getattr(sub, "pmid", None)
                    item_ref = it.get("reference") or sub.reference
                    out.append({
                        "activity_group": it.get("activity_group"),
                        "target_organism": it.get("target_organism"),
                        "activity_type": it.get("activity_type"),
                        "value": it.get("value"),
                        "unit": it.get("unit"),
                        "mechanism_of_action": it.get("mechanism_of_action"),
                        "doi": item_doi,
                        "pmid": item_pmid,
                        "reference": item_ref,
                    })
                return out
        except ValueError:
            pass

    if any(
        getattr(sub, k) is not None
        for k in ("activity_group", "target_organism", "activity_type", "value", "unit", "mechanism_of_action")
    ):
        return [{
            "activity_group": sub.activity_group,
            "target_organism": sub.target_organism,
            "activity_type": sub.activity_type,
            "value": sub.value,
            "unit": sub.unit,
            "mechanism_of_action": sub.mechanism_of_action,
            "doi": getattr(sub, "doi", None),
            "pmid": getattr(sub, "pmid", None),
            "reference": sub.reference,
        }]
    return []


def create_submission(
    session: Session,
    *,
    submission_type: str,
    reference: str = "",
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    submitter_name: str,
    submitter_institution: str,
    submitter_email: Optional[str] = None,
    entry_id: Optional[str] = None,
    sequence: Optional[str] = None,
    peptide_name: Optional[str] = None,
    source_organism: Optional[str] = None,
    smiles: Optional[str] = None,
    activity_group: Optional[str] = None,
    target_organism: Optional[str] = None,
    activity_type: Optional[str] = None,
    value: Optional[Any] = None,
    unit: Optional[str] = None,
    mechanism_of_action: Optional[str] = None,
    activities: Optional[Sequence[Dict[str, Any]]] = None,
    activities_json: Optional[str] = None,
    notes: Optional[str] = None,
    submitted_by: Optional[str] = None,
    allow_network_lookup: Optional[bool] = None,
) -> CommunitySubmission:
    """
    Validates and stores a pending community submission (supporting multiple biological
    activities, each linked to a DOI/PMID reference) for administrator review.
    """
    clean_type = (submission_type or "").strip().lower()
    if clean_type not in SUBMISSION_TYPES:
        raise SubmissionError("Submission type must be 'new_peptide' or 'new_activity'.")

    resolved_ref = resolve_reference_pair(
        session,
        reference=reference,
        doi=doi,
        pmid=pmid,
        allow_network=allow_network_lookup,
    )
    clean_ref = (resolved_ref["reference"] or "").strip()
    clean_doi = resolved_ref["doi"]
    clean_pmid = resolved_ref["pmid"]

    raw_activities = _parse_activities_input(activities=activities, activities_json=activities_json)

    # Allow a caller to supply references only on individual activities when submitting multi-activity payloads,
    # synthesizing a top-level reference summary from them if top-level reference is blank.
    if not clean_ref and raw_activities:
        first_act_refs = [
            format_reference_string(
                str(a.get("reference") or ""),
                extract_doi(a.get("doi")) or extract_doi(a.get("reference")),
                extract_pmid_strict(a.get("pmid")) or extract_pmid_strict(a.get("reference")),
            )
            for a in raw_activities
            if isinstance(a, dict)
        ]
        first_act_refs = [r for r in first_act_refs if r]
        if first_act_refs:
            clean_ref = first_act_refs[0]
            clean_doi, clean_pmid = extract_reference_identifiers(clean_ref)

    if not clean_ref:
        raise SubmissionError("A literature or patent reference (DOI, PMID, or citation) is required.")
    if len(clean_ref) > 2000:
        raise SubmissionError("Reference text is too long (maximum 2000 characters).")

    clean_name = (submitter_name or "").strip()
    if not clean_name:
        raise SubmissionError("Your name is required.")
    if len(clean_name) > 128:
        raise SubmissionError("Submitter name is too long (maximum 128 characters).")

    clean_inst = (submitter_institution or "").strip()
    if not clean_inst:
        raise SubmissionError("Your institution / affiliation is required.")
    if len(clean_inst) > 255:
        raise SubmissionError("Institution name is too long (maximum 255 characters).")

    clean_email = (submitter_email or "").strip()[:255] or None
    if clean_email and ("@" not in clean_email or " " in clean_email):
        raise SubmissionError("Please enter a valid email address or leave it blank.")

    clean_entry = (entry_id or "").strip() or None
    clean_seq = _clean_sequence(sequence or "") or None
    clean_pep_name = (peptide_name or "").strip()[:255] or None
    clean_src_org = (source_organism or "").strip()[:255] or None
    clean_smiles = (smiles or "").strip()[:2000] or None
    clean_notes = (notes or "").strip()[:4000] or None

    if raw_activities is None:
        raw_activities = [{
            "activity_group": activity_group,
            "target_organism": target_organism,
            "activity_type": activity_type,
            "value": value,
            "unit": unit,
            "mechanism_of_action": mechanism_of_action,
            "doi": clean_doi,
            "pmid": clean_pmid,
            "reference": clean_ref,
        }]

    normalized_activities: List[Dict[str, Any]] = []
    for raw_act in raw_activities:
        norm = _normalize_activity_item(
            raw_act,
            session=session,
            default_reference=clean_ref,
            default_doi=clean_doi,
            default_pmid=clean_pmid,
            require_target=(clean_type == "new_activity"),
            allow_network=allow_network_lookup,
        )
        if norm is not None:
            normalized_activities.append(norm)

    if clean_type == "new_peptide":
        if not clean_seq or len(clean_seq) < 2:
            raise SubmissionError("A valid amino acid sequence (at least 2 residues) is required.")
        if not _SEQ_RE.match(clean_seq):
            raise SubmissionError(
                "Peptide sequence must contain standard one-letter amino acid characters only."
            )
        clean_entry = None
    else:
        if not clean_entry:
            raise SubmissionError("An existing peptide Entry ID is required for a new activity.")
        pep = session.scalars(
            select(Peptide).where(Peptide.entry_id == clean_entry)
        ).first()
        if pep is None or bool(pep.is_decoy):
            raise SubmissionError(f"No peptide with id {clean_entry!r}.")
        if not normalized_activities:
            raise SubmissionError("At least one biological activity with a target organism is required.")
        clean_seq = pep.sequence

    first_act = normalized_activities[0] if normalized_activities else {}
    sub = CommunitySubmission(
        submission_type=clean_type,
        entry_id=clean_entry,
        sequence=clean_seq,
        peptide_name=clean_pep_name,
        source_organism=clean_src_org,
        smiles=clean_smiles,
        activity_group=first_act.get("activity_group"),
        target_organism=first_act.get("target_organism"),
        activity_type=first_act.get("activity_type"),
        value=first_act.get("value"),
        unit=first_act.get("unit"),
        mechanism_of_action=first_act.get("mechanism_of_action"),
        reference=clean_ref,
        doi=clean_doi,
        pmid=clean_pmid,
        activities_json=json.dumps(normalized_activities, ensure_ascii=False),
        submitter_name=clean_name,
        submitter_institution=clean_inst,
        submitter_email=clean_email,
        submitted_by=(submitted_by or "").strip()[:64] or None,
        notes=clean_notes,
        status="pending",
        created_at=_now(),
    )
    session.add(sub)
    session.flush()
    logger.info(
        f"Community submission #{sub.id} ({clean_type}, {len(normalized_activities)} activity/ies) "
        f"received from {clean_name!r} ({clean_inst!r})."
    )
    return sub


def count_submissions(session: Session) -> Dict[str, int]:
    counts = {s: 0 for s in SUBMISSION_STATUSES}
    rows = session.execute(
        select(CommunitySubmission.status, func.count(CommunitySubmission.id))
        .group_by(CommunitySubmission.status)
    ).all()
    for status, total in rows:
        if status in counts:
            counts[status] = int(total)
    counts["total"] = sum(counts.values())
    return counts


def list_submissions(
    session: Session,
    *,
    status: str = "pending",
    submission_type: str = "",
    query: str = "",
    limit: int = 200,
) -> List[CommunitySubmission]:
    stmt = select(CommunitySubmission)
    clean_status = (status or "").strip().lower()
    if clean_status and clean_status != "all" and clean_status in SUBMISSION_STATUSES:
        stmt = stmt.where(CommunitySubmission.status == clean_status)
    clean_type = (submission_type or "").strip().lower()
    if clean_type in SUBMISSION_TYPES:
        stmt = stmt.where(CommunitySubmission.submission_type == clean_type)
    clean_q = (query or "").strip()
    if clean_q:
        like = f"%{clean_q}%"
        stmt = stmt.where(
            CommunitySubmission.entry_id.ilike(like)
            | CommunitySubmission.sequence.ilike(like)
            | CommunitySubmission.peptide_name.ilike(like)
            | CommunitySubmission.target_organism.ilike(like)
            | CommunitySubmission.submitter_name.ilike(like)
            | CommunitySubmission.submitter_institution.ilike(like)
            | CommunitySubmission.reference.ilike(like)
            | CommunitySubmission.doi.ilike(like)
            | CommunitySubmission.pmid.ilike(like)
            | CommunitySubmission.activities_json.ilike(like)
        )
    stmt = stmt.order_by(CommunitySubmission.id.desc()).limit(max(1, min(int(limit), 1000)))
    return list(session.scalars(stmt))


def get_submission(session: Session, submission_id: int) -> Optional[CommunitySubmission]:
    return session.scalars(
        select(CommunitySubmission).where(CommunitySubmission.id == int(submission_id))
    ).first()


def find_existing_sequence(session: Session, sequence: Optional[str]) -> Optional[str]:
    """Returns an existing non-decoy ``entry_id`` matching ``sequence``, or ``None``."""
    clean = _clean_sequence(sequence or "")
    if not clean:
        return None
    row = session.scalars(
        select(Peptide).where(Peptide.sequence == clean, Peptide.is_decoy == 0)
    ).first()
    return row.entry_id if row is not None else None


def _ensure_bibliography_tables(session: Session) -> None:
    bind = session.get_bind()
    for tbl in (
        BibliographyEntry.__table__,
        PeptideBibliography.__table__,
        ActivityReference.__table__,
    ):
        tbl.create(bind=bind, checkfirst=True)


def ensure_activity_reference(
    session: Session,
    *,
    entry_id: str,
    activity_id: Optional[int] = None,
    reference: Optional[str] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    source_db: str = "Community submission",
) -> Optional[BibliographyEntry]:
    """
    Ensures a :class:`BibliographyEntry` exists for the given reference / DOI / PMID and links
    it to ``entry_id`` in ``peptide_bibliography`` and (when ``activity_id`` is provided) to
    ``activity_id`` in ``activity_references``.
    """
    clean_doi, clean_pmid = extract_reference_identifiers(reference, doi=doi, pmid=pmid)
    clean_ref = format_reference_string(reference, clean_doi, clean_pmid)
    if not (clean_doi or clean_pmid or clean_ref):
        return None

    _ensure_bibliography_tables(session)

    if clean_doi:
        ref_key = f"doi:{clean_doi}"
    elif clean_pmid:
        ref_key = f"pmid:{clean_pmid}"
    else:
        digest = hashlib.sha256(clean_ref.encode("utf-8")).hexdigest()[:24]
        ref_key = f"ref:{digest}"

    bib: Optional[BibliographyEntry] = None
    if clean_doi:
        bib = session.scalars(
            select(BibliographyEntry).where(func.lower(BibliographyEntry.doi) == clean_doi.lower())
        ).first()
    if bib is None and clean_pmid:
        bib = session.scalars(
            select(BibliographyEntry).where(BibliographyEntry.pmid == clean_pmid)
        ).first()
    if bib is None:
        bib = session.scalars(
            select(BibliographyEntry).where(BibliographyEntry.ref_key == ref_key)
        ).first()

    url = (
        f"https://doi.org/{clean_doi}"
        if clean_doi
        else (f"https://pubmed.ncbi.nlm.nih.gov/{clean_pmid}/" if clean_pmid else None)
    )

    if bib is None:
        apa = clean_ref or (f"DOI: {clean_doi}" if clean_doi else f"PMID: {clean_pmid}")
        # Best-effort metadata hydration from local cache (no network wait)
        title = None
        journal = None
        year = None
        authors_str = None
        if clean_doi or clean_pmid:
            try:
                from sample.crossref import lookup_identifier_pair

                info = lookup_identifier_pair(
                    doi=clean_doi,
                    pmid=clean_pmid,
                    allow_network=False,
                    session=session,
                )
                if info.get("doi") and not clean_doi:
                    clean_doi = info["doi"]
                if info.get("pmid") and not clean_pmid:
                    clean_pmid = info["pmid"]
                title = info.get("title")
                journal = info.get("journal")
                year = info.get("year")
                if info.get("authors"):
                    authors_str = "; ".join(info["authors"])
                if info.get("apa"):
                    apa = info["apa"]
                if info.get("url"):
                    url = info["url"]
            except Exception:
                pass

        bib = BibliographyEntry(
            ref_key=ref_key,
            pmid=clean_pmid,
            doi=clean_doi,
            title=title,
            authors=authors_str,
            journal=journal,
            year=year,
            apa=apa,
            url=url,
            source_db=source_db,
        )
        session.add(bib)
        session.flush()
    else:
        if clean_doi and not bib.doi:
            bib.doi = clean_doi
        if clean_pmid and not bib.pmid:
            bib.pmid = clean_pmid
        if url and not bib.url:
            bib.url = url
        session.flush()

    existing_pb = session.scalars(
        select(PeptideBibliography).where(
            PeptideBibliography.peptide_id == entry_id,
            PeptideBibliography.reference_id == bib.id,
        )
    ).first()
    if existing_pb is None:
        session.add(PeptideBibliography(peptide_id=entry_id, reference_id=bib.id))

    if activity_id is not None:
        existing_ar = session.scalars(
            select(ActivityReference).where(
                ActivityReference.activity_id == int(activity_id),
                ActivityReference.reference_id == bib.id,
            )
        ).first()
        if existing_ar is None:
            session.add(ActivityReference(activity_id=int(activity_id), reference_id=bib.id))
    session.flush()
    return bib


def _insert_activity_with_conversions(
    session: Session,
    *,
    entry_id: str,
    activity_group: Optional[str],
    target_organism: Optional[str],
    activity_type: Optional[str],
    value: Optional[float],
    unit: Optional[str],
    mechanism_of_action: Optional[str],
    source_accession: str,
    reference: Optional[str] = None,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    source_db: str = "Community submission",
) -> Activity:
    act = Activity(
        entry_id=entry_id,
        activity_group=activity_group,
        target_organism=target_organism,
        activity_type=activity_type,
        value=value,
        unit=unit,
        mechanism_of_action=mechanism_of_action,
        source_accession=source_accession,
    )
    session.add(act)
    session.flush()

    # Recompute pipeline-materialized concentration columns if present in the database.
    try:
        cols = {c["name"] for c in inspect(session.get_bind()).get_columns("activities")}
    except Exception:
        cols = set()
    if {"value_mM", "value_ug_ml", "potency"}.issubset(cols) and value is not None and unit:
        desc = session.scalars(
            select(Descriptor).where(Descriptor.entry_id == entry_id)
        ).first()
        mw = desc.molecular_weight if desc is not None else None
        try:
            from sample.concentration import concentration_conversions

            conv = concentration_conversions(float(value), unit, mw)
            session.execute(
                text(
                    "UPDATE activities SET value_mM = :mM, value_ug_ml = :ug, potency = :pot "
                    "WHERE id = :aid"
                ),
                {"mM": conv["mM"], "ug": conv["ug_ml"], "pot": conv["potency"], "aid": int(act.id)},
            )
        except Exception:
            pass

    if reference or doi or pmid:
        ensure_activity_reference(
            session,
            entry_id=entry_id,
            activity_id=int(act.id),
            reference=reference,
            doi=doi,
            pmid=pmid,
            source_db=source_db,
        )
    return act


def approve_submission(
    session: Session,
    submission_id: int,
    admin_username: str,
    *,
    updates: Optional[Dict[str, str]] = None,
    review_note: Optional[str] = None,
) -> Tuple[CommunitySubmission, str]:
    """
    Approves a pending submission and publishes the new peptide and/or all submitted biological
    activities into the live database tables, linking every activity to its reference (DOI/PMID).

    :returns: ``(updated_submission, target_entry_id)``.
    """
    sub = get_submission(session, submission_id)
    if sub is None:
        raise SubmissionError(f"Submission #{submission_id} not found.")
    if sub.status == "approved":
        raise SubmissionError(f"Submission #{submission_id} has already been approved.")

    # Allow the reviewing administrator to polish submitted fields before publishing.
    if updates:
        if "sequence" in updates and updates["sequence"].strip():
            sub.sequence = _clean_sequence(updates["sequence"])
        for attr in (
            "peptide_name", "source_organism", "smiles", "activity_group",
            "target_organism", "activity_type", "unit", "mechanism_of_action",
            "reference", "doi", "pmid",
        ):
            if attr in updates:
                val = str(updates[attr] or "").strip()
                if attr == "reference" and not val and not str(updates.get("doi") or "").strip() and not str(updates.get("pmid") or "").strip():
                    raise SubmissionError("Reference cannot be empty.")
                setattr(sub, attr, val or None)
        if "value" in updates:
            raw_v = str(updates["value"] or "").strip()
            if raw_v == "":
                sub.value = None
            else:
                try:
                    sub.value = float(raw_v)
                except ValueError as exc:
                    raise SubmissionError(f"Activity value {raw_v!r} must be numeric.") from exc

        resolved = resolve_reference_pair(
            session,
            reference=sub.reference or "",
            doi=getattr(sub, "doi", None),
            pmid=getattr(sub, "pmid", None),
            allow_network=False,
        )
        sub.doi = resolved["doi"]
        sub.pmid = resolved["pmid"]
        if resolved["reference"]:
            sub.reference = resolved["reference"]

    # Determine the final list of activities to publish.
    if updates and "activities_json" in updates and str(updates["activities_json"] or "").strip():
        raw_acts = _parse_activities_input(activities_json=updates["activities_json"]) or []
        activities_to_publish: List[Dict[str, Any]] = []
        for raw_act in raw_acts:
            norm = _normalize_activity_item(
                raw_act,
                session=session,
                default_reference=sub.reference,
                default_doi=getattr(sub, "doi", None),
                default_pmid=getattr(sub, "pmid", None),
                require_target=(sub.submission_type == "new_activity"),
                allow_network=False,
            )
            if norm is not None:
                activities_to_publish.append(norm)
        sub.activities_json = json.dumps(activities_to_publish, ensure_ascii=False)
        if activities_to_publish:
            first_a = activities_to_publish[0]
            sub.activity_group = first_a.get("activity_group")
            sub.target_organism = first_a.get("target_organism")
            sub.activity_type = first_a.get("activity_type")
            sub.value = first_a.get("value")
            sub.unit = first_a.get("unit")
            sub.mechanism_of_action = first_a.get("mechanism_of_action")
    elif updates and any(
        k in updates for k in ("activity_group", "target_organism", "activity_type", "value", "unit", "mechanism_of_action")
    ) and len(get_submission_activities(sub)) <= 1:
        # Legacy single-activity edit form
        single = _normalize_activity_item(
            {
                "activity_group": sub.activity_group,
                "target_organism": sub.target_organism,
                "activity_type": sub.activity_type,
                "value": sub.value,
                "unit": sub.unit,
                "mechanism_of_action": sub.mechanism_of_action,
                "doi": getattr(sub, "doi", None),
                "pmid": getattr(sub, "pmid", None),
                "reference": sub.reference,
            },
            session=session,
            default_reference=sub.reference,
            default_doi=getattr(sub, "doi", None),
            default_pmid=getattr(sub, "pmid", None),
            require_target=(sub.submission_type == "new_activity"),
            allow_network=False,
        )
        activities_to_publish = [single] if single is not None else []
        sub.activities_json = json.dumps(activities_to_publish, ensure_ascii=False)
    else:
        activities_to_publish = get_submission_activities(sub)

    source_tag = f"Community submission #{sub.id}"
    attribution = f"{sub.reference} (Submitted by {sub.submitter_name}, {sub.submitter_institution})"

    if sub.submission_type == "new_peptide":
        clean_seq = _clean_sequence(sub.sequence or "")
        if not clean_seq or not _SEQ_RE.match(clean_seq):
            raise SubmissionError("Cannot publish: peptide sequence is invalid.")
        existing_id = find_existing_sequence(session, clean_seq)
        if existing_id:
            target_id = existing_id
        else:
            target_id = _next_entry_id(session)
            first_group = None
            for act in activities_to_publish:
                if act.get("activity_group"):
                    first_group = str(act["activity_group"]).capitalize()
                    break
            pep = Peptide(
                entry_id=target_id,
                sequence=clean_seq,
                SMILES=sub.smiles,
                source="Community submission",
                is_decoy=0,
                Reference=attribution,
                Biological_Activity=first_group or (
                    (sub.activity_group or "").capitalize() or None
                ),
                source_organism=sub.source_organism,
            )
            session.add(pep)
            session.flush()
            length, mw, charge = _estimate_descriptors(clean_seq)
            session.add(
                Descriptor(
                    entry_id=target_id,
                    sequence_length=length,
                    molecular_weight=mw,
                    charge=charge,
                )
            )
            session.flush()
        if sub.peptide_name:
            exists_name = session.scalars(
                select(PeptideName).where(
                    PeptideName.entry_id == target_id,
                    PeptideName.name == sub.peptide_name,
                )
            ).first()
            if exists_name is None:
                session.add(
                    PeptideName(
                        entry_id=target_id,
                        name=sub.peptide_name,
                        source_db=source_tag,
                    )
                )
        for act in activities_to_publish:
            act_ref = act.get("reference") or sub.reference
            act_doi = act.get("doi") or getattr(sub, "doi", None)
            act_pmid = act.get("pmid") or getattr(sub, "pmid", None)
            if not (act_ref or act_doi or act_pmid):
                raise SubmissionError("Every activity must be linked to a reference (DOI/PMID).")
            _insert_activity_with_conversions(
                session,
                entry_id=target_id,
                activity_group=act.get("activity_group"),
                target_organism=act.get("target_organism"),
                activity_type=act.get("activity_type"),
                value=act.get("value"),
                unit=act.get("unit"),
                mechanism_of_action=act.get("mechanism_of_action"),
                source_accession=source_tag,
                reference=act_ref,
                doi=act_doi,
                pmid=act_pmid,
                source_db=source_tag,
            )
        if not activities_to_publish and (sub.reference or getattr(sub, "doi", None) or getattr(sub, "pmid", None)):
            ensure_activity_reference(
                session,
                entry_id=target_id,
                activity_id=None,
                reference=sub.reference,
                doi=getattr(sub, "doi", None),
                pmid=getattr(sub, "pmid", None),
                source_db=source_tag,
            )
        sub.entry_id = target_id
    else:
        target_id = (sub.entry_id or "").strip()
        pep = session.scalars(select(Peptide).where(Peptide.entry_id == target_id)).first()
        if pep is None or bool(pep.is_decoy):
            raise SubmissionError(f"Target peptide {target_id!r} no longer exists.")
        if not activities_to_publish:
            raise SubmissionError("Target organism / cell line is required to publish an activity.")
        for act in activities_to_publish:
            if not act.get("target_organism"):
                raise SubmissionError("Target organism / cell line is required to publish an activity.")
            act_ref = act.get("reference") or sub.reference
            act_doi = act.get("doi") or getattr(sub, "doi", None)
            act_pmid = act.get("pmid") or getattr(sub, "pmid", None)
            if not (act_ref or act_doi or act_pmid):
                raise SubmissionError("Every activity must be linked to a reference (DOI/PMID).")
            _insert_activity_with_conversions(
                session,
                entry_id=target_id,
                activity_group=act.get("activity_group"),
                target_organism=act.get("target_organism"),
                activity_type=act.get("activity_type"),
                value=act.get("value"),
                unit=act.get("unit"),
                mechanism_of_action=act.get("mechanism_of_action"),
                source_accession=source_tag,
                reference=act_ref,
                doi=act_doi,
                pmid=act_pmid,
                source_db=source_tag,
            )

    sub.status = "approved"
    sub.reviewed_by = admin_username
    sub.reviewed_at = _now()
    sub.review_note = (review_note or "").strip()[:2000] or f"Approved and published to {target_id}."
    session.flush()
    logger.info(
        f"Admin {admin_username!r} approved submission #{sub.id} ({sub.submission_type}, "
        f"{len(activities_to_publish)} activity/ies) -> {target_id}."
    )
    return sub, target_id


def reject_submission(
    session: Session,
    submission_id: int,
    admin_username: str,
    review_note: Optional[str] = None,
) -> CommunitySubmission:
    sub = get_submission(session, submission_id)
    if sub is None:
        raise SubmissionError(f"Submission #{submission_id} not found.")
    sub.status = "rejected"
    sub.reviewed_by = admin_username
    sub.reviewed_at = _now()
    sub.review_note = (review_note or "").strip()[:2000] or None
    session.flush()
    logger.info(f"Admin {admin_username!r} rejected submission #{sub.id}.")
    return sub
