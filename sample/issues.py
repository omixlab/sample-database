"""
User-reported issue tracking and admin correction helpers.

Public visitors browsing a peptide page can flag a potential problem on the peptide record,
its metadata (names, source organism, SMILES, references, etc.), or a specific biological
activity measurement. Reports are stored in :class:`~sample.models.IssueReport`, which lives
alongside :class:`~sample.models.Admin` and :class:`~sample.models.PeptideOverride` and is never
dropped by pipeline step 46.

Administrators review open reports under ``/admin/issues`` and can apply corrections directly
to peptide fields (recorded durably in :class:`~sample.models.PeptideOverride`), peptide names
(:class:`~sample.models.PeptideName`), or biological activity rows (recorded durably in
:class:`~sample.models.ActivityOverride` with derived concentration columns recomputed).
"""
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from sample.config import EDITABLE_ACTIVITY_FIELDS, EDITABLE_PEPTIDE_FIELDS
from sample.models import (
    Activity,
    ActivityOverride,
    Descriptor,
    IssueReport,
    Peptide,
    PeptideName,
    PeptideOverride,
)

logger = logging.getLogger("sample.issues")

#: Allowed scopes for a user issue report.
SCOPES: Tuple[str, ...] = ("record", "metadata", "activity")

#: Allowed user action types for a submission.
ACTION_TYPES: Tuple[str, ...] = ("comment", "update", "remove_activity", "remove_peptide")

#: Human-readable labels for each submission action type.
ACTION_LABELS: Dict[str, str] = {
    "comment": "Comment",
    "update": "Suggested Update",
    "remove_activity": "Suggest Activity Removal",
    "remove_peptide": "Suggest Peptide Removal",
}

#: Allowed lifecycle statuses for an issue report.
STATUSES: Tuple[str, ...] = ("open", "resolved", "dismissed")

#: Sentinel field stored in :class:`ActivityOverride` / :class:`PeptideOverride` on admin deletion.
DELETED_ACTIVITY_FIELD = "__deleted__"
DELETED_PEPTIDE_FIELD = "__deleted__"

#: Cloudflare Turnstile siteverify endpoint.
TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"

#: Length bounds protecting the database against accidental dumps or spam payloads.
MAX_DESCRIPTION_LEN = 4000
MAX_SUGGESTED_LEN = 1000
MAX_FIELD_NAME_LEN = 64
MAX_REPORTER_NAME_LEN = 128
MAX_REPORTER_EMAIL_LEN = 255
MAX_NOTE_LEN = 2000


class IssueError(Exception):
    """A rejected issue report or correction action."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _env_var(name: str) -> str:
    """Reads an environment variable, loading ``.env`` if unset (matching :mod:`sample.engine`)."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        return ""
    return os.environ.get(name, "").strip()


def turnstile_site_key() -> str:
    """:returns: Public Cloudflare Turnstile site key, or ``""`` when unconfigured."""
    return _env_var("CLOUDFLARE_TURNSTILE_KEY") or _env_var("TURNSTILE_SITE_KEY")


def turnstile_secret_key() -> str:
    """:returns: Private Cloudflare Turnstile secret key, or ``""`` when unconfigured."""
    return _env_var("CLOUDFLARE_TURNSTILE_SECRET") or _env_var("TURNSTILE_SECRET_KEY")


def turnstile_bypassed() -> bool:
    """
    :returns: ``True`` only when ``SAMPLE_TURNSTILE_BYPASS`` is explicitly enabled (for local
        development or unit tests). Defaults to ``False``.
    """
    return _env_var("SAMPLE_TURNSTILE_BYPASS").lower() in ("1", "true", "yes")


def verify_turnstile(token: str, remote_ip: Optional[str] = None) -> None:
    """
    Verifies a Cloudflare Turnstile response token server-side.

    Fails closed unless ``SAMPLE_TURNSTILE_BYPASS=1`` is explicitly configured.

    :param token: The ``cf-turnstile-response`` string submitted by the browser.
    :param remote_ip: Optional client IP forwarded to Cloudflare's ``siteverify`` endpoint.
    :raises IssueError: If Turnstile is unconfigured, the token is empty, or verification fails.
    """
    if turnstile_bypassed():
        return

    secret = turnstile_secret_key()
    if not secret:
        raise IssueError(
            "Cloudflare Turnstile is not configured on this server "
            "(administrators must set CLOUDFLARE_TURNSTILE_KEY and CLOUDFLARE_TURNSTILE_SECRET)."
        )

    clean_token = (token or "").strip()
    if not clean_token:
        raise IssueError("Please complete the Cloudflare Turnstile verification before submitting.")

    params: Dict[str, str] = {"secret": secret, "response": clean_token}
    if remote_ip:
        params["remoteip"] = remote_ip
    encoded = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(
        TURNSTILE_VERIFY_URL,
        data=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.warning(f"Cloudflare Turnstile siteverify request failed: {exc}")
        raise IssueError(
            "Could not reach the Cloudflare Turnstile verification service. Please try again."
        ) from exc

    if not isinstance(body, dict) or not body.get("success"):
        codes = body.get("error-codes") if isinstance(body, dict) else None
        logger.warning(f"Cloudflare Turnstile verification rejected (error-codes={codes}).")
        raise IssueError("Cloudflare Turnstile verification failed. Please try again.")


def ensure_issue_schema(session: Session) -> None:
    """
    Ensures newly added columns (such as ``action_type``) exist on an already-created
    ``issue_reports`` table without dropping existing reports.
    """
    try:
        cols = {c["name"] for c in inspect(session.get_bind()).get_columns("issue_reports")}
    except Exception:
        return
    if "action_type" not in cols:
        session.execute(
            text("ALTER TABLE issue_reports ADD COLUMN action_type VARCHAR(32) NOT NULL DEFAULT 'update'")
        )
        session.flush()


def format_activity_summary(activity: Activity) -> str:
    """
    Builds a concise human-readable summary of an :class:`Activity` row.

    Stored on :class:`IssueReport` at submission time so the report stays legible even if the
    activity row is later edited, deleted, or renumbered across a rebuild.
    """
    parts: List[str] = []
    if activity.activity_group:
        parts.append(str(activity.activity_group).capitalize())
    if activity.target_organism:
        parts.append(str(activity.target_organism))
    metric = str(activity.activity_type or "").strip()
    val = "" if activity.value is None else f"{activity.value:g}"
    unit = str(activity.unit or "").strip()
    measurement = " ".join(p for p in (metric, val, unit) if p).strip()
    if measurement:
        parts.append(measurement)
    return " · ".join(parts) if parts else f"Activity #{activity.id}"


def create_issue(
    session: Session,
    *,
    entry_id: str,
    scope: str,
    description: str,
    action_type: str = "update",
    activity_id: Optional[int] = None,
    field_name: Optional[str] = None,
    target_summary: Optional[str] = None,
    suggested_value: Optional[str] = None,
    reporter_name: Optional[str] = None,
    reporter_email: Optional[str] = None,
) -> IssueReport:
    """
    Validates and persists a user-submitted comment, update suggestion, or removal request.

    :param session: Writable SQLAlchemy session; the caller commits.
    :param entry_id: Release identifier of the peptide being flagged.
    :param scope: One of ``"record"``, ``"metadata"``, or ``"activity"``.
    :param description: Free-text comment or explanation (required).
    :param action_type: One of ``"comment"``, ``"update"``, ``"remove_activity"``, or
        ``"remove_peptide"``.
    :param activity_id: Optional ``activities.id`` when targeting a specific activity.
    :param field_name: Optional specific field name flagged by the reporter.
    :param target_summary: Optional human-readable snapshot; auto-populated for activities.
    :param suggested_value: Optional suggested correction or citation.
    :param reporter_name: Optional reporter name.
    :param reporter_email: Optional contact email (shown to admins only).
    :returns: The newly created :class:`IssueReport`.
    :raises IssueError: If validation fails or the peptide/activity does not exist.
    """
    ensure_issue_schema(session)
    clean_entry = (entry_id or "").strip()
    if not clean_entry:
        raise IssueError("A peptide entry id is required.")

    peptide = session.scalars(
        select(Peptide).where(Peptide.entry_id == clean_entry)
    ).first()
    if peptide is None or bool(peptide.is_decoy):
        raise IssueError(f"No peptide with id {clean_entry!r}.")

    clean_action = (action_type or "update").strip().lower()
    if clean_action not in ACTION_TYPES:
        raise IssueError(f"Action type must be one of {', '.join(ACTION_TYPES)}.")

    clean_scope = (scope or "").strip().lower()
    # Keep scope coherent with explicit removal actions.
    if clean_action == "remove_activity":
        clean_scope = "activity"
    elif clean_action == "remove_peptide":
        clean_scope = "record"
    if clean_scope not in SCOPES:
        raise IssueError(f"Scope must be one of {', '.join(SCOPES)}.")

    clean_desc = (description or "").strip()
    if not clean_desc:
        raise IssueError("Please enter a comment or description of the issue.")
    if len(clean_desc) > MAX_DESCRIPTION_LEN:
        raise IssueError(
            f"Description is too long (maximum {MAX_DESCRIPTION_LEN} characters)."
        )

    clean_field = (field_name or "").strip()[:MAX_FIELD_NAME_LEN] or None
    clean_suggested = (suggested_value or "").strip()[:MAX_SUGGESTED_LEN] or None
    clean_name = (reporter_name or "").strip()[:MAX_REPORTER_NAME_LEN] or None
    clean_email = (reporter_email or "").strip()[:MAX_REPORTER_EMAIL_LEN] or None
    if clean_email and ("@" not in clean_email or " " in clean_email):
        raise IssueError("Please enter a valid email address or leave it blank.")

    clean_activity_id: Optional[int] = None
    summary = (target_summary or "").strip() or None
    if activity_id is not None and str(activity_id).strip() != "":
        try:
            clean_activity_id = int(activity_id)
        except (TypeError, ValueError) as exc:
            raise IssueError("Invalid activity identifier.") from exc
        act = session.scalars(
            select(Activity).where(
                Activity.id == clean_activity_id,
                Activity.entry_id == clean_entry,
            )
        ).first()
        if act is None:
            raise IssueError(
                f"Activity #{clean_activity_id} does not belong to {clean_entry}."
            )
        if not summary:
            summary = format_activity_summary(act)
    elif clean_action == "remove_peptide" and not summary:
        summary = f"Suggest removal of peptide {clean_entry}"
    elif clean_scope == "metadata" and clean_field and not summary:
        summary = f"Metadata field: {clean_field}"
    elif clean_scope == "record" and clean_field and not summary:
        summary = f"Record field: {clean_field}"

    report = IssueReport(
        entry_id=clean_entry,
        scope=clean_scope,
        action_type=clean_action,
        activity_id=clean_activity_id,
        field_name=clean_field,
        target_summary=summary,
        description=clean_desc,
        suggested_value=clean_suggested,
        reporter_name=clean_name,
        reporter_email=clean_email,
        status="open",
        created_at=_now(),
    )
    session.add(report)
    session.flush()
    logger.info(
        f"Issue #{report.id} submitted for {clean_entry} "
        f"(action={clean_action}, scope={clean_scope}, activity_id={clean_activity_id}, field={clean_field!r})."
    )
    return report


def count_issues(session: Session) -> Dict[str, int]:
    """
    :returns: Counts of issues by status (``open``, ``resolved``, ``dismissed``, ``total``).
    """
    ensure_issue_schema(session)
    counts = {s: 0 for s in STATUSES}
    rows = session.execute(
        select(IssueReport.status, func.count(IssueReport.id)).group_by(IssueReport.status)
    ).all()
    for status, total in rows:
        if status in counts:
            counts[status] = int(total)
    counts["total"] = sum(counts.values())
    return counts


def list_issues(
    session: Session,
    *,
    status: str = "open",
    scope: str = "",
    action_type: str = "",
    query: str = "",
    limit: int = 200,
) -> List[IssueReport]:
    """
    Lists user-submitted issue reports with optional filtering, newest first.
    """
    ensure_issue_schema(session)
    stmt = select(IssueReport)
    clean_status = (status or "").strip().lower()
    if clean_status and clean_status != "all":
        if clean_status in STATUSES:
            stmt = stmt.where(IssueReport.status == clean_status)
    clean_scope = (scope or "").strip().lower()
    if clean_scope in SCOPES:
        stmt = stmt.where(IssueReport.scope == clean_scope)
    clean_action = (action_type or "").strip().lower()
    if clean_action in ACTION_TYPES:
        stmt = stmt.where(IssueReport.action_type == clean_action)
    clean_q = (query or "").strip()
    if clean_q:
        like = f"%{clean_q}%"
        stmt = stmt.where(
            IssueReport.entry_id.ilike(like)
            | IssueReport.description.ilike(like)
            | IssueReport.target_summary.ilike(like)
            | IssueReport.field_name.ilike(like)
        )
    stmt = stmt.order_by(IssueReport.id.desc()).limit(max(1, min(int(limit), 1000)))
    return list(session.scalars(stmt))


def get_issue(session: Session, issue_id: int) -> Optional[IssueReport]:
    """:returns: One issue report by primary key, or ``None``."""
    ensure_issue_schema(session)
    return session.scalars(select(IssueReport).where(IssueReport.id == int(issue_id))).first()


def update_issue_status(
    session: Session,
    issue_id: int,
    status: str,
    admin_username: str,
    resolution_note: Optional[str] = None,
) -> IssueReport:
    """
    Updates an issue's lifecycle status (resolve, dismiss, or reopen).
    """
    clean_status = (status or "").strip().lower()
    if clean_status not in STATUSES:
        raise IssueError(f"Status must be one of {', '.join(STATUSES)}.")
    issue = get_issue(session, issue_id)
    if issue is None:
        raise IssueError(f"No issue report #{issue_id}.")

    issue.status = clean_status
    note = (resolution_note or "").strip()[:MAX_NOTE_LEN] or None
    if clean_status == "open":
        issue.resolved_by = None
        issue.resolved_at = None
        if note is not None:
            issue.resolution_note = note
    else:
        issue.resolved_by = admin_username
        issue.resolved_at = _now()
        if note is not None:
            issue.resolution_note = note
    session.flush()
    logger.info(f"Admin {admin_username!r} set issue #{issue.id} status -> {clean_status!r}.")
    return issue


def record_activity_override(
    session: Session,
    entry_id: str,
    activity_id: int,
    field: str,
    value: Optional[str],
    admin_username: str,
) -> ActivityOverride:
    """
    Upserts a durable :class:`ActivityOverride` row for one activity field (or deletion sentinel).
    """
    if field != DELETED_ACTIVITY_FIELD and field not in EDITABLE_ACTIVITY_FIELDS:
        raise IssueError(f"Field {field!r} is not an editable activity column.")
    existing = session.scalars(
        select(ActivityOverride).where(
            ActivityOverride.activity_id == int(activity_id),
            ActivityOverride.field == field,
        )
    ).first()
    now = _now()
    if existing is not None:
        existing.entry_id = entry_id
        existing.value = value
        existing.admin_username = admin_username
        existing.changed_at = now
        session.flush()
        return existing

    row = ActivityOverride(
        entry_id=entry_id,
        activity_id=int(activity_id),
        field=field,
        value=value,
        admin_username=admin_username,
        changed_at=now,
    )
    session.add(row)
    session.flush()
    return row


def _recompute_activity_concentrations(session: Session, activity: Activity) -> None:
    """
    Recomputes derived ``value_mM``, ``value_ug_ml``, and ``potency`` columns on ``activities``
    when those pipeline-materialized columns exist in the database.
    """
    try:
        cols = {c["name"] for c in inspect(session.get_bind()).get_columns("activities")}
    except Exception:
        return
    if not {"value_mM", "value_ug_ml", "potency"}.issubset(cols):
        return

    mw: Optional[float] = None
    if activity.entry_id:
        desc = session.scalars(
            select(Descriptor).where(Descriptor.entry_id == activity.entry_id)
        ).first()
        if desc is not None:
            mw = desc.molecular_weight

    val_mM = val_ug = potency = None
    if activity.value is not None and activity.unit:
        try:
            from sample.concentration import concentration_conversions

            conv = concentration_conversions(float(activity.value), activity.unit, mw)
            val_mM = conv["mM"]
            val_ug = conv["ug_ml"]
            potency = conv["potency"]
        except Exception:
            pass

    session.execute(
        text(
            "UPDATE activities SET value_mM = :mM, value_ug_ml = :ug, potency = :pot "
            "WHERE id = :aid"
        ),
        {"mM": val_mM, "ug": val_ug, "pot": potency, "aid": int(activity.id)},
    )


def apply_activity_edit(
    session: Session,
    entry_id: str,
    activity_id: int,
    updates: Dict[str, str],
    admin_username: str,
) -> List[str]:
    """
    Applies hand-edited values to an :class:`Activity` row and records durable overrides.

    :returns: Human-readable list of changes applied (empty when nothing changed).
    :raises IssueError: If the activity does not exist or a numeric value cannot be parsed.
    """
    act = session.scalars(
        select(Activity).where(
            Activity.id == int(activity_id),
            Activity.entry_id == entry_id,
        )
    ).first()
    if act is None:
        raise IssueError(f"Activity #{activity_id} not found on {entry_id}.")

    changed: List[str] = []
    concentration_dirty = False
    for field in EDITABLE_ACTIVITY_FIELDS:
        if field not in updates:
            continue
        raw = str(updates[field] or "").strip()
        if field == "value":
            if raw == "":
                new_val: Any = None
                stored_text: Optional[str] = None
            else:
                try:
                    new_val = float(raw)
                except ValueError as exc:
                    raise IssueError(
                        f"Activity value {raw!r} must be a valid number (or left blank)."
                    ) from exc
                stored_text = f"{new_val:g}"
            old_val = act.value
            if old_val == new_val:
                continue
            act.value = new_val
            record_activity_override(session, entry_id, act.id, field, stored_text, admin_username)
            changed.append(f"value: {old_val!r} -> {new_val!r}")
            concentration_dirty = True
        else:
            new_str: Optional[str] = raw or None
            old_str = getattr(act, field, None) or None
            if new_str == old_str:
                continue
            setattr(act, field, new_str)
            record_activity_override(session, entry_id, act.id, field, new_str, admin_username)
            changed.append(f"{field}: {old_str!r} -> {new_str!r}")
            if field == "unit":
                concentration_dirty = True

    if changed:
        session.flush()
        if concentration_dirty:
            _recompute_activity_concentrations(session, act)
        logger.info(
            f"Admin {admin_username!r} edited activity #{act.id} on {entry_id}: "
            f"{'; '.join(changed)}"
        )
    return changed


def delete_activity(
    session: Session,
    entry_id: str,
    activity_id: int,
    admin_username: str,
) -> str:
    """
    Deletes an erroneous :class:`Activity` row and records a durable deletion override.

    :returns: Summary of the deleted activity for logging and feedback.
    """
    act = session.scalars(
        select(Activity).where(
            Activity.id == int(activity_id),
            Activity.entry_id == entry_id,
        )
    ).first()
    if act is None:
        raise IssueError(f"Activity #{activity_id} not found on {entry_id}.")
    summary = format_activity_summary(act)
    session.delete(act)
    record_activity_override(
        session, entry_id, int(activity_id), DELETED_ACTIVITY_FIELD, "1", admin_username
    )
    session.flush()
    logger.info(
        f"Admin {admin_username!r} deleted activity #{activity_id} on {entry_id} ({summary})."
    )
    return summary


def add_peptide_name(
    session: Session,
    entry_id: str,
    name: str,
    source_db: str,
    admin_username: str,
) -> PeptideName:
    """Adds a synonym to ``peptide_names`` for ``entry_id``."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise IssueError("Peptide name may not be empty.")
    peptide = session.scalars(select(Peptide).where(Peptide.entry_id == entry_id)).first()
    if peptide is None:
        raise IssueError(f"No peptide with id {entry_id!r}.")
    existing = session.scalars(
        select(PeptideName).where(
            PeptideName.entry_id == entry_id,
            PeptideName.name == clean_name,
        )
    ).first()
    if existing is not None:
        raise IssueError(f"Name {clean_name!r} is already listed on {entry_id}.")
    row = PeptideName(
        entry_id=entry_id,
        name=clean_name,
        source_db=(source_db or "Admin curation").strip() or "Admin curation",
    )
    session.add(row)
    session.flush()
    logger.info(f"Admin {admin_username!r} added name {clean_name!r} to {entry_id}.")
    return row


def delete_peptide(
    session: Session,
    entry_id: str,
    admin_username: str,
) -> str:
    """
    Removes an erroneous peptide record and records a durable ``__deleted__`` override in
    :class:`PeptideOverride` so future pipeline rebuilds keep it removed.

    :returns: The removed peptide's sequence (truncated for logging).
    """
    peptide = session.scalars(
        select(Peptide).where(Peptide.entry_id == entry_id)
    ).first()
    if peptide is None:
        raise IssueError(f"Peptide {entry_id!r} not found.")
    seq_preview = (peptide.sequence or "")[:40]

    # Record durable deletion override before removing the peptide.
    existing = session.scalars(
        select(PeptideOverride).where(
            PeptideOverride.entry_id == entry_id,
            PeptideOverride.field == DELETED_PEPTIDE_FIELD,
        )
    ).first()
    now = _now()
    if existing is not None:
        existing.value = "1"
        existing.admin_username = admin_username
        existing.changed_at = now
    else:
        session.add(
            PeptideOverride(
                entry_id=entry_id,
                field=DELETED_PEPTIDE_FIELD,
                value="1",
                admin_username=admin_username,
                changed_at=now,
            )
        )
    session.delete(peptide)
    session.flush()
    logger.info(f"Admin {admin_username!r} removed peptide {entry_id!r} ({seq_preview}).")
    return seq_preview


def delete_peptide_name(
    session: Session,
    entry_id: str,
    name: str,
    admin_username: str,
) -> str:
    """Removes a synonym from ``peptide_names`` on ``entry_id``."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise IssueError("Peptide name is required.")
    row = session.scalars(
        select(PeptideName).where(
            PeptideName.entry_id == entry_id,
            PeptideName.name == clean_name,
        )
    ).first()
    if row is None:
        raise IssueError(f"Name {clean_name!r} not found on {entry_id}.")
    label = row.name
    session.delete(row)
    session.flush()
    logger.info(f"Admin {admin_username!r} removed name {label!r} from {entry_id}.")
    return label
