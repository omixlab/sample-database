"""
Human curation of the extracted records, as an append-only event log.

Only what sAMPle extracted is reviewable. The ~50,744 peptides imported from the precursor
databases carry those databases' own curation and are not this interface's business; the 5,135
peptides that came out of literature and patent mining, and the activities attached to them, are.
:func:`is_reviewable` is the single place that rule is expressed.

**Why an event log rather than a value table.** :class:`sample.models.PeptideOverride` keeps one
row per ``(entry_id, field)`` -- the current correction, with no record of what preceded it. That
is enough to hold a value but not enough to answer "who changed this, from what, and can we put
it back", which is the whole point of a review pass with several people in it. Every action here
appends a row instead: an edit records both the old and the new value, an undo is itself an event
pointing at the one it reverses, and the current value of a field is whatever the latest
non-undone edit says. Nothing is ever updated in place, so the history cannot be rewritten by
further editing.

**Where it is kept.** Not in the release database. The event log lives in its own file
(``data/curation.db``, attached as ``cur``), so a review in progress is a temporary save that
has changed nothing a consumer can see. :func:`apply_to_database` is what writes the curated
values across into ``peptides`` and ``activities``, and it is called by the commit step rather
than on every edit. Two things follow: a review pass can be abandoned without having touched the
release, and step 44 rebuilding ``peptides`` from the CSVs cannot take the review with it,
because the review was never in that file. Committing again after a rebuild reapplies it. A
curated row whose ``entry_id`` or activity no longer exists is skipped and counted, not an error
-- a record legitimately dropping out between releases is normal.
"""
import json
import logging
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("sample.curation_review")

#: Peptide columns a curator may correct, mapped to the label the form shows. Deliberately narrow:
#: these are the fields a reader of the source document can actually check. Derived columns
#: (descriptors, embeddings, family assignments) are recomputed by the pipeline and editing them
#: by hand would be overwritten at the next run with no warning.
EDITABLE_PEPTIDE_FIELDS: Dict[str, str] = {
    "sequence": "Peptide sequence",
    "source_organism": "Source organism",
}

#: Activity columns a curator may correct.
EDITABLE_ACTIVITY_FIELDS: Dict[str, str] = {
    "activity_group": "Activity name",
    "activity_type": "Activity metric",
    "value": "Activity value",
    "unit": "Activity unit",
    "target_organism": "Target organism",
}

#: The peptide name lives in its own table (``peptide_names``), not a column on ``peptides``, so
#: it is addressed as a pseudo-field rather than appearing in EDITABLE_PEPTIDE_FIELDS.
PEPTIDE_NAME_FIELD = "primary_name"

#: Actions an event can record.
ACTION_EDIT = "edit"
ACTION_REVIEW = "review"
ACTION_NOTE = "note"
ACTION_UNDO = "undo"
ACTIONS = (ACTION_EDIT, ACTION_REVIEW, ACTION_NOTE, ACTION_UNDO)

#: Target kinds.
KIND_PEPTIDE = "peptide"
KIND_ACTIVITY = "activity"


class CurationError(Exception):
    """A rejected curation action."""


def _now() -> str:
    """:returns: Timestamp in the format the rest of the schema uses."""
    return time.strftime("%Y-%m-%dT%H:%M:%S")


#: Where the review is staged. A separate file from the release database on purpose: a review
#: pass is work in progress, and holding it here means the release database is untouched until
#: somebody commits. An abandoned pass costs nothing, and the pipeline's own rebuild of
#: ``peptides``/``activities`` cannot take the review with it.
DEFAULT_STAGING_PATH = os.path.join("data", "curation.db")

#: Schema name the staging database is attached under.
STAGING_SCHEMA = "cur"


def staging_path() -> str:
    """
    :returns: The staging database path. ``SAMPLE_CURATION_DB`` overrides it, which is what the
        tests and a second reviewer working from a copy use.
    """
    return os.environ.get("SAMPLE_CURATION_DB") or DEFAULT_STAGING_PATH


def connect(db_path: Optional[str] = None,
            staging: Optional[str] = None) -> sqlite3.Connection:
    """
    Opens the release database with the staging database attached.

    Reads of ``peptides`` and ``activities`` and writes of review events then happen over one
    connection and one transaction boundary, without the review ever being written into the
    release file.

    :param db_path: Release database; :func:`sample.db.default_db_path` when omitted.
    :param staging: Staging database; :func:`staging_path` when omitted.
    :returns: A connection with the staging schema attached as ``cur`` and its tables created.
    """
    from sample import db as db_mod

    target = staging or staging_path()
    directory = os.path.dirname(os.path.abspath(target))
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(db_path or db_mod.default_db_path())
    conn.execute("ATTACH DATABASE ? AS cur", (target,))
    create_schema(conn)
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    """
    Creates the staging tables if they are absent, and leaves them alone otherwise.

    Called on every connection rather than once at install time, because the staging database
    has to exist for a curator opening it the first time and in a test fixture, without either
    having run an explicit migration.

    :param conn: Open connection with the staging database attached as ``cur``.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cur.curation_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id TEXT NOT NULL,
            target_kind TEXT NOT NULL,
            target_id TEXT NOT NULL,
            field TEXT,
            old_value TEXT,
            new_value TEXT,
            action TEXT NOT NULL,
            note TEXT,
            reviewer TEXT NOT NULL,
            created_at TEXT NOT NULL,
            undoes INTEGER REFERENCES curation_events(id)
        );
        CREATE INDEX IF NOT EXISTS cur.idx_curation_entry   ON curation_events(entry_id);
        CREATE INDEX IF NOT EXISTS cur.idx_curation_target  ON curation_events(target_kind, target_id);
        CREATE INDEX IF NOT EXISTS cur.idx_curation_undoes  ON curation_events(undoes);
        CREATE INDEX IF NOT EXISTS cur.idx_curation_action  ON curation_events(action);
    """)
    conn.commit()


def is_reviewable(conn: sqlite3.Connection, entry_id: str) -> bool:
    """
    Whether a peptide is in scope for review.

    :param conn: Open connection.
    :param entry_id: Peptide to test.
    :returns: True when the peptide came from sAMPle's own literature or patent extraction. A
        peptide present only in a precursor database is out of scope: its fields were curated by
        that database, this interface shows no source document for it, and there is nothing here
        a reviewer could check it against.
    """
    row = conn.execute(
        "SELECT LITERATURE, PATENT FROM peptides "
        "WHERE entry_id = ? AND COALESCE(is_decoy, 0) = 0", (entry_id,)).fetchone()
    if row is None:
        return False
    return bool((row[0] or "").strip() or (row[1] or "").strip())


def _field_label(target_kind: str, field: str) -> str:
    """:returns: The human label for a field, or the raw name when it has none."""
    if field == PEPTIDE_NAME_FIELD:
        return "Peptide name"
    table = EDITABLE_PEPTIDE_FIELDS if target_kind == KIND_PEPTIDE else EDITABLE_ACTIVITY_FIELDS
    return table.get(field, field)


def _check_field(target_kind: str, field: str) -> None:
    """
    :raises CurationError: When `field` is not editable for this kind of target. The field name
        reaches raw SQL in :func:`apply_to_database`, so it is validated at write time and again
        at replay time rather than trusted from the form.
    """
    if target_kind == KIND_PEPTIDE:
        allowed = set(EDITABLE_PEPTIDE_FIELDS) | {PEPTIDE_NAME_FIELD}
    elif target_kind == KIND_ACTIVITY:
        allowed = set(EDITABLE_ACTIVITY_FIELDS)
    else:
        raise CurationError(f"{target_kind!r} is not a curation target.")
    if field not in allowed:
        raise CurationError(f"{field!r} is not editable on a {target_kind}.")


def _append(conn: sqlite3.Connection, *, entry_id: str, target_kind: str, target_id: str,
            action: str, reviewer: str, field: Optional[str] = None,
            old_value: Optional[str] = None, new_value: Optional[str] = None,
            note: Optional[str] = None, undoes: Optional[int] = None) -> int:
    """
    Appends one event. The only writer; nothing else in this module updates a row.

    :returns: The new event's id.
    """
    cursor = conn.execute(
        "INSERT INTO cur.curation_events (entry_id, target_kind, target_id, field, old_value, "
        "new_value, action, note, reviewer, created_at, undoes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (entry_id, target_kind, target_id, field, old_value, new_value, action, note,
         reviewer, _now(), undoes))
    conn.commit()
    return int(cursor.lastrowid)


def record_edit(conn: sqlite3.Connection, entry_id: str, target_kind: str, target_id: str,
                field: str, new_value: Optional[str], reviewer: str,
                note: Optional[str] = None) -> int:
    """
    Records a correction to one field.

    The old value is read here rather than taken from the form, so the history records what was
    actually replaced even if the page a curator was looking at had gone stale.

    :param conn: Open connection.
    :param entry_id: Peptide the correction belongs to.
    :param target_kind: :data:`KIND_PEPTIDE` or :data:`KIND_ACTIVITY`.
    :param target_id: ``entry_id`` for a peptide, the activity's id for an activity.
    :param field: Column being corrected.
    :param new_value: Replacement, as text; ``None`` or ``""`` clears the field.
    :param reviewer: Username making the change.
    :param note: Optional explanation, shown with the change.
    :returns: The event id.
    :raises CurationError: When the peptide is out of scope or the field is not editable.
    """
    _check_field(target_kind, field)
    if not is_reviewable(conn, entry_id):
        raise CurationError(f"{entry_id} was not extracted by sAMPle and is not reviewable.")
    old = effective_value(conn, entry_id, target_kind, target_id, field)
    new_text = None if new_value is None else str(new_value)
    if (old or "") == (new_text or ""):
        raise CurationError("That is the value already recorded.")
    return _append(conn, entry_id=entry_id, target_kind=target_kind, target_id=target_id,
                   action=ACTION_EDIT, reviewer=reviewer, field=field,
                   old_value=old, new_value=new_text, note=note)


def record_review(conn: sqlite3.Connection, entry_id: str, reviewer: str,
                  note: Optional[str] = None, target_kind: str = KIND_PEPTIDE,
                  target_id: Optional[str] = None) -> int:
    """
    Marks a record as checked against its source, with no change required.

    A reviewed-and-correct record is a result, not a non-event: without it there is no way to
    tell a record nobody has looked at from one somebody checked and found right. Marking an
    individual activity is what puts the verified badge on that row of the public peptide page.

    :param entry_id: Peptide the review belongs to.
    :param reviewer: Who checked it.
    :param note: Optional remark, shown with the review.
    :param target_kind: :data:`KIND_PEPTIDE` for the whole record, or :data:`KIND_ACTIVITY`.
    :param target_id: The activity's id when reviewing one activity; defaults to the peptide.
    :returns: The event id.
    :raises CurationError: When the peptide is out of scope.
    """
    if not is_reviewable(conn, entry_id):
        raise CurationError(f"{entry_id} was not extracted by sAMPle and is not reviewable.")
    return _append(conn, entry_id=entry_id, target_kind=target_kind,
                   target_id=str(target_id or entry_id), action=ACTION_REVIEW,
                   reviewer=reviewer, note=note)


def verified_activities(conn: sqlite3.Connection, entry_id: str) -> Dict[str, Dict[str, Any]]:
    """
    Which of a peptide's activities carry a human check, and who made it.

    An activity counts as verified when somebody reviewed it directly, or corrected one of its
    fields -- a curator who fixed a value has necessarily read the source for that row. Only live
    events count: an edit that was undone leaves no claim behind it.

    This is what the public peptide page reads to badge a row, so it is kept cheap: one query per
    peptide, not one per activity.

    :param entry_id: Peptide whose activities to report on.
    :returns: ``{activity_id: {"reviewers": [...], "at": str, "n_edits": int}}``, holding only
        the activities that have been checked.
    """
    rows = conn.execute(
        f"SELECT c.target_id, c.action, c.reviewer, c.created_at FROM cur.curation_events c "
        f"WHERE c.entry_id = ? AND c.target_kind = ? AND c.action IN (?, ?) AND {_LIVE} "
        f"ORDER BY c.id ASC",
        (entry_id, KIND_ACTIVITY, ACTION_REVIEW, ACTION_EDIT)).fetchall()
    out: Dict[str, Dict[str, Any]] = {}
    for target_id, action, reviewer, created_at in rows:
        state = out.setdefault(str(target_id), {"reviewers": [], "at": None, "n_edits": 0})
        if reviewer not in state["reviewers"]:
            state["reviewers"].append(reviewer)
        state["at"] = created_at
        if action == ACTION_EDIT:
            state["n_edits"] += 1
    return out


def record_note(conn: sqlite3.Connection, entry_id: str, reviewer: str, note: str,
                target_kind: str = KIND_PEPTIDE, target_id: Optional[str] = None) -> int:
    """
    Attaches a note without changing a value. Notes are shown on the public peptide page.

    :raises CurationError: When the note is empty or the peptide is out of scope.
    """
    if not note.strip():
        raise CurationError("A note cannot be empty.")
    if not is_reviewable(conn, entry_id):
        raise CurationError(f"{entry_id} was not extracted by sAMPle and is not reviewable.")
    return _append(conn, entry_id=entry_id, target_kind=target_kind,
                   target_id=target_id or entry_id, action=ACTION_NOTE, reviewer=reviewer,
                   note=note.strip())


def undo(conn: sqlite3.Connection, event_id: int, reviewer: str,
         note: Optional[str] = None) -> int:
    """
    Reverses one event by appending an undo that points at it.

    The reversed event stays in the table. An undo is itself undoable, which is what makes the
    history a record rather than a draft: redoing a change means undoing the undo.

    :param event_id: Event to reverse.
    :param reviewer: Who is reversing it.
    :returns: The undo event's id.
    :raises CurationError: When the event does not exist or is already undone.
    """
    row = conn.execute(
        "SELECT entry_id, target_kind, target_id, field, old_value, new_value, action "
        "FROM cur.curation_events WHERE id = ?", (event_id,)).fetchone()
    if row is None:
        raise CurationError(f"No curation event {event_id}.")
    if conn.execute("SELECT 1 FROM cur.curation_events WHERE undoes = ?", (event_id,)).fetchone():
        raise CurationError(f"Event {event_id} has already been undone.")
    entry_id, kind, target_id, field, old_value, new_value, action = row
    # The undo carries the swap explicitly, so reading the log tells the whole story without
    # having to resolve pointers.
    return _append(conn, entry_id=entry_id, target_kind=kind, target_id=target_id,
                   action=ACTION_UNDO, reviewer=reviewer, field=field,
                   old_value=new_value, new_value=old_value, note=note, undoes=event_id)


#: An event is live when nothing points at it with `undoes`. Used by every read below, so the
#: definition of "current" exists once. Every query that interpolates it aliases the table as
#: ``c``, which is what the subquery correlates against.
_LIVE = "NOT EXISTS (SELECT 1 FROM cur.curation_events u WHERE u.undoes = c.id)"


def current_value(conn: sqlite3.Connection, entry_id: str, target_kind: str, target_id: str,
                  field: str) -> Optional[str]:
    """
    The curated value of one field, or ``None`` when no live edit touches it.

    Resolution is "latest live edit wins": an undone edit is skipped, and an undo of an undo
    restores the original because the undo is itself an event carrying the swapped values.

    :returns: The curated value, or ``None`` when the pipeline value still stands.
    """
    row = conn.execute(
        f"SELECT c.new_value FROM cur.curation_events c "
        f"WHERE c.entry_id = ? AND c.target_kind = ? AND c.target_id = ? AND c.field = ? "
        f"  AND c.action IN (?, ?) AND {_LIVE} "
        f"ORDER BY c.id DESC LIMIT 1",
        (entry_id, target_kind, str(target_id), field, ACTION_EDIT, ACTION_UNDO)).fetchone()
    return None if row is None else row[0]


def pipeline_value(conn: sqlite3.Connection, target_kind: str, target_id: str,
                   field: str) -> Optional[str]:
    """
    The value the pipeline produced for one field, before any curation.

    :returns: The stored value as text, or ``None`` when the row or column is absent.
    """
    try:
        if target_kind == KIND_PEPTIDE and field == PEPTIDE_NAME_FIELD:
            row = conn.execute("SELECT name FROM peptide_names WHERE entry_id = ? "
                               "ORDER BY rowid LIMIT 1", (target_id,)).fetchone()
        elif target_kind == KIND_PEPTIDE:
            _check_field(target_kind, field)
            row = conn.execute(f"SELECT {field} FROM peptides WHERE entry_id = ?",
                               (target_id,)).fetchone()
        else:
            _check_field(target_kind, field)
            row = conn.execute(f"SELECT {field} FROM activities WHERE id = ?",
                               (int(target_id),)).fetchone()
    except (sqlite3.OperationalError, ValueError, CurationError):
        return None
    if row is None or row[0] is None:
        return None
    value = row[0]
    # Floats come back as 16.0 where the form shows 16, so a no-op save of an unchanged number
    # is recognised as one rather than recorded as a change.
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def effective_value(conn: sqlite3.Connection, entry_id: str, target_kind: str, target_id: str,
                    field: str) -> Optional[str]:
    """
    What the field currently reads as: the live curated value, or the pipeline's if none.

    :returns: The effective value, or ``None`` when neither holds one.
    """
    curated = current_value(conn, entry_id, target_kind, target_id, field)
    if curated is not None:
        return curated
    return pipeline_value(conn, target_kind, target_id, field)


def curated_fields(conn: sqlite3.Connection, entry_id: str) -> Dict[Tuple[str, str, str], str]:
    """
    Every live curated value for one peptide and its activities.

    :returns: ``{(target_kind, target_id, field): value}``.
    """
    rows = conn.execute(
        f"SELECT target_kind, target_id, field, new_value FROM cur.curation_events c "
        f"WHERE entry_id = ? AND field IS NOT NULL AND action IN (?, ?) "
        f"  AND NOT EXISTS (SELECT 1 FROM cur.curation_events u WHERE u.undoes = c.id) "
        f"  AND id = (SELECT MAX(id) FROM cur.curation_events c2 "
        f"            WHERE c2.entry_id = c.entry_id AND c2.target_kind = c.target_kind "
        f"              AND c2.target_id = c.target_id AND c2.field = c.field "
        f"              AND c2.action IN (?, ?) "
        f"              AND NOT EXISTS (SELECT 1 FROM cur.curation_events u2 WHERE u2.undoes = c2.id))",
        (entry_id, ACTION_EDIT, ACTION_UNDO, ACTION_EDIT, ACTION_UNDO)).fetchall()
    return {(k, str(t), f): v for k, t, f, v in rows}


def history(conn: sqlite3.Connection, entry_id: str) -> List[Dict[str, Any]]:
    """
    Every event for one peptide, newest first, each marked with whether it still stands.

    :returns: Event dicts carrying ``id``, ``action``, ``field``, ``field_label``, ``old_value``,
        ``new_value``, ``note``, ``reviewer``, ``created_at``, ``undoes`` and ``undone_by``.
    """
    rows = conn.execute(
        "SELECT c.id, c.target_kind, c.target_id, c.field, c.old_value, c.new_value, c.action, "
        "       c.note, c.reviewer, c.created_at, c.undoes, "
        "       (SELECT u.id FROM cur.curation_events u WHERE u.undoes = c.id) AS undone_by "
        "FROM cur.curation_events c WHERE c.entry_id = ? ORDER BY c.id DESC", (entry_id,)).fetchall()
    out = []
    for (eid, kind, target_id, field, old, new, action, note, reviewer, created_at,
         undoes, undone_by) in rows:
        out.append({
            "id": eid, "target_kind": kind, "target_id": target_id, "field": field,
            "field_label": _field_label(kind, field) if field else None,
            "old_value": old, "new_value": new, "action": action, "note": note,
            "reviewer": reviewer, "created_at": created_at, "undoes": undoes,
            "undone_by": undone_by, "live": undone_by is None,
        })
    return out


def review_summary(conn: sqlite3.Connection, entry_id: str) -> Dict[str, Any]:
    """
    Who has touched one peptide and when, for the public page.

    :returns: ``{"reviewers": [...], "last_reviewed_at": str|None, "n_edits": int,
        "notes": [{"note", "reviewer", "created_at"}, ...]}``. Reviewers are listed in the order
        they first acted, so the person who did the work appears before anyone who amended it.
    """
    rows = conn.execute(
        f"SELECT c.action, c.reviewer, c.created_at, c.note FROM cur.curation_events c "
        f"WHERE c.entry_id = ? AND {_LIVE} ORDER BY c.id ASC", (entry_id,)).fetchall()
    reviewers: List[str] = []
    notes: List[Dict[str, str]] = []
    last_reviewed: Optional[str] = None
    n_edits = 0
    for action, reviewer, created_at, note in rows:
        if reviewer not in reviewers:
            reviewers.append(reviewer)
        if action == ACTION_EDIT:
            n_edits += 1
        if action in (ACTION_REVIEW, ACTION_EDIT):
            last_reviewed = created_at
        if note:
            notes.append({"note": note, "reviewer": reviewer, "created_at": created_at,
                          "action": action})
    return {"reviewers": reviewers, "last_reviewed_at": last_reviewed,
            "n_edits": n_edits, "notes": notes, "reviewed": bool(rows)}


def stats(conn: sqlite3.Connection) -> Dict[str, int]:
    """
    Progress across the reviewable corpus, for the curation dashboard.

    :returns: Counts of reviewable peptides, how many carry a live event, edits, notes and undos.
    """
    reviewable = conn.execute(
        "SELECT COUNT(*) FROM peptides WHERE COALESCE(is_decoy, 0) = 0 "
        "AND (COALESCE(TRIM(LITERATURE), '') != '' OR COALESCE(TRIM(PATENT), '') != '')"
    ).fetchone()[0]
    touched = conn.execute(
        f"SELECT COUNT(DISTINCT c.entry_id) FROM cur.curation_events c WHERE {_LIVE}").fetchone()[0]
    by_action = dict(conn.execute(
        f"SELECT c.action, COUNT(*) FROM cur.curation_events c WHERE {_LIVE} GROUP BY c.action"
    ).fetchall())
    return {
        "reviewable": int(reviewable),
        "reviewed": int(touched),
        "remaining": int(reviewable) - int(touched),
        "edits": int(by_action.get(ACTION_EDIT, 0)),
        "reviews": int(by_action.get(ACTION_REVIEW, 0)),
        "notes": int(by_action.get(ACTION_NOTE, 0)),
        "undos": int(by_action.get(ACTION_UNDO, 0)),
    }


def queue(conn: sqlite3.Connection, status: str = "pending", query: str = "",
          limit: int = 50, offset: int = 0) -> Tuple[List[Dict[str, Any]], int]:
    """
    Reviewable peptides, filtered by how far their review has got.

    :param status: ``"pending"`` (nobody has acted), ``"reviewed"`` (somebody has),
        ``"edited"`` (a value was corrected), or ``"all"``.
    :param query: Case-insensitive substring of the entry id, sequence or a recorded name.
    :param limit: Rows returned.
    :param offset: Rows to skip.
    :returns: ``(rows, total)``; each row carries ``entry_id``, ``sequence``, ``n_activities``,
        ``reviewers``, ``last_reviewed_at`` and ``n_edits``.
    """
    where = ["COALESCE(p.is_decoy, 0) = 0",
             "(COALESCE(TRIM(p.LITERATURE), '') != '' OR COALESCE(TRIM(p.PATENT), '') != '')"]
    params: List[Any] = []
    if query.strip():
        needle = f"%{query.strip().lower()}%"
        where.append("(lower(p.entry_id) LIKE ? OR lower(p.sequence) LIKE ? OR EXISTS ("
                     "SELECT 1 FROM peptide_names pn WHERE pn.entry_id = p.entry_id "
                     "AND lower(pn.name) LIKE ?))")
        params.extend([needle] * 3)

    touched = (f"EXISTS (SELECT 1 FROM cur.curation_events c WHERE c.entry_id = p.entry_id AND "
               f"NOT EXISTS (SELECT 1 FROM cur.curation_events u WHERE u.undoes = c.id))")
    edited = (f"EXISTS (SELECT 1 FROM cur.curation_events c WHERE c.entry_id = p.entry_id "
              f"AND c.action = '{ACTION_EDIT}' AND NOT EXISTS "
              f"(SELECT 1 FROM cur.curation_events u WHERE u.undoes = c.id))")
    if status == "pending":
        where.append(f"NOT {touched}")
    elif status == "reviewed":
        where.append(touched)
    elif status == "edited":
        where.append(edited)

    clause = " AND ".join(where)
    total = conn.execute(f"SELECT COUNT(*) FROM peptides p WHERE {clause}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT p.entry_id, p.sequence, "
        f"  (SELECT COUNT(*) FROM activities a WHERE a.entry_id = p.entry_id) AS n_activities "
        f"FROM peptides p WHERE {clause} ORDER BY p.entry_id LIMIT ? OFFSET ?",
        params + [int(limit), int(offset)]).fetchall()

    out = []
    for entry_id, sequence, n_activities in rows:
        summary = review_summary(conn, entry_id)
        out.append({"entry_id": entry_id, "sequence": sequence,
                    "n_activities": int(n_activities),
                    "reviewers": summary["reviewers"],
                    "last_reviewed_at": summary["last_reviewed_at"],
                    "n_edits": summary["n_edits"]})
    return out, int(total)


def _provenance(literature: str, patent: str) -> List[Dict[str, str]]:
    """
    Parses the pipe-separated ``source:docid.json`` tokens into document references.

    :returns: ``[{"source", "doc_id", "kind"}, ...]``; unparseable tokens are skipped rather
        than raised on, because a malformed token should cost one evidence link, not the page.
    """
    docs: List[Dict[str, str]] = []
    for kind, blob in (("literature", literature or ""), ("patent", patent or "")):
        for token in blob.split("|"):
            token = token.strip()
            if not token or ":" not in token:
                continue
            source, _, name = token.partition(":")
            doc_id = name[:-5] if name.endswith(".json") else name
            if source.strip() and doc_id.strip():
                docs.append({"source": source.strip(), "doc_id": doc_id.strip(), "kind": kind})
    return docs


def record(conn: sqlite3.Connection, entry_id: str) -> Optional[Dict[str, Any]]:
    """
    Everything the review page shows for one peptide: values, their origin, and its history.

    Each field carries both the pipeline value and the curated one, so the page can show what
    was extracted beside what a curator made of it rather than silently replacing one with the
    other.

    :returns: ``None`` when the peptide does not exist or is out of scope.
    """
    row = conn.execute(
        "SELECT entry_id, sequence, source_organism, LITERATURE, PATENT, source "
        "FROM peptides WHERE entry_id = ? AND COALESCE(is_decoy, 0) = 0", (entry_id,)).fetchone()
    if row is None:
        return None
    entry_id, sequence, source_organism, literature, patent, source = row
    if not ((literature or "").strip() or (patent or "").strip()):
        return None

    curated = curated_fields(conn, entry_id)
    name_row = conn.execute(
        "SELECT name FROM peptide_names WHERE entry_id = ? ORDER BY rowid LIMIT 1",
        (entry_id,)).fetchone()

    def field(kind: str, target_id: str, name: str, pipeline: Any) -> Dict[str, Any]:
        key = (kind, str(target_id), name)
        return {"field": name, "label": _field_label(kind, name),
                "pipeline_value": "" if pipeline is None else str(pipeline),
                "curated_value": curated.get(key),
                "value": curated.get(key) if key in curated else (
                    "" if pipeline is None else str(pipeline)),
                "is_curated": key in curated}

    peptide_fields = [field(KIND_PEPTIDE, entry_id, PEPTIDE_NAME_FIELD,
                            name_row[0] if name_row else ""),
                      field(KIND_PEPTIDE, entry_id, "sequence", sequence),
                      field(KIND_PEPTIDE, entry_id, "source_organism", source_organism)]

    activities = []
    for act in conn.execute(
            "SELECT id, activity_group, activity_type, value, unit, target_organism, "
            "       target_taxid, source_accession FROM activities WHERE entry_id = ? "
            "ORDER BY id", (entry_id,)).fetchall():
        act_id = str(act[0])
        activities.append({
            "id": act_id,
            "source_accession": act[7],
            "target_taxid": act[6],
            "fields": [field(KIND_ACTIVITY, act_id, name, value) for name, value in (
                ("activity_group", act[1]), ("activity_type", act[2]), ("value", act[3]),
                ("unit", act[4]), ("target_organism", act[5]))],
        })

    return {"entry_id": entry_id, "source": source,
            "documents": _provenance(literature, patent),
            "peptide_fields": peptide_fields, "activities": activities,
            "history": history(conn, entry_id), "summary": review_summary(conn, entry_id)}


#: Curated activity fields mapped to the SQL type the column expects, so a value typed into a
#: text box lands in `activities` as the right type rather than as a string in a float column.
_ACTIVITY_CASTS: Dict[str, str] = {
    "activity_group": "text", "activity_type": "text", "unit": "text",
    "target_organism": "text", "value": "float",
}


def _coerce(value: Optional[str], kind: str) -> Any:
    """
    :returns: `value` in the column's type, or ``None`` when it is blank or uninterpretable. A
        number that will not parse is cleared rather than written as text, because a string in a
        REAL column would read back as a silent type error in every consumer downstream.
    """
    if value is None or str(value).strip() == "":
        return None
    if kind == "float":
        try:
            return float(str(value).replace(",", "."))
        except ValueError:
            return None
    return str(value)


def apply_to_database(conn: sqlite3.Connection) -> Dict[str, int]:
    """
    Replays every live curated value onto the just-rebuilt ``peptides`` and ``activities``.

    Step 44 drops and repopulates both tables from the CSVs on each run, which is right for
    everything the pipeline derives and wrong for a curator's correction, which the pipeline
    knows nothing about. This table is never dropped, so the corrections are reapplied here
    afterwards -- the same arrangement ``peptide_overrides`` has, extended to activities and to
    a history that can be undone.

    Field names reach raw SQL here, so each is checked against the editable sets again rather
    than trusted because it was checked when written.

    :param conn: Open connection, after the pipeline tables have been repopulated.
    :returns: Counts of what was applied and what could not be.
    """
    create_schema(conn)
    applied = skipped_missing = skipped_field = 0

    rows = conn.execute(
        f"SELECT c.entry_id, c.target_kind, c.target_id, c.field, c.new_value "
        f"FROM cur.curation_events c WHERE c.field IS NOT NULL AND c.action IN (?, ?) AND {_LIVE} "
        f"  AND c.id = (SELECT MAX(id) FROM cur.curation_events c2 "
        f"              WHERE c2.entry_id = c.entry_id AND c2.target_kind = c.target_kind "
        f"                AND c2.target_id = c.target_id AND c2.field = c.field "
        f"                AND c2.action IN (?, ?) AND NOT EXISTS "
        f"                (SELECT 1 FROM cur.curation_events u WHERE u.undoes = c2.id))",
        (ACTION_EDIT, ACTION_UNDO, ACTION_EDIT, ACTION_UNDO)).fetchall()

    for entry_id, kind, target_id, field, value in rows:
        try:
            _check_field(kind, field)
        except CurationError:
            skipped_field += 1
            continue

        if kind == KIND_PEPTIDE and field == PEPTIDE_NAME_FIELD:
            exists = conn.execute("SELECT 1 FROM peptides WHERE entry_id = ?",
                                  (entry_id,)).fetchone()
            if exists is None:
                skipped_missing += 1
                continue
            # The names table holds several per peptide; a curated primary name replaces the
            # first row rather than adding yet another spelling to the pile.
            conn.execute("DELETE FROM peptide_names WHERE entry_id = ?", (entry_id,))
            if value:
                conn.execute("INSERT INTO peptide_names (entry_id, name) VALUES (?, ?)",
                             (entry_id, value))
            applied += 1
        elif kind == KIND_PEPTIDE:
            cur = conn.execute(f"UPDATE peptides SET {field} = ? WHERE entry_id = ?",
                               (_coerce(value, "text"), entry_id))
            applied += cur.rowcount
            skipped_missing += (cur.rowcount == 0)
        else:
            cast = _ACTIVITY_CASTS.get(field, "text")
            cur = conn.execute(f"UPDATE activities SET {field} = ? WHERE id = ?",
                               (_coerce(value, cast), int(target_id)))
            applied += cur.rowcount
            skipped_missing += (cur.rowcount == 0)

    conn.commit()
    summary = {"applied": applied, "skipped_missing": skipped_missing,
               "skipped_field": skipped_field, "considered": len(rows)}
    if rows:
        logger.info("Curation replay: %s of %s values applied (%s gone from this release, "
                    "%s no longer editable).", applied, len(rows), skipped_missing,
                    skipped_field)
    return summary


def pending_changes(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """
    Every staged value that a commit would write into the release database.

    Shown on the commit page so a curator sees exactly what is about to change, rather than
    being asked to trust a count.

    :param conn: Open connection with the staging database attached.
    :returns: One row per field, with the value the release currently holds beside the staged
        replacement, newest first.
    """
    rows = conn.execute(
        f"SELECT c.entry_id, c.target_kind, c.target_id, c.field, c.new_value, c.reviewer, "
        f"       c.created_at FROM cur.curation_events c "
        f"WHERE c.field IS NOT NULL AND c.action IN (?, ?) AND {_LIVE} "
        f"  AND c.id = (SELECT MAX(id) FROM cur.curation_events c2 "
        f"              WHERE c2.entry_id = c.entry_id AND c2.target_kind = c.target_kind "
        f"                AND c2.target_id = c.target_id AND c2.field = c.field "
        f"                AND c2.action IN (?, ?) AND NOT EXISTS "
        f"                (SELECT 1 FROM cur.curation_events u WHERE u.undoes = c2.id)) "
        f"ORDER BY c.id DESC",
        (ACTION_EDIT, ACTION_UNDO, ACTION_EDIT, ACTION_UNDO)).fetchall()

    out: List[Dict[str, Any]] = []
    for entry_id, kind, target_id, field, new_value, reviewer, created_at in rows:
        if kind == KIND_PEPTIDE and field == PEPTIDE_NAME_FIELD:
            row = conn.execute("SELECT name FROM peptide_names WHERE entry_id = ? "
                               "ORDER BY rowid LIMIT 1", (entry_id,)).fetchone()
        elif kind == KIND_PEPTIDE:
            row = conn.execute(f"SELECT {field} FROM peptides WHERE entry_id = ?",
                               (entry_id,)).fetchone()
        else:
            row = conn.execute(f"SELECT {field} FROM activities WHERE id = ?",
                               (int(target_id),)).fetchone()
        out.append({
            "entry_id": entry_id, "target_kind": kind, "target_id": target_id,
            "field": field, "field_label": _field_label(kind, field),
            "release_value": "" if row is None or row[0] is None else str(row[0]),
            "staged_value": new_value or "",
            "reviewer": reviewer, "created_at": created_at,
            "missing": row is None,
        })
    return out


#: Table the commit materialises into the *release* database so the published site and the
#: Zenodo archive carry the attribution. The staging database is working state and does not
#: ship; this is the committed record of who checked what.
PUBLISHED_REVIEWS_DDL = """
CREATE TABLE IF NOT EXISTS curation_reviews (
    target_kind TEXT NOT NULL,
    target_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    reviewers TEXT NOT NULL,
    reviewed_at TEXT NOT NULL,
    n_edits INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    PRIMARY KEY (target_kind, target_id)
);
CREATE INDEX IF NOT EXISTS idx_curation_reviews_entry ON curation_reviews(entry_id);
"""


def publish_reviews(conn: sqlite3.Connection) -> int:
    """
    Materialises the review attribution into the release database.

    Called by the commit, after the values have been applied. The public peptide page reads this
    table to badge a verified activity and to show the notes a curator left, so the attribution
    travels with the release rather than living only in a staging file on one machine.

    Rebuilt wholesale each time rather than merged: it is a projection of the event log, and a
    review that was undone must disappear from it.

    :param conn: Open connection with the staging database attached.
    :returns: How many rows were published.
    """
    conn.executescript(PUBLISHED_REVIEWS_DDL)
    conn.execute("DELETE FROM curation_reviews")

    rows = conn.execute(
        f"SELECT c.target_kind, c.target_id, c.entry_id, c.action, c.reviewer, c.created_at, "
        f"       c.note FROM cur.curation_events c WHERE {_LIVE} AND c.action IN (?, ?, ?) "
        f"ORDER BY c.id ASC",
        (ACTION_REVIEW, ACTION_EDIT, ACTION_NOTE)).fetchall()

    state: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for kind, target_id, entry_id, action, reviewer, created_at, note in rows:
        key = (kind, str(target_id))
        entry = state.setdefault(key, {"entry_id": entry_id, "reviewers": [], "at": created_at,
                                       "n_edits": 0, "notes": []})
        if reviewer not in entry["reviewers"]:
            entry["reviewers"].append(reviewer)
        entry["at"] = created_at
        if action == ACTION_EDIT:
            entry["n_edits"] += 1
        if note:
            entry["notes"].append(f"{note} — {reviewer}, {created_at}")

    conn.executemany(
        "INSERT INTO curation_reviews (target_kind, target_id, entry_id, reviewers, "
        "reviewed_at, n_edits, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(kind, target_id, v["entry_id"], ", ".join(v["reviewers"]), v["at"], v["n_edits"],
          "\n".join(v["notes"]) or None) for (kind, target_id), v in state.items()])
    conn.commit()
    logger.info("Published %s review attributions into the release database.", len(state))
    return len(state)


def published_reviews(conn: sqlite3.Connection, entry_id: str) -> Dict[str, Dict[str, Any]]:
    """
    The committed review attribution for one peptide, as the public page reads it.

    Reads the release database only, so it works on a published copy with no staging file
    anywhere near it.

    :param conn: Connection to the release database.
    :param entry_id: Peptide to report on.
    :returns: ``{"peptide": {...}} | {activity_id: {...}}`` keyed by target id, with the peptide
        keyed under its entry id. Empty when nothing has been committed for it.
    """
    try:
        rows = conn.execute(
            "SELECT target_kind, target_id, reviewers, reviewed_at, n_edits, notes "
            "FROM curation_reviews WHERE entry_id = ?", (entry_id,)).fetchall()
    except sqlite3.OperationalError:
        return {}        # a release built before any review was committed
    out: Dict[str, Dict[str, Any]] = {}
    for kind, target_id, reviewers, reviewed_at, n_edits, notes in rows:
        out[str(target_id)] = {
            "kind": kind,
            "reviewers": [r.strip() for r in (reviewers or "").split(",") if r.strip()],
            "reviewed_at": reviewed_at, "n_edits": int(n_edits or 0),
            "notes": [n for n in (notes or "").split("\n") if n.strip()],
        }
    return out
