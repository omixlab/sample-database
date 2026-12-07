"""
The curation interface: reviewing what sAMPle extracted, inside the platform application.

Mounted under ``/admin/curation`` and reached from the Admin area, so there is one application,
one set of accounts and one sign-in. :mod:`sample.admin` owns the accounts and the session
cookie; this module owns the review.

Corrections are staged in a separate database (:mod:`sample.curation`) and change nothing a
visitor or a download can see until somebody commits them, which is why the commit console also
rebuilds the serialized archive and the Zenodo dump: the review is only finished once what ships
agrees with the database it was built from.
"""
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from sample import admin as admin_mod
from sample import curation_evidence
from sample import curation_review as curation
from sample.api.common import STATIC_DIR, templates

logger = logging.getLogger("sample.api.curation_app")

#: Records per page in the queue.
PER_PAGE = 50

#: Where the interface lives. Templates build their links from it, so moving the mount point is
#: a one-line change rather than a search through the markup.
PREFIX = "/admin/curation"

router = APIRouter(prefix=PREFIX, tags=["curation"], include_in_schema=False)


def _connect() -> sqlite3.Connection:
    """
    :returns: The release database with the staging database attached. Reviews are written to
        the staging file; the release is only changed by a commit.
    """
    return curation.connect()


def current_user(request: Request) -> Optional[str]:
    """
    :param request: Incoming request.
    :returns: The signed-in curator's username, or ``None``. Delegates to the admin area so the
        two share one session rather than issuing cookies that could disagree.
    """
    from sample.api.admin import current_admin

    return current_admin(request)


def _login_redirect() -> RedirectResponse:
    """:returns: A redirect to the admin sign-in, which is the only sign-in there is."""
    return RedirectResponse(url="/admin/login", status_code=303)


def create_app() -> FastAPI:
    """
    Builds a standalone application serving only the curation interface.

    Used by ``sample-cli curate --standalone`` and by the tests. The normal path is the platform
    application, which mounts :data:`router` alongside everything else.

    :returns: The configured app.
    """
    from sample.api.admin import router as admin_router

    app = FastAPI(title="sAMPle curation", docs_url=None, redoc_url=None)
    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    # The admin router carries the sign-in this interface redirects to.
    app.include_router(admin_router)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def _home() -> Any:
        return RedirectResponse(url=PREFIX, status_code=303)

    return app


@router.get("", response_class=HTMLResponse)
def queue(request: Request, status: str = "pending", q: str = "", page: int = 1) -> Any:
    """The review queue: which extracted records still need a human to look at them."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    page = max(1, int(page))
    conn = _connect()
    try:
        rows, total = curation.queue(conn, status=status, query=q,
                                     limit=PER_PAGE, offset=(page - 1) * PER_PAGE)
        progress = curation.stats(conn)
    finally:
        conn.close()
    return templates.TemplateResponse(request, "curation_queue.html", {
        "title": "Curation queue", "user": user, "rows": rows, "total": total,
        "status": status, "query": q, "page": page, "per_page": PER_PAGE,
        "pages": max(1, (total + PER_PAGE - 1) // PER_PAGE), "stats": progress})

@router.get("/record/{entry_id}", response_class=HTMLResponse)
def record(request: Request, entry_id: str) -> Any:
    """One record, with its values, its provenance and its history."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    conn = _connect()
    try:
        data = curation.record(conn, entry_id)
        verified = curation.verified_activities(conn, entry_id) if data else {}
    finally:
        conn.close()
    if data is None:
        return templates.TemplateResponse(request, "curation_missing.html", {
            "title": "Not reviewable", "user": user, "entry_id": entry_id}, status_code=404)
    return templates.TemplateResponse(request, "curation_record.html", {
        "title": entry_id, "user": user, "record": data, "verified": verified,
        "peptide_fields": curation.EDITABLE_PEPTIDE_FIELDS,
        "activity_fields": curation.EDITABLE_ACTIVITY_FIELDS})

@router.post("/record/{entry_id}/edit")
async def edit(request: Request, entry_id: str) -> Any:
    """Applies one correction and returns to the record."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    form = await request.form()
    conn = _connect()
    try:
        curation.record_edit(
            conn, entry_id,
            target_kind=str(form.get("target_kind", curation.KIND_PEPTIDE)),
            target_id=str(form.get("target_id", entry_id)),
            field=str(form.get("field", "")),
            new_value=str(form.get("value", "")),
            reviewer=user,
            note=str(form.get("note", "")).strip() or None)
        message = "Saved."
    except curation.CurationError as error:
        message = str(error)
    finally:
        conn.close()
    return RedirectResponse(url=f"{PREFIX}/record/{entry_id}?message={message}", status_code=303)

@router.post("/record/{entry_id}/review")
async def review(request: Request, entry_id: str) -> Any:
    """Marks the record, or one activity of it, as checked and correct."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    form = await request.form()
    target_id = str(form.get("target_id", "")).strip()
    conn = _connect()
    try:
        curation.record_review(
            conn, entry_id, reviewer=user,
            note=str(form.get("note", "")).strip() or None,
            target_kind=(curation.KIND_ACTIVITY if target_id else curation.KIND_PEPTIDE),
            target_id=target_id or entry_id)
        message = "Marked as reviewed."
    except curation.CurationError as error:
        message = str(error)
    finally:
        conn.close()
    return RedirectResponse(url=f"{PREFIX}/record/{entry_id}?message={message}", status_code=303)

@router.post("/record/{entry_id}/note")
async def note(request: Request, entry_id: str) -> Any:
    """Attaches a note, which the public peptide page will show."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    form = await request.form()
    conn = _connect()
    try:
        curation.record_note(conn, entry_id, reviewer=user,
                             note=str(form.get("note", "")))
        message = "Note added."
    except curation.CurationError as error:
        message = str(error)
    finally:
        conn.close()
    return RedirectResponse(url=f"{PREFIX}/record/{entry_id}?message={message}", status_code=303)

@router.post("/record/{entry_id}/undo")
async def undo(request: Request, entry_id: str) -> Any:
    """Reverses one event, including an earlier undo."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    form = await request.form()
    conn = _connect()
    try:
        curation.undo(conn, int(form.get("event_id", 0)), reviewer=user,
                      note=str(form.get("note", "")).strip() or None)
        message = "Reverted."
    except (curation.CurationError, ValueError) as error:
        message = str(error)
    finally:
        conn.close()
    return RedirectResponse(url=f"{PREFIX}/record/{entry_id}?message={message}", status_code=303)

@router.get("/evidence/{entry_id}")
def evidence(request: Request, entry_id: str, source: str, doc_id: str,
             kind: str = "literature", sentence: str = "") -> Any:
    """
    The extraction JSON and the located crop for one document, as JSON for the page to load
    on demand. Fetched per document rather than with the record, because rendering a crop
    costs a PDF open and a record can cite seven documents.
    """
    if current_user(request) is None:
        return Response(status_code=401)
    conn = _connect()
    try:
        data = curation.record(conn, entry_id)
    finally:
        conn.close()
    if data is None:
        return Response(status_code=404)
    sequence = next((f["value"] for f in data["peptide_fields"]
                     if f["field"] == "sequence"), "")
    found = curation_evidence.evidence_for(kind, source, doc_id, sequence, sentence)
    crop = found.get("crop")
    return {
        "pdf_url": (f"{PREFIX}/pdf/{kind}/{source}/{doc_id}" if found["pdf_exists"] else None),
        "crop_url": (f"{PREFIX}/crop/{os.path.basename(crop['png'])}" if crop else None),
        "page": (crop["page"] + 1) if crop else None,
        "matched": crop["matched"] if crop else None,
        "sentence": found["sentence"],
        "reason": found["reason"],
        "peptide": found["peptide"],
        "metadata": (found["extraction"] or {}).get("metadata"),
    }

@router.get("/crop/{name}")
def crop_image(request: Request, name: str) -> Any:
    """Serves a rendered crop out of the cache directory."""
    if current_user(request) is None:
        return Response(status_code=401)
    # Only a bare cache filename, so the path cannot be steered out of the directory.
    if not name.endswith(".png") or "/" in name or ".." in name:
        return Response(status_code=400)
    path = os.path.join(curation_evidence.CACHE_DIR, name)
    if not os.path.exists(path):
        return Response(status_code=404)
    return FileResponse(path, media_type="image/png")

@router.get("/pdf/{kind}/{source}/{doc_id}")
def pdf(request: Request, kind: str, source: str, doc_id: str) -> Any:
    """Serves the source document inline, so the browser opens it rather than downloading."""
    if current_user(request) is None:
        return Response(status_code=401)
    path = curation_evidence.pdf_path(kind, source, doc_id)
    if path is None:
        return Response(status_code=404)
    return FileResponse(path, media_type="application/pdf", headers={
        "Content-Disposition": f'inline; filename="{doc_id}.pdf"'})

@router.post("/commit")
async def commit(request: Request) -> Any:
    """Starts a commit: writes the staged corrections across, then rebuilds the artifacts."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    from sample import curation_commit, db as db_mod

    form = await request.form()
    try:
        curation_commit.start(
            db_mod.default_db_path(),
            skip_rebuild=str(form.get("skip_rebuild", "")) == "1")
        message = "Commit started."
    except RuntimeError as error:
        message = str(error)
    return RedirectResponse(url=f"{PREFIX}/commit?message={message}", status_code=303)

@router.get("/commit", response_class=HTMLResponse)
def commit_page(request: Request) -> Any:
    """The commit console: what is staged, and the running job's log."""
    user = current_user(request)
    if user is None:
        return _login_redirect()
    from sample import curation_commit

    conn = _connect()
    try:
        progress = curation.stats(conn)
        pending = curation.pending_changes(conn)
    finally:
        conn.close()
    return templates.TemplateResponse(request, "curation_commit.html", {
        "title": "Commit review", "user": user, "stats": progress,
        "pending": pending, "job": curation_commit.current_job().snapshot()})

@router.get("/commit/status")
def commit_status(request: Request, offset: int = 0) -> Any:
    """
    The job's state and whatever it has logged since `offset`.

    Polled rather than streamed: polling survives a proxy that buffers responses, and a
    rebuild logs slowly enough that a second between updates is not noticeable.
    """
    if current_user(request) is None:
        return Response(status_code=401)
    from sample import curation_commit

    return curation_commit.current_job().snapshot(offset=max(0, int(offset)))
