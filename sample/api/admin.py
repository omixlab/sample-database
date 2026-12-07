"""
The administrator interface: sign-in, account management and manual record edits.

Mounted under ``/admin`` and deliberately kept out of the OpenAPI schema -- it is an operator
tool, not part of the public API, and listing its routes in the published documentation would
advertise them to everyone reading the API docs.

**What "manual edit" means here, and what it cannot mean.** Most tables in this database are
*derived*: step 44 rebuilds peptides, descriptors, activities, names, families and the
bibliography from the CSVs, dropping and repopulating as they go. A value written directly to one
of those tables is erased by the next pipeline run -- so a change made here is instead recorded in
:class:`~sample.models.PeptideOverride`, which step 44 does not touch, and
:func:`sample.serialize.load_sql_database` reapplies every row there onto the freshly rebuilt
``peptides`` table before it hands the database back. The correction survives as many rebuilds as
it takes for the underlying source data to actually fix itself.

Editing is still restricted to :class:`~sample.models.Peptide` fields a curator would plausibly
correct (see :data:`~sample.config.EDITABLE_PEPTIDE_FIELDS`), and every save is recorded in the log
with the account that made it, in addition to the durable override row.

Names are not editable here. A peptide's names live in :class:`~sample.models.PeptideName`, one row
per synonym, so editing them is a different shape of operation than overwriting a column -- it is
add/remove against a set. Pretending otherwise with a single text box would silently drop the other
60,648 harvested synonyms.
"""
import logging
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from sample import admin as admin_mod
from sample import issues as issues_mod
from sample import pdf_submissions as pdf_mod
from sample import submissions as sub_mod
from sample import users as users_mod
from sample.api.common import templates
from sample.config import EDITABLE_ACTIVITY_FIELDS, EDITABLE_PEPTIDE_FIELDS

logger = logging.getLogger("sample.api.admin")

router = APIRouter(prefix="/admin", tags=["admin"], include_in_schema=False)


async def _field(request: Request, name: str, default: str = "") -> str:
    """
    Reads one value from a submitted form.

    Read this way rather than through FastAPI's ``Form(...)`` parameters, which is the more
    idiomatic spelling but fails *at import* when ``python-multipart`` is absent -- one such
    parameter anywhere stops the whole application from starting, rather than breaking only the
    page that uses it. Reading the body here fails at request time instead, which is the failure
    the page routes already have.

    ``python-multipart`` is required either way: Starlette 1.4 asserts on it for **all** form
    parsing, not only multipart uploads, so it is now declared in the web environment. That was
    not true of the 1.3 series, where urlencoded bodies parsed without it -- which is exactly why
    it went undeclared for so long.

    :param request: Incoming request.
    :param name: Field to read.
    :param default: Value when the field is absent.
    :returns: The submitted value, stripped.
    """
    form = await request.form()
    value = form.get(name)
    return str(value).strip() if value is not None else default


def _session() -> Any:
    """
    :returns: A writable transactional session, with the durable admin, override, and issue tables
        guaranteed to exist. Each has the opposite lifecycle from the pipeline-derived tables (see
        :func:`sample.engine.create_table`), so none is created by a schema reset -- only here,
        on demand.
    """
    from sample.engine import create_table, session_scope
    from sample.models import (
        ActivityOverride,
        Admin,
        CommunitySubmission,
        ContributorUser,
        IssueReport,
        PdfSubmissionJob,
        PeptideOverride,
    )

    create_table(Admin)
    create_table(ContributorUser)
    create_table(PeptideOverride)
    create_table(ActivityOverride)
    create_table(IssueReport)
    create_table(CommunitySubmission)
    create_table(PdfSubmissionJob)
    users_mod.ensure_contributor_schema()
    return session_scope()


def current_admin(request: Request) -> Optional[str]:
    """
    Identifies the signed-in administrator — either a legacy :class:`~sample.models.Admin`
    account (``sample_admin`` cookie) or an approved :class:`~sample.models.ContributorUser`
    granted ``role="admin"`` (``sample_user`` cookie).

    Returns ``None`` if the account is flagged ``must_change_password == 1`` so a One-Time
    Password login cannot invoke admin actions before setting a personal password.
    """
    admin_token = request.cookies.get(admin_mod.SESSION_COOKIE, "")
    user_token = request.cookies.get(users_mod.USER_SESSION_COOKIE, "")
    if not admin_token and not user_token:
        return None
    try:
        with _session() as session:
            if admin_token:
                adm = admin_mod.admin_for_token(session, admin_token)
                if adm is not None and not bool(getattr(adm, "must_change_password", 0)):
                    return adm.username
            if user_token:
                user = users_mod.user_for_token(session, user_token)
                if (
                    user is not None
                    and (getattr(user, "role", None) or "contributor") == "admin"
                    and not bool(getattr(user, "must_change_password", 0))
                ):
                    return user.username
            return None
    except Exception as e:
        logger.error(f"Could not verify admin session: {e}")
        return None


def _redirect_to_login() -> RedirectResponse:
    """:returns: A redirect to the unified sign-in page, as a GET."""
    return RedirectResponse(url="/login?next=/admin", status_code=303)


def _render(request: Request, username: str, **extra: Any) -> Any:
    """
    Renders the dashboard with the account list.

    :param request: Incoming request.
    :param username: The signed-in administrator.
    :param extra: Message or error to display.
    :returns: The rendered ``admin.html``.
    """
    with _session() as session:
        admins = [
            {
                "username": a.username,
                "full_name": getattr(a, "full_name", None),
                "email": getattr(a, "email", None),
                "is_active": bool(a.is_active),
                "must_change_password": bool(getattr(a, "must_change_password", 0)),
                "created_at": a.created_at,
            }
            for a in admin_mod.list_admins(session)
        ]
        issue_counts = issues_mod.count_issues(session)
        submission_counts = sub_mod.count_submissions(session)
        pdf_job_counts = pdf_mod.count_pdf_jobs(session)
        user_counts = users_mod.count_users(session)
        registered_users = [
            users_mod.user_to_dict(u)
            for u in users_mod.list_users(session, status="all", limit=500)
        ]
        admin_users = [u for u in registered_users if u.get("is_admin")]
    return templates.TemplateResponse(request, "admin.html", {
        "active_tab": "admin", "title": "Administration",
        "username": username, "admins": admins,
        "admin_users": admin_users,
        "registered_users": registered_users,
        "issue_counts": issue_counts,
        "submission_counts": submission_counts,
        "pdf_job_counts": pdf_job_counts,
        "user_counts": user_counts,
        "editable_fields": EDITABLE_PEPTIDE_FIELDS,
        "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
        **extra,
    })


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request) -> Any:
    """
    The sign-in page.

    :param request: Incoming request.
    :returns: The form, or a redirect to the dashboard when already signed in.
    """
    if current_admin(request):
        return RedirectResponse(url="/admin", status_code=303)
    with _session() as session:
        no_accounts = not admin_mod.list_admins(session)
    return templates.TemplateResponse(request, "admin_login.html", {
        "title": "Sign in", "active_tab": "admin", "no_accounts": no_accounts,
    })


@router.post("/login")
async def login(request: Request) -> Any:
    """
    Checks credentials and starts a session (accepts both legacy ``Admin`` accounts and
    approved ``ContributorUser`` accounts with ``role="admin"``).
    """
    form = await request.form()
    username = str(form.get("username") or "").strip()
    password = str(form.get("password") or "")

    with _session() as session:
        adm = admin_mod.authenticate(session, username, password)
        if adm is not None:
            token = admin_mod.issue_token(adm.username, int(adm.token_version or 1))
            name = adm.username
            must_change = bool(getattr(adm, "must_change_password", 0))
            cookie_name = admin_mod.SESSION_COOKIE
            cookie_ttl = admin_mod.SESSION_TTL_SECONDS
        else:
            user, _ = users_mod.authenticate_user(session, username, password)
            if user is None or (getattr(user, "role", None) or "contributor") != "admin":
                logger.warning(f"Failed admin sign-in for {str(username).strip().lower()!r}.")
                return templates.TemplateResponse(request, "admin_login.html", {
                    "title": "Sign in", "active_tab": "admin",
                    "error": "Incorrect username or password.",
                }, status_code=401)
            token = users_mod.issue_user_token(user.username, int(user.token_version or 1))
            name = user.username
            must_change = bool(getattr(user, "must_change_password", 0))
            cookie_name = users_mod.USER_SESSION_COOKIE
            cookie_ttl = users_mod.USER_SESSION_TTL_SECONDS

    target_url = "/account/change-password" if must_change else "/admin"
    response = RedirectResponse(url=target_url, status_code=303)
    response.set_cookie(
        cookie_name, token,
        max_age=cookie_ttl,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    logger.info(f"Admin {name!r} signed in.")
    return response


@router.post("/logout")
def logout(request: Request) -> Any:
    """
    Ends the session cleanly for both legacy admin and contributor-admin cookies.
    """
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(admin_mod.SESSION_COOKIE, path="/")
    response.delete_cookie(users_mod.USER_SESSION_COOKIE, path="/")
    return response


@router.get("", response_class=HTMLResponse)
def dashboard(request: Request) -> Any:
    """
    The administration dashboard.

    :param request: Incoming request.
    :returns: The dashboard, or a redirect to sign in.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()
    return _render(request, username)


@router.post("/password")
async def change_password(request: Request) -> Any:
    """
    Changes the signed-in administrator's own password (works for both legacy ``Admin`` and
    ``ContributorUser`` with ``role="admin"``).
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    current_password = str(form.get("current_password") or "")
    new_password = str(form.get("new_password") or "")
    confirm_password = str(form.get("confirm_password") or "")

    if new_password != confirm_password:
        return _render(request, username, error="The new passwords did not match.")

    cookie_name = admin_mod.SESSION_COOKIE
    cookie_ttl = admin_mod.SESSION_TTL_SECONDS
    try:
        with _session() as session:
            if request.cookies.get(admin_mod.SESSION_COOKIE):
                if admin_mod.authenticate(session, username, current_password) is None:
                    logger.warning(f"Admin {username!r} gave the wrong current password.")
                    return _render(request, username, error="Your current password is incorrect.")
                adm = admin_mod.set_password(session, username, new_password)
                token = admin_mod.issue_token(adm.username, int(adm.token_version))
            else:
                user = users_mod.change_user_password(
                    session, username, current_password, new_password
                )
                token = users_mod.issue_user_token(user.username, int(user.token_version))
                cookie_name = users_mod.USER_SESSION_COOKIE
                cookie_ttl = users_mod.USER_SESSION_TTL_SECONDS
    except (admin_mod.AdminError, users_mod.UserError) as e:
        return _render(request, username, error=str(e))

    response = RedirectResponse(url="/admin", status_code=303)
    response.set_cookie(
        cookie_name, token, max_age=cookie_ttl,
        httponly=True, samesite="lax", secure=request.url.scheme == "https", path="/")
    return response


@router.post("/admins/reset-password")
async def reset_legacy_admin_password(request: Request) -> Any:
    """
    Resets a legacy administrator's password to a freshly generated One-Time Password (OTP)
    that must be changed on first login. Admins never see the previous password.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    target = await _field(request, "target")
    try:
        with _session() as session:
            otp = admin_mod.reset_admin_password_otp(session, target)
    except admin_mod.AdminError as e:
        return _render(request, username, error=str(e))

    return _render(
        request,
        username,
        otp_result={"username": target.strip().lower(), "otp": otp},
        message=f"Generated a one-time password for administrator '{target.strip().lower()}'.",
    )


@router.post("/admins/create")
async def add_admin(request: Request) -> Any:
    """
    Creates another administrator.

    :param request: Incoming request, carrying ``new_username`` and ``new_user_password``.
    :returns: The dashboard with the outcome.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    new_username = str(form.get("new_username") or "").strip()
    new_user_password = str(form.get("new_user_password") or "")

    try:
        with _session() as session:
            admin_mod.create_admin(session, new_username, new_user_password)
    except admin_mod.AdminError as e:
        return _render(request, username, error=str(e))
    logger.info(f"Admin {username!r} created account "
                f"{str(new_username).strip().lower()!r}.")
    return _render(request, username,
                   message=f"Created {str(new_username).strip().lower()!r}.")


@router.post("/admins/delete")
async def remove_admin(request: Request) -> Any:
    """
    Deletes another administrator.

    :param request: Incoming request, carrying ``target``.
    :returns: The dashboard with the outcome. Deleting your own account is refused, as is deleting
        the last active one -- see :func:`sample.admin.delete_admin`.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    target = await _field(request, "target")
    if str(target).strip().lower() == username:
        return _render(request, username,
                       error="You cannot delete the account you are signed in with.")
    try:
        with _session() as session:
            admin_mod.delete_admin(session, target)
    except admin_mod.AdminError as e:
        return _render(request, username, error=str(e))
    logger.info(f"Admin {username!r} deleted account {str(target).strip().lower()!r}.")
    return _render(request, username, message=f"Deleted {str(target).strip().lower()!r}.")


@router.post("/admins/toggle")
async def toggle_admin(request: Request) -> Any:
    """
    Suspends or re-enables another administrator.

    :param request: Incoming request, carrying ``target`` and ``active`` (``"1"`` to enable,
        anything else to suspend).
    :returns: The dashboard with the outcome.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    target = str(form.get("target") or "").strip()
    active = str(form.get("active") or "")

    if str(target).strip().lower() == username:
        return _render(request, username,
                       error="You cannot suspend the account you are signed in with.")
    try:
        with _session() as session:
            admin_mod.set_active(session, target, active == "1")
    except admin_mod.AdminError as e:
        return _render(request, username, error=str(e))
    return _render(request, username,
                   message=f"{str(target).strip().lower()!r} "
                           f"{'enabled' if active == '1' else 'suspended'}.")


@router.get("/entry", response_class=HTMLResponse)
def find_entry(request: Request, entry_id: str = "") -> Any:
    """
    Loads one peptide for editing.

    :param request: Incoming request.
    :param entry_id: The peptide to load.
    :returns: The dashboard with the record populated, or an error when it does not exist.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()
    if not entry_id.strip():
        return _render(request, username)

    from sqlalchemy import select

    from sample.models import Peptide

    with _session() as session:
        peptide = session.scalars(
            select(Peptide).where(Peptide.entry_id == entry_id.strip())).first()
        if peptide is None:
            return _render(request, username, error=f"No peptide with id {entry_id.strip()!r}.")
        record = {"entry_id": peptide.entry_id, "is_decoy": bool(peptide.is_decoy),
                  **{f: getattr(peptide, f, None) for f in EDITABLE_PEPTIDE_FIELDS}}
    return _render(request, username, record=record)


@router.post("/entry")
async def save_entry(request: Request) -> Any:
    """
    Writes hand-edited values back to a peptide.

    :param request: Incoming request; ``entry_id`` names the record and the edited fields are read
        from the same body, so the allow-list is applied in one place rather than repeated as
        parameters.
    :returns: The dashboard with the outcome.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    entry_id = str(form.get("entry_id") or "").strip()
    if not entry_id:
        return _render(request, username, error="No entry id was submitted.")

    from sqlalchemy import select

    from sample.models import Peptide

    with _session() as session:
        peptide = session.scalars(
            select(Peptide).where(Peptide.entry_id == entry_id.strip())).first()
        if peptide is None:
            return _render(request, username, error=f"No peptide with id {entry_id.strip()!r}.")

        changed = []
        for field in EDITABLE_PEPTIDE_FIELDS:
            if field not in form:
                continue
            new = str(form.get(field) or "").strip()
            old = str(getattr(peptide, field, "") or "")
            if new == old:
                continue
            # A peptide with no sequence is unusable: it is the key every other table joins on and
            # the input to every descriptor.
            if field == "sequence" and not new:
                return _render(request, username, error="A peptide's sequence may not be empty.")
            setattr(peptide, field, new)
            admin_mod.record_override(session, entry_id.strip(), field, new, username)
            changed.append(f"{field}: {old!r} -> {new!r}")

        record = {"entry_id": peptide.entry_id, "is_decoy": bool(peptide.is_decoy),
                  **{f: getattr(peptide, f, None) for f in EDITABLE_PEPTIDE_FIELDS}}

    if not changed:
        return _render(request, username, record=record, message="No changes to save.")

    # The audit trail: who changed what, since the edit itself leaves no other trace.
    logger.info(f"Admin {username!r} edited {entry_id.strip()!r}: {'; '.join(changed)}")
    return _render(request, username, record=record,
                   message=f"Saved {len(changed)} change(s) to {entry_id.strip()}. "
                           f"This will survive the next pipeline rebuild (step 44).")


# ---------------------------------------------------------------------------
# User-reported issues: queue, inspection, inline corrections & resolution
# ---------------------------------------------------------------------------

def _issue_redirect(issue_id: int, *, message: str = "", error: str = "") -> RedirectResponse:
    from urllib.parse import quote_plus

    params = []
    if message:
        params.append(f"message={quote_plus(message)}")
    if error:
        params.append(f"error={quote_plus(error)}")
    qs = ("?" + "&".join(params)) if params else ""
    return RedirectResponse(url=f"/admin/issues/{issue_id}{qs}", status_code=303)


def _issue_to_dict(issue: Any) -> dict:
    action = getattr(issue, "action_type", None) or "update"
    return {
        "id": issue.id,
        "entry_id": issue.entry_id,
        "scope": issue.scope,
        "action_type": action,
        "action_label": issues_mod.ACTION_LABELS.get(action, action),
        "activity_id": issue.activity_id,
        "field_name": issue.field_name,
        "target_summary": issue.target_summary,
        "description": issue.description,
        "suggested_value": issue.suggested_value,
        "reporter_name": issue.reporter_name,
        "reporter_email": issue.reporter_email,
        "status": issue.status,
        "created_at": issue.created_at,
        "resolved_by": issue.resolved_by,
        "resolved_at": issue.resolved_at,
        "resolution_note": issue.resolution_note,
    }


@router.get("/issues", response_class=HTMLResponse)
def list_user_issues(
    request: Request,
    status: str = "open",
    scope: str = "",
    action_type: str = "",
    q: str = "",
) -> Any:
    """
    The administrator queue of user-reported comments, update suggestions, and removal requests.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    clean_status = (status or "open").strip().lower()
    if clean_status not in (*issues_mod.STATUSES, "all"):
        clean_status = "open"
    clean_scope = (scope or "").strip().lower()
    if clean_scope not in issues_mod.SCOPES:
        clean_scope = ""
    clean_action = (action_type or "").strip().lower()
    if clean_action not in issues_mod.ACTION_TYPES:
        clean_action = ""

    with _session() as session:
        counts = issues_mod.count_issues(session)
        rows = [
            _issue_to_dict(r)
            for r in issues_mod.list_issues(
                session,
                status=clean_status,
                scope=clean_scope,
                action_type=clean_action,
                query=q,
            )
        ]

    return templates.TemplateResponse(request, "admin_issues.html", {
        "active_tab": "admin",
        "title": "Reported Issues",
        "username": username,
        "issues": rows,
        "counts": counts,
        "status": clean_status,
        "scope": clean_scope,
        "action_type": clean_action,
        "action_labels": issues_mod.ACTION_LABELS,
        "query": q,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.get("/issues/{issue_id}", response_class=HTMLResponse)
def inspect_user_issue(request: Request, issue_id: int) -> Any:
    """
    Inspects one user-reported issue alongside the live peptide record, names, and activities so
    an administrator can verify and fix the problem directly from one page.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    from sqlalchemy import select
    from sample.models import Activity, Peptide, PeptideName

    with _session() as session:
        issue = issues_mod.get_issue(session, issue_id)
        if issue is None:
            return RedirectResponse(
                url="/admin/issues?error=Issue+not+found.", status_code=303
            )
        issue_dict = _issue_to_dict(issue)
        peptide = session.scalars(
            select(Peptide).where(Peptide.entry_id == issue.entry_id)
        ).first()
        record = None
        is_curation_reviewable = False
        names = []
        activities = []
        flagged_activity = None
        if peptide is not None:
            record = {
                "entry_id": peptide.entry_id,
                "is_decoy": bool(peptide.is_decoy),
                **{f: getattr(peptide, f, None) for f in EDITABLE_PEPTIDE_FIELDS},
            }
            is_curation_reviewable = bool(
                (peptide.LITERATURE or "").strip() or (peptide.PATENT or "").strip()
            )
            names = [
                {"name": n.name, "source_db": n.source_db}
                for n in session.scalars(
                    select(PeptideName)
                    .where(PeptideName.entry_id == peptide.entry_id)
                    .order_by(PeptideName.name.asc())
                )
            ]
            for act in session.scalars(
                select(Activity)
                .where(Activity.entry_id == peptide.entry_id)
                .order_by(Activity.id.asc())
            ):
                act_dict = {
                    "id": act.id,
                    "activity_group": act.activity_group,
                    "target_organism": act.target_organism,
                    "activity_type": act.activity_type,
                    "value": act.value,
                    "unit": act.unit,
                    "mechanism_of_action": act.mechanism_of_action,
                    "source_accession": act.source_accession,
                }
                activities.append(act_dict)
                if issue.activity_id is not None and act.id == issue.activity_id:
                    flagged_activity = act_dict

    return templates.TemplateResponse(request, "admin_issue_detail.html", {
        "active_tab": "admin",
        "title": f"Issue #{issue_dict['id']} — {issue_dict['entry_id']}",
        "username": username,
        "issue": issue_dict,
        "record": record,
        "is_curation_reviewable": is_curation_reviewable,
        "names": names,
        "activities": activities,
        "flagged_activity": flagged_activity,
        "editable_peptide_fields": EDITABLE_PEPTIDE_FIELDS,
        "editable_activity_fields": EDITABLE_ACTIVITY_FIELDS,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.post("/issues/{issue_id}/status")
async def update_user_issue_status(request: Request, issue_id: int) -> Any:
    """Marks an issue as resolved, dismissed, or reopens it."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    new_status = str(form.get("status") or "").strip().lower()
    resolution_note = str(form.get("resolution_note") or "").strip() or None

    try:
        with _session() as session:
            issues_mod.update_issue_status(
                session, issue_id, new_status, username, resolution_note=resolution_note
            )
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    return _issue_redirect(issue_id, message=f"Issue #{issue_id} marked as {new_status}.")


@router.post("/issues/{issue_id}/fix-peptide")
async def fix_peptide_from_issue(request: Request, issue_id: int) -> Any:
    """
    Applies durable peptide/metadata field corrections from the issue detail page and optionally
    marks the issue resolved in the same transaction.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    mark_resolved = str(form.get("mark_resolved") or "") == "1"
    resolution_note = str(form.get("resolution_note") or "").strip()

    from sqlalchemy import select
    from sample.models import Peptide

    with _session() as session:
        issue = issues_mod.get_issue(session, issue_id)
        if issue is None:
            return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
        entry_id = issue.entry_id
        peptide = session.scalars(
            select(Peptide).where(Peptide.entry_id == entry_id)
        ).first()
        if peptide is None:
            return _issue_redirect(issue_id, error=f"Peptide {entry_id!r} no longer exists.")

        changed = []
        for field in EDITABLE_PEPTIDE_FIELDS:
            if field not in form:
                continue
            new = str(form.get(field) or "").strip()
            old = str(getattr(peptide, field, "") or "")
            if new == old:
                continue
            if field == "sequence" and not new:
                return _issue_redirect(issue_id, error="A peptide's sequence may not be empty.")
            setattr(peptide, field, new or None)
            admin_mod.record_override(session, entry_id, field, new or None, username)
            changed.append(f"{field}: {old!r} -> {new!r}")

        if not changed:
            return _issue_redirect(issue_id, message="No peptide fields were modified.")

        if mark_resolved:
            auto_note = resolution_note or f"Updated {', '.join(c.split(':')[0] for c in changed)}."
            issues_mod.update_issue_status(
                session, issue_id, "resolved", username, resolution_note=auto_note
            )

    logger.info(f"Admin {username!r} fixed {entry_id} via issue #{issue_id}: {'; '.join(changed)}")
    msg = f"Saved {len(changed)} peptide change(s)" + (" and marked issue resolved." if mark_resolved else ".")
    return _issue_redirect(issue_id, message=msg)


@router.post("/issues/{issue_id}/fix-activity")
async def fix_activity_from_issue(request: Request, issue_id: int) -> Any:
    """
    Applies durable corrections to a specific biological activity row and optionally marks the
    issue resolved in the same transaction.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    mark_resolved = str(form.get("mark_resolved") or "") == "1"
    resolution_note = str(form.get("resolution_note") or "").strip()
    try:
        activity_id = int(form.get("activity_id") or 0)
    except ValueError:
        return _issue_redirect(issue_id, error="Invalid activity id.")

    updates = {f: str(form.get(f) or "") for f in EDITABLE_ACTIVITY_FIELDS if f in form}

    try:
        with _session() as session:
            issue = issues_mod.get_issue(session, issue_id)
            if issue is None:
                return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
            changed = issues_mod.apply_activity_edit(
                session, issue.entry_id, activity_id, updates, username
            )
            if not changed:
                return _issue_redirect(issue_id, message="No activity fields were modified.")
            if mark_resolved:
                auto_note = (
                    resolution_note
                    or f"Corrected activity #{activity_id} ({', '.join(c.split(':')[0] for c in changed)})."
                )
                issues_mod.update_issue_status(
                    session, issue_id, "resolved", username, resolution_note=auto_note
                )
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    msg = f"Saved {len(changed)} change(s) to activity #{activity_id}" + (
        " and marked issue resolved." if mark_resolved else "."
    )
    return _issue_redirect(issue_id, message=msg)


@router.post("/issues/{issue_id}/delete-activity")
async def delete_activity_from_issue(request: Request, issue_id: int) -> Any:
    """Removes an erroneous activity row durably and optionally resolves the issue."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    mark_resolved = str(form.get("mark_resolved") or "") == "1"
    resolution_note = str(form.get("resolution_note") or "").strip()
    try:
        activity_id = int(form.get("activity_id") or 0)
    except ValueError:
        return _issue_redirect(issue_id, error="Invalid activity id.")

    try:
        with _session() as session:
            issue = issues_mod.get_issue(session, issue_id)
            if issue is None:
                return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
            summary = issues_mod.delete_activity(session, issue.entry_id, activity_id, username)
            if mark_resolved:
                auto_note = resolution_note or f"Removed activity #{activity_id} ({summary})."
                issues_mod.update_issue_status(
                    session, issue_id, "resolved", username, resolution_note=auto_note
                )
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    msg = f"Deleted activity #{activity_id}" + (
        " and marked issue resolved." if mark_resolved else "."
    )
    return _issue_redirect(issue_id, message=msg)


@router.post("/issues/{issue_id}/add-name")
async def add_name_from_issue(request: Request, issue_id: int) -> Any:
    """Adds a peptide name/synonym from the issue detail page."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    name = str(form.get("name") or "").strip()
    source_db = str(form.get("source_db") or "Admin curation").strip()
    mark_resolved = str(form.get("mark_resolved") or "") == "1"

    try:
        with _session() as session:
            issue = issues_mod.get_issue(session, issue_id)
            if issue is None:
                return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
            issues_mod.add_peptide_name(session, issue.entry_id, name, source_db, username)
            if mark_resolved:
                issues_mod.update_issue_status(
                    session, issue_id, "resolved", username,
                    resolution_note=f"Added peptide name {name!r}.",
                )
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    return _issue_redirect(issue_id, message=f"Added name {name!r}.")


@router.post("/issues/{issue_id}/delete-name")
async def delete_name_from_issue(request: Request, issue_id: int) -> Any:
    """Deletes an erroneous peptide name/synonym from the issue detail page."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    name = str(form.get("name") or "").strip()

    try:
        with _session() as session:
            issue = issues_mod.get_issue(session, issue_id)
            if issue is None:
                return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
            removed = issues_mod.delete_peptide_name(session, issue.entry_id, name, username)
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    return _issue_redirect(issue_id, message=f"Removed name {removed!r}.")


@router.post("/issues/{issue_id}/delete-peptide")
async def delete_peptide_from_issue(request: Request, issue_id: int) -> Any:
    """
    Removes an erroneous peptide record durably (recording a ``__deleted__`` override in
    ``peptide_overrides``) and optionally marks the issue resolved.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    mark_resolved = str(form.get("mark_resolved") or "") == "1"
    resolution_note = str(form.get("resolution_note") or "").strip()

    try:
        with _session() as session:
            issue = issues_mod.get_issue(session, issue_id)
            if issue is None:
                return RedirectResponse(url="/admin/issues?error=Issue+not+found.", status_code=303)
            entry_id = issue.entry_id
            issues_mod.delete_peptide(session, entry_id, username)
            if mark_resolved:
                auto_note = resolution_note or f"Removed peptide record {entry_id}."
                issues_mod.update_issue_status(
                    session, issue_id, "resolved", username, resolution_note=auto_note
                )
    except issues_mod.IssueError as exc:
        return _issue_redirect(issue_id, error=str(exc))

    msg = f"Removed peptide {entry_id}" + (" and marked issue resolved." if mark_resolved else ".")
    return _issue_redirect(issue_id, message=msg)


# ---------------------------------------------------------------------------
# Community submissions: review & approval of new peptides and activities
# ---------------------------------------------------------------------------

def _sub_redirect(submission_id: int, *, message: str = "", error: str = "") -> RedirectResponse:
    from urllib.parse import quote_plus

    params = []
    if message:
        params.append(f"message={quote_plus(message)}")
    if error:
        params.append(f"error={quote_plus(error)}")
    qs = ("?" + "&".join(params)) if params else ""
    return RedirectResponse(url=f"/admin/submissions/{submission_id}{qs}", status_code=303)


def _sub_to_dict(sub: Any) -> dict:
    activities = sub_mod.get_submission_activities(sub)
    return {
        "id": sub.id,
        "submission_type": sub.submission_type,
        "type_label": sub_mod.SUBMISSION_LABELS.get(sub.submission_type, sub.submission_type),
        "entry_id": sub.entry_id,
        "sequence": sub.sequence,
        "peptide_name": sub.peptide_name,
        "source_organism": sub.source_organism,
        "smiles": sub.smiles,
        "activity_group": sub.activity_group,
        "target_organism": sub.target_organism,
        "activity_type": sub.activity_type,
        "value": sub.value,
        "unit": sub.unit,
        "mechanism_of_action": sub.mechanism_of_action,
        "activities": activities,
        "reference": sub.reference,
        "doi": getattr(sub, "doi", None),
        "pmid": getattr(sub, "pmid", None),
        "submitter_name": sub.submitter_name,
        "submitter_institution": sub.submitter_institution,
        "submitter_email": sub.submitter_email,
        "notes": sub.notes,
        "status": sub.status,
        "created_at": sub.created_at,
        "reviewed_by": sub.reviewed_by,
        "reviewed_at": sub.reviewed_at,
        "review_note": sub.review_note,
    }


@router.get("/submissions", response_class=HTMLResponse)
def list_community_submissions(
    request: Request,
    status: str = "pending",
    submission_type: str = "",
    q: str = "",
) -> Any:
    """Lists user-submitted new peptides and new activities awaiting admin review."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    clean_status = (status or "pending").strip().lower()
    if clean_status not in (*sub_mod.SUBMISSION_STATUSES, "all"):
        clean_status = "pending"
    clean_type = (submission_type or "").strip().lower()
    if clean_type not in sub_mod.SUBMISSION_TYPES:
        clean_type = ""

    with _session() as session:
        counts = sub_mod.count_submissions(session)
        rows = [
            _sub_to_dict(s)
            for s in sub_mod.list_submissions(
                session, status=clean_status, submission_type=clean_type, query=q
            )
        ]

    return templates.TemplateResponse(request, "admin_submissions.html", {
        "active_tab": "admin",
        "title": "Community Submissions",
        "username": username,
        "submissions": rows,
        "counts": counts,
        "status": clean_status,
        "submission_type": clean_type,
        "query": q,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.get("/submissions/{submission_id}", response_class=HTMLResponse)
def inspect_community_submission(request: Request, submission_id: int) -> Any:
    """Inspects one pending/reviewed community submission with inline editing before approval."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    with _session() as session:
        sub = sub_mod.get_submission(session, submission_id)
        if sub is None:
            return RedirectResponse(
                url="/admin/submissions?error=Submission+not+found.", status_code=303
            )
        sub_dict = _sub_to_dict(sub)
        duplicate_entry_id = (
            sub_mod.find_existing_sequence(session, sub.sequence)
            if sub.submission_type == "new_peptide" and sub.status == "pending"
            else None
        )

    return templates.TemplateResponse(request, "admin_submission_detail.html", {
        "active_tab": "admin",
        "title": f"Submission #{sub_dict['id']}",
        "username": username,
        "sub": sub_dict,
        "duplicate_entry_id": duplicate_entry_id,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.post("/submissions/{submission_id}/approve")
async def approve_community_submission(request: Request, submission_id: int) -> Any:
    """Approves a community submission (with optional admin edits) and publishes it."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    review_note = str(form.get("review_note") or "").strip() or None
    editable_keys = (
        "sequence", "peptide_name", "source_organism", "smiles",
        "activity_group", "target_organism", "activity_type", "value", "unit",
        "mechanism_of_action", "activities_json", "reference", "doi", "pmid",
    )
    updates = {k: str(form.get(k) or "") for k in editable_keys if k in form}

    try:
        with _session() as session:
            _, target_id = sub_mod.approve_submission(
                session, submission_id, username, updates=updates, review_note=review_note
            )
    except sub_mod.SubmissionError as exc:
        return _sub_redirect(submission_id, error=str(exc))

    return _sub_redirect(
        submission_id,
        message=f"Submission #{submission_id} approved and published to {target_id}.",
    )


@router.post("/submissions/{submission_id}/reject")
async def reject_community_submission(request: Request, submission_id: int) -> Any:
    """Rejects a community submission with an optional admin review note."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    review_note = str(form.get("review_note") or "").strip() or None

    try:
        with _session() as session:
            sub_mod.reject_submission(session, submission_id, username, review_note=review_note)
    except sub_mod.SubmissionError as exc:
        return _sub_redirect(submission_id, error=str(exc))

    return _sub_redirect(submission_id, message=f"Submission #{submission_id} rejected.")


# ---------------------------------------------------------------------------
# PDF Upload Submission Jobs: review extracted candidates & launch enrichment
# ---------------------------------------------------------------------------

def _pdf_job_redirect(job_id: str, *, message: str = "", error: str = "") -> RedirectResponse:
    from urllib.parse import quote_plus

    params = []
    if message:
        params.append(f"message={quote_plus(message)}")
    if error:
        params.append(f"error={quote_plus(error)}")
    qs = ("?" + "&".join(params)) if params else ""
    return RedirectResponse(url=f"/admin/pdf-jobs/{job_id}{qs}", status_code=303)


@router.get("/pdf-jobs", response_class=HTMLResponse)
def list_admin_pdf_jobs(
    request: Request,
    status: str = "pending",
    q: str = "",
) -> Any:
    """Lists user-uploaded PDF extraction jobs for administrator review."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    clean_status = (status or "pending").strip().lower()
    if clean_status not in ("pending", "approved", "rejected", "all"):
        clean_status = "pending"

    with _session() as session:
        counts = pdf_mod.count_pdf_jobs(session)
        rows = [
            pdf_mod.job_to_dict(j, include_private=True)
            for j in pdf_mod.list_pdf_jobs(session, admin_status=clean_status, query=q)
        ]

    return templates.TemplateResponse(request, "admin_pdf_jobs.html", {
        "active_tab": "admin",
        "title": "PDF Submission Jobs",
        "username": username,
        "jobs": rows,
        "counts": counts,
        "status": clean_status,
        "query": q,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.get("/pdf-jobs/{job_id}", response_class=HTMLResponse)
def inspect_admin_pdf_job(request: Request, job_id: str) -> Any:
    """Inspects one PDF extraction job, its pipeline log, and extracted candidates."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    from sqlalchemy import select
    from sample.models import PdfSubmissionJob

    with _session() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None:
            return RedirectResponse(url="/admin/pdf-jobs?error=Job+not+found.", status_code=303)
        job_data = pdf_mod.job_to_dict(job, include_private=True)
        extract_log = pdf_mod.read_job_log_tail(job_id, "extract")
        enrich_log = pdf_mod.read_job_log_tail(job_id, "enrich")

    return templates.TemplateResponse(request, "admin_pdf_job_detail.html", {
        "active_tab": "admin",
        "title": f"PDF Job {job_id}",
        "username": username,
        "job": job_data,
        "extract_log": extract_log,
        "enrich_log": enrich_log,
        "message": request.query_params.get("message") or "",
        "error": request.query_params.get("error") or "",
    })


@router.get("/pdf-jobs/{job_id}/pdf")
def serve_admin_pdf_job_file(request: Request, job_id: str) -> Any:
    """Serves the uploaded PDF inline for administrator verification."""
    import os
    from fastapi.responses import FileResponse, Response
    from sqlalchemy import select
    from sample.models import PdfSubmissionJob

    if current_admin(request) is None:
        return Response(status_code=401)
    with _session() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None or not os.path.isfile(job.pdf_path):
            return Response(status_code=404)
        pdf_path = job.pdf_path
        filename = job.filename
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.post("/pdf-jobs/{job_id}/approve")
async def approve_admin_pdf_job(request: Request, job_id: str) -> Any:
    """
    Approves selected/edited candidates from a PDF job, assigns existing or new ``SAMPLE`` IDs,
    records the administrator's response for the contributor, and starts post-approval enrichment.
    """
    import json
    import os

    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    admin_response = str(form.get("admin_response") or "").strip() or None
    candidates_raw = str(form.get("candidates_json") or "").strip()
    ref_override = str(form.get("reference") or "").strip() or None if "reference" in form else None
    doi_override = str(form.get("doi") or "").strip() or None if "doi" in form else None
    pmid_override = str(form.get("pmid") or "").strip() or None if "pmid" in form else None

    try:
        candidates = json.loads(candidates_raw) if candidates_raw else []
        if not isinstance(candidates, list):
            raise ValueError("candidates_json must be a JSON array.")
    except ValueError as exc:
        return _pdf_job_redirect(job_id, error=f"Invalid candidates JSON: {exc}")

    try:
        with _session() as session:
            _, outcomes = pdf_mod.approve_pdf_job(
                session,
                job_id,
                username,
                candidates=candidates,
                admin_response=admin_response,
                reference=ref_override,
                doi=doi_override,
                pmid=pmid_override,
            )
    except sub_mod.SubmissionError as exc:
        return _pdf_job_redirect(job_id, error=str(exc))

    if os.environ.get("SAMPLE_PDF_NO_BACKGROUND", "").lower() not in ("1", "true", "yes"):
        pdf_mod.launch_enrichment_job(job_id)

    assigned = ", ".join(f"{o['entry_id']} ({o['disposition']})" for o in outcomes)
    return _pdf_job_redirect(
        job_id,
        message=f"Approved {len(outcomes)} entry(ies): {assigned}. Enrichment started.",
    )


@router.post("/pdf-jobs/{job_id}/reject")
async def reject_admin_pdf_job(request: Request, job_id: str) -> Any:
    """Declines a PDF submission job and saves the administrator's response for the contributor."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    admin_response = str(form.get("admin_response") or "").strip() or None

    try:
        with _session() as session:
            pdf_mod.reject_pdf_job(session, job_id, username, admin_response=admin_response)
    except sub_mod.SubmissionError as exc:
        return _pdf_job_redirect(job_id, error=str(exc))

    return _pdf_job_redirect(job_id, message=f"Job {job_id} declined and response saved.")


@router.post("/pdf-jobs/{job_id}/retry")
def retry_admin_pdf_job(request: Request, job_id: str) -> Any:
    """Resets a stuck/failed PDF extraction job and re-launches it in the pipeline environment."""
    import json
    import os
    from sqlalchemy import select
    from sample.models import PdfSubmissionJob

    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    with _session() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None:
            return RedirectResponse(url="/admin/pdf-jobs?error=Job+not+found.", status_code=303)
        job.pipeline_status = "queued"
        job.current_stage = "Re-queued for extraction pipeline"
        job.error = None
        job.stages_json = json.dumps([
            {"stage": "pdf_text_parsing", "label": "PDF Text Parsing", "status": "pending", "detail": ""},
            {"stage": "pdf_table_parsing", "label": "PDF Table Parsing", "status": "pending", "detail": ""},
            {"stage": "known_peptide_search", "label": "Known-Peptide Search & NLP", "status": "pending", "detail": ""},
            {"stage": "langextract", "label": "LangExtract Structured Extraction", "status": "pending", "detail": ""},
            {"stage": "llm_refinement", "label": "LLM Refinement & Validation", "status": "pending", "detail": ""},
            {"stage": "database_matching", "label": "Database Sequence Matching", "status": "pending", "detail": ""},
        ])

    if os.environ.get("SAMPLE_PDF_NO_BACKGROUND", "").lower() not in ("1", "true", "yes"):
        pdf_mod.launch_extraction_job(job_id)

    return _pdf_job_redirect(job_id, message=f"Re-launched extraction pipeline for job {job_id}.")


# ==========================================
# CONTRIBUTOR REGISTRATION APPROVALS
# ==========================================

def _users_redirect(status: str = "pending", *, message: str = "", error: str = "") -> RedirectResponse:
    from urllib.parse import quote_plus

    qs = f"status={quote_plus(status)}"
    if message:
        qs += f"&message={quote_plus(message)}"
    if error:
        qs += f"&error={quote_plus(error)}"
    return RedirectResponse(url=f"/admin/users?{qs}", status_code=303)


def _render_users(
    request: Request,
    username: str,
    *,
    status: str = "all",
    query: str = "",
    message: str = "",
    error: str = "",
    otp_result: Optional[dict] = None,
) -> Any:
    clean_status = (status or "all").strip().lower()
    if clean_status not in ("pending", "approved", "rejected", "suspended", "all"):
        clean_status = "all"

    with _session() as session:
        counts = users_mod.count_users(session)
        rows = [
            users_mod.user_to_dict(u)
            for u in users_mod.list_users(session, status=clean_status, query=query)
        ]
        built_in_admins = [
            {
                "username": a.username,
                "full_name": getattr(a, "full_name", None),
                "email": getattr(a, "email", None),
                "is_active": bool(a.is_active),
                "must_change_password": bool(getattr(a, "must_change_password", 0)),
                "created_at": a.created_at,
            }
            for a in admin_mod.list_admins(session)
        ]

    return templates.TemplateResponse(request, "admin_users.html", {
        "active_tab": "admin",
        "title": "User & Role Management",
        "username": username,
        "users": rows,
        "built_in_admins": built_in_admins,
        "counts": counts,
        "status": clean_status,
        "query": query,
        "message": message,
        "error": error,
        "otp_result": otp_result,
    })


@router.get("/users", response_class=HTMLResponse)
def list_admin_users(request: Request, status: str = "all", q: str = "") -> Any:
    """Lists user accounts, roles, approval state, and management actions."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    return _render_users(
        request,
        username,
        status=status,
        query=q,
        message=request.query_params.get("message") or "",
        error=request.query_params.get("error") or "",
    )


@router.post("/users/{target_username}/update")
async def update_admin_user(request: Request, target_username: str) -> Any:
    """Updates a user's profile details, status, and role (contributor vs admin)."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    back_status = str(form.get("back_status") or "all").strip().lower()
    try:
        with _session() as session:
            updated = users_mod.update_user(
                session,
                target_username,
                admin_username=username,
                new_username=str(form.get("new_username")) if "new_username" in form else None,
                full_name=str(form.get("full_name")) if "full_name" in form else None,
                institution=str(form.get("institution")) if "institution" in form else None,
                email=str(form.get("email")) if "email" in form else None,
                status=str(form.get("status")) if "status" in form else None,
                role=str(form.get("role")) if "role" in form else None,
                research_interest=(
                    str(form.get("research_interest")) if "research_interest" in form else None
                ),
            )
            role_label = updated.role
            updated_username = updated.username
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    renamed = (updated_username or "").strip()
    suffix = f", renamed to '{renamed}'" if renamed and renamed != target_username else ""
    return _users_redirect(
        back_status,
        message=f"Updated user '{target_username}' (role: {role_label}){suffix}.",
    )


@router.post("/users/{target_username}/reset-password")
async def reset_admin_user_password(request: Request, target_username: str) -> Any:
    """
    Replaces a user's password with a cryptographically generated One-Time Password (OTP)
    that must be changed on first login. Rendered directly in the POST response (never placed
    in a URL query string or exposed again after dismissal).
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    back_status = str(form.get("status") or "all").strip().lower()
    query = str(form.get("q") or "").strip()

    try:
        with _session() as session:
            otp = users_mod.reset_user_password_otp(session, target_username, username)
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    return _render_users(
        request,
        username,
        status=back_status,
        query=query,
        message=(
            f"Password reset for '{target_username}'. Share the one-time password below securely; "
            "the user will be required to change it immediately upon signing in."
        ),
        otp_result={"username": target_username, "otp": otp},
    )


@router.post("/users/{target_username}/delete")
async def delete_admin_user(request: Request, target_username: str) -> Any:
    """Permanently removes a user account."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    back_status = str(form.get("status") or "all").strip().lower()

    try:
        with _session() as session:
            users_mod.delete_user(session, target_username, username)
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    return _users_redirect(back_status, message=f"Removed user '{target_username}'.")


@router.post("/users/{target_username}/approve")
async def approve_admin_user(request: Request, target_username: str) -> Any:
    """Approves a pending/rejected/suspended contributor so they can sign in and submit data."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    note = str(form.get("review_note") or "").strip() or None
    back_status = str(form.get("status") or "pending").strip().lower()

    try:
        with _session() as session:
            users_mod.approve_user(session, target_username, username, note=note)
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    return _users_redirect(back_status, message=f"Approved contributor '{target_username}'.")


@router.post("/users/{target_username}/reject")
async def reject_admin_user(request: Request, target_username: str) -> Any:
    """Declines a pending contributor registration."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    note = str(form.get("review_note") or "").strip() or None
    back_status = str(form.get("status") or "pending").strip().lower()

    try:
        with _session() as session:
            users_mod.reject_user(session, target_username, username, note=note)
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    return _users_redirect(back_status, message=f"Declined registration for '{target_username}'.")


@router.post("/users/{target_username}/suspend")
async def suspend_admin_user(request: Request, target_username: str) -> Any:
    """Suspends an approved contributor account and revokes its active sessions."""
    username = current_admin(request)
    if not username:
        return _redirect_to_login()

    form = await request.form()
    note = str(form.get("review_note") or "").strip() or None
    back_status = str(form.get("status") or "approved").strip().lower()

    try:
        with _session() as session:
            users_mod.suspend_user(session, target_username, username, note=note)
    except users_mod.UserError as exc:
        return _users_redirect(back_status, error=str(exc))

    return _users_redirect(back_status, message=f"Suspended contributor '{target_username}'.")


# ==========================================
# LIVE ANALYTICS DASHBOARD
# ==========================================

@router.get("/analytics", response_class=HTMLResponse)
def analytics_dashboard(request: Request) -> Any:
    """
    Live traffic and resource dashboard: where requests arrive from, when, what they ask for,
    and what the server process tree is currently holding in memory.

    :param request: Incoming request.
    :returns: The rendered ``admin_analytics.html``, or a redirect to sign in.
    """
    username = current_admin(request)
    if not username:
        return _redirect_to_login()
    return templates.TemplateResponse(request, "admin_analytics.html", {
        "active_tab": "admin",
        "title": "Live Analytics",
        "username": username,
    })


@router.get("/analytics/data")
def analytics_data(
    request: Request,
    hours: int = 24,
    bucket: str = "hour",
    periods: int = 48,
) -> Any:
    """
    JSON feed behind the analytics dashboard, polled on an interval.

    Deliberately excluded from the access log itself (see ``_IGNORED_PREFIXES``): a dashboard
    left open would otherwise manufacture the traffic it is reporting.

    :param hours: Window for the summary, map and resource ranking.
    :param bucket: Time-series granularity -- minute, hour, day, week or month.
    :param periods: Number of buckets to return.
    :returns: Summary counters, per-country counts, the time series, top resources,
        the most recent requests, and a live memory snapshot of the process tree.
    """
    from fastapi.responses import JSONResponse

    username = current_admin(request)
    if not username:
        return JSONResponse({"detail": "Authentication required."}, status_code=401)

    from sample import access_log, system_stats

    safe_hours = max(1, min(int(hours or 24), 24 * 365))
    safe_periods = max(1, min(int(periods or 48), 500))
    allowed_buckets = ("minute", "hour", "day", "week", "month")
    safe_bucket = bucket if bucket in allowed_buckets else "hour"

    geo = access_log.country_stats(hours=safe_hours)
    return JSONResponse({
        "generated_at": _now_iso_utc(),
        "summary": access_log.summary(hours=safe_hours),
        "countries": geo["countries"],
        "unmapped_countries": geo["unmapped"],
        "series": access_log.series(bucket=safe_bucket, periods=safe_periods),
        "top_resources": access_log.top_resources(hours=safe_hours),
        "recent": access_log.recent(limit=25),
        "memory": system_stats.memory_snapshot(),
    })


def _now_iso_utc() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
