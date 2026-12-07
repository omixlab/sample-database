"""
Contributor account registration, administrator approval, password hashing, and session tokens.

Allows researchers to register an account to submit novel peptides, biological activities, and
research PDFs. Every new registration starts in ``pending`` status and cannot sign in or submit
data until explicitly approved by an administrator.

Built strictly on Python's standard library (reusing :mod:`sample.admin`'s scrypt hashing and
signing key) with a dedicated cookie (``sample_user``) and domain-separated HMAC payload prefix
(``"user:"``) so contributor cookies can never be replayed as administrator cookies.
"""
import base64
import hashlib
import hmac
import logging
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session

from sample import admin as admin_mod
from sample.models import Admin, ContributorUser

logger = logging.getLogger("sample.users")

USER_SESSION_COOKIE = "sample_user"
USER_SESSION_TTL_SECONDS = 7 * 24 * 60 * 60  # 7 days
PASSWORD_RESET_TTL_SECONDS = 30 * 60  # 30 minutes
ACCOUNT_ACTIVATION_TTL_SECONDS = 24 * 60 * 60  # 24 hours
USER_STATUSES = ("pending", "approved", "rejected", "suspended")
USER_ROLES = ("contributor", "admin")

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")


class UserError(Exception):
    """Validation or account-state error safe to show verbatim to the caller."""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _now_unix() -> int:
    return int(time.time())


def _normalise_username(username: str) -> str:
    return str(username or "").strip().lower()


def _normalise_email(email: str) -> str:
    return str(email or "").strip().lower()


def ensure_contributor_schema() -> None:
    """
    Ensures all durable application tables and versioned schema migrations (including
    ``submitted_by``, ``contributor_users.role``, and ``must_change_password``) are applied
    on a writable engine via :func:`sample.migrations.run_migrations`.
    """
    from sample.migrations import run_migrations

    run_migrations()


def issue_user_token(
    username: str,
    token_version: int,
    ttl: int = USER_SESSION_TTL_SECONDS,
) -> str:
    """
    Mints a domain-separated HMAC-signed session token for a contributor account.
    """
    expiry = _now_unix() + int(ttl)
    payload = f"user:{username}:{token_version}:{expiry}"
    signature = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{payload}:{signature}"


def verify_user_token(token: str) -> Optional[Tuple[str, int]]:
    """
    Validates a contributor session token signature and expiry.
    """
    if not token:
        return None
    parts = str(token).rsplit(":", 1)
    if len(parts) != 2:
        return None
    payload, signature = parts
    expected = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        prefix, username, version, expiry = payload.split(":")
        if prefix != "user":
            return None
        if _now_unix() >= int(expiry):
            return None
        return username, int(version)
    except (ValueError, TypeError):
        return None


def get_user(session: Session, username: str) -> Optional[ContributorUser]:
    name = _normalise_username(username)
    if not name:
        return None
    return session.scalars(
        select(ContributorUser).where(func.lower(ContributorUser.username) == name)
    ).first()


def get_user_by_email(session: Session, email: str) -> Optional[ContributorUser]:
    clean = _normalise_email(email)
    if not clean:
        return None
    return session.scalars(
        select(ContributorUser).where(func.lower(ContributorUser.email) == clean)
    ).first()


def _admin_exists_with_email(session: Session, email: str) -> bool:
    clean = _normalise_email(email)
    if not clean:
        return False
    return (
        session.scalars(
            select(Admin).where(func.lower(Admin.email) == clean)
        ).first()
        is not None
    )


def register_user(
    session: Session,
    *,
    username: str,
    password: str,
    full_name: str,
    institution: str,
    email: str,
    research_interest: Optional[str] = None,
) -> ContributorUser:
    """
    Registers a new contributor account in ``pending`` status awaiting administrator approval.
    """
    name = _normalise_username(username)
    if not _USERNAME_RE.match(name):
        raise UserError(
            "Username must be 3-64 characters and use lowercase letters, numbers, '.', '_' or '-'."
        )
    if get_user(session, name) is not None or admin_mod.get_admin(session, name) is not None:
        raise UserError(f"Username {name!r} is already taken.")

    clean_full_name = (full_name or "").strip()
    if not clean_full_name or len(clean_full_name) < 2:
        raise UserError("Your full name is required.")
    if len(clean_full_name) > 128:
        raise UserError("Full name must be at most 128 characters.")

    clean_institution = (institution or "").strip()
    if not clean_institution or len(clean_institution) < 2:
        raise UserError("Your institution / affiliation is required.")
    if len(clean_institution) > 255:
        raise UserError("Institution name must be at most 255 characters.")

    clean_email = _normalise_email(email)
    if not clean_email or "@" not in clean_email or "." not in clean_email.split("@")[-1] or " " in clean_email:
        raise UserError("A valid email address is required.")
    if len(clean_email) > 255:
        raise UserError("Email address is too long.")
    if get_user_by_email(session, clean_email) is not None or _admin_exists_with_email(session, clean_email):
        raise UserError("An account with this email address already exists.")

    try:
        pw_hash = admin_mod.hash_password(password)
    except admin_mod.AdminError as exc:
        raise UserError(str(exc)) from exc

    clean_interest = (research_interest or "").strip()[:1000] or None

    user = ContributorUser(
        username=name,
        password_hash=pw_hash,
        full_name=clean_full_name,
        institution=clean_institution,
        email=clean_email,
        research_interest=clean_interest,
        status="pending",
        role="contributor",
        email_verified=0,
        must_change_password=0,
        token_version=1,
        created_at=_now_iso(),
    )
    session.add(user)
    session.flush()
    logger.info(
        f"Registered pending contributor {name!r} ({clean_full_name!r}, {clean_institution!r})."
    )
    return user


def authenticate_user(
    session: Session,
    username_or_email: str,
    password: str,
) -> Tuple[Optional[ContributorUser], Optional[str]]:
    """
    Validates contributor credentials and approval state.

    :returns: ``(user, None)`` when credentials match an approved account, otherwise
        ``(None, error_message)``.
    """
    identifier = (username_or_email or "").strip().lower()
    user = None
    if "@" in identifier:
        user = get_user_by_email(session, identifier)
    else:
        user = get_user(session, identifier)

    if user is None:
        # Equalise timing so unknown usernames cannot be distinguished by stopwatch.
        admin_mod.hash_password("x" * admin_mod.MIN_PASSWORD_LENGTH)
        return None, "Invalid username or password."

    if not admin_mod.verify_password(password, user.password_hash):
        return None, "Invalid username or password."

    if user.status == "pending":
        if not bool(getattr(user, "email_verified", 1)):
            return (
                None,
                "Your account has not been activated yet. Please click the activation link sent "
                "to your email address (or wait for administrator approval).",
            )
        return (
            None,
            "Your contributor account is awaiting administrator approval. "
            "You will be able to sign in and submit data once approved.",
        )
    if user.status == "rejected":
        note = f" ({user.review_note})" if user.review_note else ""
        return None, f"Your registration was declined by an administrator{note}."
    if user.status == "suspended":
        note = f" ({user.review_note})" if user.review_note else ""
        return None, f"Your contributor account has been suspended{note}."
    if user.status != "approved":
        return None, "Account is not active."

    return user, None


def user_for_token(session: Session, token: str) -> Optional[ContributorUser]:
    """
    Resolves a signed ``sample_user`` cookie to an approved :class:`ContributorUser`.
    """
    verified = verify_user_token(token)
    if verified is None:
        return None
    username, version = verified
    user = get_user(session, username)
    if user is None or user.status != "approved":
        return None
    if int(user.token_version or 1) != int(version):
        return None
    return user


def count_users(session: Session) -> Dict[str, int]:
    counts = {st: 0 for st in USER_STATUSES}
    rows = session.execute(
        select(ContributorUser.status, func.count(ContributorUser.username)).group_by(
            ContributorUser.status
        )
    ).all()
    for st, n in rows:
        if st in counts:
            counts[st] = int(n)
    counts["all"] = sum(counts.values())
    return counts


def list_users(
    session: Session,
    *,
    status: str = "pending",
    query: str = "",
    limit: int = 200,
) -> List[ContributorUser]:
    stmt = select(ContributorUser)
    clean_status = (status or "pending").strip().lower()
    if clean_status in USER_STATUSES:
        stmt = stmt.where(ContributorUser.status == clean_status)
    q = (query or "").strip()
    if q:
        like = f"%{q}%"
        stmt = stmt.where(
            or_(
                ContributorUser.username.ilike(like),
                ContributorUser.full_name.ilike(like),
                ContributorUser.institution.ilike(like),
                ContributorUser.email.ilike(like),
            )
        )
    stmt = stmt.order_by(ContributorUser.created_at.desc()).limit(max(1, min(limit, 500)))
    return list(session.scalars(stmt).all())


def _set_user_status(
    session: Session,
    username: str,
    new_status: str,
    admin_username: str,
    note: Optional[str] = None,
) -> ContributorUser:
    user = get_user(session, username)
    if user is None:
        raise UserError(f"Contributor account {username!r} not found.")
    user.status = new_status
    user.reviewed_by = admin_username
    user.reviewed_at = _now_iso()
    user.review_note = (note or "").strip()[:1000] or None
    if new_status != "approved":
        user.token_version = int(user.token_version or 1) + 1
    session.flush()
    logger.info(f"Admin {admin_username!r} set contributor {user.username!r} status -> {new_status}.")
    return user


def approve_user(
    session: Session,
    username: str,
    admin_username: str,
    note: Optional[str] = None,
) -> ContributorUser:
    user = _set_user_status(session, username, "approved", admin_username, note=note)
    user.email_verified = 1
    session.flush()
    return user


def reject_user(
    session: Session,
    username: str,
    admin_username: str,
    note: Optional[str] = None,
) -> ContributorUser:
    return _set_user_status(session, username, "rejected", admin_username, note=note)


def suspend_user(
    session: Session,
    username: str,
    admin_username: str,
    note: Optional[str] = None,
) -> ContributorUser:
    user = get_user(session, username)
    if user is None:
        raise UserError(f"Contributor account {username!r} not found.")
    if (
        (user.role or "contributor") == "admin"
        and user.status == "approved"
        and admin_mod.count_active(session) <= 1
    ):
        raise UserError("Cannot suspend the last active administrator.")
    return _set_user_status(session, username, "suspended", admin_username, note=note)


def generate_one_time_password() -> str:
    """
    Generates a cryptographically strong One-Time Password (OTP) satisfying
    :data:`sample.admin.MIN_PASSWORD_LENGTH`. Never logged or stored in plaintext.
    """
    return secrets.token_urlsafe(12)


def _validate_email(email: str) -> str:
    clean_email = _normalise_email(email)
    if (
        not clean_email
        or "@" not in clean_email
        or "." not in clean_email.split("@")[-1]
        or " " in clean_email
    ):
        raise UserError("A valid email address is required.")
    if len(clean_email) > 255:
        raise UserError("Email address is too long.")
    return clean_email


def update_user(
    session: Session,
    username: str,
    *,
    admin_username: str,
    new_username: Optional[str] = None,
    full_name: Optional[str] = None,
    institution: Optional[str] = None,
    email: Optional[str] = None,
    status: Optional[str] = None,
    role: Optional[str] = None,
    research_interest: Optional[str] = None,
    review_note: Optional[str] = None,
) -> ContributorUser:
    """
    Updates a user's profile, status, and/or role (``"contributor"`` vs ``"admin"``).
    Prevents demoting or disabling the last active administrator across the system.

    :param new_username: A replacement login name. Renaming revokes the account's sessions by
        bumping ``token_version``: the old name is what its existing cookies were issued
        against, so leaving them valid would keep a session alive under a login that no longer
        exists.
    """
    user = get_user(session, username)
    if user is None:
        raise UserError(f"User account {username!r} not found.")

    renamed_from: Optional[str] = None
    if new_username is not None:
        candidate = _normalise_username(new_username)
        if candidate != user.username:
            if not _USERNAME_RE.match(candidate):
                raise UserError(
                    "Username must be 3-64 characters, start with a letter or digit, and use "
                    "only lowercase letters, digits, dots, hyphens or underscores."
                )
            if get_user(session, candidate) is not None:
                raise UserError(f"Another account already uses the username {candidate!r}.")
            if admin_mod.get_admin(session, candidate) is not None:
                raise UserError(f"An administrator already uses the username {candidate!r}.")
            renamed_from = user.username
            user.username = candidate
            # Sessions were issued against the previous name; invalidate them.
            user.token_version = int(user.token_version or 1) + 1

    if full_name is not None:
        clean_full_name = full_name.strip()
        if len(clean_full_name) < 2:
            raise UserError("Full name must be at least 2 characters.")
        if len(clean_full_name) > 128:
            raise UserError("Full name must be at most 128 characters.")
        user.full_name = clean_full_name

    if institution is not None:
        clean_inst = institution.strip()
        if len(clean_inst) < 2:
            raise UserError("Institution must be at least 2 characters.")
        if len(clean_inst) > 255:
            raise UserError("Institution must be at most 255 characters.")
        user.institution = clean_inst

    if email is not None:
        clean_email = _validate_email(email)
        existing = get_user_by_email(session, clean_email)
        if (existing is not None and existing.username != user.username) or _admin_exists_with_email(
            session, clean_email
        ):
            raise UserError("Another account with this email address already exists.")
        user.email = clean_email

    if research_interest is not None:
        user.research_interest = research_interest.strip()[:1000] or None

    old_is_active_admin = (user.status == "approved") and ((user.role or "contributor") == "admin")
    new_status = (status or user.status).strip().lower()
    if new_status not in USER_STATUSES:
        raise UserError(f"Invalid status {new_status!r}.")
    new_role = (role or user.role or "contributor").strip().lower()
    if new_role not in USER_ROLES:
        raise UserError(f"Invalid role {new_role!r}.")

    new_is_active_admin = (new_status == "approved") and (new_role == "admin")
    if old_is_active_admin and not new_is_active_admin:
        if admin_mod.count_active(session) <= 1:
            raise UserError(
                "Cannot demote or disable the last active administrator. Assign another admin first."
            )

    if new_status != "approved" and user.status == "approved":
        user.token_version = int(user.token_version or 1) + 1

    user.status = new_status
    user.role = new_role
    user.reviewed_by = admin_username
    user.reviewed_at = _now_iso()
    if review_note is not None:
        user.review_note = review_note.strip()[:1000] or None

    session.flush()
    logger.info(
        f"Admin {admin_username!r} updated user {user.username!r} "
        f"(status={user.status}, role={user.role})"
        + (f"; renamed from {renamed_from!r}, sessions revoked" if renamed_from else "")
        + "."
    )
    return user


def delete_user(session: Session, username: str, admin_username: str) -> None:
    """
    Permanently deletes a user account. Refuses deleting the signed-in admin's own account or
    the last active administrator.
    """
    user = get_user(session, username)
    if user is None:
        raise UserError(f"User account {username!r} not found.")
    if user.username == _normalise_username(admin_username):
        raise UserError("You cannot remove the account you are currently signed in with.")
    if (
        (user.role or "contributor") == "admin"
        and user.status == "approved"
        and admin_mod.count_active(session) <= 1
    ):
        raise UserError(
            "Cannot remove the last active administrator. Assign another admin first."
        )
    session.delete(user)
    session.flush()
    logger.info(f"Admin {admin_username!r} removed user {user.username!r}.")


def reset_user_password_otp(
    session: Session,
    username: str,
    admin_username: str,
) -> str:
    """
    Replaces a user's password with a freshly generated One-Time Password (OTP), revokes all
    active sessions, and flags the account to require a password change on first login.

    Admins never see the user's previous password, and the OTP is returned only once for handoff.
    """
    user = get_user(session, username)
    if user is None:
        raise UserError(f"User account {username!r} not found.")
    otp = generate_one_time_password()
    user.password_hash = admin_mod.hash_password(otp)
    user.must_change_password = 1
    user.token_version = int(user.token_version or 1) + 1
    user.reviewed_by = admin_username
    user.reviewed_at = _now_iso()
    session.flush()
    logger.info(
        f"Admin {admin_username!r} reset password with a one-time password for {user.username!r}."
    )
    return otp


def change_user_password(
    session: Session,
    username: str,
    current_password: str,
    new_password: str,
) -> ContributorUser:
    """
    Changes a user's own password (used for normal password rotation and mandatory first-login
    OTP replacement). Clears ``must_change_password`` and bumps ``token_version``.
    """
    user = get_user(session, username)
    if user is None:
        raise UserError(f"User account {username!r} not found.")
    if not admin_mod.verify_password(current_password, user.password_hash):
        raise UserError("Your current password is incorrect.")
    if new_password == current_password:
        raise UserError("Your new password must be different from your current / one-time password.")
    try:
        user.password_hash = admin_mod.hash_password(new_password)
    except admin_mod.AdminError as exc:
        raise UserError(str(exc)) from exc
    user.must_change_password = 0
    user.token_version = int(user.token_version or 1) + 1
    session.flush()
    logger.info(f"User {user.username!r} changed their password; existing sessions revoked.")
    return user


def set_user_password_after_otp(
    session: Session,
    username: str,
    new_password: str,
) -> ContributorUser:
    """
    Sets a new personal password after a user has already authenticated with a One-Time Password.
    Rejects reusing the OTP itself, clears ``must_change_password``, and bumps ``token_version``.
    """
    user = get_user(session, username)
    if user is None:
        raise UserError(f"User account {username!r} not found.")
    if admin_mod.verify_password(new_password, user.password_hash):
        raise UserError("Your new password must be different from your one-time password.")
    try:
        user.password_hash = admin_mod.hash_password(new_password)
    except admin_mod.AdminError as exc:
        raise UserError(str(exc)) from exc
    user.must_change_password = 0
    user.token_version = int(user.token_version or 1) + 1
    session.flush()
    logger.info(f"User {user.username!r} replaced OTP with a new password; existing sessions revoked.")
    return user


def user_to_dict(user: ContributorUser) -> Dict[str, Any]:
    role = (getattr(user, "role", None) or "contributor").strip().lower()
    return {
        "username": user.username,
        "full_name": user.full_name,
        "institution": user.institution,
        "email": user.email,
        "research_interest": user.research_interest,
        "status": user.status,
        "role": role,
        "is_admin": role == "admin",
        "email_verified": bool(getattr(user, "email_verified", 1)),
        "must_change_password": bool(getattr(user, "must_change_password", 0)),
        "created_at": user.created_at,
        "reviewed_by": user.reviewed_by,
        "reviewed_at": user.reviewed_at,
        "review_note": user.review_note,
    }


# ---------------------------------------------------------------------------
# Email-based password recovery (time-limited, single-use signed tokens)
# ---------------------------------------------------------------------------

def issue_password_reset_token(
    account_kind: str,
    username: str,
    token_version: int,
    ttl: int = PASSWORD_RESET_TTL_SECONDS,
) -> str:
    """
    Mints a URL-safe, HMAC-signed, time-limited, single-use password-reset token.

    Bound to ``token_version`` so completing a reset (or an admin password reset / suspension)
    immediately invalidates the link.
    """
    kind = "admin" if account_kind == "admin" else "user"
    expiry = _now_unix() + int(ttl)
    payload = f"pwreset:{kind}:{_normalise_username(username)}:{int(token_version)}:{expiry}"
    sig = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    raw = f"{payload}:{sig}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def verify_password_reset_token(token: str) -> Optional[Tuple[str, str, int]]:
    """
    Validates a password-reset token's signature and expiry.

    :returns: ``(account_kind, username, token_version)`` or ``None`` if invalid/expired.
    """
    clean = str(token or "").strip()
    if not clean:
        return None
    try:
        padded = clean + "=" * (-len(clean) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        payload, sig = decoded.rsplit(":", 1)
    except Exception:
        return None

    expected = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None

    try:
        prefix, kind, username, version, expiry = payload.split(":")
        if prefix != "pwreset" or kind not in ("user", "admin"):
            return None
        if _now_unix() >= int(expiry):
            return None
        return kind, username, int(version)
    except (ValueError, TypeError):
        return None


def resolve_account_for_password_reset(
    session: Session, identifier: str
) -> Optional[Dict[str, Any]]:
    """
    Looks up an active account (approved ``ContributorUser`` or active legacy ``Admin`` with a
    registered email address) by email or username for password recovery.
    """
    clean = (identifier or "").strip().lower()
    if not clean:
        return None

    user = get_user_by_email(session, clean) if "@" in clean else get_user(session, clean)
    if user is not None and user.status == "approved" and user.email:
        return {
            "kind": "user",
            "username": user.username,
            "full_name": user.full_name,
            "email": user.email,
            "token_version": int(user.token_version or 1),
        }

    # Fall back to legacy Admin accounts that have a registered email address.
    if "@" in clean:
        adm = session.scalars(
            select(Admin).where(func.lower(Admin.email) == clean, Admin.is_active == 1)
        ).first()
    else:
        adm = admin_mod.get_admin(session, clean)
        if adm is not None and not adm.is_active:
            adm = None

    if adm is not None and (adm.email or "").strip():
        return {
            "kind": "admin",
            "username": adm.username,
            "full_name": adm.full_name or adm.username,
            "email": adm.email.strip().lower(),
            "token_version": int(adm.token_version or 1),
        }

    return None


def account_for_reset_token(session: Session, token: str) -> Optional[Dict[str, Any]]:
    """Verifies a reset token against the live database record and its ``token_version``."""
    parsed = verify_password_reset_token(token)
    if parsed is None:
        return None
    kind, username, version = parsed
    if kind == "user":
        user = get_user(session, username)
        if user is None or user.status != "approved":
            return None
        if int(user.token_version or 1) != version:
            return None
        return {"kind": "user", "username": user.username, "full_name": user.full_name}

    adm = admin_mod.get_admin(session, username)
    if adm is None or not adm.is_active:
        return None
    if int(adm.token_version or 1) != version:
        return None
    return {"kind": "admin", "username": adm.username, "full_name": adm.full_name or adm.username}


def complete_password_reset(
    session: Session, token: str, new_password: str
) -> Tuple[str, str]:
    """
    Completes an email password reset: verifies the single-use token, hashes and saves the new
    password, clears ``must_change_password``, and bumps ``token_version`` to invalidate the link
    and all prior sessions.
    """
    parsed = verify_password_reset_token(token)
    if parsed is None:
        raise UserError("This password recovery link is invalid or has expired. Please request a new one.")

    kind, username, version = parsed
    if kind == "user":
        user = get_user(session, username)
        if user is None or user.status != "approved" or int(user.token_version or 1) != version:
            raise UserError("This password recovery link has already been used or is no longer valid.")
        try:
            user.password_hash = admin_mod.hash_password(new_password)
        except admin_mod.AdminError as exc:
            raise UserError(str(exc)) from exc
        user.must_change_password = 0
        user.token_version = int(user.token_version or 1) + 1
        session.flush()
        logger.info("Completed email password recovery for user %r.", user.username)
        return "user", user.username

    adm = admin_mod.get_admin(session, username)
    if adm is None or not adm.is_active or int(adm.token_version or 1) != version:
        raise UserError("This password recovery link has already been used or is no longer valid.")
    try:
        admin_mod.set_password(session, adm.username, new_password)
    except admin_mod.AdminError as exc:
        raise UserError(str(exc)) from exc
    logger.info("Completed email password recovery for admin %r.", adm.username)
    return "admin", adm.username


def recover_password_with_otp(
    session: Session, identifier: str
) -> Optional[Dict[str, Any]]:
    """
    Replaces an active user's or legacy admin's password with a freshly generated One-Time
    Password (OTP), sets ``must_change_password = 1``, and revokes all existing sessions so
    the OTP can be emailed to the account's registered email address.

    Returns ``None`` if no active account with a registered email matches ``identifier``.
    """
    account = resolve_account_for_password_reset(session, identifier)
    if account is None:
        return None

    otp = generate_one_time_password()
    pw_hash = admin_mod.hash_password(otp)
    if account["kind"] == "user":
        user = get_user(session, account["username"])
        if user is None:
            return None
        user.password_hash = pw_hash
        user.must_change_password = 1
        user.token_version = int(user.token_version or 1) + 1
        session.flush()
    else:
        adm = admin_mod.get_admin(session, account["username"])
        if adm is None:
            return None
        adm.password_hash = pw_hash
        adm.must_change_password = 1
        adm.token_version = int(adm.token_version or 1) + 1
        session.flush()

    logger.info("Generated recovery OTP for %s %r.", account["kind"], account["username"])
    return {
        "kind": account["kind"],
        "username": account["username"],
        "full_name": account["full_name"],
        "email": account["email"],
        "otp": otp,
    }


# ---------------------------------------------------------------------------
# Email activation on user registration (time-limited, single-use links)
# ---------------------------------------------------------------------------

def issue_activation_token(
    username: str,
    token_version: int,
    ttl: int = ACCOUNT_ACTIVATION_TTL_SECONDS,
) -> str:
    """Mints a URL-safe, HMAC-signed, 24-hour account-activation token."""
    expiry = _now_unix() + int(ttl)
    payload = f"activate:{_normalise_username(username)}:{int(token_version)}:{expiry}"
    sig = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    raw = f"{payload}:{sig}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def verify_activation_token(token: str) -> Optional[Tuple[str, int]]:
    """Validates an activation token's signature and expiry."""
    clean = str(token or "").strip()
    if not clean:
        return None
    try:
        padded = clean + "=" * (-len(clean) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        payload, sig = decoded.rsplit(":", 1)
    except Exception:
        return None

    expected = hmac.new(
        admin_mod.secret_key(), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None

    try:
        prefix, username, version, expiry = payload.split(":")
        if prefix != "activate":
            return None
        if _now_unix() >= int(expiry):
            return None
        return username, int(version)
    except (ValueError, TypeError):
        return None


def activate_user_by_token(session: Session, token: str) -> ContributorUser:
    """
    Verifies a registration activation link and activates the user account (marking
    ``email_verified = 1`` and ``status = "approved"`` if currently ``pending``), bumping
    ``token_version`` so the link is strictly single-use.
    """
    parsed = verify_activation_token(token)
    if parsed is None:
        raise UserError(
            "This activation link is invalid or has expired. Please request a new activation email."
        )
    username, version = parsed
    user = get_user(session, username)
    if user is None:
        raise UserError("Account not found for this activation link.")
    if user.status in ("rejected", "suspended"):
        raise UserError("This account cannot be activated because it has been suspended or declined.")
    if int(user.token_version or 1) != version:
        if user.status == "approved" and bool(getattr(user, "email_verified", 0)):
            raise UserError("This account is already activated. You can sign in directly.")
        raise UserError("This activation link is no longer valid. Please request a new one.")

    user.email_verified = 1
    if user.status == "pending":
        user.status = "approved"
        user.reviewed_by = "email-activation"
        user.reviewed_at = _now_iso()
        user.review_note = "Activated via email verification link."
    user.token_version = int(user.token_version or 1) + 1
    session.flush()
    logger.info("Activated user account %r via email verification link.", user.username)
    return user
