"""
Versioned, idempotent database schema migrations for durable sAMPle tables.

Pipeline-derived tables (``peptides``, ``activities``, ``descriptors``, etc.) are rebuilt from
scratch by step 44/46, whereas durable application tables (``admins``, ``contributor_users``,
``issue_reports``, ``community_submissions``, ``pdf_submission_jobs``, ``peptide_overrides``,
``activity_overrides``) outlive releases and therefore evolve in place.

Every schema change to a durable table MUST be registered here as a numbered migration.
:func:`run_migrations` always opens a **writable** engine (``get_engine(read_only=False)``),
records applied versions in ``schema_migrations``, and is invoked automatically when the FastAPI
application starts as well as via ``python -m sample.migrations``.
"""
import logging
import time
from typing import Any, Callable, List, Optional, Tuple

from sqlalchemy import inspect, text

logger = logging.getLogger("sample.migrations")


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _ensure_migrations_table(engine: Any) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "  version INTEGER PRIMARY KEY,"
                "  name VARCHAR(128) NOT NULL,"
                "  applied_at VARCHAR(32) NOT NULL"
                ")"
            )
        )


def _column_exists(engine: Any, table_name: str, col_name: str) -> bool:
    insp = inspect(engine)
    if not insp.has_table(table_name):
        return False
    return col_name in {c["name"] for c in insp.get_columns(table_name)}


def _add_column_if_missing(engine: Any, table_name: str, col_name: str, col_ddl: str) -> bool:
    insp = inspect(engine)
    if not insp.has_table(table_name):
        return False
    if _column_exists(engine, table_name, col_name):
        return False
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"))
    logger.info("Migration added column %s.%s (%s)", table_name, col_name, col_ddl)
    return True


def _m001_submitted_by_columns(engine: Any) -> None:
    _add_column_if_missing(engine, "community_submissions", "submitted_by", "VARCHAR(64)")
    _add_column_if_missing(engine, "pdf_submission_jobs", "submitted_by", "VARCHAR(64)")


def _m002_user_roles_and_otp(engine: Any) -> None:
    _add_column_if_missing(
        engine, "contributor_users", "role", "VARCHAR(32) NOT NULL DEFAULT 'contributor'"
    )
    _add_column_if_missing(
        engine, "contributor_users", "must_change_password", "INTEGER NOT NULL DEFAULT 0"
    )
    _add_column_if_missing(
        engine, "admins", "must_change_password", "INTEGER NOT NULL DEFAULT 0"
    )


def _m003_issue_action_type(engine: Any) -> None:
    _add_column_if_missing(
        engine, "issue_reports", "action_type", "VARCHAR(32) NOT NULL DEFAULT 'update'"
    )


def _m004_email_verified(engine: Any) -> None:
    # Default 1 for pre-existing accounts; newly registered accounts explicitly store 0 until activated.
    _add_column_if_missing(
        engine, "contributor_users", "email_verified", "INTEGER NOT NULL DEFAULT 1"
    )


def _m006_pdf_job_bypass_cache(engine: Any) -> None:
    """Adds the per-job cache-bypass flag to ``pdf_submission_jobs``."""
    _add_column_if_missing(
        engine, "pdf_submission_jobs", "bypass_cache", "INTEGER NOT NULL DEFAULT 0"
    )


def _m007_submission_references_and_activities(engine: Any) -> None:
    """Adds DOI, PMID, and multi-activity JSON storage to submission tables."""
    _add_column_if_missing(engine, "community_submissions", "doi", "VARCHAR(255)")
    _add_column_if_missing(engine, "community_submissions", "pmid", "VARCHAR(32)")
    _add_column_if_missing(engine, "community_submissions", "activities_json", "TEXT")
    _add_column_if_missing(engine, "pdf_submission_jobs", "doi", "VARCHAR(255)")
    _add_column_if_missing(engine, "pdf_submission_jobs", "pmid", "VARCHAR(32)")


def _m005_unique_account_identifiers(engine: Any) -> None:
    """Enforces case-insensitive uniqueness on usernames and emails at the database layer."""
    dialect = getattr(engine.dialect, "name", "")
    if dialect not in ("sqlite", "postgresql"):
        return
    ddl_statements = (
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_contributor_users_username_lower "
        "ON contributor_users (LOWER(username))",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_contributor_users_email_lower "
        "ON contributor_users (LOWER(email))",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_admins_username_lower "
        "ON admins (LOWER(username))",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_admins_email_lower "
        "ON admins (LOWER(email)) WHERE email IS NOT NULL AND TRIM(email) != ''",
    )
    for stmt in ddl_statements:
        try:
            with engine.begin() as conn:
                conn.execute(text(stmt))
        except Exception as exc:
            logger.warning("Could not create unique index (%s): %s", stmt, exc)


#: Ordered list of (version, name, migration_fn). Append-only: never renumber existing entries.
MIGRATIONS: Tuple[Tuple[int, str, Callable[[Any], None]], ...] = (
    (1, "add_submitted_by_columns", _m001_submitted_by_columns),
    (2, "add_user_roles_and_otp_columns", _m002_user_roles_and_otp),
    (3, "add_issue_action_type_column", _m003_issue_action_type),
    (4, "add_email_verified_column", _m004_email_verified),
    (5, "unique_account_identifiers", _m005_unique_account_identifiers),
    (6, "pdf_job_bypass_cache", _m006_pdf_job_bypass_cache),
    (7, "submission_references_and_activities", _m007_submission_references_and_activities),
)


def run_migrations(engine: Optional[Any] = None) -> List[str]:
    """
    Ensures all durable application tables exist and applies every pending numbered migration
    against a writable database engine.

    Also performs a safety verification pass on every registered migration's columns so a
    restored backup or out-of-band table recreation can never leave a declared column missing.

    :param engine: Optional writable SQLAlchemy engine; defaults to ``get_engine(read_only=False)``.
    :returns: List of newly applied migration names (empty when already up to date).
    """
    from sample.engine import create_table, get_engine
    from sample.models import (
        ActivityOverride,
        Admin,
        CommunitySubmission,
        ContributorUser,
        IssueReport,
        PdfSubmissionJob,
        PeptideOverride,
    )

    bind = engine or get_engine(read_only=False)

    for model in (
        Admin,
        ContributorUser,
        PeptideOverride,
        ActivityOverride,
        IssueReport,
        CommunitySubmission,
        PdfSubmissionJob,
    ):
        create_table(model, engine=bind)

    _ensure_migrations_table(bind)

    with bind.begin() as conn:
        applied = {
            int(row[0])
            for row in conn.execute(text("SELECT version FROM schema_migrations")).fetchall()
        }

    newly_applied: List[str] = []
    for version, name, fn in MIGRATIONS:
        # Always run idempotent column checks (cheap inspect) in case a table was recreated
        # after a migration version was previously recorded.
        fn(bind)
        if version not in applied:
            with bind.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO schema_migrations (version, name, applied_at) "
                        "VALUES (:v, :n, :t)"
                    ),
                    {"v": version, "n": name, "t": _now_iso()},
                )
            newly_applied.append(f"{version:03d}_{name}")
            logger.info("Recorded schema migration %03d_%s", version, name)

    return newly_applied


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    applied = run_migrations()
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database schema is already up to date.")
