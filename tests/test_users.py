"""
Tests for contributor registration, admin approval/decline/suspension, login-gated submissions,
Admin navbar dropdown with logout, REST API PDF job tracking, and pipeline interpreter resolution.
"""
from pathlib import Path
from typing import Any, Iterator, Tuple

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def users_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from sample.engine import dispose_engines, get_engine, session_scope
    from sample.models import Base, Peptide

    db_path = str(tmp_path / "users_test.db")
    monkeypatch.setenv("SAMPLE_DB", db_path)
    monkeypatch.setenv("SAMPLE_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "test-users-secret-key")
    monkeypatch.setenv("SAMPLE_TURNSTILE_BYPASS", "1")
    monkeypatch.setenv("SAMPLE_PDF_NO_BACKGROUND", "1")
    monkeypatch.setenv("SAMPLE_UPLOAD_DIR", str(tmp_path / "pdf_uploads"))
    # Keep unit tests offline by default (do not pick up live SMTP_PASSWORD from .env)
    monkeypatch.setenv("SMTP_PASSWORD", "")
    monkeypatch.setenv("SMTP_USERNAME", "")
    dispose_engines()
    Base.metadata.create_all(get_engine(read_only=False))

    with session_scope() as session:
        session.add(
            Peptide(
                entry_id="SAMPLE0000000010",
                sequence="GIGKFLHSAKKFGKAFVGEIMNS",
                is_decoy=0,
            )
        )

    yield db_path
    dispose_engines()


@pytest.fixture
def client(users_env: str) -> TestClient:
    from sample.api.app import app

    return TestClient(app, follow_redirects=False)


@pytest.fixture
def admin_creds(users_env: str) -> Tuple[str, str]:
    from sample import admin as admin_mod
    from sample.engine import session_scope

    with session_scope() as session:
        admin_mod.create_admin(session, "alice", "a-very-long-admin-password")
    return ("alice", "a-very-long-admin-password")


def test_contributor_registration_admin_approval_and_login_flow(
    client: TestClient, admin_creds: Tuple[str, str]
) -> None:
    # 1. Registration page renders
    r_get = client.get("/register")
    assert r_get.status_code == 200
    assert "Register Contributor Account" in r_get.text

    # 2. Register new contributor -> pending approval
    r_reg = client.post(
        "/register",
        data={
            "username": "jdoe",
            "email": "jdoe@uni.edu",
            "full_name": "Dr. Jane Doe",
            "institution": "Federal University",
            "password": "a-very-secure-passphrase",
            "confirm_password": "a-very-secure-passphrase",
            "research_interest": "Antifungal peptides",
        },
    )
    assert r_reg.status_code == 303
    assert "registered=jdoe" in r_reg.headers["location"]

    # 3. Pending unactivated contributor cannot sign in yet
    r_pending = client.post(
        "/login",
        data={"username": "jdoe", "password": "a-very-secure-passphrase"},
    )
    assert r_pending.status_code == 401
    assert "not been activated" in r_pending.text.lower() or "awaiting administrator approval" in r_pending.text.lower()

    # 4. Admin signs in -> unified Account dropdown includes Admin links and Sign out
    r_adm = client.post(
        "/admin/login",
        data={"username": admin_creds[0], "password": admin_creds[1]},
    )
    assert r_adm.status_code == 303
    dash = client.get("/admin")
    assert dash.status_code == 200
    assert "accountNavDropdown" in dash.text
    assert "adminNavDropdown" not in dash.text
    assert 'action="/logout"' in dash.text
    assert "Sign out" in dash.text
    assert "Admin Dashboard" in dash.text
    assert "1 pending" in dash.text

    # 5. Admin inspects pending registrations and approves jdoe
    queue = client.get("/admin/users?status=pending")
    assert queue.status_code == 200
    assert "Dr. Jane Doe" in queue.text
    assert "Antifungal peptides" in queue.text

    approve = client.post(
        "/admin/users/jdoe/approve",
        data={"status": "pending", "review_note": "Verified institutional email."},
    )
    assert approve.status_code == 303

    # Admin logs out via dropdown endpoint
    logout = client.post("/admin/logout")
    assert logout.status_code == 303

    # 6. Approved contributor can now sign in and submit data
    r_login = client.post(
        "/login",
        data={"username": "jdoe", "password": "a-very-secure-passphrase"},
    )
    assert r_login.status_code == 303

    submit_page = client.get("/submit")
    assert submit_page.status_code == 200
    assert "Dr. Jane Doe" in submit_page.text
    assert "Federal University" in submit_page.text

    r_sub = client.post(
        "/submit",
        json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1021/jdoe.2026",
            "submitter_name": "Dr. Jane Doe",
            "submitter_institution": "Federal University",
        },
    )
    assert r_sub.status_code == 201

    # 7. Contributor sees their submission on /account
    acct = client.get("/account")
    assert acct.status_code == 200
    assert "KWKLFKKIGAVLKVL" in acct.text

    # 8. Contributor logs out -> /submit is gated again
    assert client.post("/logout").status_code == 303
    blocked = client.post(
        "/submit",
        json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1021/jdoe.2026",
            "submitter_name": "Dr. Jane Doe",
            "submitter_institution": "Federal University",
        },
    )
    assert blocked.status_code == 401


def test_admin_suspend_revokes_contributor_session_immediately(
    client: TestClient, admin_creds: Tuple[str, str]
) -> None:
    from sample import users as users_mod
    from sample.engine import session_scope

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        users_mod.register_user(
            session,
            username="bob",
            password="a-very-long-bob-password",
            full_name="Bob Researcher",
            institution="Bio Institute",
            email="bob@bio.org",
        )
        users_mod.approve_user(session, "bob", "alice")

    # Bob signs in
    assert client.post(
        "/login", data={"username": "bob", "password": "a-very-long-bob-password"}
    ).status_code == 303
    assert client.get("/account").status_code == 200

    # Admin suspends Bob (in DB or via admin route)
    with session_scope() as session:
        users_mod.suspend_user(session, "bob", "alice", note="Policy violation")

    # Bob's existing cookie is immediately rejected
    assert client.get("/account").status_code == 303
    blocked = client.post(
        "/submit",
        json={
            "submission_type": "new_peptide",
            "sequence": "KWKLFKKIGAVLKVL",
            "reference": "DOI: 10.1021/bob",
            "submitter_name": "Bob Researcher",
            "submitter_institution": "Bio Institute",
        },
    )
    assert blocked.status_code == 401


def test_rest_api_docs_and_pdf_job_endpoint(
    client: TestClient, admin_creds: Tuple[str, str]
) -> None:
    # REST API documentation page and OpenAPI schema include PDF submission job endpoint
    docs_page = client.get("/docs")
    assert docs_page.status_code == 200
    assert "/api/v1/submissions/jobs/" in docs_page.text
    assert "administrator-approved contributor account" in docs_page.text

    schema = client.get("/api/v1/openapi.json").json()
    assert "/api/v1/submissions/jobs/{job_id}" in schema["paths"]

    # Create a PDF job via admin session and fetch via REST API
    assert client.post(
        "/admin/login", data={"username": admin_creds[0], "password": admin_creds[1]}
    ).status_code == 303
    up = client.post(
        "/submit/pdf",
        data={
            "reference": "DOI: 10.1000/api-test",
            "submitter_name": "Admin User",
            "submitter_institution": "sAMPle",
        },
        files={"pdf_file": ("api.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")},
        headers={"Accept": "application/json"},
    )
    assert up.status_code == 202
    job_id = up.json()["job_id"]

    api_resp = client.get(f"/api/v1/submissions/jobs/{job_id}")
    assert api_resp.status_code == 200
    data = api_resp.json()
    assert data["job_id"] == job_id
    assert data["pipeline_status"] == "queued"
    assert "submitter_email" not in data
    assert "pdf_path" not in data

    # Unknown job id returns 404
    assert client.get("/api/v1/submissions/jobs/pdf_doesnotexist").status_code == 404


def test_pipeline_python_resolution_never_picks_missing_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    from sample import pdf_submissions as pdf_mod

    pdf_mod.resolve_pipeline_python.cache_clear()
    resolved = pdf_mod.resolve_pipeline_python("extraction")
    assert resolved
    # Must be able to import fitz (and sqlalchemy when available)
    assert pdf_mod._python_supports_imports(resolved, ("fitz",))
    assert "sample-web" not in resolved


def test_navbar_restructure_merged_pages_and_admin_visibility(
    client: TestClient, admin_creds: Tuple[str, str]
) -> None:
    from sample import users as users_mod
    from sample.engine import session_scope

    # Anonymous visitor on home page: Home icon (no Dashboard), Analysis dropdown, Explore, merged Datasets,
    # and NO Admin functions visible anywhere in the navbar.
    home = client.get("/")
    assert home.status_code == 200
    assert ">Home<" in home.text
    assert ">Dashboard<" not in home.text
    assert "analysisNavDropdown" in home.text
    assert "Biological Targets" in home.text
    assert "Annotate" in home.text
    assert "AMP Prediction" in home.text
    assert ">ML Models<" not in home.text
    assert ">Explore<" in home.text
    assert ">Analytics<" not in home.text
    assert ">External DBs<" not in home.text
    assert "adminNavDropdown" not in home.text
    assert "Admin Dashboard" not in home.text
    assert "User &amp; Role Management" not in home.text

    # /datasets includes merged External Databases; /databases redirects cleanly
    ds = client.get("/datasets")
    assert ds.status_code == 200
    assert "Integrated External Databases" in ds.text
    assert "DBAASP" in ds.text
    redir = client.get("/databases")
    assert redir.status_code == 303
    assert redir.headers["location"] == "/datasets#external-dbs"

    # /models renamed to AMP Prediction
    m_page = client.get("/models")
    assert m_page.status_code == 200
    assert "AMP Prediction" in m_page.text

    # Non-admin contributor signs in -> STILL cannot see admin links
    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        users_mod.register_user(
            session,
            username="regular_user",
            password="a-regular-user-passphrase",
            full_name="Regular User",
            institution="University",
            email="regular@uni.edu",
        )
        users_mod.approve_user(session, "regular_user", "alice")

    assert client.post(
        "/login", data={"username": "regular_user", "password": "a-regular-user-passphrase"}
    ).status_code == 303
    home_user = client.get("/")
    assert "regular_user" in home_user.text
    assert "Admin Dashboard" not in home_user.text
    assert client.get("/admin").status_code == 303


def test_admin_role_assignment_crud_and_otp_forced_password_change(
    client: TestClient, admin_creds: Tuple[str, str]
) -> None:
    import re
    from sample import users as users_mod
    from sample.engine import session_scope

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        users_mod.register_user(
            session,
            username="carol",
            password="carol-initial-passphrase",
            full_name="Carol Scientist",
            institution="Old Lab",
            email="carol@old.org",
        )
        users_mod.approve_user(session, "carol", "alice")

    # 1. Legacy admin signs in via unified /login
    assert client.post(
        "/login", data={"username": admin_creds[0], "password": admin_creds[1]}
    ).status_code == 303

    # 2. Admin updates Carol's details and grants her admin role
    upd = client.post(
        "/admin/users/carol/update",
        data={
            "back_status": "all",
            "full_name": "Dr. Carol Lead",
            "institution": "New Institute",
            "email": "carol@new.org",
            "role": "admin",
            "status": "approved",
        },
    )
    assert upd.status_code == 303

    # Verify admin cannot see Carol's password anywhere on /admin/users
    users_page = client.get("/admin/users?status=all")
    assert users_page.status_code == 200
    assert "Dr. Carol Lead" in users_page.text
    assert "New Institute" in users_page.text
    assert "carol-initial-passphrase" not in users_page.text
    assert "scrypt$" not in users_page.text

    # 3. Admin resets Carol's password to a One-Time Password (OTP)
    reset = client.post("/admin/users/carol/reset-password", data={"status": "all"})
    assert reset.status_code == 200
    assert "One-Time Password Issued" in reset.text
    m = re.search(r'id="issuedOtpValue"[^>]*>([^<]+)<', reset.text)
    assert m is not None, "Expected one-time password to be rendered once in response"
    otp = m.group(1).strip()
    assert len(otp) >= 12
    assert otp != "carol-initial-passphrase"

    # Admin signs out
    assert client.post("/logout").status_code == 303

    # 4. Carol's old password no longer works
    old_try = client.post(
        "/login", data={"username": "carol", "password": "carol-initial-passphrase"}
    )
    assert old_try.status_code == 401

    # 5. Carol signs in with the OTP -> forced immediately to /account/change-password
    otp_login = client.post("/login", data={"username": "carol", "password": otp})
    assert otp_login.status_code == 303
    assert otp_login.headers["location"] == "/account/change-password"

    # Attempting to visit /admin or /account before changing OTP redirects back to change-password
    assert client.get("/admin").status_code == 303
    assert client.get("/admin").headers["location"] == "/account/change-password"
    assert client.get("/account").status_code == 303
    assert client.get("/account").headers["location"] == "/account/change-password"

    # Reusing the OTP as the new password is rejected
    reuse = client.post(
        "/account/change-password",
        data={"current_password": otp, "new_password": otp, "confirm_password": otp},
    )
    assert reuse.status_code == 400

    # Setting a new personal password unlocks her admin account
    new_pw = "carol-brand-new-secret-pass"
    ch = client.post(
        "/account/change-password",
        data={"current_password": otp, "new_password": new_pw, "confirm_password": new_pw},
    )
    assert ch.status_code == 303

    # 6. Carol now has full Admin access and sees Admin menu inside accountNavDropdown
    carol_admin = client.get("/admin")
    assert carol_admin.status_code == 200
    assert "Admin Dashboard" in carol_admin.text
    assert "User &amp; Role Management" in carol_admin.text

    # 7. Carol creates and then deletes another user cleanly
    with session_scope() as session:
        users_mod.register_user(
            session,
            username="tempuser",
            password="temp-user-passphrase",
            full_name="Temp User",
            institution="Temp Lab",
            email="temp@lab.org",
        )
    del_resp = client.post("/admin/users/tempuser/delete", data={"status": "all"})
    assert del_resp.status_code == 303
    with session_scope() as session:
        assert users_mod.get_user(session, "tempuser") is None


def test_login_migrates_legacy_sqlite_schema_without_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Regression test: on a live SQLite DB where SAMPLE_DATABASE_URL is unset (so get_engine()
    defaults to read_only=True) and `admins`/`contributor_users` predate the `role` and
    `must_change_password` columns, POST /login must migrate cleanly with a writable engine
    instead of throwing 500 Internal Server Error.
    """
    import sqlite3
    from sample import admin as admin_mod
    from sample.api.app import app
    from sample.engine import dispose_engines

    db_path = tmp_path / "legacy_live.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username VARCHAR(64) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                full_name VARCHAR(255),
                email VARCHAR(255),
                created_at VARCHAR(32) NOT NULL,
                token_version INTEGER NOT NULL DEFAULT 1,
                is_active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE contributor_users (
                username VARCHAR(64) PRIMARY KEY,
                password_hash VARCHAR(255) NOT NULL,
                full_name VARCHAR(128) NOT NULL,
                institution VARCHAR(255) NOT NULL,
                email VARCHAR(255) UNIQUE NOT NULL,
                research_interest TEXT,
                status VARCHAR(32) NOT NULL DEFAULT 'pending',
                token_version INTEGER NOT NULL DEFAULT 1,
                created_at VARCHAR(32) NOT NULL,
                reviewed_by VARCHAR(64),
                reviewed_at VARCHAR(32),
                review_note TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO admins (username, password_hash, created_at, token_version, is_active) "
            "VALUES (?, ?, '2026-01-01T00:00:00', 1, 1)",
            ("legacyadmin", admin_mod.hash_password("a-very-long-legacy-pw")),
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setenv("SAMPLE_DB", str(db_path))
    monkeypatch.delenv("SAMPLE_DATABASE_URL", raising=False)
    monkeypatch.setenv("SAMPLE_SECRET_KEY", "legacy-migration-secret")
    dispose_engines()
    try:
        tc = TestClient(app, follow_redirects=False)
        resp = tc.post(
            "/login",
            data={"username": "legacyadmin", "password": "a-very-long-legacy-pw"},
        )
        assert resp.status_code == 303
        assert resp.headers["location"] == "/admin"
        assert tc.get("/admin").status_code == 200
    finally:
        dispose_engines()


def test_email_password_recovery_otp_and_registration_email_activation(
    client: TestClient,
    admin_creds: Tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    from urllib.parse import unquote
    from sample import mailer

    monkeypatch.setenv("SMTP_HOST", "smtps.ufpel.edu.br")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USE_TLS", "1")
    monkeypatch.setenv("SMTP_USE_SSL", "0")
    monkeypatch.setenv("SMTP_USERNAME", "noreply-omixlab")
    monkeypatch.setenv("SMTP_PASSWORD", "test-smtp-secret")
    monkeypatch.setenv("SMTP_FROM", "sAMPle <noreply-omixlab@ufpel.edu.br>")
    monkeypatch.setenv("SAMPLE_PUBLIC_URL", "https://sample-database.com.br")

    sent_messages = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            self.host = host
            self.port = port
            self.started_tls = False
            self.logged_in = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def ehlo(self):
            pass

        def starttls(self, context=None):
            self.started_tls = True

        def login(self, user, password):
            self.logged_in = (user, password)

        def send_message(self, msg):
            sent_messages.append({
                "host": self.host,
                "port": self.port,
                "started_tls": self.started_tls,
                "login_user": self.logged_in[0] if self.logged_in else None,
                "to": msg["To"],
                "from": msg["From"],
                "subject": msg["Subject"],
                "body": msg.get_body(preferencelist=("plain",)).get_content(),
            })

    monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)

    # --- PART A: Registration requires clicking email activation link ---
    r_reg = client.post(
        "/register",
        data={
            "username": "elena",
            "email": "elena@ufpel.edu.br",
            "full_name": "Dr. Elena Silva",
            "institution": "UFPel",
            "password": "elena-original-password",
            "confirm_password": "elena-original-password",
        },
    )
    assert r_reg.status_code == 303
    assert "activation_sent=1" in r_reg.headers["location"]
    assert len(sent_messages) == 1
    act_mail = sent_messages[0]
    assert act_mail["host"] == "smtps.ufpel.edu.br"
    assert act_mail["port"] == 587
    assert act_mail["started_tls"] is True
    assert act_mail["login_user"] == "noreply-omixlab"
    assert act_mail["to"] == "elena@ufpel.edu.br"
    assert "https://sample-database.com.br/activate?token=" in act_mail["body"]

    # Cannot sign in before clicking activation link
    r_before = client.post(
        "/login", data={"username": "elena", "password": "elena-original-password"}
    )
    assert r_before.status_code == 401
    assert "not been activated" in r_before.text.lower()

    # Click activation link -> activates account and redirects to /login
    m_act = re.search(r"/activate\?token=([A-Za-z0-9_%-]+)", act_mail["body"])
    assert m_act is not None
    act_token = unquote(m_act.group(1))
    r_act = client.get(f"/activate?token={act_token}")
    assert r_act.status_code == 303
    assert "/login" in r_act.headers["location"]

    # Activation link is strictly single-use
    assert client.get(f"/activate?token={act_token}").status_code == 400

    # Can now sign in cleanly, then sign out
    assert client.post(
        "/login", data={"username": "elena", "password": "elena-original-password"}
    ).status_code == 303
    assert client.post("/logout").status_code == 303

    # --- PART B: Password recovery by email sends a One-Time Password (OTP) ---
    assert "/forgot-password" in client.get("/login").text
    assert client.get("/forgot-password").status_code == 200

    # Unknown email returns neutral 303 without sending any email (anti-enumeration)
    assert client.post("/forgot-password", data={"identifier": "nobody@ufpel.edu.br"}).status_code == 303
    assert len(sent_messages) == 1

    # Known active email dispatches OTP via UFPel STARTTLS
    assert client.post("/forgot-password", data={"identifier": "elena@ufpel.edu.br"}).status_code == 303
    assert len(sent_messages) == 2
    otp_mail = sent_messages[1]
    assert otp_mail["to"] == "elena@ufpel.edu.br"
    assert "One-Time Password" in otp_mail["subject"]

    m_otp = re.search(r"One-Time Password \(OTP\) is:\s+([A-Za-z0-9_-]{12,})", otp_mail["body"])
    assert m_otp is not None
    otp = m_otp.group(1).strip()

    # Old password no longer works
    assert client.post(
        "/login", data={"username": "elena", "password": "elena-original-password"}
    ).status_code == 401

    # Signing in with the emailed OTP forces password change on first login
    r_otp = client.post("/login", data={"username": "elena", "password": otp})
    assert r_otp.status_code == 303
    assert r_otp.headers["location"] == "/account/change-password"
    assert client.get("/account").headers["location"] == "/account/change-password"

    # Change-password page after OTP login omits current_password input
    ch_page = client.get("/account/change-password")
    assert ch_page.status_code == 200
    assert 'name="current_password"' not in ch_page.text
    assert 'name="new_password"' in ch_page.text

    # Reusing the OTP itself as the new password is rejected
    r_reuse = client.post(
        "/account/change-password",
        data={"new_password": otp, "confirm_password": otp},
    )
    assert r_reuse.status_code == 400

    # Setting a new personal password unlocks the account without re-entering the OTP
    r_ch = client.post(
        "/account/change-password",
        data={
            "new_password": "elena-brand-new-password",
            "confirm_password": "elena-brand-new-password",
        },
    )
    assert r_ch.status_code == 303
    assert client.get("/account").status_code == 200


def test_duplicate_username_and_email_blocked_case_insensitively_across_tables(
    users_env: str,
) -> None:
    """Neither usernames nor emails may be duplicated (case-insensitively) across contributors or admins."""
    from sqlalchemy.orm import Session
    from sample.admin import AdminError, create_admin
    from sample.engine import get_engine
    from sample.migrations import run_migrations
    from sample.users import UserError, register_user, update_user

    run_migrations()

    with Session(get_engine(read_only=False)) as sess:
        create_admin(sess, "RootAdmin", "root-admin-password-123", email="RootAdmin@UFPel.edu.br")
        register_user(
            sess,
            username="MariaSilva",
            email="Maria.Silva@UFPel.edu.br",
            password="maria-password-123",
            full_name="Maria Silva",
            institution="UFPel",
        )
        sess.commit()

        # Duplicate contributor username (different case)
        with pytest.raises(UserError, match="already taken"):
            register_user(
                sess,
                username="mariasilva",
                email="other1@ufpel.edu.br",
                password="other-password-123",
                full_name="Other",
                institution="UFPel",
            )

        # Duplicate contributor email (different case)
        with pytest.raises(UserError, match="already"):
            register_user(
                sess,
                username="other_user_1",
                email="MARIA.SILVA@ufpel.edu.br",
                password="other-password-123",
                full_name="Other",
                institution="UFPel",
            )

        # Contributor colliding with admin username (different case)
        with pytest.raises(UserError, match="already"):
            register_user(
                sess,
                username="rootadmin",
                email="other2@ufpel.edu.br",
                password="other-password-123",
                full_name="Other",
                institution="UFPel",
            )

        # Contributor colliding with admin email (different case)
        with pytest.raises(UserError, match="already"):
            register_user(
                sess,
                username="other_user_2",
                email="rootadmin@ufpel.edu.br",
                password="other-password-123",
                full_name="Other",
                institution="UFPel",
            )

        # Admin colliding with contributor username or email (different case)
        with pytest.raises(AdminError, match="already"):
            create_admin(sess, "mariasilva", "admin-pass-123", email="unique-admin@ufpel.edu.br")
        with pytest.raises(AdminError, match="already"):
            create_admin(sess, "unique_admin_2", "admin-pass-123", email="maria.silva@ufpel.edu.br")

        # Updating another contributor to an existing email (contributor or admin) is rejected
        register_user(
            sess,
            username="carlos",
            email="carlos@ufpel.edu.br",
            password="carlos-password-123",
            full_name="Carlos",
            institution="UFPel",
        )
        sess.commit()
        with pytest.raises(UserError, match="already"):
            update_user(sess, "carlos", email="MARIA.SILVA@UFPEL.EDU.BR", admin_username="rootadmin")
        with pytest.raises(UserError, match="already"):
            update_user(sess, "carlos", email="rootadmin@ufpel.edu.br", admin_username="rootadmin")


def test_sample_branded_html_emails_rendering_and_escaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All outgoing emails include sAMPle's sky-teal-slate HTML aesthetic with proper escaping."""
    from sample import mailer

    captured: list[Any] = []

    class _FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int = 15) -> None:
            pass

        def __enter__(self) -> "_FakeSMTP":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def ehlo(self) -> None:
            pass

        def starttls(self, context: Any = None) -> None:
            pass

        def login(self, user: str, pwd: str) -> None:
            pass

        def send_message(self, msg: Any) -> None:
            captured.append(msg)

    monkeypatch.setenv("SMTP_HOST", "smtps.ufpel.edu.br")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USE_TLS", "1")
    monkeypatch.setenv("SMTP_USERNAME", "noreply-omixlab")
    monkeypatch.setenv("SMTP_PASSWORD", "fake-pass")
    monkeypatch.setattr(mailer.smtplib, "SMTP", _FakeSMTP)

    mailer.send_password_recovery_otp_email(
        to_email="user@ufpel.edu.br",
        username="fred<script>",
        otp="AbCdEf1234567890",
        full_name="Fred <b>Kremer</b>",
        login_url="https://sample-database.com.br/login",
    )
    mailer.send_account_activation_email(
        to_email="user@ufpel.edu.br",
        username="fred",
        activation_url="https://sample-database.com.br/activate?token=tok123",
        full_name="Fred Kremer",
    )
    mailer.send_password_reset_email(
        to_email="user@ufpel.edu.br",
        username="fred",
        reset_url="https://sample-database.com.br/reset-password?token=rst123",
        full_name="Fred Kremer",
    )

    assert len(captured) == 3
    otp_html = captured[0].get_body(preferencelist=("html",)).get_content()
    act_html = captured[1].get_body(preferencelist=("html",)).get_content()
    rst_html = captured[2].get_body(preferencelist=("html",)).get_content()

    for html_body in (otp_html, act_html, rst_html):
        assert "sAMPle" in html_body
        assert "#0284c7" in html_body and "#0f766e" in html_body
        assert "OmixLab" in html_body and "UFPel" in html_body

    # OTP box + HTML escaping verified
    assert "AbCdEf1234567890" in otp_html
    assert "#0a0f1d" in otp_html
    assert "<script>" not in otp_html and "&lt;script&gt;" in otp_html
    assert "<b>Kremer</b>" not in otp_html and "&lt;b&gt;Kremer&lt;/b&gt;" in otp_html

    # CTA URLs verified
    assert "https://sample-database.com.br/activate?token=tok123" in act_html
    assert "https://sample-database.com.br/reset-password?token=rst123" in rst_html
