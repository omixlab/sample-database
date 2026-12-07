"""
The FastAPI application.

Replaces the Flask app in ``sample/webserver.py``. Two routers are mounted:

* :mod:`sample.api.pages` — the HTML dashboard, at the URL paths it has always used. The
  templates hard-code those paths and the compose healthcheck hits ``/``, so they are the
  contract and did not change during the port.
* :mod:`sample.api.v1` — the JSON API under ``/api/v1``, with OpenAPI generated from its response
  models rather than maintained as a separate document that would drift.
"""
from contextlib import asynccontextmanager
import logging
import os
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from sample.api import admin, curation_app, pages, v1
from sample.api.common import STATIC_DIR, templates

logger = logging.getLogger("sample.api.app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

DESCRIPTION = """
Programmatic access to the sAMPle antimicrobial peptide database.

Supported by CNPq (Brazil), CAPES (Brazil), African Center for Technology Studies (ACTS), Lacuna Fund, and Wellcome Trust.

**Decoys are never returned.** The underlying table stores generated training negatives
(shuffled sequences and UniProt fragments) alongside real peptides; every endpoint here filters
them out. A sequence returned by this API is a real, recorded peptide.

Prediction is asynchronous: submit to `/api/v1/predict`, then poll `/api/v1/jobs/{job_id}`.

**Community Data Submissions & Access Policy:** Read access and programmatic queries under
`/api/v1` are open without authentication. Submitting new peptides, biological activities, or
research PDFs (`/submit`) requires a contributor account registered at `/register` and approved
by an administrator, plus Cloudflare Turnstile verification. Uploaded PDFs run the full
background extraction & refinement pipeline and expose live tracking via
`/api/v1/submissions/jobs/{job_id}` (and the interactive web view at `/submissions/job/{job_id}`).
"""

@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Runs versioned database schema migrations and resets the Redis computation cache on startup."""
    try:
        from sample.engine import database_url, default_sqlite_path
        from sample.migrations import run_migrations

        url = database_url(read_only=False)
        if not url.startswith("sqlite") or os.path.isfile(default_sqlite_path()):
            applied = run_migrations()
            if applied:
                logger.info("Applied database migrations on startup: %s", ", ".join(applied))
    except Exception as exc:
        logger.warning("Startup database migration check skipped/failed: %s", exc)

    try:
        from sample.cache import reset_cache_on_startup

        cleared = reset_cache_on_startup()
        logger.info("Startup Redis cache reset complete (%d stale key(s) cleared).", cleared)
    except Exception as exc:
        logger.warning("Startup Redis cache reset skipped/failed: %s", exc)
    yield


app = FastAPI(
    title="sAMPle API",
    description=DESCRIPTION,
    version="1.0.0",
    lifespan=_lifespan,
    openapi_url="/api/v1/openapi.json",
    # The Swagger UI widget's "Servers" selector and every "Try it out" call default to the
    # browser's own origin when this is omitted, which is right for local dev but shows
    # http://127.0.0.1:<port> or 0.0.0.0 to anyone reading the hosted docs. Named explicitly so
    # the docs always point at the real deployment regardless of which host/port actually served
    # the page.
    servers=[{"url": "https://sample-database.com.br", "description": "Production"}],
    # Served by our own route below (sample/templates/swagger_standalone.html), not FastAPI's
    # built-in HTML, so it can pick up the site's Light/Dark mode (sample/static/css/swagger-theme.css)
    # instead of FastAPI's unthemed default.
    docs_url=None,
    redoc_url="/api/v1/redoc",
)

SESSION_COOKIE_NAME = "sample_session_id"


@app.middleware("http")
async def access_log_middleware(request: Request, call_next: Any) -> Any:
    """
    Records one row per request for the administrator analytics dashboard.

    The country is taken from Cloudflare's ``CF-IPCountry`` header, which is already on the
    request -- no geo-IP lookup and no third-party call. The client address is passed only to
    derive a salted, non-reversible visitor fingerprint for counting uniques; it is never stored
    (see :mod:`sample.access_log`).

    Timing wraps ``call_next`` so a slow handler is visible in the dashboard, and the recording
    itself is best-effort: an analytics failure must never turn a served page into an error.
    """
    import time as _time

    started = _time.perf_counter()
    response = await call_next(request)
    try:
        from sample import access_log

        forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        access_log.record(
            method=request.method,
            path=request.url.path,
            status=int(getattr(response, "status_code", 0) or 0),
            duration_ms=(_time.perf_counter() - started) * 1000.0,
            country=request.headers.get("cf-ipcountry"),
            client_ip=forwarded or (request.client.host if request.client else ""),
            user_agent=request.headers.get("user-agent") or "",
        )
    except Exception:  # noqa: BLE001 - never let analytics break a response
        logger.debug("Access log middleware skipped a request", exc_info=True)
    return response


@app.middleware("http")
async def session_middleware(request: Request, call_next: Any) -> Any:
    cookie_session = request.cookies.get(SESSION_COOKIE_NAME)
    header_session = request.headers.get("x-session-id")
    session_id = cookie_session or header_session
    had_cookie = bool(cookie_session)
    if not session_id:
        session_id = str(uuid.uuid4())
    request.state.session_id = session_id

    # Attach signed-in account and admin role state to request.state so base.html renders a
    # single unified Account menu where Admin links are visible ONLY to users with admin role.
    request.state.admin_username = None
    request.state.contributor_user = None
    request.state.account_identity = None
    request.state.is_admin = False
    request.state.must_change_password = False

    has_auth_cookie = bool(
        request.cookies.get("sample_user") or request.cookies.get("sample_admin")
    )
    if has_auth_cookie:
        try:
            from sample.api.common import current_contributor, current_user

            c_user = current_user(request)
            request.state.contributor_user = c_user
            identity = c_user or current_contributor(request)
            request.state.account_identity = identity
            if identity is not None:
                request.state.must_change_password = bool(identity.get("must_change_password"))
                if identity.get("is_admin") and not request.state.must_change_password:
                    request.state.is_admin = True
                    request.state.admin_username = identity["username"]
        except Exception:
            request.state.admin_username = None
            request.state.contributor_user = None
            request.state.account_identity = None
            request.state.is_admin = False
            request.state.must_change_password = False

    # Enforce mandatory password replacement after an admin One-Time Password (OTP) reset.
    if request.state.must_change_password:
        path = request.url.path
        allowed_paths = ("/account/change-password", "/logout", "/admin/logout")
        if path not in allowed_paths and not path.startswith("/static/"):
            accept = (request.headers.get("accept") or "").lower()
            if "application/json" in accept and "text/html" not in accept:
                return JSONResponse(
                    {
                        "detail": "You signed in with a one-time password and must change your "
                                  "password before continuing.",
                        "change_password_url": "/account/change-password",
                    },
                    status_code=403,
                )
            return RedirectResponse(url="/account/change-password", status_code=303)

    response = await call_next(request)
    if not had_cookie:
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=session_id,
            max_age=30 * 86400,
            httponly=False,
            samesite="lax",
            path="/"
        )
    return response

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.include_router(v1.router)
# Before the page router, whose catch-all detail routes would otherwise shadow /admin/*.
app.include_router(admin.router)
# Curation lives under /admin/curation and shares the admin sign-in, so it is mounted
# here for the same reason: before the page router's catch-all detail routes.
app.include_router(curation_app.router)
app.include_router(pages.router)


@app.get("/api/v1/docs", response_class=HTMLResponse, include_in_schema=False)
def swagger_standalone(request: Request) -> Any:
    """
    Standalone Swagger UI, themed to match the dashboard's own Light/Dark mode.

    Not FastAPI's built-in docs page (disabled above via ``docs_url=None``): that page is a
    fixed light theme with no connection to the rest of the site, so a reader who switched the
    dashboard to dark mode and then opened this link in a new tab got a jarring flash back to
    light with no way to change it there. This serves the same Swagger UI bundle through our own
    template instead, carrying the site's theme-toggle script and CSS tokens
    (sample/static/css/swagger-theme.css).

    :param request: Incoming request.
    :returns: The rendered ``swagger_standalone`` template.
    """
    return templates.TemplateResponse(request, "swagger_standalone.html", {
        "openapi_url": app.openapi_url,
    })


@app.exception_handler(FileNotFoundError)
def handle_missing_database(request: Request, exc: FileNotFoundError) -> JSONResponse:
    """
    Turns a missing release database into an explanatory 503 rather than a stack trace.

    The database is built by pipeline step 44, so this is a deployment state a fresh checkout is
    legitimately in, and the response should say which step produces it.

    :param request: The request that failed.
    :param exc: The underlying error.
    :returns: A 503 naming the remedy.
    """
    logger.error(f"{request.url.path}: {exc}")
    # No `detail` kwarg: JSONResponse does not take one, and passing it raised a TypeError
    # inside the handler -- which turned every missing-database 503 into an opaque 500 and hid
    # the one message that says which pipeline step produces the file.
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """
    Starts the application under uvicorn. Also launches the background ML worker
    to process queued predictions unless SAMPLE_NO_WORKER=1 is set.

    :param host: Interface to bind. Defaults to all interfaces so the dashboard is reachable from
        other machines on the network.
    :param port: TCP port to listen on.
    :param reload: Restart on source changes; for development only.
    :returns: ``None``; blocks until the server stops.
    """
    import subprocess
    import sys
    import uvicorn

    worker_proc = None
    if os.environ.get("SAMPLE_NO_WORKER", "").lower() not in ("1", "true", "yes"):
        try:
            logger.info("Spawning background ML model worker process (sample.worker)...")
            worker_proc = subprocess.Popen([sys.executable, "-m", "sample.worker"])
        except Exception as e:
            logger.warning(f"Could not spawn ML worker process: {e}")

    logger.info(f"Starting sAMPle on http://{host}:{port} (docs at /api/v1/docs)")
    try:
        uvicorn.run("sample.api.app:app" if reload else app, host=host, port=port, reload=reload)
    finally:
        if worker_proc and worker_proc.poll() is None:
            logger.info("Stopping background ML model worker process...")
            try:
                worker_proc.terminate()
                worker_proc.wait(timeout=5)
            except Exception:
                try:
                    worker_proc.kill()
                except Exception:
                    pass

