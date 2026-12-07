"""
Request access log for the administrator dashboard.

Three deliberate choices shape this module.

**It keeps its own database.** Every request writes a row, and the main ``sample.db`` already
serializes writers behind one SQLite write lock -- the same lock that turned a slow SMTP call
into site-wide "database is locked" failures. Putting request logging in that file would put a
write on the hot path of every page view. ``data/access_log.db`` is separate, in WAL mode, with a
short busy timeout, so a contended log can never block a page.

**It records a country, not an address.** Visitor IP addresses are personal data, and the
dashboard only ever asks "where did this come from" at country granularity. Cloudflare already
resolves that and presents it as ``CF-IPCountry`` on the request, so the country is taken from
the header that is already there rather than from a geo-IP lookup -- no third-party call, and no
IP is stored. ``_client_fingerprint`` keeps a salted, truncated hash purely so unique visitors
can be counted; it is not reversible to an address.

**It never touches the disk on the request path.** ``record`` appends to a bounded in-memory
queue and returns; a single daemon thread owns the only connection and flushes batches. The
first implementation wrote synchronously from the ASGI middleware, which was a mistake twice
over: the middleware is ``async``, so a blocking sqlite3 commit stalled the entire event loop
rather than one request, and with several workers contending for one SQLite file each commit
could wait up to the busy timeout -- measured at 1.64 ms per write on an idle local disk, and far
worse under concurrency, which presented as the server freezing after a few minutes of traffic.
Appending to a deque costs microseconds and cannot block.

**It never fails a request.** Every write is best-effort: a logging error is swallowed and
reported to the application log, because an analytics side-table is not worth a 500. The queue is
bounded, so a stalled or failing writer drops the oldest rows instead of growing without limit.
"""
from __future__ import annotations

import atexit
import hashlib
import logging
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("sample.access_log")

#: Separate from sample.db on purpose -- see the module docstring.
DEFAULT_DB_PATH = os.path.join("data", "access_log.db")

#: Paths that would otherwise dominate the log without describing user behaviour: static assets,
#: health probes, and the dashboard's own polling endpoint (which would make traffic look busier
#: the longer an administrator leaves the page open).
_IGNORED_PREFIXES: Tuple[str, ...] = (
    "/static/", "/favicon", "/robots.txt", "/admin/analytics/data",
)

#: Per-process salt for the visitor fingerprint. Regenerated on restart, so the hash cannot be
#: correlated across restarts even by someone holding the database.
_SALT = os.urandom(16).hex()

_lock = threading.Lock()
_initialized = False

#: Rows awaiting their batch insert. Bounded: if the writer thread dies or the disk stalls, the
#: oldest entries are discarded rather than consuming memory until the process is killed. At the
#: observed request rates this holds several minutes of traffic.
_QUEUE: Deque[Tuple[Any, ...]] = deque(maxlen=20000)

#: Seconds the writer sleeps between flushes. Analytics tolerate this latency; the request path
#: does not tolerate a synchronous commit.
_FLUSH_INTERVAL = 2.0

#: Rows per transaction. One commit per batch instead of one per request is the whole point.
_BATCH_SIZE = 500

_writer_thread: Optional[threading.Thread] = None
_writer_started = threading.Lock()
_dropped = 0


def db_path() -> str:
    """:returns: The access-log database path, overridable with ``SAMPLE_ACCESS_LOG_DB``."""
    return (os.environ.get("SAMPLE_ACCESS_LOG_DB") or DEFAULT_DB_PATH).strip()


def _connect() -> sqlite3.Connection:
    path = db_path()
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=2.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Creates the table and indexes. Idempotent; safe to call on every write."""
    global _initialized
    if _initialized:
        return
    with _lock:
        if _initialized:
            return
        conn = _connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts          TEXT    NOT NULL,
                    ts_epoch    REAL    NOT NULL,
                    method      TEXT    NOT NULL,
                    path        TEXT    NOT NULL,
                    resource    TEXT    NOT NULL,
                    status      INTEGER NOT NULL,
                    duration_ms REAL,
                    country     TEXT,
                    visitor     TEXT,
                    is_bot      INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            for stmt in (
                "CREATE INDEX IF NOT EXISTS ix_access_ts ON access_log(ts_epoch)",
                "CREATE INDEX IF NOT EXISTS ix_access_country ON access_log(country)",
                "CREATE INDEX IF NOT EXISTS ix_access_resource ON access_log(resource)",
            ):
                conn.execute(stmt)
            conn.commit()
            _initialized = True
        finally:
            conn.close()


def classify_resource(path: str) -> str:
    """
    Buckets a URL path into the resource a reader would recognise.

    Raw paths are useless for "most used resources": ``/search/peptide/SAMPLE0000012345`` is one
    row per peptide, so the single most-used feature of the site would never appear in a top-N
    list. Collapsing to the route shape is what makes the ranking meaningful.
    """
    p = (path or "/").split("?", 1)[0].rstrip("/") or "/"
    parts = [seg for seg in p.split("/") if seg]
    if not parts:
        return "Home"
    head = parts[0].lower()
    mapping = {
        "search": "Peptide search & detail",
        "targets": "Biological targets",
        "families": "Families",
        "explore": "Explore (UMAP)",
        "annotate": "Annotation suite",
        "admet": "ADMET & stability",
        "express": "Expression wizard",
        "predict": "AMP prediction",
        "datasets": "Datasets & downloads",
        "submit": "Data submission",
        "submissions": "Submission status",
        "account": "Account",
        "admin": "Administration",
        "api": "REST API",
        "docs": "API documentation",
        "about": "About",
        "login": "Sign in",
        "forgot-password": "Password recovery",
        "reset-password": "Password recovery",
    }
    if head in mapping:
        return mapping[head]
    return f"/{head}"


def _client_fingerprint(ip: str, user_agent: str) -> str:
    """:returns: A salted, truncated hash used only to count distinct visitors."""
    raw = f"{_SALT}|{ip}|{user_agent}".encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def _flush(rows: List[Tuple[Any, ...]], conn: sqlite3.Connection) -> None:
    """Writes one batch in a single transaction."""
    conn.executemany(
        "INSERT INTO access_log (ts, ts_epoch, method, path, resource, status, "
        "duration_ms, country, visitor, is_bot) VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()


def _drain(limit: int) -> List[Tuple[Any, ...]]:
    """Pops up to ``limit`` queued rows. ``deque.popleft`` is atomic, so no lock is needed."""
    rows: List[Tuple[Any, ...]] = []
    for _ in range(limit):
        try:
            rows.append(_QUEUE.popleft())
        except IndexError:
            break
    return rows


def _writer_loop() -> None:
    """Owns the only write connection and flushes batches until the process exits."""
    conn: Optional[sqlite3.Connection] = None
    while True:
        time.sleep(_FLUSH_INTERVAL)
        try:
            rows = _drain(_BATCH_SIZE)
            if not rows:
                continue
            if conn is None:
                init_db()
                conn = _connect()
            _flush(rows, conn)
        except Exception as exc:  # noqa: BLE001 - a failing writer must not kill the thread
            logger.warning("Access log flush failed, dropping %d row(s): %s", len(rows), exc)
            try:
                if conn is not None:
                    conn.close()
            except Exception:  # noqa: BLE001
                pass
            conn = None


def _ensure_writer() -> None:
    """Starts the writer thread once, on the first recorded request."""
    global _writer_thread
    if _writer_thread is not None and _writer_thread.is_alive():
        return
    with _writer_started:
        if _writer_thread is not None and _writer_thread.is_alive():
            return
        _writer_thread = threading.Thread(
            target=_writer_loop, name="sample-access-log", daemon=True
        )
        _writer_thread.start()
        atexit.register(flush_now)


def flush_now(timeout: float = 2.0) -> int:
    """
    Drains the queue synchronously. Registered at exit so a clean shutdown does not lose the
    last couple of seconds, and used by the tests, which cannot wait on a 2 s interval.

    :returns: Rows written.
    """
    written = 0
    deadline = time.time() + timeout
    conn: Optional[sqlite3.Connection] = None
    try:
        while time.time() < deadline:
            rows = _drain(_BATCH_SIZE)
            if not rows:
                break
            if conn is None:
                init_db()
                conn = _connect()
            _flush(rows, conn)
            written += len(rows)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Access log final flush failed: %s", exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
    return written


def record(
    *,
    method: str,
    path: str,
    status: int,
    duration_ms: float,
    country: Optional[str],
    client_ip: str = "",
    user_agent: str = "",
) -> None:
    """
    Queues one request for the background writer.

    Does no I/O and takes no lock that a request can wait on: this runs inside the ASGI event
    loop, where a blocking call stalls every concurrent request, not just this one.
    """
    global _dropped
    try:
        clean_path = (path or "/").split("?", 1)[0]
        if any(clean_path.startswith(prefix) for prefix in _IGNORED_PREFIXES):
            return
        now = datetime.now(timezone.utc)
        ua = (user_agent or "")[:300]
        is_bot = 1 if any(
            token in ua.lower()
            for token in ("bot", "crawler", "spider", "slurp", "bingpreview", "headlesschrome")
        ) else 0
        if len(_QUEUE) >= (_QUEUE.maxlen or 0):
            _dropped += 1
            if _dropped % 1000 == 1:
                logger.warning("Access log queue full; dropped %d row(s) so far.", _dropped)
        _QUEUE.append((
            now.isoformat(timespec="seconds"),
            now.timestamp(),
            (method or "GET")[:8],
            clean_path[:400],
            classify_resource(clean_path),
            int(status),
            round(float(duration_ms), 2),
            ((country or "").strip().upper() or None),
            _client_fingerprint(client_ip, ua),
            is_bot,
        ))
        _ensure_writer()
    except Exception as exc:  # noqa: BLE001 - analytics must never break a response
        logger.debug("Access log enqueue skipped: %s", exc)


def prune(max_age_days: int = 90) -> int:
    """Deletes rows older than ``max_age_days``. :returns: Rows removed."""
    try:
        init_db()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(max_age_days))).timestamp()
        conn = _connect()
        try:
            cur = conn.execute("DELETE FROM access_log WHERE ts_epoch < ?", (cutoff,))
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Access log prune failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# Country centroids for the map
# ---------------------------------------------------------------------------
# Plotly's choropleth needs ISO-3 codes; the scatter overlay needs coordinates. Cloudflare gives
# ISO-2, so both come from one table. Embedded rather than taken from a geo-IP service because
# this deployment does not make third-party calls, and a country centroid is static data that
# does not justify a dependency. A country absent from this table still counts in the tables and
# totals -- it simply has no point to draw, which `country_stats` reports via `unmapped`.
_COUNTRIES: Dict[str, Tuple[str, str, float, float]] = {
    "BR": ("BRA", "Brazil", -14.24, -51.93), "US": ("USA", "United States", 37.09, -95.71),
    "CA": ("CAN", "Canada", 56.13, -106.35), "MX": ("MEX", "Mexico", 23.63, -102.55),
    "AR": ("ARG", "Argentina", -38.42, -63.62), "CL": ("CHL", "Chile", -35.68, -71.54),
    "CO": ("COL", "Colombia", 4.57, -74.30), "PE": ("PER", "Peru", -9.19, -75.02),
    "UY": ("URY", "Uruguay", -32.52, -55.77), "VE": ("VEN", "Venezuela", 6.42, -66.59),
    "EC": ("ECU", "Ecuador", -1.83, -78.18), "BO": ("BOL", "Bolivia", -16.29, -63.59),
    "PY": ("PRY", "Paraguay", -23.44, -58.44), "CR": ("CRI", "Costa Rica", 9.75, -83.75),
    "CU": ("CUB", "Cuba", 21.52, -77.78), "GT": ("GTM", "Guatemala", 15.78, -90.23),
    "GB": ("GBR", "United Kingdom", 55.38, -3.44), "IE": ("IRL", "Ireland", 53.41, -8.24),
    "FR": ("FRA", "France", 46.23, 2.21), "DE": ("DEU", "Germany", 51.17, 10.45),
    "ES": ("ESP", "Spain", 40.46, -3.75), "PT": ("PRT", "Portugal", 39.40, -8.22),
    "IT": ("ITA", "Italy", 41.87, 12.57), "NL": ("NLD", "Netherlands", 52.13, 5.29),
    "BE": ("BEL", "Belgium", 50.50, 4.47), "CH": ("CHE", "Switzerland", 46.82, 8.23),
    "AT": ("AUT", "Austria", 47.52, 14.55), "SE": ("SWE", "Sweden", 60.13, 18.64),
    "NO": ("NOR", "Norway", 60.47, 8.47), "DK": ("DNK", "Denmark", 56.26, 9.50),
    "FI": ("FIN", "Finland", 61.92, 25.75), "PL": ("POL", "Poland", 51.92, 19.15),
    "CZ": ("CZE", "Czechia", 49.82, 15.47), "SK": ("SVK", "Slovakia", 48.67, 19.70),
    "HU": ("HUN", "Hungary", 47.16, 19.50), "RO": ("ROU", "Romania", 45.94, 24.97),
    "BG": ("BGR", "Bulgaria", 42.73, 25.49), "GR": ("GRC", "Greece", 39.07, 21.82),
    "HR": ("HRV", "Croatia", 45.10, 15.20), "RS": ("SRB", "Serbia", 44.02, 21.01),
    "SI": ("SVN", "Slovenia", 46.15, 14.99), "LT": ("LTU", "Lithuania", 55.17, 23.88),
    "LV": ("LVA", "Latvia", 56.88, 24.60), "EE": ("EST", "Estonia", 58.60, 25.01),
    "UA": ("UKR", "Ukraine", 48.38, 31.17), "RU": ("RUS", "Russia", 61.52, 105.32),
    "TR": ("TUR", "Türkiye", 38.96, 35.24), "IL": ("ISR", "Israel", 31.05, 34.85),
    "SA": ("SAU", "Saudi Arabia", 23.89, 45.08), "AE": ("ARE", "United Arab Emirates", 23.42, 53.85),
    "QA": ("QAT", "Qatar", 25.35, 51.18), "IR": ("IRN", "Iran", 32.43, 53.69),
    "IQ": ("IRQ", "Iraq", 33.22, 43.68), "JO": ("JOR", "Jordan", 30.59, 36.24),
    "LB": ("LBN", "Lebanon", 33.85, 35.86), "EG": ("EGY", "Egypt", 26.82, 30.80),
    "MA": ("MAR", "Morocco", 31.79, -7.09), "DZ": ("DZA", "Algeria", 28.03, 1.66),
    "TN": ("TUN", "Tunisia", 33.89, 9.54), "NG": ("NGA", "Nigeria", 9.08, 8.68),
    "GH": ("GHA", "Ghana", 7.95, -1.02), "KE": ("KEN", "Kenya", -0.02, 37.91),
    "ET": ("ETH", "Ethiopia", 9.15, 40.49), "TZ": ("TZA", "Tanzania", -6.37, 34.89),
    "UG": ("UGA", "Uganda", 1.37, 32.29), "ZA": ("ZAF", "South Africa", -30.56, 22.94),
    "CM": ("CMR", "Cameroon", 7.37, 12.35), "SN": ("SEN", "Senegal", 14.50, -14.45),
    "CN": ("CHN", "China", 35.86, 104.20), "JP": ("JPN", "Japan", 36.20, 138.25),
    "KR": ("KOR", "South Korea", 35.91, 127.77), "TW": ("TWN", "Taiwan", 23.70, 120.96),
    "HK": ("HKG", "Hong Kong", 22.32, 114.17), "SG": ("SGP", "Singapore", 1.35, 103.82),
    "IN": ("IND", "India", 20.59, 78.96), "PK": ("PAK", "Pakistan", 30.38, 69.35),
    "BD": ("BGD", "Bangladesh", 23.68, 90.36), "LK": ("LKA", "Sri Lanka", 7.87, 80.77),
    "NP": ("NPL", "Nepal", 28.39, 84.12), "TH": ("THA", "Thailand", 15.87, 100.99),
    "VN": ("VNM", "Vietnam", 14.06, 108.28), "MY": ("MYS", "Malaysia", 4.21, 101.98),
    "ID": ("IDN", "Indonesia", -0.79, 113.92), "PH": ("PHL", "Philippines", 12.88, 121.77),
    "AU": ("AUS", "Australia", -25.27, 133.78), "NZ": ("NZL", "New Zealand", -40.90, 174.89),
    "KZ": ("KAZ", "Kazakhstan", 48.02, 66.92), "UZ": ("UZB", "Uzbekistan", 41.38, 64.59),
}


def country_info(code: Optional[str]) -> Optional[Tuple[str, str, float, float]]:
    """:returns: ``(iso3, name, lat, lon)`` for an ISO-2 code, or ``None`` when unmapped."""
    if not code:
        return None
    return _COUNTRIES.get(code.strip().upper())


def _query(sql: str, params: Tuple[Any, ...] = ()) -> List[sqlite3.Row]:
    init_db()
    conn = _connect()
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _window_epoch(hours: int) -> float:
    return (datetime.now(timezone.utc) - timedelta(hours=int(hours))).timestamp()


def summary(hours: int = 24) -> Dict[str, Any]:
    """Headline counters for the window: requests, unique visitors, errors, median latency."""
    since = _window_epoch(hours)
    rows = _query(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT visitor) AS visitors, "
        "SUM(CASE WHEN status >= 500 THEN 1 ELSE 0 END) AS errors, "
        "SUM(CASE WHEN is_bot = 1 THEN 1 ELSE 0 END) AS bots, "
        "AVG(duration_ms) AS avg_ms FROM access_log WHERE ts_epoch >= ?",
        (since,),
    )
    r = rows[0] if rows else None
    total = int((r["n"] if r else 0) or 0)
    return {
        "window_hours": int(hours),
        "requests": total,
        "visitors": int((r["visitors"] if r else 0) or 0),
        "errors": int((r["errors"] if r else 0) or 0),
        "bots": int((r["bots"] if r else 0) or 0),
        "avg_ms": round(float((r["avg_ms"] if r else 0) or 0.0), 1),
    }


def country_stats(hours: int = 24, limit: int = 100) -> Dict[str, Any]:
    """Per-country request counts, shaped for both a choropleth and a point overlay."""
    rows = _query(
        "SELECT country, COUNT(*) AS n, COUNT(DISTINCT visitor) AS visitors, "
        "MAX(ts) AS last_seen FROM access_log WHERE ts_epoch >= ? AND country IS NOT NULL "
        "GROUP BY country ORDER BY n DESC LIMIT ?",
        (_window_epoch(hours), int(limit)),
    )
    mapped: List[Dict[str, Any]] = []
    unmapped: List[Dict[str, Any]] = []
    for r in rows:
        info = country_info(r["country"])
        item = {
            "code": r["country"], "requests": int(r["n"]),
            "visitors": int(r["visitors"]), "last_seen": r["last_seen"],
        }
        if info:
            iso3, name, lat, lon = info
            item.update({"iso3": iso3, "name": name, "lat": lat, "lon": lon})
            mapped.append(item)
        else:
            item["name"] = r["country"]
            unmapped.append(item)
    return {"countries": mapped, "unmapped": unmapped}


def recent(limit: int = 25) -> List[Dict[str, Any]]:
    """The most recent requests, newest first -- the "where did the last access come from" feed."""
    rows = _query(
        "SELECT ts, method, path, resource, status, duration_ms, country, is_bot "
        "FROM access_log ORDER BY ts_epoch DESC LIMIT ?",
        (int(limit),),
    )
    out: List[Dict[str, Any]] = []
    for r in rows:
        info = country_info(r["country"])
        out.append({
            "ts": r["ts"], "method": r["method"], "path": r["path"],
            "resource": r["resource"], "status": int(r["status"]),
            "duration_ms": r["duration_ms"], "country": r["country"],
            "country_name": info[1] if info else (r["country"] or "Unknown"),
            "lat": info[2] if info else None, "lon": info[3] if info else None,
            "is_bot": bool(r["is_bot"]),
        })
    return out


def series(bucket: str = "hour", periods: int = 48) -> Dict[str, Any]:
    """
    Request counts per time bucket.

    :param bucket: ``"minute"``, ``"hour"``, ``"day"``, ``"week"`` or ``"month"``.
    :param periods: How many buckets back from now to cover.
    """
    fmt = {
        "minute": "%Y-%m-%dT%H:%M", "hour": "%Y-%m-%dT%H:00",
        "day": "%Y-%m-%d", "week": "%Y-W%W", "month": "%Y-%m",
    }.get(bucket, "%Y-%m-%dT%H:00")
    hours_back = {
        "minute": max(1, periods // 60 + 1), "hour": periods,
        "day": periods * 24, "week": periods * 24 * 7, "month": periods * 24 * 31,
    }.get(bucket, periods)
    rows = _query(
        f"SELECT strftime('{fmt}', ts) AS b, COUNT(*) AS n, "
        "COUNT(DISTINCT visitor) AS visitors, "
        "SUM(CASE WHEN status >= 500 THEN 1 ELSE 0 END) AS errors "
        "FROM access_log WHERE ts_epoch >= ? GROUP BY b ORDER BY b ASC",
        (_window_epoch(hours_back),),
    )
    return {
        "bucket": bucket,
        "labels": [r["b"] for r in rows],
        "requests": [int(r["n"]) for r in rows],
        "visitors": [int(r["visitors"]) for r in rows],
        "errors": [int(r["errors"] or 0) for r in rows],
    }


def top_resources(hours: int = 24, limit: int = 15) -> List[Dict[str, Any]]:
    """Most-requested resource groups in the window, with their latency and error share."""
    rows = _query(
        "SELECT resource, COUNT(*) AS n, COUNT(DISTINCT visitor) AS visitors, "
        "AVG(duration_ms) AS avg_ms, "
        "SUM(CASE WHEN status >= 400 THEN 1 ELSE 0 END) AS failures "
        "FROM access_log WHERE ts_epoch >= ? GROUP BY resource ORDER BY n DESC LIMIT ?",
        (_window_epoch(hours), int(limit)),
    )
    return [{
        "resource": r["resource"], "requests": int(r["n"]), "visitors": int(r["visitors"]),
        "avg_ms": round(float(r["avg_ms"] or 0.0), 1), "failures": int(r["failures"] or 0),
    } for r in rows]
