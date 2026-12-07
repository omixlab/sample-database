"""
Redis-backed SHA-256 checksum cache for expensive sAMPle computations.

Caches four computation domains by canonical SHA-256 checksums of their inputs:
  1. Peptide-level annotations (ADMET / physicochemical descriptors & single-peptide annotator)
  2. Multi-peptide batch annotations (Pfam-A, sAMPle HMMs, ESM-2 kNN, physicochemical)
  3. ML model predictions (per model + sequence)
  4. PDF extraction results (keyed on raw PDF file bytes)

Persistence & reset contract:
  * Cache entries are written to Redis **without any TTL** (``ex=None``), so they remain valid
    for the entire lifetime of the running application.
  * The cache is **only reset when the application restarts**, via :func:`reset_cache_on_startup`
    invoked from FastAPI's startup lifespan hook. Only keys under ``sample:cache:*`` are removed,
    so Celery broker queues, task states, and any unrelated Redis keys are never touched.
  * When Redis is unreachable in a local development environment, the module logs a warning once
    and degrades gracefully to an in-process dictionary (which also resets on restart) so user
    requests never fail with 500 errors.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import threading
from typing import Any, Dict, Optional
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger("sample.cache")

#: Prefix shared by every cache key so startup cleanup only ever touches sAMPle cache entries.
CACHE_KEY_PREFIX: str = "sample:cache:"

#: Default Redis DB index used for cache storage (Celery broker uses /0, result backend uses /1).
DEFAULT_CACHE_REDIS_DB: int = 2

_lock = threading.RLock()
_redis_client: Any = None
_redis_initialized: bool = False
_redis_override: Any = None
_warned_fallback: bool = False
_memory_fallback: Dict[str, str] = {}


def cache_enabled() -> bool:
    """Returns False only when ``SAMPLE_CACHE_DISABLE`` is explicitly enabled."""
    flag = os.environ.get("SAMPLE_CACHE_DISABLE", "").strip().lower()
    return flag not in ("1", "true", "yes", "on")


def cache_redis_url() -> str:
    """
    Resolves the Redis URL for the cache backend.

    Precedence:
      1. ``SAMPLE_CACHE_REDIS_URL`` environment variable.
      2. ``SAMPLE_BROKER_URL`` (when it points at ``redis://`` or ``rediss://``), rewritten to DB
         ``/2`` so cache entries live on the same Redis host without sharing DB ``/0`` or ``/1``
         with Celery.
      3. ``redis://localhost:6379/2``.
    """
    explicit = os.environ.get("SAMPLE_CACHE_REDIS_URL", "").strip()
    if explicit:
        return explicit

    broker = os.environ.get("SAMPLE_BROKER_URL", "").strip()
    if broker.startswith(("redis://", "rediss://")):
        parts = urlsplit(broker)
        return urlunsplit((parts.scheme, parts.netloc, f"/{DEFAULT_CACHE_REDIS_DB}", parts.query, ""))

    return f"redis://localhost:6379/{DEFAULT_CACHE_REDIS_DB}"


def _sanitize_url(url: str) -> str:
    """Strips embedded passwords from a Redis URL for safe logging/stats."""
    try:
        parts = urlsplit(url)
        if parts.password:
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            user = f"{parts.username}:***@" if parts.username else ":***@"
            return urlunsplit((parts.scheme, f"{user}{host}{port}", parts.path, parts.query, ""))
    except Exception:
        pass
    return url


def sha256_bytes(data: bytes) -> str:
    """Returns the lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Returns the lowercase hexadecimal SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_default(obj: Any) -> Any:
    """Converts common scientific Python types (numpy scalars, sets, tuples) for JSON encoding."""
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def sha256_json(payload: Any) -> str:
    """Returns the deterministic SHA-256 digest of a JSON-serializable structure."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_cache_key(namespace: str, checksum: str) -> str:
    """Builds the namespaced Redis key for a SHA-256 checksum."""
    ns = str(namespace).strip().replace(":", "_")
    return f"{CACHE_KEY_PREFIX}{ns}:{checksum}"


def set_redis_client(client: Any) -> None:
    """
    Injects a custom Redis client (e.g. a fake/mock Redis in unit tests) and clears local fallback
    state. Pass ``None`` to restore automatic Redis connection resolution.
    """
    global _redis_override, _redis_client, _redis_initialized, _warned_fallback
    with _lock:
        _redis_override = client
        _redis_client = None
        _redis_initialized = False
        _warned_fallback = False
        _memory_fallback.clear()


def reset_client_state() -> None:
    """Drops any cached Redis client reference and clears in-memory fallback (for tests)."""
    set_redis_client(None)


def get_redis_client() -> Any:
    """
    Returns a connected ``redis.Redis`` client, or ``None`` if caching is disabled or Redis is
    currently unreachable.
    """
    global _redis_client, _redis_initialized, _warned_fallback
    if not cache_enabled():
        return None

    with _lock:
        if _redis_override is not None:
            return _redis_override
        if _redis_initialized:
            return _redis_client

        _redis_initialized = True
        url = cache_redis_url()
        try:
            import redis  # type: ignore

            client = redis.Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
                retry_on_timeout=False,
            )
            client.ping()
            _redis_client = client
            logger.info("Connected to Redis cache at %s", _sanitize_url(url))
            return _redis_client
        except Exception as exc:
            _redis_client = None
            if not _warned_fallback:
                _warned_fallback = True
                logger.warning(
                    "Redis cache unavailable at %s (%s); falling back to process-local cache "
                    "until restart.",
                    _sanitize_url(url),
                    exc,
                )
            return None


def _encode_value(value: Any) -> str:
    """Serializes a cache value to JSON, preserving floats (including NaN -> null safety)."""
    def _clean_floats(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _clean_floats(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_floats(v) for v in obj]
        if isinstance(obj, tuple):
            return [_clean_floats(v) for v in obj]
        return obj

    return json.dumps(
        _clean_floats(value),
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def cache_get(namespace: str, checksum: str) -> Optional[Any]:
    """
    Fetches a cached value by ``(namespace, checksum)``.

    Returns ``None`` on a cache miss or when caching is disabled. Always returns a fresh
    deserialized object so caller mutations cannot corrupt cached data.
    """
    if not cache_enabled():
        return None
    key = make_cache_key(namespace, checksum)
    client = get_redis_client()
    raw: Optional[str] = None

    if client is not None:
        try:
            raw = client.get(key)
        except Exception as exc:
            logger.warning("Redis cache GET failed for %s: %s", key, exc)
            raw = None

    if raw is None:
        with _lock:
            raw = _memory_fallback.get(key)

    if raw is None:
        return None

    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Failed to deserialize cached value for %s: %s", key, exc)
        return None


def cache_set(namespace: str, checksum: str, value: Any) -> bool:
    """
    Stores ``value`` in Redis under ``sample:cache:{namespace}:{checksum}`` with **no TTL** so
    the entry persists until the application restarts.

    :returns: ``True`` when stored in Redis or the local fallback, ``False`` when disabled or
        unserializable.
    """
    if not cache_enabled():
        return False
    key = make_cache_key(namespace, checksum)
    try:
        encoded = _encode_value(value)
    except Exception as exc:
        logger.warning("Failed to serialize cache value for %s: %s", key, exc)
        return False

    client = get_redis_client()
    if client is not None:
        try:
            # Deliberately no `ex` / `px` TTL: cache must only be reset on app restart.
            client.set(key, encoded)
            return True
        except Exception as exc:
            logger.warning("Redis cache SET failed for %s (%s); storing in local fallback.", key, exc)

    with _lock:
        _memory_fallback[key] = encoded
    return True


def reset_cache_on_startup() -> int:
    """
    Clears all sAMPle cache entries (``sample:cache:*``) when the application starts/restarts.

    Uses ``SCAN`` + ``DELETE`` scoped strictly to :data:`CACHE_KEY_PREFIX` so Celery broker
    queues, task states, and unrelated Redis keys are never affected.

    :returns: Total number of cache keys removed across Redis and any in-memory fallback.
    """
    deleted = 0
    with _lock:
        deleted += len(_memory_fallback)
        _memory_fallback.clear()

    client = get_redis_client()
    if client is None:
        return deleted

    pattern = f"{CACHE_KEY_PREFIX}*"
    try:
        cursor: Any = 0
        while True:
            cursor, keys = client.scan(cursor=cursor, match=pattern, count=500)
            if keys:
                deleted += int(client.delete(*keys) or 0)
            if cursor == 0 or cursor == "0":
                break
        logger.info("Reset sAMPle Redis cache on app startup (removed %d key(s)).", deleted)
    except Exception as exc:
        logger.warning("Could not reset Redis cache keys on startup: %s", exc)
    return deleted


def cache_stats() -> Dict[str, Any]:
    """Returns diagnostic information about the active cache backend and key count."""
    if not cache_enabled():
        return {"enabled": False, "backend": "disabled", "keys": 0, "prefix": CACHE_KEY_PREFIX}

    client = get_redis_client()
    if client is not None:
        count = 0
        try:
            cursor: Any = 0
            while True:
                cursor, keys = client.scan(cursor=cursor, match=f"{CACHE_KEY_PREFIX}*", count=500)
                count += len(keys)
                if cursor == 0 or cursor == "0":
                    break
        except Exception:
            count = -1
        return {
            "enabled": True,
            "backend": "redis",
            "url": _sanitize_url(cache_redis_url()),
            "keys": count,
            "prefix": CACHE_KEY_PREFIX,
            "ttl": None,
        }

    with _lock:
        count = len(_memory_fallback)
    return {
        "enabled": True,
        "backend": "memory_fallback",
        "url": _sanitize_url(cache_redis_url()),
        "keys": count,
        "prefix": CACHE_KEY_PREFIX,
        "ttl": None,
    }


def clone_cached(value: Any) -> Any:
    """Returns a deep copy of a cached structure when callers may mutate it in place."""
    return copy.deepcopy(value)
