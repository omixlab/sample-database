"""
Live memory accounting for the sAMPle server and the processes it spawns.

Reads ``/proc`` directly rather than depending on ``psutil``: the figures needed here are two
integers per process, the deployment is Linux, and adding a C-extension dependency to the web
environment for that is not a trade worth making. On a platform without ``/proc`` the collector
reports ``available = False`` instead of raising, and the dashboard says so.

**PSS is preferred over RSS where the kernel exposes it.** A worker forked from the web process
shares most of its pages with the parent, so summing RSS across a process tree double-counts
that shared memory and can report far more than the machine actually has committed. ``PSS``
(proportional set size, from ``/proc/<pid>/smaps_rollup``) divides each shared page by the number
of processes mapping it, so a tree total is meaningful. ``smaps_rollup`` requires permission to
read the target process, so RSS remains the documented fallback and the response records which
measure produced the number.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("sample.system_stats")

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def available() -> bool:
    """:returns: Whether this host exposes the ``/proc`` interfaces this module reads."""
    return os.path.isdir("/proc") and os.path.isdir(f"/proc/{os.getpid()}")


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except (OSError, PermissionError):
        return None


def _pss_kb(pid: int) -> Optional[int]:
    text = _read(f"/proc/{pid}/smaps_rollup")
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("Pss:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return None


def _statm(pid: int) -> Optional[Dict[str, int]]:
    text = _read(f"/proc/{pid}/statm")
    if not text:
        return None
    fields = text.split()
    if len(fields) < 2:
        return None
    return {
        "vms_kb": int(fields[0]) * _PAGE_SIZE // 1024,
        "rss_kb": int(fields[1]) * _PAGE_SIZE // 1024,
    }


def _cmdline(pid: int) -> str:
    raw = _read(f"/proc/{pid}/cmdline") or ""
    parts = [p for p in raw.split("\x00") if p]
    return " ".join(parts)[:200]


def _proc_name(pid: int) -> str:
    text = _read(f"/proc/{pid}/status") or ""
    for line in text.splitlines():
        if line.startswith("Name:"):
            return line.split(":", 1)[1].strip()
    return f"pid {pid}"


def _children(pid: int) -> List[int]:
    """:returns: Direct children of ``pid``, from the task/children interface."""
    out: List[int] = []
    tasks_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(tasks_dir)
    except OSError:
        return out
    for tid in tids:
        text = _read(f"{tasks_dir}/{tid}/children")
        if text:
            out.extend(int(x) for x in text.split() if x.isdigit())
    return sorted(set(out))


def _descendants(root_pid: int, limit: int = 200) -> List[int]:
    """:returns: ``root_pid`` and every descendant, breadth-first, bounded by ``limit``."""
    seen = [root_pid]
    queue = [root_pid]
    while queue and len(seen) < limit:
        current = queue.pop(0)
        for child in _children(current):
            if child not in seen:
                seen.append(child)
                queue.append(child)
    return seen


def _meminfo() -> Dict[str, int]:
    text = _read("/proc/meminfo") or ""
    out: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":") and parts[1].isdigit():
            out[parts[0][:-1]] = int(parts[1])
    return out


def memory_snapshot(root_pid: Optional[int] = None) -> Dict[str, Any]:
    """
    :param root_pid: Tree root; the current process when omitted.
    :returns: Per-process and total memory for the server and its descendants, plus host totals.
    """
    if not available():
        return {"available": False, "reason": "This host does not expose /proc.", "processes": []}

    root = int(root_pid or os.getpid())
    processes: List[Dict[str, Any]] = []
    total_kb = 0
    measure = "pss"

    for pid in _descendants(root):
        statm = _statm(pid)
        if statm is None:
            continue  # exited between listing and reading
        pss = _pss_kb(pid)
        if pss is None:
            measure = "rss"
        used_kb = pss if pss is not None else statm["rss_kb"]
        total_kb += used_kb
        processes.append({
            "pid": pid,
            "name": _proc_name(pid),
            "cmdline": _cmdline(pid),
            "memory_mb": round(used_kb / 1024.0, 1),
            "rss_mb": round(statm["rss_kb"] / 1024.0, 1),
            "vms_mb": round(statm["vms_kb"] / 1024.0, 1),
            "is_root": pid == root,
        })

    processes.sort(key=lambda p: p["memory_mb"], reverse=True)
    mem = _meminfo()
    total_ram_kb = mem.get("MemTotal", 0)
    available_kb = mem.get("MemAvailable", 0)

    return {
        "available": True,
        # Which measure produced `memory_mb`: "pss" sums correctly across a forked tree,
        # "rss" double-counts shared pages and is only used where smaps_rollup was unreadable.
        "measure": measure,
        "root_pid": root,
        "process_count": len(processes),
        "total_mb": round(total_kb / 1024.0, 1),
        "host_total_mb": round(total_ram_kb / 1024.0, 1) if total_ram_kb else None,
        "host_available_mb": round(available_kb / 1024.0, 1) if available_kb else None,
        "percent_of_host": (
            round(100.0 * total_kb / total_ram_kb, 1) if total_ram_kb else None
        ),
        "processes": processes,
    }
