"""
Committing a review pass: write the corrections into the database, then rebuild what ships.

A curator's edits live in ``curation_events`` and change nothing a consumer can see until they
are applied to ``peptides``/``activities`` and the release artifacts are rebuilt from the result.
That rebuild takes minutes and must not be fired twice at once, so it runs as a single background
job whose progress the interface can watch.

The job is held in memory, in the one process that serves the curation app. That is deliberate:
this interface runs on loopback for the length of a review pass, not as a service, and a job that
survived a restart would be a job nobody is watching. A restart mid-commit leaves the database
consistent regardless, because each stage is a separate process that either completes or does not.
"""
import logging
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("sample.curation_commit")

#: Job states the interface renders.
IDLE, RUNNING, DONE, FAILED = "idle", "running", "done", "failed"


class CommitJob:
    """
    One commit, with the log it has produced so far.

    Thread-safe: the worker appends lines under the lock while request threads read slices of
    them. Readers take a snapshot rather than the live list, so a line appended mid-read cannot
    produce a short or duplicated page of output.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: List[str] = []
        self.state: str = IDLE
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.error: str = ""
        self.summary: Dict[str, Any] = {}

    def log(self, line: str) -> None:
        """Appends one line, stamped with how long the job has been running."""
        with self._lock:
            elapsed = (time.time() - self.started_at) if self.started_at else 0.0
            self._lines.append(f"[{elapsed:6.1f}s] {line.rstrip()}")

    def snapshot(self, offset: int = 0) -> Dict[str, Any]:
        """
        :param offset: How many lines the caller already has.
        :returns: State plus the lines after `offset`, so polling transfers only what is new.
        """
        with self._lock:
            lines = self._lines[offset:]
            total = len(self._lines)
        return {
            "state": self.state, "lines": lines, "next_offset": total,
            "error": self.error, "summary": self.summary,
            "elapsed": round((self.finished_at or time.time()) - self.started_at, 1)
                       if self.started_at else 0.0,
        }


#: The single job slot. A second commit while one runs is refused rather than queued: two
#: rebuilds writing the same release directory would interleave their output.
_job = CommitJob()
_job_lock = threading.Lock()


def current_job() -> CommitJob:
    """:returns: The job slot, running or finished."""
    return _job


def _run(job: CommitJob, command: List[str], label: str, cwd: str) -> int:
    """
    Runs one stage, streaming its output into the job log as it arrives.

    :param job: Job to log into.
    :param command: Argument vector.
    :param label: Stage name for the log.
    :param cwd: Working directory.
    :returns: The exit code.
    """
    job.log(f"--- {label} ---")
    try:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as error:
        job.log(f"could not start: {error}")
        return 127
    assert process.stdout is not None
    for line in process.stdout:
        job.log(line)
    process.wait()
    job.log(f"--- {label} finished with exit code {process.returncode} ---")
    return int(process.returncode)


def _worker(job: CommitJob, db_path: str, project_root: str, python: str,
            skip_rebuild: bool) -> None:
    """The body of a commit, run on its own thread."""
    from sample import curation_review as curation

    try:
        job.log("Applying curated values to peptides and activities.")
        # Opened here rather than passed in: a SQLite connection belongs to the thread that
        # created it, and this runs on the worker thread.
        conn = curation.connect(db_path)
        try:
            applied = curation.apply_to_database(conn)
            published = curation.publish_reviews(conn)
        finally:
            conn.close()
        job.summary["published_reviews"] = published
        job.log(f"{published} review attributions published into the release database, so the "
                f"public pages and the archive carry who checked what.")
        job.summary["applied"] = applied
        job.log(f"{applied['applied']} of {applied['considered']} curated values written "
                f"({applied['skipped_missing']} refer to records not in this release).")

        if skip_rebuild:
            job.log("Rebuild skipped at the caller's request; the database is updated.")
        else:
            code = _run(job, [python, os.path.join("sample", "serialize_archive.py")],
                        "Re-serializing the per-record archive", project_root)
            if code != 0:
                raise RuntimeError(f"Serialization failed with exit code {code}.")
            code = _run(job, [os.path.join(os.path.dirname(python), "sample-cli"),
                              "generate-zenodo-dump"],
                        "Rebuilding the Zenodo dump", project_root)
            if code != 0:
                raise RuntimeError(f"Zenodo dump failed with exit code {code}.")

        job.state = DONE
        job.log("Commit complete.")
    except Exception as error:
        job.state = FAILED
        job.error = str(error)
        job.log(f"FAILED: {error}")
        logger.exception("Curation commit failed.")
    finally:
        job.finished_at = time.time()


def start(db_path: str, project_root: str = ".", python: Optional[str] = None,
          skip_rebuild: bool = False) -> CommitJob:
    """
    Starts a commit, unless one is already running.

    :param db_path: Release database the corrections are written into.
    :param project_root: Directory the rebuild commands run from.
    :param python: Interpreter to run the serialization with; this one when omitted.
    :param skip_rebuild: Apply the corrections but do not rebuild the artifacts. Used by the
        tests, and by anyone who wants the database updated without a ten-minute rebuild.
    :returns: The job, already running.
    :raises RuntimeError: When a commit is already in flight.
    """
    import sys

    global _job
    with _job_lock:
        if _job.state == RUNNING:
            raise RuntimeError("A commit is already running.")
        _job = CommitJob()
        _job.state = RUNNING
        _job.started_at = time.time()
        job = _job

    thread = threading.Thread(
        target=_worker,
        args=(job, db_path, os.path.abspath(project_root), python or sys.executable,
              skip_rebuild),
        daemon=True, name="curation-commit")
    thread.start()
    return job
