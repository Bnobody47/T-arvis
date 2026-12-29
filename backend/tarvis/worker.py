"""Background worker. Run as many copies as needed: python -m tarvis.worker"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import signal
import socket
import tempfile
import threading
import time
import uuid

from tarvis.core import config
from tarvis.core.logging import setup_logging
from tarvis.db import jobs, users
from tarvis.db.pool import close_pool
from tarvis.ingestion.processing import run_job

log = logging.getLogger("tarvis.worker")
HEALTH_FILE = Path(tempfile.gettempdir()) / "tarvis-worker-alive"


def run_one(worker_id: str) -> bool:
    """Take and finish one job. False when the queue is empty."""
    job = jobs.claim(worker_id)
    if job is None:
        return False
    started = time.monotonic()
    finished, owned = threading.Event(), threading.Event()
    owned.set()

    def keep_lease() -> None:
        while not finished.wait(config.JOB_LEASE_SECONDS / 3):
            if time.monotonic() - started > config.JOB_TIMEOUT_SECONDS:
                # A stuck parser cannot be interrupted from Python. Exit; the container restarts
                # and the job is retried or, after the last attempt, marked as failed.
                log.error("job %s passed the time limit, stopping worker", job["id"])
                logging.shutdown()
                os._exit(1)
            try:
                if not jobs.renew_lease(job["id"], worker_id):
                    owned.clear()
                    return
                HEALTH_FILE.touch()
            except Exception:
                log.exception("could not renew the lease of job %s", job["id"])

    keeper = threading.Thread(target=keep_lease, daemon=True)
    keeper.start()
    try:
        run_job(job, worker_id, owned.is_set)
    finally:
        finished.set()
        keeper.join()
    log.info(
        "job finished",
        extra={
            "job_id": job["id"],
            "kind": job["kind"],
            "document_id": job["document_id"],
            "attempt": job["attempts"],
            "seconds": round(time.monotonic() - started, 2),
        },
    )
    return True


def main() -> None:
    setup_logging()
    worker_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    log.info("worker %s started", worker_id)
    next_cleanup = 0.0
    while not stopping.is_set():
        try:
            HEALTH_FILE.touch()
            if time.monotonic() >= next_cleanup:
                users.purge_expired()
                next_cleanup = time.monotonic() + 3600
            if run_one(worker_id):
                continue
        except Exception:
            log.exception("worker loop error, trying again shortly")
            stopping.wait(5)
        stopping.wait(config.WORKER_POLL_SECONDS)
    close_pool()
    log.info("worker %s stopped", worker_id)


if __name__ == "__main__":
    main()
