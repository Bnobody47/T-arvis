"""Durable job queue in PostgreSQL.

A worker holds a job through a lease that it keeps renewing. If the worker dies, the lease runs
out and another worker takes the job, so nothing is lost on a crash or restart.
"""

from __future__ import annotations

from typing import Any, Optional

import psycopg

from tarvis.core import config
from tarvis.db.pool import get_connection


def enqueue(
    conn: psycopg.Connection[Any], document_id: int, workspace: str, kind: str, total_chunks: int = 0
) -> dict[str, Any]:
    """Add a job inside the caller's transaction. An identical waiting job is reused."""
    return dict(
        conn.execute(
            """
            INSERT INTO indexing_jobs (document_id, workspace, kind, total_chunks)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (document_id, kind) WHERE status = 'pending'
            DO UPDATE SET run_after = NOW(), attempts = 0, total_chunks = EXCLUDED.total_chunks,
                          updated_at = NOW()
            RETURNING *;
            """,
            (document_id, workspace, kind, total_chunks),
        ).fetchone()
    )


def claim(worker_id: str) -> Optional[dict[str, Any]]:
    """Take the next job, including one whose worker disappeared."""
    with get_connection() as conn:
        # A job that keeps killing its worker must not be retried forever.
        dead = conn.execute(
            """
            UPDATE indexing_jobs
            SET status = 'failed', locked_by = NULL, lease_expires_at = NULL, updated_at = NOW(),
                error_message = 'Processing stopped unexpectedly too many times.'
            WHERE status = 'running' AND lease_expires_at < NOW() AND attempts >= %s
            RETURNING document_id, error_message;
            """,
            (config.JOB_MAX_ATTEMPTS,),
        ).fetchall()
        for row in dead:
            _mark_document_failed(conn, row["document_id"], row["error_message"])

        job = conn.execute(
            """
            UPDATE indexing_jobs SET status = 'running', attempts = attempts + 1, locked_by = %(me)s,
                   lease_expires_at = NOW() + make_interval(secs => %(lease)s), updated_at = NOW()
            WHERE id = (
                SELECT j.id FROM indexing_jobs j
                WHERE ((j.status = 'pending' AND j.run_after <= NOW())
                       OR (j.status = 'running' AND j.lease_expires_at < NOW()))
                  AND NOT EXISTS (
                      SELECT 1 FROM indexing_jobs r
                      WHERE r.document_id = j.document_id AND r.id <> j.id
                        AND r.status = 'running' AND r.lease_expires_at >= NOW())
                ORDER BY j.run_after, j.id
                FOR UPDATE SKIP LOCKED LIMIT 1
            )
            RETURNING *;
            """,
            {"me": worker_id, "lease": config.JOB_LEASE_SECONDS},
        ).fetchone()
        return dict(job) if job else None


def renew_lease(job_id: int, worker_id: str) -> bool:
    """False means another worker owns the job now."""
    with get_connection() as conn:
        return (
            conn.execute(
                """
                UPDATE indexing_jobs SET lease_expires_at = NOW() + make_interval(secs => %s)
                WHERE id = %s AND locked_by = %s AND status = 'running' RETURNING id;
                """,
                (config.JOB_LEASE_SECONDS, job_id, worker_id),
            ).fetchone()
            is not None
        )


def set_progress(job_id: int, worker_id: str, embedded_chunks: int, total_chunks: int) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE indexing_jobs SET embedded_chunks = %s, total_chunks = %s, updated_at = NOW()
            WHERE id = %s AND locked_by = %s;
            """,
            (embedded_chunks, total_chunks, job_id, worker_id),
        )


def complete(job_id: int, worker_id: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE indexing_jobs SET status = 'completed', error_message = NULL, locked_by = NULL,
                   lease_expires_at = NULL, updated_at = NOW()
            WHERE id = %s AND locked_by = %s;
            """,
            (job_id, worker_id),
        )


def fail(job: dict[str, Any], worker_id: str, error: str, *, retry: bool) -> bool:
    """Record a failure. Returns True when the job will run again later."""
    will_retry = retry and int(job["attempts"]) < config.JOB_MAX_ATTEMPTS
    delay = min(900, 15 * 2 ** (int(job["attempts"]) - 1))
    with get_connection() as conn:
        if will_retry:
            # A newer identical job may already be waiting; it then replaces this one.
            will_retry = (
                conn.execute(
                    """
                    UPDATE indexing_jobs j SET status = 'pending', locked_by = NULL, lease_expires_at = NULL,
                           run_after = NOW() + make_interval(secs => %s), error_message = %s, updated_at = NOW()
                    WHERE id = %s AND locked_by = %s AND NOT EXISTS (
                        SELECT 1 FROM indexing_jobs p WHERE p.document_id = j.document_id
                          AND p.kind = j.kind AND p.status = 'pending')
                    RETURNING id;
                    """,
                    (delay, error[:400], job["id"], worker_id),
                ).fetchone()
                is not None
            )
            if will_retry:
                return True
        failed = conn.execute(
            """
            UPDATE indexing_jobs SET status = 'failed', locked_by = NULL, lease_expires_at = NULL,
                   error_message = %s, updated_at = NOW()
            WHERE id = %s AND locked_by = %s RETURNING id;
            """,
            (error[:400], job["id"], worker_id),
        ).fetchone()
        if failed:
            _mark_document_failed(conn, job["document_id"], error[:400])
    return False


def _mark_document_failed(conn: psycopg.Connection[Any], document_id: int, error: str) -> None:
    """With text extracted a document still works for keyword search, so it is only 'partial'."""
    conn.execute(
        """
        UPDATE documents SET error_message = %s,
               index_status = CASE WHEN chunk_count > 0 THEN 'partial' ELSE 'failed' END
        WHERE id = %s AND NOT EXISTS (
            SELECT 1 FROM indexing_jobs WHERE document_id = %s AND status = 'pending');
        """,
        (error, document_id, document_id),
    )


_SELECT = """
    SELECT j.id, j.document_id, d.filename, j.workspace, j.kind, j.status, j.total_chunks,
           j.embedded_chunks, j.attempts, j.error_message, j.created_at, j.updated_at
    FROM indexing_jobs j JOIN documents d ON d.id = j.document_id
    WHERE (%(ws)s::text IS NULL OR j.workspace = %(ws)s::text)
"""


def get_job(job_id: int, workspace: Optional[str] = None) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(f"{_SELECT} AND j.id = %(id)s;", {"id": job_id, "ws": workspace}).fetchone()
        return dict(row) if row else None


def list_jobs(limit: int = 50, workspace: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            f"{_SELECT} ORDER BY j.id DESC LIMIT %(limit)s;", {"limit": limit, "ws": workspace}
        ).fetchall()
        return [dict(row) for row in rows]


def queue_embedding(document_id: int, workspace: str, total_chunks: int) -> dict[str, Any]:
    with get_connection() as conn:
        conn.execute(
            "UPDATE documents SET index_status = 'indexing', error_message = NULL WHERE id = %s;",
            (document_id,),
        )
        return enqueue(conn, document_id, workspace, "embed", total_chunks)
