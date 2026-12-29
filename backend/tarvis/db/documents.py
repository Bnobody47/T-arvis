"""Documents and their chunks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from tarvis.core import config
from tarvis.db import jobs
from tarvis.db.pool import get_connection
from tarvis.nlp.amharic_nlp import normalize_ethiopic_orthography

# Document status, in the order a healthy upload passes through it:
#   queued -> processing -> indexing (keyword search works) -> ready
# "partial" means searchable by keyword only; "failed" means the file could not be read.

_SELECT = """
    SELECT d.id, d.filename, d.file_type, d.file_hash, d.file_size, d.page_count, d.chunk_count,
           d.workspace, d.owner_user_id, u.username AS owner_username, d.original_path,
           d.extraction_version, d.index_status, d.error_message, d.extraction_warnings, d.created_at
    FROM documents d LEFT JOIN users u ON u.id = d.owner_user_id
"""


class DuplicateDocumentError(Exception):
    """This workspace already holds a file with the same content."""


def create_queued_document(
    *,
    filename: str,
    file_type: str,
    file_hash: str,
    file_size: int,
    original_path: str,
    workspace: str,
    owner_user_id: Optional[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record an uploaded file and its processing job together, or neither."""
    try:
        with get_connection() as conn:
            doc_id = conn.execute(
                """
                INSERT INTO documents (filename, file_type, file_hash, file_size, page_count,
                                       workspace, owner_user_id, original_path, index_status)
                VALUES (%s, %s, %s, %s, 0, %s, %s, %s, 'queued') RETURNING id;
                """,
                (filename, file_type, file_hash, file_size, workspace, owner_user_id, original_path),
            ).fetchone()["id"]
            job = jobs.enqueue(conn, doc_id, workspace, "ingest")
            doc = conn.execute(f"{_SELECT} WHERE d.id = %s;", (doc_id,)).fetchone()
            return dict(doc), job
    except UniqueViolation as exc:
        raise DuplicateDocumentError("This document has already been uploaded.") from exc


def read_by_older_version() -> list[dict[str, Any]]:
    """Documents whose text was taken out by an earlier version of the reader."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, workspace, filename, original_path FROM documents
            WHERE extraction_version IS DISTINCT FROM
                  CASE WHEN file_type = 'pdf' THEN %s ELSE %s END
            ORDER BY id;
            """,
            (config.PDF_EXTRACTION_VERSION, config.DOCX_EXTRACTION_VERSION),
        ).fetchall()


def requeue_document(document_id: int, workspace: str) -> dict[str, Any]:
    """Process the stored original again. The current text stays searchable until it is replaced."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE documents SET index_status = 'queued', error_message = NULL WHERE id = %s;",
            (document_id,),
        )
        return jobs.enqueue(conn, document_id, workspace, "ingest")


def document_exists_by_hash(file_hash: str, workspace: str) -> bool:
    with get_connection() as conn:
        return (
            conn.execute(
                "SELECT 1 FROM documents WHERE file_hash = %s AND workspace = %s;", (file_hash, workspace)
            ).fetchone()
            is not None
        )


def get_document(document_id: int, workspace: Optional[str] = None) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            f"{_SELECT} WHERE d.id = %(id)s AND (%(ws)s::text IS NULL OR d.workspace = %(ws)s::text);",
            {"id": int(document_id), "ws": workspace},
        ).fetchone()
        return dict(row) if row else None


def list_documents(workspace: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            f"""{_SELECT} WHERE (%(ws)s::text IS NULL OR d.workspace = %(ws)s::text)
            ORDER BY d.created_at DESC, d.id DESC;""",
            {"ws": workspace},
        ).fetchall()
        return [dict(row) for row in rows]


def set_status(document_id: int, status: str, error_message: Optional[str] = None) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE documents SET index_status = %s, error_message = %s WHERE id = %s;",
            (status, error_message, document_id),
        )


def replace_document_chunks(
    document_id: int,
    page_count: int,
    chunks: Sequence[dict[str, Any]],
    *,
    extraction_version: str,
    extraction_warnings: Optional[list[str]] = None,
    queue_embedding: bool,
) -> bool:
    """Swap in newly extracted text in one transaction. False if the document was deleted."""
    with get_connection() as conn:
        doc = conn.execute(
            "SELECT workspace FROM documents WHERE id = %s FOR UPDATE;", (document_id,)
        ).fetchone()
        if doc is None:
            return False
        conn.execute("DELETE FROM chunks WHERE document_id = %s;", (document_id,))

        # Reserve the ids first so neighbours can be linked in the same insert.
        ids = [
            row["id"]
            for row in conn.execute(
                "SELECT nextval(pg_get_serial_sequence('chunks', 'id'))::integer AS id "
                "FROM generate_series(1, %s);",
                (len(chunks),),
            ).fetchall()
        ]
        rows = []
        for pos, chunk in enumerate(chunks):
            original = str(chunk.get("original_text") or chunk["content"])
            rows.append(
                (
                    ids[pos],
                    document_id,
                    int(chunk["page_number"]),
                    int(chunk["chunk_index"]),
                    original,
                    chunk.get("section_title"),
                    chunk.get("article_number"),
                    chunk.get("clause_number"),
                    chunk.get("language"),
                    chunk.get("content_type") or "prose",
                    original,
                    str(
                        chunk.get("normalized_text")
                        or normalize_ethiopic_orthography(original, fold_punctuation=True)
                    ),
                    ids[pos - 1] if pos > 0 else None,
                    ids[pos + 1] if pos + 1 < len(ids) else None,
                    chunk.get("extraction_version") or extraction_version,
                )
            )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (id, document_id, page_number, chunk_index, content, section_title,
                                    article_number, clause_number, language, content_type, original_text,
                                    normalized_text, previous_chunk_id, next_chunk_id, extraction_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                rows,
            )
        conn.execute(
            """
            UPDATE documents
            SET page_count = %s, chunk_count = %s, extraction_version = %s, extraction_warnings = %s,
                index_status = %s, error_message = NULL
            WHERE id = %s;
            """,
            (
                page_count,
                len(rows),
                extraction_version,
                Jsonb(extraction_warnings) if extraction_warnings else None,
                "indexing" if queue_embedding else "ready",
                document_id,
            ),
        )
        if queue_embedding:
            jobs.enqueue(conn, document_id, doc["workspace"], "embed", total_chunks=len(rows))
        return True


def delete_document(document_id: int, workspace: Optional[str] = None) -> bool:
    """Delete a document; its chunks, vectors and jobs go with it."""
    with get_connection() as conn:
        row = conn.execute(
            """
            DELETE FROM documents
            WHERE id = %(id)s AND (%(ws)s::text IS NULL OR workspace = %(ws)s::text) RETURNING id;
            """,
            {"id": int(document_id), "ws": workspace},
        ).fetchone()
        return row is not None
