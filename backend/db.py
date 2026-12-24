"""PostgreSQL Full-Text Search (FTS) data access layer.

In default keyword mode (SEARCH_MODE="keyword"), this module uses only standard
PostgreSQL features (tsvector generated column + GIN index + plainto_tsquery /
ts_headline / ts_rank_cd) and does NOT require pgvector.

Optional pgvector schema creation is isolated in `init_ai_schema()` and runs
only when SEARCH_MODE="ai".
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import re
from typing import Any, Optional

import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

import config
from pdf_utils import extract_best_snippet


class DuplicateDocumentError(Exception):
    """Raised when inserting a PDF whose SHA-256 hash already exists."""


@contextmanager
def get_connection() -> Iterator[psycopg.Connection[dict[str, Any]]]:
    """Open a short-lived PostgreSQL connection returning rows as dicts."""
    conn = psycopg.connect(config.DATABASE_URL, row_factory=dict_row, connect_timeout=5)
    try:
        yield conn
    finally:
        conn.close()


def init_ai_schema(conn: psycopg.Connection[Any]) -> None:
    """Dormant pgvector schema hook used only when SEARCH_MODE == 'ai'.

    Kept separate from `chunks` so keyword mode never requires pgvector.
    """
    dim = int(config.EMBEDDING_DIM)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                embedding vector({dim}) NOT NULL,
                model_name TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )


def init_db() -> None:
    """Create the relational FTS schema and indexes idempotently."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        filename TEXT NOT NULL,
                        file_type TEXT NOT NULL DEFAULT 'pdf',
                        file_hash TEXT NOT NULL UNIQUE,
                        file_size INTEGER NOT NULL,
                        page_count INTEGER NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                # Safe idempotent migration for existing databases created before Word support.
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS file_type TEXT NOT NULL DEFAULT 'pdf';
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        id SERIAL PRIMARY KEY,
                        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        page_number INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        search_vector TSVECTOR GENERATED ALWAYS AS (
                            to_tsvector('english', content)
                        ) STORED
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
                    ON chunks USING GIN (search_vector);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON chunks (document_id);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_page_idx
                    ON chunks (document_id, page_number, chunk_index);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_documents_created_at
                    ON documents (created_at DESC);
                    """
                )
            if config.is_vector_search_enabled():
                init_ai_schema(conn)


def reset_database() -> None:
    """Drop and recreate all tables cleanly (useful when migrating from pgvector)."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS chunk_embeddings CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunks CASCADE;")
                cur.execute("DROP TABLE IF EXISTS documents CASCADE;")
    init_db()


def document_exists_by_hash(file_hash: str) -> bool:
    """Return True if a document with the given SHA-256 hex digest is stored."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM documents WHERE file_hash = %(file_hash)s LIMIT 1;",
                {"file_hash": file_hash},
            )
            return cur.fetchone() is not None


def list_documents() -> list[dict[str, Any]]:
    """Return uploaded documents ordered newest first with chunk counts."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.id,
                    d.filename,
                    d.file_type,
                    d.page_count,
                    d.file_size,
                    d.created_at,
                    COUNT(c.id)::integer AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC, d.id DESC;
                """
            )
            rows = cur.fetchall()
            return [dict(row) for row in rows]


def save_document_with_chunks(
    filename: str,
    file_hash: str,
    file_size: int,
    page_count: int,
    chunks: Sequence[dict[str, Any]],
    embeddings: Optional[Sequence[Sequence[float]]] = None,
    file_type: str = "pdf",
) -> dict[str, Any]:
    """Atomically insert a document and all of its chunks in one transaction."""
    try:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO documents (filename, file_type, file_hash, file_size, page_count)
                        VALUES (%(filename)s, %(file_type)s, %(file_hash)s, %(file_size)s, %(page_count)s)
                        RETURNING id, filename, file_type, file_hash, file_size, page_count, created_at;
                        """,
                        {
                            "filename": filename,
                            "file_type": file_type,
                            "file_hash": file_hash,
                            "file_size": file_size,
                            "page_count": page_count,
                        },
                    )
                    doc_row = cur.fetchone()
                    assert doc_row is not None
                    document_id = doc_row["id"]

                    chunk_ids: list[int] = []
                    if config.is_vector_search_enabled() and embeddings is not None:
                        if len(embeddings) != len(chunks):
                            raise ValueError("embeddings length must match chunks length.")
                        for chunk in chunks:
                            cur.execute(
                                """
                                INSERT INTO chunks (document_id, page_number, chunk_index, content)
                                VALUES (%(document_id)s, %(page_number)s, %(chunk_index)s, %(content)s)
                                RETURNING id;
                                """,
                                {
                                    "document_id": document_id,
                                    "page_number": int(chunk["page_number"]),
                                    "chunk_index": int(chunk["chunk_index"]),
                                    "content": str(chunk["content"]),
                                },
                            )
                            inserted = cur.fetchone()
                            assert inserted is not None
                            chunk_ids.append(inserted["id"])

                        embedding_rows = [
                            {
                                "chunk_id": chunk_id,
                                "embedding": list(vec),
                                "model_name": config.EMBEDDING_MODEL,
                            }
                            for chunk_id, vec in zip(chunk_ids, embeddings)
                        ]
                        cur.executemany(
                            """
                            INSERT INTO chunk_embeddings (chunk_id, embedding, model_name)
                            VALUES (%(chunk_id)s, %(embedding)s, %(model_name)s);
                            """,
                            embedding_rows,
                        )
                    elif chunks:
                        chunk_rows = [
                            {
                                "document_id": document_id,
                                "page_number": int(chunk["page_number"]),
                                "chunk_index": int(chunk["chunk_index"]),
                                "content": str(chunk["content"]),
                            }
                            for chunk in chunks
                        ]
                        cur.executemany(
                            """
                            INSERT INTO chunks (document_id, page_number, chunk_index, content)
                            VALUES (%(document_id)s, %(page_number)s, %(chunk_index)s, %(content)s);
                            """,
                            chunk_rows,
                        )

                    result = dict(doc_row)
                    result["chunk_count"] = len(chunks)
                    return result
    except UniqueViolation as exc:
        raise DuplicateDocumentError("This PDF has already been uploaded.") from exc


def delete_document(document_id: int) -> bool:
    """Delete a document (cascading its chunks). Returns True if a row was removed."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE id = %(document_id)s RETURNING id;",
                    {"document_id": document_id},
                )
                return cur.fetchone() is not None


def search_chunks_keyword(
    query: str,
    limit: int = config.SEARCH_TOP_K,
    document_id: Optional[int] = None,
    *,
    filter_weak_matches: bool = False,
) -> list[dict[str, Any]]:
    """Run OR-based, stemmed PostgreSQL FTS ranked by matched term coverage + proximity.

    When `filter_weak_matches=True` (used in multi-doc AI/RAG mode), weak 1-term
    accidental overlaps from unrelated documents are dropped whenever stronger
    multi-term matches exist so answers stay strictly grounded in the right doc.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query or limit <= 0:
        return []

    sql = """
        WITH parsed_query AS (
            SELECT
                plainto_tsquery('english', %(query)s::text) AS tsq_and,
                NULLIF(
                    replace(plainto_tsquery('english', %(query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq
        )
        SELECT
            c.id,
            c.document_id,
            d.filename,
            d.file_type,
            c.page_number,
            c.chunk_index,
            c.content,
            ts_headline(
                'english',
                c.content,
                pq.tsq,
                'StartSel=[[HL]], StopSel=[[/HL]], HighlightAll=true'
            ) AS highlighted_content,
            ts_rank_cd(c.search_vector, pq.tsq, 1) AS score,
            (
                SELECT COUNT(*)::integer
                FROM unnest(string_to_array(pq.tsq_and::text, ' & ')) AS tok
                WHERE tok <> '' AND c.search_vector @@ tok::tsquery
            ) AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE pq.tsq IS NOT NULL
          AND c.search_vector @@ pq.tsq
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                {
                    "query": cleaned_query,
                    "document_id": document_id,
                    "limit": int(limit),
                },
            )
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = row["highlighted_content"]
        snippet, is_truncated = extract_best_snippet(
            highlighted,
            query=cleaned_query,
        )
        results.append(
            {
                "chunk_id": int(row["id"]),
                "document_id": int(row["document_id"]),
                "filename": row["filename"],
                "file_type": row["file_type"],
                "page_number": int(row["page_number"]),
                "chunk_index": int(row["chunk_index"]),
                "content": row["content"],
                "highlighted_content": highlighted,
                "snippet": snippet,
                "is_truncated": is_truncated,
                "matched_terms": int(row["matched_terms"]),
                "score": float(row["score"]),
            }
        )

    if filter_weak_matches and len(results) > 1:
        best_hits = results[0]["matched_terms"]
        best_score = results[0]["score"]
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            top_doc_id = results[0]["document_id"]
            filtered = [
                item
                for item in results
                if item["matched_terms"] >= min_hits
                and (
                    item["document_id"] == top_doc_id
                    or item["matched_terms"] == best_hits
                    or item["score"] >= best_score * 0.35
                )
            ]
            if filtered:
                results = filtered

    return results


_EMAIL_QUERY_RE = re.compile(r"\b(?:e-?mail|emial|mail|gmail)\b", re.IGNORECASE)
_PHONE_QUERY_RE = re.compile(
    r"\b(?:phone|phoen|fone|number|numbers|num|tel|telephone|mobile|cell|call|whatsapp|contact)\b",
    re.IGNORECASE,
)
_LINK_QUERY_RE = re.compile(
    r"\b(?:website|url|link|github|linkedin|portfolio)\b",
    re.IGNORECASE,
)

_EMAIL_CONTENT_REGEX = r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
_PHONE_CONTENT_REGEX = r"\+?[0-9][0-9\s().-]{6,}[0-9]"
_LINK_CONTENT_REGEX = r"(https?://|www\.|linkedin|github|portfolio)"


def _format_fallback_row(row: dict[str, Any], max_chars: int = 380) -> dict[str, Any]:
    content = str(row["content"])
    is_truncated = len(content) > max_chars
    snippet = content[:max_chars].rsplit(" ", 1)[0].strip() + " …" if is_truncated else content
    return {
        "chunk_id": int(row["id"]),
        "document_id": int(row["document_id"]),
        "filename": row["filename"],
        "file_type": row.get("file_type", "pdf"),
        "page_number": int(row["page_number"]),
        "chunk_index": int(row["chunk_index"]),
        "content": content,
        "highlighted_content": content,
        "snippet": snippet,
        "is_truncated": is_truncated,
        "matched_terms": 0,
        "score": 0.0,
    }


def get_ai_fallback_chunks(
    query: str,
    limit: int = config.AI_MAX_CONTEXT_PASSAGES,
    document_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Retrieve pattern-matched or opening chunks when FTS finds 0 literal hits.

    Used only in AI mode so questions like "what is the name or phone number"
    or "what is the email" still find CVs, invoices, and headers that contain
    the value (e.g., "+251 940819290") without the literal label word ("phone").
    """
    if limit <= 0:
        return []

    patterns: list[str] = []
    if _EMAIL_QUERY_RE.search(query):
        patterns.append(_EMAIL_CONTENT_REGEX)
    if _PHONE_QUERY_RE.search(query):
        patterns.append(_PHONE_CONTENT_REGEX)
    if _LINK_QUERY_RE.search(query):
        patterns.append(_LINK_CONTENT_REGEX)

    rows: list[dict[str, Any]] = []
    with get_connection() as conn:
        with conn.cursor() as cur:
            if patterns:
                combined_pattern = "|".join(f"(?:{p})" for p in patterns)
                cur.execute(
                    """
                    SELECT
                        c.id,
                        c.document_id,
                        d.filename,
                        d.file_type,
                        c.page_number,
                        c.chunk_index,
                        c.content
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.content ~* %(pattern)s::text
                      AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "pattern": combined_pattern,
                        "document_id": document_id,
                        "limit": int(limit),
                    },
                )
                rows = cur.fetchall()

            if not rows:
                cur.execute(
                    """
                    SELECT
                        c.id,
                        c.document_id,
                        d.filename,
                        d.file_type,
                        c.page_number,
                        c.chunk_index,
                        c.content
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "document_id": document_id,
                        "limit": int(limit),
                    },
                )
                rows = cur.fetchall()

    return [_format_fallback_row(row) for row in rows]
