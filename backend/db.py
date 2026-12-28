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
import hashlib
import hmac
import os
import re
import secrets
import threading
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

import config
from amharic_nlp import normalize_ethiopic_orthography
from pdf_utils import (
    contains_ethiopic,
    ethiopic_morphology_regex,
    extract_best_snippet,
    replace_ethiopic_punctuation,
)

# Common Amharic function/question words skipped during keyword matching.
_AMHARIC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "ነው",
        "ናት",
        "ናቸው",
        "ነበር",
        "ነበሩ",
        "እና",
        "ወይም",
        "ግን",
        "ነገር",
        "ላይ",
        "ውስጥ",
        "ጋር",
        "ወደ",
        "ስለ",
        "ከ",
        "በ",
        "ለ",
        "የ",
        "ምን",
        "ምንድን",
        "ማን",
        "የት",
        "መቼ",
        "እንዴት",
        "ስንት",
        "ይህ",
        "ያ",
        "እነዚህ",
        "እነዚያ",
        "የሆነ",
        "ሆኖ",
        "እባክህ",
        "እባክዎ",
        "ንገረኝ",
        "አሳየኝ",
        "ስጠኝ",
        "እሱ",
        "እሷ",
        "እነሱ",
        "የእሱ",
        "የእሷ",
        "የእነሱ",
        "በዚህ",
        "ከዚህ",
        "ስለዚህ",
    }
)


def _split_bilingual_query(query: str) -> tuple[list[str], str]:
    """Split a mixed Amharic+English query into (amharic_terms, english_subquery)."""
    cleaned = replace_ethiopic_punctuation(query, " ")
    amharic_terms: list[str] = []
    seen_am: set[str] = set()
    latin_parts: list[str] = []

    for raw_tok in re.split(r"[\s.,;:!?()\[\]{}\"'/\\|]+", cleaned):
        tok = raw_tok.strip()
        if not tok:
            continue
        if contains_ethiopic(tok):
            if tok in _AMHARIC_STOP_WORDS or len(tok) < 2:
                continue
            if tok not in seen_am:
                seen_am.add(tok)
                amharic_terms.append(tok)
        else:
            latin_parts.append(tok)

    return amharic_terms, " ".join(latin_parts).strip()


def _highlight_ethiopic_terms(text: str, terms: Sequence[str]) -> str:
    """Wrap matched Amharic tokens (and containing words) in [[HL]]...[[/HL]]."""
    if not text or not terms:
        return text

    result = text
    # Sort longer terms first so shorter substrings don't fracture longer markers.
    for term in sorted({t for t in terms if t}, key=len, reverse=True):
        morph_rx = ethiopic_morphology_regex(term)
        # Match full Ethiopic word containing the term (incl. final-fidel inflections like ፈቃድ->ፈቃዱ).
        pattern = re.compile(
            rf"(?<!\[\[HL\]\])([\u1200-\u137F]*{morph_rx}[\u1200-\u137F]*)(?!\[\[/HL\]\])"
        )
        # Only wrap spans that aren't already inside [[HL]]...[[/HL]].
        parts = re.split(r"(\[\[HL\]\].*?\[\[/HL\]\])", result, flags=re.DOTALL)
        for idx in range(0, len(parts), 2):
            parts[idx] = pattern.sub(r"[[HL]]\1[[/HL]]", parts[idx])
        result = "".join(parts)
    return result

# Thread-safe in-memory cache of L2-normalized float32 embeddings (Option A hybrid search).
_VECTOR_CACHE_LOCK = threading.Lock()
_VECTOR_CACHE: dict[str, Any] = {
    "model_name": None,
    "chunk_ids": None,
    "doc_ids": None,
    "matrix": None,
}


def invalidate_vector_cache() -> None:
    """Clear the cached embedding matrix after uploads, deletes, or backfills."""
    with _VECTOR_CACHE_LOCK:
        _VECTOR_CACHE["model_name"] = None
        _VECTOR_CACHE["chunk_ids"] = None
        _VECTOR_CACHE["doc_ids"] = None
        _VECTOR_CACHE["matrix"] = None


def _normalize_vector(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def encode_vector(vec: Sequence[float]) -> bytes:
    """Pack an L2-normalized float32 vector into compact bytes for PostgreSQL BYTEA."""
    return _normalize_vector(vec).tobytes()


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
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS workspace TEXT NOT NULL DEFAULT 'default';
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS owner_user_id INTEGER NULL;
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS original_path TEXT NULL;
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS extraction_version TEXT NULL;
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS index_status TEXT NOT NULL DEFAULT 'ready';
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD COLUMN IF NOT EXISTS extraction_warnings JSONB NULL;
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
                        ) STORED,
                        search_vector_simple TSVECTOR GENERATED ALWAYS AS (
                            to_tsvector(
                                'simple',
                                replace(
                                    replace(
                                        replace(
                                            replace(
                                                replace(
                                                    replace(
                                                        replace(
                                                            replace(content, '።', ' '),
                                                            '፣', ' '
                                                        ),
                                                        '፤', ' '
                                                    ),
                                                    '፥', ' '
                                                ),
                                                '፦', ' '
                                            ),
                                            '፧', ' '
                                        ),
                                        '፨', ' '
                                    ),
                                    '፡', ' '
                                )
                            )
                        ) STORED
                    );
                    """
                )
                # Idempotent migration for existing databases created before Amharic support.
                cur.execute(
                    """
                    ALTER TABLE chunks
                    ADD COLUMN IF NOT EXISTS search_vector_simple TSVECTOR GENERATED ALWAYS AS (
                        to_tsvector(
                            'simple',
                            replace(
                                replace(
                                    replace(
                                        replace(
                                            replace(
                                                replace(
                                                    replace(
                                                        replace(content, '።', ' '),
                                                        '፣', ' '
                                                    ),
                                                    '፤', ' '
                                                ),
                                                '፥', ' '
                                            ),
                                            '፦', ' '
                                        ),
                                        '፧', ' '
                                    ),
                                    '፨', ' '
                                ),
                                '፡', ' '
                            )
                        )
                    ) STORED;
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
                    CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_simple
                    ON chunks USING GIN (search_vector_simple);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                    ON chunks (document_id);
                    """
                )
                # Additive RAG metadata migrations (safe on existing databases; zero data loss).
                for _col_sql in (
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_title TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS article_number TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS clause_number TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS language TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_type TEXT NOT NULL DEFAULT 'prose';",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS original_text TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS normalized_text TEXT NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS previous_chunk_id INTEGER NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS next_chunk_id INTEGER NULL;",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS extraction_version TEXT NULL;",
                ):
                    cur.execute(_col_sql)
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_clause
                    ON chunks (document_id, clause_number);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc_article
                    ON chunks (document_id, article_number);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_norm_fts
                    ON chunks USING GIN (to_tsvector('simple', COALESCE(normalized_text, '')));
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
                # Extension-free BYTEA float32 embedding store (Option A hybrid search).
                # Requires zero pgvector extension and cascades cleanly with chunks.
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunk_embeddings_local (
                        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                        model_name TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector BYTEA NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_local_model
                    ON chunk_embeddings_local (model_name);
                    """
                )
                # Persistent chat threads and messages (Batch 1 saved chats).
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id SERIAL PRIMARY KEY,
                        title TEXT NOT NULL,
                        document_id INTEGER NULL REFERENCES documents(id) ON DELETE SET NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        mode TEXT NULL,
                        sources JSONB NULL,
                        ai_error TEXT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                    ON messages (conversation_id, id);
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE conversations
                    ADD COLUMN IF NOT EXISTS workspace TEXT NOT NULL DEFAULT 'default';
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE conversations
                    ADD COLUMN IF NOT EXISTS owner_user_id INTEGER NULL;
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        username TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('admin', 'member')),
                        workspace TEXT NOT NULL DEFAULT 'default',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        token_hash TEXT PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        expires_at TIMESTAMPTZ NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS indexing_jobs (
                        id SERIAL PRIMARY KEY,
                        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        workspace TEXT NOT NULL DEFAULT 'default',
                        status TEXT NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'running', 'completed', 'partial', 'failed')),
                        total_chunks INTEGER NOT NULL DEFAULT 0,
                        embedded_chunks INTEGER NOT NULL DEFAULT 0,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        error_message TEXT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_indexing_jobs_doc
                    ON indexing_jobs (document_id, id DESC);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_documents_workspace
                    ON documents (workspace, created_at DESC);
                    """
                )
            if config.is_vector_search_enabled():
                init_ai_schema(conn)


def _database_name_from_url(url: str) -> str:
    parsed = urlparse(url or "")
    return parsed.path.lstrip("/").strip()


def reset_database(*, force: bool = False) -> None:
    """Drop and recreate all tables cleanly (guarded against accidental non-test wipes)."""
    db_name = _database_name_from_url(config.DATABASE_URL)
    allow_env = os.getenv("ALLOW_DB_RESET", "").strip() == "1"
    is_test_db = "test" in db_name.lower()
    if not (force or allow_env or is_test_db):
        raise RuntimeError(
            f"Refusing to reset non-test database {db_name!r}. "
            "Use a database name containing 'test', set ALLOW_DB_RESET=1, "
            "or pass force=True explicitly."
        )
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS indexing_jobs CASCADE;")
                cur.execute("DROP TABLE IF EXISTS sessions CASCADE;")
                cur.execute("DROP TABLE IF EXISTS users CASCADE;")
                cur.execute("DROP TABLE IF EXISTS messages CASCADE;")
                cur.execute("DROP TABLE IF EXISTS conversations CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunk_embeddings_local CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunk_embeddings CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunks CASCADE;")
                cur.execute("DROP TABLE IF EXISTS documents CASCADE;")
    invalidate_vector_cache()
    init_db()


def document_exists_by_hash(file_hash: str, workspace: Optional[str] = None) -> bool:
    """Return True if a document with the given SHA-256 hex digest is stored."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT 1 FROM documents
                WHERE file_hash = %(file_hash)s
                  AND (%(workspace)s::text IS NULL OR workspace = %(workspace)s::text)
                LIMIT 1;
                """,
                {"file_hash": file_hash, "workspace": workspace},
            )
            return cur.fetchone() is not None


def get_document(document_id: int, workspace: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Return a single document record (scoped by workspace if supplied)."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    d.id,
                    d.filename,
                    d.file_type,
                    d.file_hash,
                    d.file_size,
                    d.page_count,
                    d.workspace,
                    d.owner_user_id,
                    d.original_path,
                    d.extraction_version,
                    d.index_status,
                    d.extraction_warnings,
                    d.created_at,
                    COUNT(c.id)::integer AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.id = %(document_id)s::integer
                  AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                GROUP BY d.id;
                """,
                {"document_id": int(document_id), "workspace": workspace},
            )
            row = cur.fetchone()
            return dict(row) if row else None


def list_documents(workspace: Optional[str] = None) -> list[dict[str, Any]]:
    """Return uploaded documents ordered newest first with chunk counts & status."""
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
                    d.workspace,
                    d.extraction_version,
                    d.index_status,
                    d.extraction_warnings,
                    d.created_at,
                    COUNT(c.id)::integer AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                GROUP BY d.id
                ORDER BY d.created_at DESC, d.id DESC;
                """,
                {"workspace": workspace},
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
    embedding_model: Optional[str] = None,
    workspace: str = "default",
    owner_user_id: Optional[int] = None,
    original_path: Optional[str] = None,
    extraction_version: Optional[str] = None,
    index_status: str = "ready",
    extraction_warnings: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Atomically insert a document, its chunks, and optional local/pgvector embeddings."""
    from psycopg.types.json import Jsonb

    try:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO documents (
                            filename, file_type, file_hash, file_size, page_count,
                            workspace, owner_user_id, original_path, extraction_version,
                            index_status, extraction_warnings
                        )
                        VALUES (
                            %(filename)s, %(file_type)s, %(file_hash)s, %(file_size)s, %(page_count)s,
                            %(workspace)s, %(owner_user_id)s, %(original_path)s, %(extraction_version)s,
                            %(index_status)s, %(extraction_warnings)s
                        )
                        RETURNING
                            id, filename, file_type, file_hash, file_size, page_count,
                            workspace, owner_user_id, original_path, extraction_version,
                            index_status, extraction_warnings, created_at;
                        """,
                        {
                            "filename": filename,
                            "file_type": file_type,
                            "file_hash": file_hash,
                            "file_size": file_size,
                            "page_count": page_count,
                            "workspace": workspace or config.DEFAULT_WORKSPACE,
                            "owner_user_id": owner_user_id,
                            "original_path": original_path,
                            "extraction_version": extraction_version,
                            "index_status": index_status,
                            "extraction_warnings": (
                                Jsonb(extraction_warnings) if extraction_warnings else None
                            ),
                        },
                    )
                    doc_row = cur.fetchone()
                    assert doc_row is not None
                    document_id = doc_row["id"]

                    if embeddings is not None and len(embeddings) != len(chunks):
                        raise ValueError("embeddings length must match chunks length.")

                    chunk_ids: list[int] = []
                    for chunk in chunks:
                        orig_text = str(chunk.get("original_text") or chunk["content"])
                        norm_text = str(
                            chunk.get("normalized_text")
                            or normalize_ethiopic_orthography(orig_text, fold_punctuation=True)
                        )
                        cur.execute(
                            """
                            INSERT INTO chunks (
                                document_id, page_number, chunk_index, content,
                                section_title, article_number, clause_number,
                                language, content_type, original_text,
                                normalized_text, extraction_version
                            )
                            VALUES (
                                %(document_id)s, %(page_number)s, %(chunk_index)s, %(content)s,
                                %(section_title)s, %(article_number)s, %(clause_number)s,
                                %(language)s, %(content_type)s, %(original_text)s,
                                %(normalized_text)s, %(extraction_version)s
                            )
                            RETURNING id;
                            """,
                            {
                                "document_id": document_id,
                                "page_number": int(chunk["page_number"]),
                                "chunk_index": int(chunk["chunk_index"]),
                                "content": orig_text,
                                "section_title": chunk.get("section_title"),
                                "article_number": chunk.get("article_number"),
                                "clause_number": chunk.get("clause_number"),
                                "language": chunk.get("language"),
                                "content_type": chunk.get("content_type") or "prose",
                                "original_text": orig_text,
                                "normalized_text": norm_text,
                                "extraction_version": chunk.get("extraction_version") or extraction_version,
                            },
                        )
                        inserted = cur.fetchone()
                        assert inserted is not None
                        chunk_ids.append(int(inserted["id"]))

                    # Link sequential previous_chunk_id / next_chunk_id within the document.
                    _link_chunk_neighbors(cur, chunk_ids)

                    if embeddings is not None and chunk_ids:
                        if config.is_vector_search_enabled():
                            embedding_rows = [
                                {
                                    "chunk_id": chunk_id,
                                    "embedding": list(vec),
                                    "model_name": embedding_model or config.EMBEDDING_MODEL,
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
                        else:
                            model_name = embedding_model or config.EMBEDDING_MODEL
                            expected_dim = int(config.EMBEDDING_DIM)
                            local_rows = []
                            for chunk_id, vec in zip(chunk_ids, embeddings):
                                if len(vec) != expected_dim:
                                    raise ValueError(
                                        f"Embedding dimension mismatch for {model_name}: "
                                        f"got {len(vec)}, expected {expected_dim}."
                                    )
                                local_rows.append(
                                    {
                                        "chunk_id": chunk_id,
                                        "model_name": model_name,
                                        "dim": len(vec),
                                        "vector": encode_vector(vec),
                                    }
                                )
                            cur.executemany(
                                """
                                INSERT INTO chunk_embeddings_local (chunk_id, model_name, dim, vector)
                                VALUES (%(chunk_id)s, %(model_name)s, %(dim)s, %(vector)s)
                                ON CONFLICT (chunk_id) DO UPDATE SET
                                    model_name = EXCLUDED.model_name,
                                    dim = EXCLUDED.dim,
                                    vector = EXCLUDED.vector,
                                    created_at = NOW();
                                """,
                                local_rows,
                            )

                    result = dict(doc_row)
                    result["chunk_count"] = len(chunks)
                    result["embedded_count"] = len(embeddings) if embeddings is not None else 0
                    invalidate_vector_cache()
                    return result
    except UniqueViolation as exc:
        raise DuplicateDocumentError("This document has already been uploaded.") from exc


def update_document_metadata(
    document_id: int,
    *,
    original_path: Optional[str] = None,
    index_status: Optional[str] = None,
    extraction_version: Optional[str] = None,
    extraction_warnings: Optional[list[str]] = None,
) -> None:
    """Update mutable document metadata fields (original path, indexing status, warnings)."""
    from psycopg.types.json import Jsonb

    sets: list[str] = []
    params: dict[str, Any] = {"document_id": int(document_id)}
    if original_path is not None:
        sets.append("original_path = %(original_path)s")
        params["original_path"] = original_path
    if index_status is not None:
        sets.append("index_status = %(index_status)s")
        params["index_status"] = index_status
    if extraction_version is not None:
        sets.append("extraction_version = %(extraction_version)s")
        params["extraction_version"] = extraction_version
    if extraction_warnings is not None:
        sets.append("extraction_warnings = %(extraction_warnings)s")
        params["extraction_warnings"] = Jsonb(extraction_warnings)
    if not sets:
        return
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE documents SET {', '.join(sets)} WHERE id = %(document_id)s::integer;",
                    params,
                )


def _link_chunk_neighbors(cur: Any, chunk_ids: Sequence[int]) -> None:
    """Populate previous_chunk_id and next_chunk_id pointers inside one transaction."""
    if len(chunk_ids) <= 1:
        return
    updates = []
    for idx, cid in enumerate(chunk_ids):
        updates.append(
            {
                "id": int(cid),
                "prev_id": int(chunk_ids[idx - 1]) if idx > 0 else None,
                "next_id": int(chunk_ids[idx + 1]) if idx + 1 < len(chunk_ids) else None,
            }
        )
    cur.executemany(
        """
        UPDATE chunks
        SET previous_chunk_id = %(prev_id)s,
            next_chunk_id = %(next_id)s
        WHERE id = %(id)s;
        """,
        updates,
    )


def replace_document_chunks(
    document_id: int,
    page_count: int,
    chunks: Sequence[dict[str, Any]],
    *,
    embeddings: Optional[Sequence[Sequence[float]]] = None,
    embedding_model: Optional[str] = None,
    extraction_version: Optional[str] = None,
    index_status: str = "ready",
    extraction_warnings: Optional[list[str]] = None,
) -> Optional[dict[str, Any]]:
    """Atomically replace a document's chunks/embeddings (rollback-safe reprocess)."""
    from psycopg.types.json import Jsonb

    if embeddings is not None and len(embeddings) != len(chunks):
        raise ValueError("embeddings length must match chunks length.")

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM documents WHERE id = %(document_id)s::integer FOR UPDATE;",
                    {"document_id": int(document_id)},
                )
                if cur.fetchone() is None:
                    return None
                cur.execute(
                    "DELETE FROM chunks WHERE document_id = %(document_id)s::integer;",
                    {"document_id": int(document_id)},
                )
                chunk_ids: list[int] = []
                for chunk in chunks:
                    orig_text = str(chunk.get("original_text") or chunk["content"])
                    norm_text = str(
                        chunk.get("normalized_text")
                        or normalize_ethiopic_orthography(orig_text, fold_punctuation=True)
                    )
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            document_id, page_number, chunk_index, content,
                            section_title, article_number, clause_number,
                            language, content_type, original_text,
                            normalized_text, extraction_version
                        )
                        VALUES (
                            %(document_id)s, %(page_number)s, %(chunk_index)s, %(content)s,
                            %(section_title)s, %(article_number)s, %(clause_number)s,
                            %(language)s, %(content_type)s, %(original_text)s,
                            %(normalized_text)s, %(extraction_version)s
                        )
                        RETURNING id;
                        """,
                        {
                            "document_id": int(document_id),
                            "page_number": int(chunk["page_number"]),
                            "chunk_index": int(chunk["chunk_index"]),
                            "content": orig_text,
                            "section_title": chunk.get("section_title"),
                            "article_number": chunk.get("article_number"),
                            "clause_number": chunk.get("clause_number"),
                            "language": chunk.get("language"),
                            "content_type": chunk.get("content_type") or "prose",
                            "original_text": orig_text,
                            "normalized_text": norm_text,
                            "extraction_version": chunk.get("extraction_version") or extraction_version,
                        },
                    )
                    chunk_ids.append(int(cur.fetchone()["id"]))

                _link_chunk_neighbors(cur, chunk_ids)

                if embeddings is not None and chunk_ids:
                    model_name = embedding_model or config.EMBEDDING_MODEL
                    expected_dim = int(config.EMBEDDING_DIM)
                    local_rows = []
                    for cid, vec in zip(chunk_ids, embeddings):
                        if len(vec) != expected_dim:
                            raise ValueError(
                                f"Embedding dimension mismatch for {model_name}: "
                                f"got {len(vec)}, expected {expected_dim}."
                            )
                        local_rows.append(
                            {
                                "chunk_id": cid,
                                "model_name": model_name,
                                "dim": len(vec),
                                "vector": encode_vector(vec),
                            }
                        )
                    cur.executemany(
                        """
                        INSERT INTO chunk_embeddings_local (chunk_id, model_name, dim, vector)
                        VALUES (%(chunk_id)s, %(model_name)s, %(dim)s, %(vector)s);
                        """,
                        local_rows,
                    )

                cur.execute(
                    """
                    UPDATE documents
                    SET page_count = %(page_count)s,
                        extraction_version = COALESCE(%(extraction_version)s, extraction_version),
                        index_status = %(index_status)s,
                        extraction_warnings = %(extraction_warnings)s
                    WHERE id = %(document_id)s::integer
                    RETURNING
                        id, filename, file_type, file_size, page_count, workspace,
                        extraction_version, index_status, extraction_warnings, created_at;
                    """,
                    {
                        "document_id": int(document_id),
                        "page_count": int(page_count),
                        "extraction_version": extraction_version,
                        "index_status": index_status,
                        "extraction_warnings": (
                            Jsonb(extraction_warnings) if extraction_warnings else None
                        ),
                    },
                )
                doc_row = dict(cur.fetchone())
                doc_row["chunk_count"] = len(chunks)
                doc_row["embedded_count"] = len(embeddings) if embeddings is not None else 0
    invalidate_vector_cache()
    return doc_row


def get_all_chunks_for_document(
    document_id: int,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return every ordered chunk of a single document (for staged summarization)."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    d.filename,
                    d.file_type,
                    c.page_number,
                    c.chunk_index,
                    c.content,
                    c.section_title,
                    c.article_number,
                    c.clause_number,
                    c.language,
                    c.content_type,
                    c.original_text,
                    c.normalized_text,
                    c.previous_chunk_id,
                    c.next_chunk_id,
                    c.extraction_version
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.document_id = %(document_id)s::integer
                  AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                ORDER BY c.page_number ASC, c.chunk_index ASC, c.id ASC;
                """,
                {"document_id": int(document_id), "workspace": workspace},
            )
            return [dict(row) for row in cur.fetchall()]


def delete_document(document_id: int, workspace: Optional[str] = None) -> bool:
    """Delete a document (cascading its chunks & embeddings). Returns True if removed."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM documents
                    WHERE id = %(document_id)s::integer
                      AND (%(workspace)s::text IS NULL OR workspace = %(workspace)s::text)
                    RETURNING id;
                    """,
                    {"document_id": int(document_id), "workspace": workspace},
                )
                deleted = cur.fetchone() is not None
    if deleted:
        invalidate_vector_cache()
    return deleted


_CLAUSE_NUM_QUERY_RE = re.compile(r"(?<![0-9.])\d+(?:\.\d+)+(?![0-9.])")


def _extract_clause_numbers(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for num in _CLAUSE_NUM_QUERY_RE.findall(query or ""):
        if num not in seen:
            seen.add(num)
            out.append(num)
    return out


def _highlight_clause_numbers(text: str, clause_nums: Sequence[str]) -> str:
    if not text or not clause_nums:
        return text
    result = text
    for num in clause_nums:
        pat = re.compile(rf"(?<!\[\[HL\]\])(?<![0-9.]){re.escape(num)}(?![0-9.])(?![^\[]*\[\[/HL\]\])")
        result = pat.sub(f"[[HL]]{num}[[/HL]]", result)
    return result


def _search_chunks_bilingual(
    cleaned_query: str,
    amharic_terms: list[str],
    english_query: str,
    limit: int,
    document_id: Optional[int],
    filter_weak_matches: bool,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Search Amharic and mixed Amharic+English content cleanly.

    Combines:
    - PostgreSQL 'english' FTS for Latin tokens (stemming & stop words)
    - PostgreSQL 'simple' FTS for exact Ethiopic tokens (Ethiopic punctuation stripped)
    - Parameterized ILIKE substring match for Amharic terms so morphological forms
      (e.g. 'ቤት' matching 'ቤቶች' / 'ከቤቱ', 'ፈቃድ' matching 'ፈቃዱ') are found.
    """
    norm_am_terms = [normalize_ethiopic_orthography(t, fold_punctuation=True) for t in amharic_terms]
    norm_am_terms = [t for t in norm_am_terms if t]
    params: dict[str, Any] = {
        "english_query": english_query,
        "simple_query": " ".join(dict.fromkeys(amharic_terms + norm_am_terms)),
        "norm_query": " ".join(dict.fromkeys(norm_am_terms)),
        "document_id": document_id,
        "limit": int(limit),
    }

    match_clauses: list[str] = []
    hit_sum_parts: list[str] = []

    if english_query:
        match_clauses.append("(pq.tsq_en IS NOT NULL AND c.search_vector @@ pq.tsq_en)")
        hit_sum_parts.append(
            """
            COALESCE((
                SELECT COUNT(*)::integer
                FROM unnest(string_to_array(pq.tsq_en_and::text, ' & ')) AS tok
                WHERE tok <> '' AND c.search_vector @@ tok::tsquery
            ), 0)
            """
        )

    if amharic_terms:
        match_clauses.append("(pq.tsq_simple IS NOT NULL AND c.search_vector_simple @@ pq.tsq_simple)")
        match_clauses.append(
            "(pq.tsq_norm IS NOT NULL AND to_tsvector('simple', COALESCE(c.normalized_text, '')) @@ pq.tsq_norm)"
        )
        for idx, term in enumerate(amharic_terms):
            pkey = f"am_rx_{idx}"
            params[pkey] = ethiopic_morphology_regex(term)
            match_clauses.append(f"c.content ~ %({pkey})s::text")
            hit_sum_parts.append(
                f"(CASE WHEN c.content ~ %({pkey})s::text THEN 1 ELSE 0 END)"
            )

    clause_nums = _extract_clause_numbers(cleaned_query)
    if clause_nums:
        for idx, cnum in enumerate(clause_nums):
            pkey = f"cl_rx_{idx}"
            pval = f"cl_eq_{idx}"
            params[pkey] = rf"(?<![0-9.]){re.escape(cnum)}(?![0-9.])"
            params[pval] = cnum
            match_clauses.append(f"(c.clause_number = %({pval})s::text OR c.content ~ %({pkey})s::text)")
            # Strongly prioritize exact dotted clause numbers (e.g. 3.5 over 3.2 / 3.7).
            hit_sum_parts.append(
                f"(CASE WHEN c.clause_number = %({pval})s::text THEN 8 "
                f"WHEN c.content ~ %({pkey})s::text THEN 6 ELSE 0 END)"
            )

    if not match_clauses:
        return []

    where_match = " OR ".join(match_clauses)
    matched_terms_expr = " + ".join(hit_sum_parts) if hit_sum_parts else "0"

    sql = f"""
        WITH parsed_query AS (
            SELECT
                plainto_tsquery('english', %(english_query)s::text) AS tsq_en_and,
                NULLIF(
                    replace(plainto_tsquery('english', %(english_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_en,
                NULLIF(
                    replace(plainto_tsquery('simple', %(simple_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_simple,
                NULLIF(
                    replace(plainto_tsquery('simple', %(norm_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_norm
        )
        SELECT
            c.id,
            c.document_id,
            d.filename,
            d.file_type,
            c.page_number,
            c.chunk_index,
            c.content,
            c.section_title,
            c.article_number,
            c.clause_number,
            c.language,
            c.content_type,
            c.original_text,
            c.normalized_text,
            c.previous_chunk_id,
            c.next_chunk_id,
            c.extraction_version,
            CASE
                WHEN pq.tsq_en IS NOT NULL AND c.search_vector @@ pq.tsq_en THEN
                    ts_headline(
                        'english',
                        c.content,
                        pq.tsq_en,
                        'StartSel=[[HL]], StopSel=[[/HL]], HighlightAll=true'
                    )
                ELSE c.content
            END AS highlighted_content,
            (
                CASE WHEN pq.tsq_en IS NOT NULL THEN ts_rank_cd(c.search_vector, pq.tsq_en, 1) ELSE 0.0 END
                + CASE WHEN pq.tsq_simple IS NOT NULL THEN ts_rank_cd(c.search_vector_simple, pq.tsq_simple, 1) ELSE 0.0 END
                + CASE WHEN pq.tsq_norm IS NOT NULL THEN ts_rank_cd(to_tsvector('simple', COALESCE(c.normalized_text, '')), pq.tsq_norm, 1) ELSE 0.0 END
            ) AS score,
            ({matched_terms_expr})::integer AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE ({where_match})
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
          AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """
    params["workspace"] = workspace

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = _highlight_clause_numbers(
            _highlight_ethiopic_terms(row["highlighted_content"], amharic_terms),
            clause_nums,
        )
        snippet, is_truncated = extract_best_snippet(highlighted, query=cleaned_query)
        matched_count = int(row["matched_terms"])
        # Ensure pure substring Amharic matches still report a positive relevance score.
        score = float(row["score"])
        if score == 0.0 and matched_count > 0:
            score = round(0.15 * matched_count, 4)
        results.append(
            {
                "chunk_id": int(row["id"]),
                "document_id": int(row["document_id"]),
                "filename": row["filename"],
                "file_type": row["file_type"],
                "page_number": int(row["page_number"]),
                "chunk_index": int(row["chunk_index"]),
                "content": row["content"],
                "section_title": row.get("section_title"),
                "article_number": row.get("article_number"),
                "clause_number": row.get("clause_number"),
                "language": row.get("language"),
                "content_type": row.get("content_type") or "prose",
                "original_text": row.get("original_text") or row["content"],
                "normalized_text": row.get("normalized_text"),
                "previous_chunk_id": row.get("previous_chunk_id"),
                "next_chunk_id": row.get("next_chunk_id"),
                "extraction_version": row.get("extraction_version"),
                "highlighted_content": highlighted,
                "snippet": snippet,
                "is_truncated": is_truncated,
                "matched_terms": matched_count,
                "score": score,
            }
        )

    if filter_weak_matches and len(results) > 1:
        best_hits = results[0]["matched_terms"]
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            filtered = [item for item in results if item["matched_terms"] >= min_hits]
            if filtered:
                results = filtered

    return results


def search_chunks_keyword(
    query: str,
    limit: int = config.SEARCH_TOP_K,
    document_id: Optional[int] = None,
    *,
    filter_weak_matches: bool = False,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run OR-based, stemmed PostgreSQL FTS ranked by matched term coverage + proximity.

    Automatically switches to bilingual Amharic + English search when the query
    contains Ethiopic (አማርኛ) characters. When `filter_weak_matches=True`, weak
    1-term accidental overlaps from unrelated documents are dropped when stronger
    multi-term matches exist.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query or limit <= 0:
        return []

    if contains_ethiopic(cleaned_query):
        amharic_terms, english_query = _split_bilingual_query(cleaned_query)
        return _search_chunks_bilingual(
            cleaned_query=cleaned_query,
            amharic_terms=amharic_terms,
            english_query=english_query,
            limit=limit,
            document_id=document_id,
            filter_weak_matches=filter_weak_matches,
            workspace=workspace,
        )

    clause_nums = _extract_clause_numbers(cleaned_query)
    params: dict[str, Any] = {
        "query": cleaned_query,
        "document_id": document_id,
        "workspace": workspace,
        "limit": int(limit),
    }
    clause_match_parts: list[str] = []
    clause_hit_parts: list[str] = []
    for idx, cnum in enumerate(clause_nums):
        pkey = f"cl_rx_{idx}"
        pval = f"cl_eq_{idx}"
        params[pkey] = rf"(?<![0-9.]){re.escape(cnum)}(?![0-9.])"
        params[pval] = cnum
        clause_match_parts.append(f"(c.clause_number = %({pval})s::text OR c.content ~ %({pkey})s::text)")
        clause_hit_parts.append(
            f"(CASE WHEN c.clause_number = %({pval})s::text THEN 8 "
            f"WHEN c.content ~ %({pkey})s::text THEN 6 ELSE 0 END)"
        )

    where_extra = f" OR {' OR '.join(clause_match_parts)}" if clause_match_parts else ""
    hits_extra = f" + {' + '.join(clause_hit_parts)}" if clause_hit_parts else ""

    sql = f"""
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
            c.section_title,
            c.article_number,
            c.clause_number,
            c.language,
            c.content_type,
            c.original_text,
            c.normalized_text,
            c.previous_chunk_id,
            c.next_chunk_id,
            c.extraction_version,
            CASE
                WHEN pq.tsq IS NOT NULL AND c.search_vector @@ pq.tsq THEN
                    ts_headline(
                        'english',
                        c.content,
                        pq.tsq,
                        'StartSel=[[HL]], StopSel=[[/HL]], HighlightAll=true'
                    )
                ELSE c.content
            END AS highlighted_content,
            CASE WHEN pq.tsq IS NOT NULL THEN ts_rank_cd(c.search_vector, pq.tsq, 1) ELSE 0.0 END AS score,
            (
                COALESCE((
                    SELECT COUNT(*)::integer
                    FROM unnest(string_to_array(pq.tsq_and::text, ' & ')) AS tok
                    WHERE tok <> '' AND c.search_vector @@ tok::tsquery
                ), 0){hits_extra}
            )::integer AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE ((pq.tsq IS NOT NULL AND c.search_vector @@ pq.tsq){where_extra})
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
          AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = _highlight_clause_numbers(row["highlighted_content"], clause_nums)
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
                "section_title": row.get("section_title"),
                "article_number": row.get("article_number"),
                "clause_number": row.get("clause_number"),
                "language": row.get("language"),
                "content_type": row.get("content_type") or "prose",
                "original_text": row.get("original_text") or row["content"],
                "normalized_text": row.get("normalized_text"),
                "previous_chunk_id": row.get("previous_chunk_id"),
                "next_chunk_id": row.get("next_chunk_id"),
                "extraction_version": row.get("extraction_version"),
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


_EMAIL_QUERY_RE = re.compile(
    r"(?:\b(?:e-?mail|emial|mail|gmail)\b|ኢሜይል|ኢሜል|ሜይል|ኢሜይሉ|ኢሜይሏ)",
    re.IGNORECASE,
)
_PHONE_QUERY_RE = re.compile(
    r"(?:\b(?:phone|phoen|fone|number|numbers|num|tel|telephone|mobile|cell|call|whatsapp|contact)\b|ስልክ|ስልኩ|ስልኳ|ቁጥር|ቁጥሩ|ቁጥሯ|ሞባይል|ቴሌፎን|አድራሻ|መገኛ|ኮንታክት)",
    re.IGNORECASE,
)
_LINK_QUERY_RE = re.compile(
    r"(?:\b(?:website|url|link|github|linkedin|portfolio)\b|ድረ-ገጽ|ድረገጽ|ሊንክ|ጊትሃብ|ሊንክድኢን)",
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
        "section_title": row.get("section_title"),
        "article_number": row.get("article_number"),
        "clause_number": row.get("clause_number"),
        "language": row.get("language"),
        "content_type": row.get("content_type") or "prose",
        "original_text": row.get("original_text") or content,
        "normalized_text": row.get("normalized_text"),
        "previous_chunk_id": row.get("previous_chunk_id"),
        "next_chunk_id": row.get("next_chunk_id"),
        "extraction_version": row.get("extraction_version"),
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
    workspace: Optional[str] = None,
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
                      AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "pattern": combined_pattern,
                        "document_id": document_id,
                        "workspace": workspace,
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
                      AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "document_id": document_id,
                        "workspace": workspace,
                        "limit": int(limit),
                    },
                )
                rows = cur.fetchall()

    return [_format_fallback_row(row) for row in rows]


def save_chunk_embeddings(
    chunk_vectors: Sequence[tuple[int, Sequence[float]]],
    model_name: str,
) -> int:
    """Upsert L2-normalized float32 embeddings into chunk_embeddings_local."""
    if not chunk_vectors:
        return 0
    expected_dim = int(config.EMBEDDING_DIM)
    rows = []
    for chunk_id, vec in chunk_vectors:
        if len(vec) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch for {model_name}: "
                f"got {len(vec)}, expected {expected_dim}."
            )
        rows.append(
            {
                "chunk_id": int(chunk_id),
                "model_name": model_name,
                "dim": len(vec),
                "vector": encode_vector(vec),
            }
        )
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunk_embeddings_local (chunk_id, model_name, dim, vector)
                    VALUES (%(chunk_id)s, %(model_name)s, %(dim)s, %(vector)s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        model_name = EXCLUDED.model_name,
                        dim = EXCLUDED.dim,
                        vector = EXCLUDED.vector,
                        created_at = NOW();
                    """,
                    rows,
                )
    invalidate_vector_cache()
    return len(rows)


def get_unembedded_chunks(
    model_name: str,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Return chunks missing an embedding for `model_name`."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.content
                FROM chunks c
                LEFT JOIN chunk_embeddings_local e
                  ON e.chunk_id = c.id AND e.model_name = %(model_name)s::text
                WHERE e.chunk_id IS NULL
                ORDER BY c.id ASC
                LIMIT %(limit)s::integer;
                """,
                {"model_name": model_name, "limit": int(limit)},
            )
            return [dict(row) for row in cur.fetchall()]


def get_unembedded_chunks_for_document(
    document_id: int,
    model_name: str,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Return chunks for one document missing an embedding for `model_name`."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.content
                FROM chunks c
                LEFT JOIN chunk_embeddings_local e
                  ON e.chunk_id = c.id AND e.model_name = %(model_name)s::text
                WHERE c.document_id = %(document_id)s::integer
                  AND e.chunk_id IS NULL
                ORDER BY c.id ASC
                LIMIT %(limit)s::integer;
                """,
                {
                    "document_id": int(document_id),
                    "model_name": model_name,
                    "limit": int(limit),
                },
            )
            return [dict(row) for row in cur.fetchall()]


def get_embedding_stats(model_name: str, workspace: Optional[str] = None) -> dict[str, Any]:
    """Return total/embedded/missing chunk counts for the local embedding store."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)::integer AS cnt
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text);
                """,
                {"workspace": workspace},
            )
            total = int(cur.fetchone()["cnt"])
            cur.execute(
                """
                SELECT COUNT(*)::integer AS cnt
                FROM chunk_embeddings_local e
                JOIN chunks c ON c.id = e.chunk_id
                JOIN documents d ON d.id = c.document_id
                WHERE e.model_name = %(model_name)s::text
                  AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text);
                """,
                {"model_name": model_name, "workspace": workspace},
            )
            embedded = int(cur.fetchone()["cnt"])
    return {
        "model": model_name,
        "total_chunks": total,
        "embedded_chunks": embedded,
        "missing_chunks": max(0, total - embedded),
    }


def get_embedding_compatibility(
    model_name: str,
    expected_dim: Optional[int] = None,
    workspace: Optional[str] = None,
) -> dict[str, Any]:
    """Detect stored vectors from incompatible embedding models or dimensions."""
    dim = int(expected_dim if expected_dim is not None else config.EMBEDDING_DIM)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT e.model_name, e.dim, COUNT(*)::integer AS cnt
                FROM chunk_embeddings_local e
                JOIN chunks c ON c.id = e.chunk_id
                JOIN documents d ON d.id = c.document_id
                WHERE (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                GROUP BY e.model_name, e.dim
                ORDER BY cnt DESC;
                """,
                {"workspace": workspace},
            )
            groups = [dict(r) for r in cur.fetchall()]

    active_count = 0
    incompatible: list[dict[str, Any]] = []
    for g in groups:
        if str(g["model_name"]) == model_name and int(g["dim"]) == dim:
            active_count += int(g["cnt"])
        else:
            incompatible.append(
                {
                    "model_name": str(g["model_name"]),
                    "dim": int(g["dim"]),
                    "chunk_count": int(g["cnt"]),
                }
            )
    return {
        "active_model": model_name,
        "active_dim": dim,
        "active_embedded_chunks": active_count,
        "incompatible_models": incompatible,
        "has_mismatch": bool(incompatible),
    }


def _load_vector_cache(model_name: str, expected_dim: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and cache all normalized chunk vectors for exact `(model_name, dim)`."""
    target_dim_filter = int(expected_dim if expected_dim is not None else config.EMBEDDING_DIM)
    cache_key = f"{model_name}:{target_dim_filter}"
    with _VECTOR_CACHE_LOCK:
        if (
            _VECTOR_CACHE["model_name"] == cache_key
            and _VECTOR_CACHE["matrix"] is not None
        ):
            return (
                _VECTOR_CACHE["chunk_ids"],
                _VECTOR_CACHE["doc_ids"],
                _VECTOR_CACHE["matrix"],
            )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT e.chunk_id, c.document_id, e.dim, e.vector
                FROM chunk_embeddings_local e
                JOIN chunks c ON c.id = e.chunk_id
                WHERE e.model_name = %(model_name)s::text
                  AND e.dim = %(dim)s::integer
                ORDER BY e.chunk_id ASC;
                """,
                {"model_name": model_name, "dim": target_dim_filter},
            )
            rows = cur.fetchall()

    if not rows:
        empty_ids = np.empty(0, dtype=np.int64)
        empty_mat = np.empty((0, 0), dtype=np.float32)
        with _VECTOR_CACHE_LOCK:
            _VECTOR_CACHE["model_name"] = cache_key
            _VECTOR_CACHE["chunk_ids"] = empty_ids
            _VECTOR_CACHE["doc_ids"] = empty_ids
            _VECTOR_CACHE["matrix"] = empty_mat
        return empty_ids, empty_ids, empty_mat

    target_dim = int(rows[0]["dim"])
    valid_rows = [r for r in rows if int(r["dim"]) == target_dim]
    chunk_ids = np.asarray([int(r["chunk_id"]) for r in valid_rows], dtype=np.int64)
    doc_ids = np.asarray([int(r["document_id"]) for r in valid_rows], dtype=np.int64)
    raw_bytes = b"".join(bytes(r["vector"]) for r in valid_rows)
    matrix = np.frombuffer(raw_bytes, dtype=np.float32).reshape(len(valid_rows), target_dim)

    with _VECTOR_CACHE_LOCK:
        _VECTOR_CACHE["model_name"] = cache_key
        _VECTOR_CACHE["chunk_ids"] = chunk_ids
        _VECTOR_CACHE["doc_ids"] = doc_ids
        _VECTOR_CACHE["matrix"] = matrix

    return chunk_ids, doc_ids, matrix


def get_chunks_by_ids(
    chunk_ids: Sequence[int],
    workspace: Optional[str] = None,
) -> dict[int, dict[str, Any]]:
    """Hydrate chunk + document metadata for a set of chunk IDs."""
    if not chunk_ids:
        return {}
    ids_list = [int(cid) for cid in chunk_ids]
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id,
                    c.document_id,
                    d.filename,
                    d.file_type,
                    c.page_number,
                    c.chunk_index,
                    c.content,
                    c.section_title,
                    c.article_number,
                    c.clause_number,
                    c.language,
                    c.content_type,
                    c.original_text,
                    c.normalized_text,
                    c.previous_chunk_id,
                    c.next_chunk_id,
                    c.extraction_version
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ANY(%(chunk_ids)s::integer[])
                  AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text);
                """,
                {"chunk_ids": ids_list, "workspace": workspace},
            )
            rows = cur.fetchall()
    return {int(row["id"]): _format_fallback_row(row) for row in rows}


def search_chunks_semantic(
    query_vector: Sequence[float],
    model_name: str,
    limit: int = 10,
    document_id: Optional[int] = None,
    min_score: float = 0.0,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Fast in-memory NumPy cosine similarity search over cached normalized vectors."""
    if limit <= 0:
        return []

    q_vec = _normalize_vector(query_vector)
    chunk_ids, doc_ids, matrix = _load_vector_cache(model_name, expected_dim=int(q_vec.shape[0]))
    if matrix.size == 0:
        return []
    if q_vec.shape[0] != matrix.shape[1]:
        return []

    if document_id is not None:
        mask = doc_ids == int(document_id)
        if not np.any(mask):
            return []
        cand_ids = chunk_ids[mask]
        cand_matrix = matrix[mask]
    elif workspace is not None:
        allowed_docs = {int(d["id"]) for d in list_documents(workspace=workspace)}
        if not allowed_docs:
            return []
        mask = np.isin(doc_ids, list(allowed_docs))
        if not np.any(mask):
            return []
        cand_ids = chunk_ids[mask]
        cand_matrix = matrix[mask]
    else:
        cand_ids = chunk_ids
        cand_matrix = matrix

    scores = cand_matrix @ q_vec
    if min_score > 0.0:
        valid = scores >= min_score
        if not np.any(valid):
            return []
        cand_ids = cand_ids[valid]
        scores = scores[valid]

    k = min(limit, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    selected_ids = [int(cand_ids[i]) for i in top_idx]
    hydrated = get_chunks_by_ids(selected_ids, workspace=workspace)

    results: list[dict[str, Any]] = []
    for i in top_idx:
        cid = int(cand_ids[i])
        item = hydrated.get(cid)
        if item is None:
            continue
        item["semantic_score"] = float(scores[i])
        item["match_type"] = "semantic"
        results.append(item)
    return results


def fuse_hybrid_results(
    keyword_results: list[dict[str, Any]],
    semantic_results: list[dict[str, Any]],
    limit: int = config.SEARCH_TOP_K,
    rrf_k: int = config.HYBRID_RRF_K,
    filter_weak_matches: bool = True,
) -> list[dict[str, Any]]:
    """Combine PostgreSQL FTS and semantic vector hits using Reciprocal Rank Fusion."""
    merged: dict[int, dict[str, Any]] = {}
    rrf_scores: dict[int, float] = {}
    has_kw: set[int] = set()
    has_sem: set[int] = set()

    for rank, item in enumerate(keyword_results, start=1):
        cid = int(item["chunk_id"])
        copy = dict(item)
        copy.setdefault("semantic_score", None)
        merged[cid] = copy
        has_kw.add(cid)
        hits = int(item.get("matched_terms") or 0)
        # Prevent a single generic shared word (e.g. "days" / "ቀናት") from outranking
        # a much stronger multilingual semantic match, while keeping it as a tiebreaker
        # when semantic scores are close and keeping full weight for multi-term hits.
        strong_kw = hits >= 2 or not semantic_results
        kw_weight = 1.0 if strong_kw else 0.25
        term_bonus = (min(hits, 5) * 0.0015) if strong_kw else 0.0
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (kw_weight / (rrf_k + rank)) + term_bonus

    for rank, item in enumerate(semantic_results, start=1):
        cid = int(item["chunk_id"])
        sem_score = float(item.get("semantic_score") or 0.0)
        has_sem.add(cid)
        if cid in merged:
            merged[cid]["semantic_score"] = sem_score
        else:
            copy = dict(item)
            copy.setdefault("matched_terms", 0)
            merged[cid] = copy
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank)) + (sem_score * 0.06)

    ranked_ids = sorted(
        merged.keys(),
        key=lambda cid: (
            rrf_scores[cid],
            int(merged[cid].get("matched_terms") or 0),
            float(merged[cid].get("semantic_score") or 0.0),
        ),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for cid in ranked_ids:
        item = merged[cid]
        if cid in has_kw and cid in has_sem:
            item["match_type"] = "hybrid"
        elif cid in has_kw:
            item["match_type"] = "keyword"
        else:
            item["match_type"] = "semantic"
        item["rrf_score"] = float(rrf_scores[cid])
        results.append(item)

    if filter_weak_matches and len(results) > 1:
        top = results[0]
        top_doc_id = top["document_id"]
        best_hits = int(top.get("matched_terms") or 0)
        best_sem = float(top.get("semantic_score") or 0.0)

        # Keep strong hybrid/keyword matches strictly pure across unrelated documents.
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            filtered = [
                item
                for item in results
                if (
                    item["match_type"] == "hybrid"
                    and (
                        item["document_id"] == top_doc_id
                        or int(item.get("matched_terms") or 0) >= min_hits
                    )
                )
                or int(item.get("matched_terms") or 0) >= min_hits
                or (
                    item["document_id"] == top_doc_id
                    and item["match_type"] == "semantic"
                    and float(item.get("semantic_score") or 0.0) >= best_sem * 0.85
                )
            ]
            if filtered:
                results = filtered
        elif top["match_type"] == "semantic" and best_sem > 0.0:
            filtered = [
                item
                for item in results
                if item["match_type"] == "hybrid"
                or item["document_id"] == top_doc_id
                or float(item.get("semantic_score") or 0.0) >= best_sem * 0.88
            ]
            if filtered:
                results = filtered

    return results[:limit]


# ---------------------------------------------------------------------------
# Persistent chat conversations & messages (reference-only sources for privacy)
# ---------------------------------------------------------------------------

def _to_source_refs(sources: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Strip full document text before persisting messages.sources."""
    if sources is None:
        return None
    refs: list[dict[str, Any]] = []
    for s in sources:
        refs.append(
            {
                "source_id": s.get("source_id"),
                "chunk_id": s.get("chunk_id"),
                "document_id": s.get("document_id"),
                "filename": s.get("filename"),
                "file_type": s.get("file_type"),
                "page_number": s.get("page_number"),
                "chunk_index": s.get("chunk_index"),
                "match_type": s.get("match_type"),
                "semantic_score": s.get("semantic_score"),
                "matched_terms": s.get("matched_terms"),
                "section_title": s.get("section_title"),
                "article_number": s.get("article_number"),
                "clause_number": s.get("clause_number"),
                "content_type": s.get("content_type"),
            }
        )
    return refs


def _hydrate_message_sources(
    msgs: list[dict[str, Any]],
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Re-hydrate live chunk text from current authorized documents; drop deleted text."""
    needed_ids: list[int] = []
    for msg in msgs:
        for s in msg.get("sources") or []:
            cid = s.get("chunk_id")
            if cid is not None:
                needed_ids.append(int(cid))
    live = get_chunks_by_ids(list(set(needed_ids)), workspace=workspace) if needed_ids else {}

    for msg in msgs:
        raw_sources = msg.get("sources")
        if not raw_sources:
            continue
        hydrated_list: list[dict[str, Any]] = []
        for s in raw_sources:
            cid = s.get("chunk_id")
            live_chunk = live.get(int(cid)) if cid is not None else None
            if live_chunk is not None:
                merged = dict(live_chunk)
                for key in ("source_id", "match_type", "semantic_score", "matched_terms", "section_title", "article_number", "clause_number", "content_type"):
                    if s.get(key) is not None:
                        merged[key] = s.get(key)
                merged["deleted"] = False
                hydrated_list.append(merged)
            else:
                hydrated_list.append(
                    {
                        "source_id": s.get("source_id"),
                        "chunk_id": cid,
                        "document_id": s.get("document_id"),
                        "filename": s.get("filename") or "Removed document",
                        "file_type": s.get("file_type") or "pdf",
                        "page_number": s.get("page_number") or 0,
                        "chunk_index": s.get("chunk_index") or 0,
                        "content": "",
                        "highlighted_content": "",
                        "snippet": "",
                        "is_truncated": False,
                        "match_type": s.get("match_type") or "deleted",
                        "deleted": True,
                    }
                )
        msg["sources"] = hydrated_list
    return msgs


def create_conversation(
    title: str = "New chat",
    document_id: Optional[int] = None,
    workspace: str = "default",
    owner_user_id: Optional[int] = None,
) -> dict[str, Any]:
    """Create a new chat conversation record."""
    clean_title = (title or "New chat").strip()[:80] or "New chat"
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO conversations (title, document_id, workspace, owner_user_id)
                    VALUES (%(title)s, %(document_id)s, %(workspace)s, %(owner_user_id)s)
                    RETURNING id, title, document_id, workspace, owner_user_id, created_at, updated_at;
                    """,
                    {
                        "title": clean_title,
                        "document_id": document_id,
                        "workspace": workspace or config.DEFAULT_WORKSPACE,
                        "owner_user_id": owner_user_id,
                    },
                )
                row = dict(cur.fetchone())
                row["message_count"] = 0
                return row


def list_conversations(
    limit: int = 50,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """List saved chat conversations ordered most recently updated first."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.document_id,
                    c.workspace,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id)::integer AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE (%(workspace)s::text IS NULL OR c.workspace = %(workspace)s::text)
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                LIMIT %(limit)s::integer;
                """,
                {"limit": int(limit), "workspace": workspace},
            )
            return [dict(row) for row in cur.fetchall()]


def get_conversation_with_messages(
    conversation_id: int,
    workspace: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single conversation and re-hydrate authorized live message sources."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, title, document_id, workspace, owner_user_id, created_at, updated_at
                FROM conversations
                WHERE id = %(conversation_id)s::integer
                  AND (%(workspace)s::text IS NULL OR workspace = %(workspace)s::text);
                """,
                {"conversation_id": int(conversation_id), "workspace": workspace},
            )
            conv = cur.fetchone()
            if conv is None:
                return None

            cur.execute(
                """
                SELECT id, conversation_id, role, content, mode, sources, ai_error, created_at
                FROM messages
                WHERE conversation_id = %(conversation_id)s::integer
                ORDER BY id ASC;
                """,
                {"conversation_id": int(conversation_id)},
            )
            msgs = [dict(row) for row in cur.fetchall()]

    _hydrate_message_sources(msgs, workspace=workspace or conv["workspace"])
    result = dict(conv)
    result["messages"] = msgs
    return result


def append_message(
    conversation_id: int,
    role: str,
    content: str,
    *,
    mode: Optional[str] = None,
    sources: Optional[list[dict[str, Any]]] = None,
    ai_error: Optional[str] = None,
) -> dict[str, Any]:
    """Append a message storing only lightweight source refs (never full source text)."""
    from psycopg.types.json import Jsonb

    source_refs = _to_source_refs(sources)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO messages (conversation_id, role, content, mode, sources, ai_error)
                    VALUES (%(conversation_id)s, %(role)s, %(content)s, %(mode)s, %(sources)s, %(ai_error)s)
                    RETURNING id, conversation_id, role, content, mode, sources, ai_error, created_at;
                    """,
                    {
                        "conversation_id": int(conversation_id),
                        "role": role,
                        "content": content,
                        "mode": mode,
                        "sources": Jsonb(source_refs) if source_refs is not None else None,
                        "ai_error": ai_error,
                    },
                )
                msg = dict(cur.fetchone())
                cur.execute(
                    "UPDATE conversations SET updated_at = NOW() WHERE id = %(conversation_id)s::integer;",
                    {"conversation_id": int(conversation_id)},
                )
                return msg


def update_conversation_title(conversation_id: int, title: str) -> None:
    """Update a conversation title cleanly."""
    clean_title = (title or "New chat").strip()[:80] or "New chat"
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE conversations
                    SET title = %(title)s, updated_at = NOW()
                    WHERE id = %(conversation_id)s::integer;
                    """,
                    {"title": clean_title, "conversation_id": int(conversation_id)},
                )


def delete_conversation(
    conversation_id: int,
    workspace: Optional[str] = None,
) -> bool:
    """Delete a conversation and cascade-delete all of its messages."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM conversations
                    WHERE id = %(conversation_id)s::integer
                      AND (%(workspace)s::text IS NULL OR workspace = %(workspace)s::text)
                    RETURNING id;
                    """,
                    {"conversation_id": int(conversation_id), "workspace": workspace},
                )
                return cur.fetchone() is not None


# ---------------------------------------------------------------------------
# Background indexing jobs queue
# ---------------------------------------------------------------------------

def create_indexing_job(
    document_id: int,
    total_chunks: int,
    workspace: str = "default",
) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO indexing_jobs (document_id, workspace, status, total_chunks)
                    VALUES (%(document_id)s, %(workspace)s, 'pending', %(total_chunks)s)
                    RETURNING *;
                    """,
                    {
                        "document_id": int(document_id),
                        "workspace": workspace or config.DEFAULT_WORKSPACE,
                        "total_chunks": int(total_chunks),
                    },
                )
                return dict(cur.fetchone())


def update_indexing_job(
    job_id: int,
    *,
    status: str,
    embedded_chunks: Optional[int] = None,
    error_message: Optional[str] = None,
    increment_attempts: bool = False,
) -> Optional[dict[str, Any]]:
    sets = ["status = %(status)s", "updated_at = NOW()"]
    params: dict[str, Any] = {"job_id": int(job_id), "status": status}
    if embedded_chunks is not None:
        sets.append("embedded_chunks = %(embedded_chunks)s")
        params["embedded_chunks"] = int(embedded_chunks)
    if error_message is not None:
        sets.append("error_message = %(error_message)s")
        params["error_message"] = error_message
    if increment_attempts:
        sets.append("attempts = attempts + 1")
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    UPDATE indexing_jobs
                    SET {', '.join(sets)}
                    WHERE id = %(job_id)s::integer
                    RETURNING *;
                    """,
                    params,
                )
                row = cur.fetchone()
                return dict(row) if row else None


def get_indexing_job(job_id: int, workspace: Optional[str] = None) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.*, d.filename
                FROM indexing_jobs j
                JOIN documents d ON d.id = j.document_id
                WHERE j.id = %(job_id)s::integer
                  AND (%(workspace)s::text IS NULL OR j.workspace = %(workspace)s::text);
                """,
                {"job_id": int(job_id), "workspace": workspace},
            )
            row = cur.fetchone()
            return dict(row) if row else None


def list_indexing_jobs(
    limit: int = 50,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.*, d.filename
                FROM indexing_jobs j
                JOIN documents d ON d.id = j.document_id
                WHERE (%(workspace)s::text IS NULL OR j.workspace = %(workspace)s::text)
                ORDER BY j.id DESC
                LIMIT %(limit)s::integer;
                """,
                {"limit": int(limit), "workspace": workspace},
            )
            return [dict(row) for row in cur.fetchall()]


# ---------------------------------------------------------------------------
# Optional multi-user authentication & workspace RBAC (stdlib scrypt)
# ---------------------------------------------------------------------------

def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt_bytes, n=16384, r=8, p=1)
    return f"{salt_bytes.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=bytes.fromhex(salt_hex), n=16384, r=8, p=1
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def count_users() -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*)::integer AS cnt FROM users;")
            return int(cur.fetchone()["cnt"])


def create_user(
    username: str,
    password: str,
    *,
    role: str = "member",
    workspace: str = "default",
) -> dict[str, Any]:
    clean_user = (username or "").strip().lower()
    if len(clean_user) < 2 or len(password or "") < 6:
        raise ValueError("Username must be >= 2 chars and password >= 6 chars.")
    pw_hash = _hash_password(password)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (username, password_hash, role, workspace)
                    VALUES (%(username)s, %(password_hash)s, %(role)s, %(workspace)s)
                    RETURNING id, username, role, workspace, created_at;
                    """,
                    {
                        "username": clean_user,
                        "password_hash": pw_hash,
                        "role": role,
                        "workspace": (workspace or config.DEFAULT_WORKSPACE).strip(),
                    },
                )
                return dict(cur.fetchone())


def authenticate_user(username: str, password: str) -> Optional[dict[str, Any]]:
    clean_user = (username or "").strip().lower()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, username, password_hash, role, workspace, created_at
                FROM users
                WHERE username = %(username)s;
                """,
                {"username": clean_user},
            )
            row = cur.fetchone()
    if row is None or not _verify_password(password or "", row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "workspace": row["workspace"],
        "created_at": row["created_at"],
    }


def create_session(user_id: int, ttl_hours: int = 168) -> str:
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO sessions (token_hash, user_id, expires_at)
                    VALUES (
                        %(token_hash)s,
                        %(user_id)s,
                        NOW() + (%(ttl_hours)s::text || ' hours')::interval
                    );
                    """,
                    {"token_hash": token_hash, "user_id": int(user_id), "ttl_hours": int(ttl_hours)},
                )
    return raw_token


def get_user_by_session_token(raw_token: str) -> Optional[dict[str, Any]]:
    if not raw_token:
        return None
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT u.id, u.username, u.role, u.workspace, u.created_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = %(token_hash)s
                  AND s.expires_at > NOW();
                """,
                {"token_hash": token_hash},
            )
            row = cur.fetchone()
            return dict(row) if row else None


def delete_session(raw_token: str) -> None:
    if not raw_token:
        return
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM sessions WHERE token_hash = %(token_hash)s;",
                    {"token_hash": token_hash},
                )
