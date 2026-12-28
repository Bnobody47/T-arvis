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
import os
import re
import threading
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

import config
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
                cur.execute("DROP TABLE IF EXISTS messages CASCADE;")
                cur.execute("DROP TABLE IF EXISTS conversations CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunk_embeddings_local CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunk_embeddings CASCADE;")
                cur.execute("DROP TABLE IF EXISTS chunks CASCADE;")
                cur.execute("DROP TABLE IF EXISTS documents CASCADE;")
    invalidate_vector_cache()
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
    embedding_model: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically insert a document, its chunks, and optional local/pgvector embeddings."""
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

                    if embeddings is not None and len(embeddings) != len(chunks):
                        raise ValueError("embeddings length must match chunks length.")

                    if embeddings is not None and chunks:
                        chunk_ids: list[int] = []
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
                    result["embedded_count"] = len(embeddings) if embeddings is not None else 0
                    invalidate_vector_cache()
                    return result
    except UniqueViolation as exc:
        raise DuplicateDocumentError("This document has already been uploaded.") from exc


def delete_document(document_id: int) -> bool:
    """Delete a document (cascading its chunks & embeddings). Returns True if removed."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE id = %(document_id)s RETURNING id;",
                    {"document_id": document_id},
                )
                deleted = cur.fetchone() is not None
    if deleted:
        invalidate_vector_cache()
    return deleted


def _search_chunks_bilingual(
    cleaned_query: str,
    amharic_terms: list[str],
    english_query: str,
    limit: int,
    document_id: Optional[int],
    filter_weak_matches: bool,
) -> list[dict[str, Any]]:
    """Search Amharic and mixed Amharic+English content cleanly.

    Combines:
    - PostgreSQL 'english' FTS for Latin tokens (stemming & stop words)
    - PostgreSQL 'simple' FTS for exact Ethiopic tokens (Ethiopic punctuation stripped)
    - Parameterized ILIKE substring match for Amharic terms so morphological forms
      (e.g. 'ቤት' matching 'ቤቶች' / 'ከቤቱ', 'ፈቃድ' matching 'ፈቃዱ') are found.
    """
    params: dict[str, Any] = {
        "english_query": english_query,
        "simple_query": " ".join(amharic_terms),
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
        for idx, term in enumerate(amharic_terms):
            pkey = f"am_rx_{idx}"
            params[pkey] = ethiopic_morphology_regex(term)
            match_clauses.append(f"c.content ~ %({pkey})s::text")
            hit_sum_parts.append(
                f"(CASE WHEN c.content ~ %({pkey})s::text THEN 1 ELSE 0 END)"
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
                )::tsquery AS tsq_simple
        )
        SELECT
            c.id,
            c.document_id,
            d.filename,
            d.file_type,
            c.page_number,
            c.chunk_index,
            c.content,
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
            ) AS score,
            ({matched_terms_expr})::integer AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE ({where_match})
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = _highlight_ethiopic_terms(row["highlighted_content"], amharic_terms)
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
        )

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


def get_embedding_stats(model_name: str) -> dict[str, Any]:
    """Return total/embedded/missing chunk counts for the local embedding store."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*)::integer AS cnt FROM chunks;")
            total = int(cur.fetchone()["cnt"])
            cur.execute(
                """
                SELECT COUNT(*)::integer AS cnt
                FROM chunk_embeddings_local
                WHERE model_name = %(model_name)s::text;
                """,
                {"model_name": model_name},
            )
            embedded = int(cur.fetchone()["cnt"])
    return {
        "model": model_name,
        "total_chunks": total,
        "embedded_chunks": embedded,
        "missing_chunks": max(0, total - embedded),
    }


def _load_vector_cache(model_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and cache all normalized chunk vectors for `model_name` as a NumPy matrix."""
    with _VECTOR_CACHE_LOCK:
        if (
            _VECTOR_CACHE["model_name"] == model_name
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
                ORDER BY e.chunk_id ASC;
                """,
                {"model_name": model_name},
            )
            rows = cur.fetchall()

    if not rows:
        empty_ids = np.empty(0, dtype=np.int64)
        empty_mat = np.empty((0, 0), dtype=np.float32)
        with _VECTOR_CACHE_LOCK:
            _VECTOR_CACHE["model_name"] = model_name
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
        _VECTOR_CACHE["model_name"] = model_name
        _VECTOR_CACHE["chunk_ids"] = chunk_ids
        _VECTOR_CACHE["doc_ids"] = doc_ids
        _VECTOR_CACHE["matrix"] = matrix

    return chunk_ids, doc_ids, matrix


def get_chunks_by_ids(chunk_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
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
                    c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ANY(%(chunk_ids)s::integer[]);
                """,
                {"chunk_ids": ids_list},
            )
            rows = cur.fetchall()
    return {int(row["id"]): _format_fallback_row(row) for row in rows}


def search_chunks_semantic(
    query_vector: Sequence[float],
    model_name: str,
    limit: int = 10,
    document_id: Optional[int] = None,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Fast in-memory NumPy cosine similarity search over cached normalized vectors."""
    if limit <= 0:
        return []

    chunk_ids, doc_ids, matrix = _load_vector_cache(model_name)
    if matrix.size == 0:
        return []

    q_vec = _normalize_vector(query_vector)
    if q_vec.shape[0] != matrix.shape[1]:
        return []

    if document_id is not None:
        mask = doc_ids == int(document_id)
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
    hydrated = get_chunks_by_ids(selected_ids)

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
# Persistent chat conversations & messages
# ---------------------------------------------------------------------------

def create_conversation(
    title: str = "New chat",
    document_id: Optional[int] = None,
) -> dict[str, Any]:
    """Create a new chat conversation record."""
    clean_title = (title or "New chat").strip()[:80] or "New chat"
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO conversations (title, document_id)
                    VALUES (%(title)s, %(document_id)s)
                    RETURNING id, title, document_id, created_at, updated_at;
                    """,
                    {"title": clean_title, "document_id": document_id},
                )
                row = dict(cur.fetchone())
                row["message_count"] = 0
                return row


def list_conversations(limit: int = 50) -> list[dict[str, Any]]:
    """List saved chat conversations ordered most recently updated first."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.document_id,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id)::integer AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                LIMIT %(limit)s::integer;
                """,
                {"limit": int(limit)},
            )
            return [dict(row) for row in cur.fetchall()]


def get_conversation_with_messages(conversation_id: int) -> Optional[dict[str, Any]]:
    """Fetch a single conversation and all of its ordered messages."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, title, document_id, created_at, updated_at
                FROM conversations
                WHERE id = %(conversation_id)s::integer;
                """,
                {"conversation_id": int(conversation_id)},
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
    """Append a user or assistant message and bump the conversation's updated_at."""
    from psycopg.types.json import Jsonb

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
                        "sources": Jsonb(sources) if sources is not None else None,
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


def delete_conversation(conversation_id: int) -> bool:
    """Delete a conversation and cascade-delete all of its messages."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM conversations WHERE id = %(conversation_id)s::integer RETURNING id;",
                    {"conversation_id": int(conversation_id)},
                )
                return cur.fetchone() is not None
