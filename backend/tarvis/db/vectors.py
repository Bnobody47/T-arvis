"""Meaning search with pgvector. Every process reads the same index, so results are never stale."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from tarvis.core import config
from tarvis.db.passages import get_chunks_by_ids
from tarvis.db.pool import get_connection


def _literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vec) + "]"


def save_chunk_embeddings(chunk_vectors: Sequence[tuple[int, Sequence[float]]], model_name: str) -> int:
    """Insert or replace vectors. Chunks deleted in the meantime are skipped."""
    expected = int(config.EMBEDDING_DIM)
    for _, vec in chunk_vectors:
        if len(vec) != expected:
            raise ValueError(
                f"Embedding dimension mismatch for {model_name}: got {len(vec)}, expected {expected}."
            )
    if not chunk_vectors:
        return 0
    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunk_vectors (chunk_id, document_id, workspace, model_name, dim, embedding)
            SELECT c.id, c.document_id, d.workspace, %(model)s, %(dim)s, %(vec)s::vector
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.id = %(id)s FOR KEY SHARE OF c
            ON CONFLICT (chunk_id) DO UPDATE SET
                model_name = EXCLUDED.model_name, dim = EXCLUDED.dim,
                embedding = EXCLUDED.embedding, created_at = NOW();
            """,
            [
                {"id": int(cid), "model": model_name, "dim": expected, "vec": _literal(vec)}
                for cid, vec in chunk_vectors
            ],
        )
        return cur.rowcount


def get_unembedded_chunks(document_id: int, model_name: str, limit: int) -> list[dict[str, Any]]:
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT c.id, c.content FROM chunks c
            LEFT JOIN chunk_vectors v
              ON v.chunk_id = c.id AND v.model_name = %(model)s AND v.dim = %(dim)s
            WHERE c.document_id = %(doc)s AND v.chunk_id IS NULL
            ORDER BY c.id LIMIT %(limit)s;
            """,
            {"doc": document_id, "model": model_name, "dim": int(config.EMBEDDING_DIM), "limit": limit},
        ).fetchall()


def documents_missing_vectors(model_name: str, workspace: Optional[str] = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT d.id, d.workspace, d.chunk_count FROM documents d
            WHERE d.chunk_count > 0
              AND (%(ws)s::text IS NULL OR d.workspace = %(ws)s::text)
              AND d.chunk_count > (
                SELECT COUNT(*) FROM chunk_vectors v
                WHERE v.document_id = d.id AND v.model_name = %(model)s AND v.dim = %(dim)s
              );
            """,
            {"ws": workspace, "model": model_name, "dim": int(config.EMBEDDING_DIM)},
        ).fetchall()


def get_vector_coverage(workspace: Optional[str] = None) -> dict[str, Any]:
    """How much of the collection the active embedding model covers."""
    model, dim = config.EMBEDDING_MODEL, int(config.EMBEDDING_DIM)
    with get_connection() as conn:
        total = conn.execute(
            """
            SELECT COALESCE(SUM(chunk_count), 0)::integer AS n FROM documents
            WHERE (%(ws)s::text IS NULL OR workspace = %(ws)s::text);
            """,
            {"ws": workspace},
        ).fetchone()["n"]
        groups = conn.execute(
            """
            SELECT model_name, dim, COUNT(*)::integer AS chunk_count FROM chunk_vectors
            WHERE (%(ws)s::text IS NULL OR workspace = %(ws)s::text)
            GROUP BY model_name, dim ORDER BY chunk_count DESC;
            """,
            {"ws": workspace},
        ).fetchall()
    active = sum(g["chunk_count"] for g in groups if (g["model_name"], g["dim"]) == (model, dim))
    others = [dict(g) for g in groups if (g["model_name"], g["dim"]) != (model, dim)]
    return {
        "model": model,
        "active_model": model,
        "active_dim": dim,
        "total_chunks": total,
        "embedded_chunks": active,
        "missing_chunks": max(0, total - active),
        "incompatible_models": others,
        "has_mismatch": bool(others),
    }


def search_chunks_semantic(
    query_vector: Sequence[float],
    model_name: str,
    limit: int = 10,
    document_id: Optional[int] = None,
    min_score: float = 0.0,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Nearest passages by cosine similarity."""
    if limit <= 0:
        return []
    # The size is written into the SQL so PostgreSQL can match the per-size index.
    dim = len(query_vector)
    distance = f"embedding::vector({dim}) <=> %(q)s::vector({dim})"
    where = [f"dim = {dim}", "model_name = %(model)s"]
    if document_id is not None:
        where.append("document_id = %(doc)s")
    if workspace is not None:
        where.append("workspace = %(ws)s")
    with get_connection() as conn:
        # Keep scanning the index until enough rows pass the workspace filter.
        conn.execute(
            "SELECT set_config('hnsw.iterative_scan', 'strict_order', true), "
            "set_config('hnsw.ef_search', %s, true);",
            (str(min(1000, max(60, limit * 2))),),
        )
        hits = conn.execute(
            f"""
            SELECT chunk_id, 1 - ({distance}) AS score FROM chunk_vectors
            WHERE {" AND ".join(where)} ORDER BY {distance} LIMIT %(limit)s;
            """,
            {
                "q": _literal(query_vector),
                "model": model_name,
                "doc": document_id,
                "ws": workspace,
                "limit": int(limit),
            },
        ).fetchall()
    # A zero vector has no direction, so its similarity is NaN; the comparison drops it.
    kept = [(h["chunk_id"], float(h["score"])) for h in hits if h["score"] >= min_score]
    # Equal scores are ordered by position, so the same question always ranks the same way.
    scores = dict(sorted(kept, key=lambda hit: (-round(hit[1], 6), hit[0])))
    passages = get_chunks_by_ids(list(scores), workspace=workspace)
    return [
        {**passages[cid], "semantic_score": score, "match_type": "semantic"}
        for cid, score in scores.items()
        if cid in passages
    ]
