"""Shared shape of a passage: the columns every search reads and the dict every caller gets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from tarvis.db.pool import get_connection

PASSAGE_COLUMNS = """c.id, c.document_id, d.filename, d.file_type, c.page_number, c.chunk_index,
            c.content, c.section_title, c.article_number, c.clause_number, c.language,
            c.content_type, c.original_text, c.normalized_text, c.previous_chunk_id,
            c.next_chunk_id, c.extraction_version"""


def passage_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": int(row["id"] if "id" in row else row["chunk_id"]),
        "document_id": int(row["document_id"]),
        "filename": row["filename"],
        "file_type": row["file_type"],
        "page_number": int(row["page_number"]),
        "chunk_index": int(row["chunk_index"]),
        "content": row["content"],
        "section_title": row["section_title"],
        "article_number": row["article_number"],
        "clause_number": row["clause_number"],
        "language": row["language"],
        "content_type": row["content_type"] or "prose",
        "original_text": row["original_text"] or row["content"],
        "normalized_text": row["normalized_text"],
        "previous_chunk_id": row["previous_chunk_id"],
        "next_chunk_id": row["next_chunk_id"],
        "extraction_version": row["extraction_version"],
    }


def plain_passage(row: dict[str, Any], max_chars: int = 380) -> dict[str, Any]:
    """A passage without keyword highlights."""
    content = str(row["content"])
    is_truncated = len(content) > max_chars
    snippet = content[:max_chars].rsplit(" ", 1)[0].strip() + " …" if is_truncated else content
    return {
        **passage_fields(row),
        "highlighted_content": content,
        "snippet": snippet,
        "is_truncated": is_truncated,
        "matched_terms": 0,
        "score": 0.0,
    }


def get_chunks_by_ids(
    chunk_ids: Sequence[int], workspace: Optional[str] = None
) -> dict[int, dict[str, Any]]:
    if not chunk_ids:
        return {}
    with get_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT {PASSAGE_COLUMNS}
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.id = ANY(%(ids)s::integer[])
              AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text);
            """,
            {"ids": [int(cid) for cid in chunk_ids], "workspace": workspace},
        ).fetchall()
    return {int(row["id"]): plain_passage(row) for row in rows}


def get_all_chunks_for_document(
    document_id: int, workspace: Optional[str] = None
) -> list[dict[str, Any]]:
    """Every passage of one document in reading order."""
    with get_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT {PASSAGE_COLUMNS}
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.document_id = %(document_id)s
              AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
            ORDER BY c.page_number, c.chunk_index, c.id;
            """,
            {"document_id": int(document_id), "workspace": workspace},
        ).fetchall()
    return [passage_fields(row) for row in rows]
