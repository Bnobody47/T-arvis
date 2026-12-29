"""Saved chats. Messages keep references to sources, never the document text itself."""

from __future__ import annotations

from typing import Any, Optional

from psycopg.types.json import Jsonb

from tarvis.core import config
from tarvis.db.passages import get_all_chunks_for_document, get_chunks_by_ids, plain_passage
from tarvis.db.pool import get_connection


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


def _same_place(ref: dict[str, Any], chunks: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The passage that now stands where a saved source pointed: same page, then clause, then position."""
    on_page = [c for c in chunks if c["page_number"] == ref.get("page_number")]
    clause = ref.get("clause_number")
    same_clause = [c for c in on_page if clause and c["clause_number"] == clause]
    if not on_page:
        return None
    position = ref.get("chunk_index") or 0
    return plain_passage(min(same_clause or on_page, key=lambda c: abs(c["chunk_index"] - position)))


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
    # Reading a file again gives its passages new ids. The document is still there, so find the same place.
    moved = {
        int(s["document_id"])
        for msg in msgs
        for s in msg.get("sources") or []
        if s.get("document_id") is not None and s.get("chunk_id") not in live
    }
    current = {document_id: get_all_chunks_for_document(document_id, workspace) for document_id in moved}

    for msg in msgs:
        raw_sources = msg.get("sources")
        if not raw_sources:
            continue
        hydrated_list: list[dict[str, Any]] = []
        for s in raw_sources:
            cid = s.get("chunk_id")
            live_chunk = live.get(int(cid)) if cid is not None else None
            if live_chunk is None:
                live_chunk = _same_place(s, current.get(s.get("document_id")) or [])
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
    owner_user_id: Optional[int] = None,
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
                  AND (%(owner)s::integer IS NULL OR c.owner_user_id = %(owner)s::integer)
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                LIMIT %(limit)s::integer;
                """,
                {"limit": int(limit), "workspace": workspace, "owner": owner_user_id},
            )
            return [dict(row) for row in cur.fetchall()]


def get_conversation_with_messages(
    conversation_id: int,
    workspace: Optional[str] = None,
    owner_user_id: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single conversation and re-hydrate authorized live message sources."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, title, document_id, workspace, owner_user_id, created_at, updated_at
                FROM conversations
                WHERE id = %(conversation_id)s::integer
                  AND (%(workspace)s::text IS NULL OR workspace = %(workspace)s::text)
                  AND (%(owner)s::integer IS NULL OR owner_user_id = %(owner)s::integer);
                """,
                {"conversation_id": int(conversation_id), "workspace": workspace, "owner": owner_user_id},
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
    replace_last_answer: bool = False,
) -> dict[str, Any]:
    """Append a message storing only lightweight source refs (never full source text)."""
    source_refs = _to_source_refs(sources)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                if replace_last_answer:
                    cur.execute(
                        """
                        DELETE FROM messages WHERE role = 'assistant' AND id = (
                            SELECT MAX(id) FROM messages WHERE conversation_id = %s
                        );
                        """,
                        (int(conversation_id),),
                    )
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
    owner_user_id: Optional[int] = None,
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
                      AND (%(owner)s::integer IS NULL OR owner_user_id = %(owner)s::integer)
                    RETURNING id;
                    """,
                    {"conversation_id": int(conversation_id), "workspace": workspace, "owner": owner_user_id},
                )
                return cur.fetchone() is not None
