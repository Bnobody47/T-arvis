"""Questions, streamed answers and saved chats."""

from __future__ import annotations

from collections.abc import Iterator
import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from tarvis.ai import service as ai
from tarvis.ai.gate import AssistantBusy, answer_slot
from tarvis.api.deps import CleanText, CurrentUser, OptionalId, QuestionRequest, RecordId, User
from tarvis.core import config
from tarvis.db import conversations, documents
from tarvis.ingestion.pdf import contains_ethiopic
from tarvis.retrieval.pipeline import PreparedQuestion, prepare_question

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class NewConversation(BaseModel):
    title: Optional[CleanText] = Field(default="New chat", max_length=80)
    document_id: OptionalId


@router.get("/conversations")
def list_conversations(user: User) -> dict[str, Any]:
    return {"conversations": conversations.list_conversations(workspace=user.scope, owner_user_id=user.id)}


@router.post("/conversations", status_code=201)
def new_conversation(user: User, payload: Optional[NewConversation] = None) -> dict[str, Any]:
    payload = payload or NewConversation()
    if payload.document_id is not None and documents.get_document(payload.document_id, user.scope) is None:
        raise HTTPException(404, "Document not found.")
    return {
        "conversation": conversations.create_conversation(
            title=payload.title or "New chat",
            document_id=payload.document_id,
            workspace=user.workspace,
            owner_user_id=user.id,
        )
    }


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: RecordId, user: User) -> dict[str, Any]:
    conv = conversations.get_conversation_with_messages(conversation_id, user.scope, user.id)
    if conv is None:
        raise HTTPException(404, "Conversation not found.")
    return conv


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: RecordId, user: User) -> dict[str, Any]:
    if not conversations.delete_conversation(conversation_id, user.scope, user.id):
        raise HTTPException(404, "Conversation not found.")
    return {"deleted": True, "id": conversation_id}


def _prepare(payload: QuestionRequest, user: CurrentUser) -> PreparedQuestion:
    query = payload.query.strip()
    if not query:
        raise HTTPException(400, "Search query cannot be empty.")
    return prepare_question(
        query,
        use_ai=payload.use_ai if payload.use_ai is not None else config.is_ai_mode(),
        top_k=payload.limit or config.SEARCH_TOP_K,
        document_id=payload.document_id,
        workspace=user.scope,
        history=[m.model_dump() for m in payload.history] if payload.history else None,
    )


def _ambiguity_message(question: PreparedQuestion) -> str:
    names = ", ".join(d["filename"] for d in question.retrieval.ambiguous_documents[:5])
    if contains_ethiopic(question.query):
        return f"ተመሳሳይ ስም ያላቸው ብዙ ሰነዶች አሉ፡ {names}። እባክዎ አንድ ሰነድ መርጠው እንደገና ይጠይቁ።"
    return f"Multiple documents match that name: {names}. Please select one document and ask again."


def _common_fields(question: PreparedQuestion) -> dict[str, Any]:
    r = question.retrieval
    return {
        "mode": "ai" if question.use_ai else "keyword",
        "query": question.query,
        "retrieval_mode": r.mode,
        "retrieval_warning": r.warning,
        "scoped_document_id": r.scoped_document_id,
        "scoped_filename": r.scoped_filename,
        "ambiguous_documents": r.ambiguous_documents,
        "used_fallback_context": r.used_fallback_context,
        "results": r.results,
    }


@router.post("/search")
def search(payload: QuestionRequest, user: User) -> dict[str, Any]:
    question = _prepare(payload, user)
    fields = _common_fields(question)
    if question.retrieval.ambiguous_documents:
        return {
            **fields,
            "status": "ambiguous",
            "answer_source": "clarification" if question.use_ai else None,
            "answer": _ambiguity_message(question) if question.use_ai else None,
            "ai_error": None,
        }
    if not question.use_ai:
        return fields
    try:
        with answer_slot(user.id):
            answer = ai.answer_with_ollama(
                query=question.query,
                passages=question.retrieval.results,
                used_fallback_context=question.retrieval.used_fallback_context,
                scoped=question.scoped,
                history=question.history,
                dependency_info=question.dependency,
            )
    except AssistantBusy as exc:
        raise HTTPException(429, str(exc)) from exc
    response = {**fields, **answer}
    if question.retrieval.conflicts:
        response["conflicting_versions"] = question.retrieval.conflicts
    if config.ENABLE_RAG_DEBUG:
        response["debug"] = question.debug_info(answer.get("usage"))
    return response


def _chat_title(question: str) -> str:
    clean = " ".join(question.split())
    return clean if len(clean) <= 52 else clean[:52].rsplit(" ", 1)[0].strip() + "…"


def _line(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


@router.post("/chat/stream")
def chat_stream(payload: QuestionRequest, user: User) -> StreamingResponse:
    """Answer as newline-delimited JSON events: meta, token..., error?, done."""
    conv_id = payload.conversation_id
    conv = None
    if conv_id is not None:
        conv = conversations.get_conversation_with_messages(conv_id, user.scope, user.id)
        if conv is None:
            raise HTTPException(404, "Conversation not found.")
    question = _prepare(payload, user)
    if conv is not None:
        if not payload.skip_save_user:
            conversations.append_message(conv_id, "user", question.query)
        if conv["title"] == "New chat" and not conv["messages"]:
            conversations.update_conversation_title(conv_id, _chat_title(question.query))
    return StreamingResponse(
        _answer_events(question, conv_id, user.id, is_retry=payload.skip_save_user),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _answer_events(
    question: PreparedQuestion, conv_id: Optional[int], user_id: Optional[int], *, is_retry: bool = False
) -> Iterator[str]:
    r = question.retrieval
    llm = question.use_ai and config.ENABLE_LLM_ANSWERS

    def save(text: str, *, sources: list[dict[str, Any]], error: Optional[str] = None) -> None:
        if conv_id is not None:
            conversations.append_message(
                conv_id,
                "assistant",
                text,
                mode="ai" if question.use_ai else "keyword",
                sources=sources,
                ai_error=error,
                replace_last_answer=is_retry,
            )

    if r.ambiguous_documents:
        source, fixed_text = "clarification", _ambiguity_message(question)
    elif not question.use_ai:
        noun = "passage" if len(r.results) == 1 else "passages"
        source = "keyword"
        fixed_text = (
            f"Found {len(r.results)} matching {noun}."
            if r.results
            else ai.build_no_match_message(question.query, scoped=question.scoped)
        )
    elif not r.results:
        source = "retrieval_empty" if llm else "extractive"
        fixed_text = ai.build_no_match_message(question.query, scoped=question.scoped)
    elif not llm:
        source = "extractive"
        fixed_text = ai.build_extractive_answer(question.query, r.results, scoped=question.scoped)
    else:
        source, fixed_text = "ollama", None

    meta = {
        "type": "meta",
        **_common_fields(question),
        "model": config.OLLAMA_MODEL if llm else None,
        "answer_source": source,
        "conversation_id": conv_id,
    }
    if config.ENABLE_RAG_DEBUG:
        meta["debug"] = question.debug_info()
    yield _line(meta)

    if fixed_text is not None:
        # The interface writes its own line for exact-word results.
        if source != "keyword":
            yield _line({"type": "token", "text": fixed_text})
        save(fixed_text, sources=r.results)
        yield _line({"type": "done", "usage": None})
        return

    parts: list[str] = []
    error: Optional[str] = None
    usage: Optional[dict[str, Any]] = None
    try:
        with answer_slot(user_id):
            for event in ai.stream_answer_events(
                query=question.query,
                passages=r.results,
                history=question.history,
                dependency_info=question.dependency,
            ):
                if event["type"] == "token":
                    parts.append(str(event["text"]))
                    yield _line({"type": "token", "text": parts[-1]})
                elif event["type"] == "usage":
                    usage = {k: v for k, v in event.items() if k != "type"}
                    if usage.get("incomplete"):
                        error = "Response was incomplete (stopped early or reached length limit)."
                        yield _line({"type": "error", "error": error})
    except (ai.OllamaError, AssistantBusy) as exc:
        error = str(exc)
        yield _line({"type": "error", "error": error})
    except Exception:
        # The response has already started, so an error page is no longer possible.
        log.exception("answer failed")
        error = "Something went wrong while writing the answer. Please try again."
        yield _line({"type": "error", "error": error})

    withheld = usage.get("validation_reason") if usage and usage.get("withheld") else None
    save(
        "".join(parts).strip()
        or "Could not generate an answer right now — here are the matching passages.",
        sources=r.results,
        error=error or withheld,
    )
    yield _line({"type": "done", "usage": usage})
