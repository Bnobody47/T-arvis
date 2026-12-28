"""FastAPI backend for keyword-only PDF search (PostgreSQL Full-Text Search)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import re
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import ai_service
import config
import db
import fact_extractor
from doc_utils import (
    FileTooLargeError,
    PDFProcessingError,
    compute_sha256,
    extract_and_chunk_document_report,
    infer_document_scope_from_query,
    strip_document_scope_phrase,
    validate_document_bytes,
    validate_document_extension,
)
from pdf_utils import contains_ethiopic

_OVERVIEW_QUERY_RE = re.compile(
    r"(?:\b(?:summary|summarize|summarise|overview|about\s+this\s+(?:doc|document|pdf|file)|"
    r"main\s+topic|what\s+is\s+this\s+(?:doc|document|pdf|file)\s+about)\b|"
    r"ማጠቃለያ|ስለ\s*ሰነዱ|አጠቃላይ\s*መረጃ)",
    re.IGNORECASE,
)
_FALLBACK_CONTACT_QUERY_RE = re.compile(
    r"(?:\b(?:name|phone|phoen|fone|tel|telephone|mobile|cell|whatsapp|"
    r"email|e-?mail|mail|contact|linkedin|github|portfolio|website|url|link)\b|"
    r"ስም|ስልክ|ቁጥር|ኢሜይል|ኢሜል|አድራሻ|እውቂያ)",
    re.IGNORECASE,
)
_EXPLICIT_FILE_SCOPE_RE = re.compile(
    r"(?:\b(?:in|from|inside)\s+(?:the\s+)?[a-z0-9_.\- ]{2,40}\s+(?:file|doc|docx|pdf|document|contract|manual|agreement)\b|"
    r"በ.{1,30}(?:ሰነድ|ፋይል|ውል))",
    re.IGNORECASE,
)

UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class SearchRequest(BaseModel):
    query: str = Field(..., description="Keywords or natural-language question.")
    document_id: Optional[int] = Field(
        default=None,
        description="Optional document ID filter (reserved for single-file search).",
    )
    limit: Optional[int] = Field(
        default=None,
        ge=1,
        le=50,
        description="Maximum number of ranked passages to return (defaults to SEARCH_TOP_K).",
    )
    use_ai: Optional[bool] = Field(
        default=None,
        description="Override SEARCH_MODE per request (true = hybrid + Ollama answer, false = keyword only).",
    )
    history: Optional[list[ChatMessage]] = Field(
        default=None,
        description="Optional recent chat messages for multi-turn follow-up questions in AI mode.",
    )
    conversation_id: Optional[int] = Field(
        default=None,
        description="Optional saved conversation ID to persist user and assistant messages.",
    )
    skip_save_user: bool = Field(
        default=False,
        description="When regenerating the last answer, skip duplicating the user message.",
    )


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default="New chat", max_length=80)
    document_id: Optional[int] = None


async def _read_upload_with_limit(file: UploadFile, max_size_bytes: int) -> bytes:
    """Read an uploaded file incrementally and abort as soon as it exceeds max_size_bytes."""
    buffer = bytearray()
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_size_bytes:
            raise FileTooLargeError(max(1, max_size_bytes // (1024 * 1024)))
    return bytes(buffer)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize PostgreSQL FTS tables and indexes cleanly on startup."""
    db.init_db()
    yield


app = FastAPI(
    title="PDF Search API",
    description="Deterministic keyword-only PDF search powered by PyMuPDF and PostgreSQL FTS.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health and active search mode."""
    return {"status": "ok", "mode": config.SEARCH_MODE}


@app.get("/ai/status")
def ai_status() -> dict[str, Any]:
    """Report optional Ollama availability without affecting /health."""
    if not config.is_ai_mode():
        return {
            "enabled": False,
            "hybrid_search": False,
            "vector_search": False,
            "model": config.OLLAMA_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "ollama": None,
        }
    return {
        "enabled": True,
        "llm_answers": config.ENABLE_LLM_ANSWERS,
        "hybrid_search": config.is_hybrid_search_enabled(),
        "vector_search": config.ENABLE_VECTOR_SEARCH,
        "model": config.OLLAMA_MODEL if config.ENABLE_LLM_ANSWERS else None,
        "embedding_model": config.EMBEDDING_MODEL,
        "ollama": ai_service.check_ollama_status(),
    }


@app.get("/embeddings/status")
def embeddings_status() -> dict[str, Any]:
    """Return indexing counts for Option A local BYTEA embeddings."""
    if not config.is_hybrid_search_enabled():
        return {
            "enabled": False,
            "model": config.EMBEDDING_MODEL,
            "total_chunks": 0,
            "embedded_chunks": 0,
            "missing_chunks": 0,
        }
    stats = db.get_embedding_stats(config.EMBEDDING_MODEL)
    return {"enabled": True, **stats}


@app.post("/embeddings/backfill")
def backfill_embeddings() -> dict[str, Any]:
    """Generate missing nomic-embed-text vectors for already-uploaded documents."""
    if not config.is_hybrid_search_enabled():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Hybrid search is not enabled. Set SEARCH_MODE=ai and ENABLE_HYBRID_SEARCH=true.",
        )

    model = config.EMBEDDING_MODEL
    indexed_now = 0
    try:
        while True:
            missing = db.get_unembedded_chunks(model, limit=config.EMBEDDING_BATCH_SIZE * 4)
            if not missing:
                break
            texts = [str(row["content"]) for row in missing]
            vectors = ai_service.generate_embeddings(texts, is_query=False)
            pairs = [(int(row["id"]), vec) for row, vec in zip(missing, vectors)]
            indexed_now += db.save_chunk_embeddings(pairs, model_name=model)
    except ai_service.OllamaError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    stats = db.get_embedding_stats(model)
    return {"indexed_now": indexed_now, **stats}


@app.get("/documents")
def get_documents() -> dict[str, list[dict[str, Any]]]:
    """List uploaded PDFs ordered newest first."""
    return {"documents": db.list_documents()}


@app.delete("/documents/{document_id}")
def remove_document(document_id: int) -> dict[str, Any]:
    """Delete an uploaded document and cascade-delete all of its chunks."""
    deleted = db.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return {"deleted": True, "id": document_id}


@app.get("/conversations")
def get_conversations() -> dict[str, list[dict[str, Any]]]:
    """List saved chat threads newest first."""
    return {"conversations": db.list_conversations()}


@app.post("/conversations", status_code=status.HTTP_201_CREATED)
def new_conversation(payload: Optional[CreateConversationRequest] = None) -> dict[str, Any]:
    """Create a new persistent chat thread."""
    title = payload.title if payload and payload.title else "New chat"
    doc_id = payload.document_id if payload else None
    return {"conversation": db.create_conversation(title=title, document_id=doc_id)}


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: int) -> dict[str, Any]:
    """Return a saved conversation and its ordered message history."""
    conv = db.get_conversation_with_messages(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return conv


@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: int) -> dict[str, Any]:
    """Delete a saved chat thread and cascade-delete its messages."""
    deleted = db.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return {"deleted": True, "id": conversation_id}


@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate, deduplicate, extract page-by-page, chunk, and store PDF or Word docs."""
    try:
        # Reject unsupported extensions before reading the body.
        validate_document_extension(file.filename)
        file_bytes = await _read_upload_with_limit(file, config.MAX_FILE_SIZE_BYTES)
        safe_filename, file_type = validate_document_bytes(
            file.filename,
            file_bytes,
            max_size_bytes=config.MAX_FILE_SIZE_BYTES,
        )
    except PDFProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    finally:
        await file.close()

    file_hash = compute_sha256(file_bytes)
    if db.document_exists_by_hash(file_hash):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document has already been uploaded.",
        )

    try:
        page_count, chunks, extraction_report = extract_and_chunk_document_report(
            file_bytes,
            file_type=file_type,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
    except PDFProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # Generate embeddings automatically for Option A hybrid search or opt-in pgvector.
    # If Ollama is temporarily offline in Option A hybrid mode, upload still succeeds
    # and the user can click "Index" later to backfill vectors.
    embeddings: Optional[list[list[float]]] = None
    embedding_model: Optional[str] = None
    embedding_warning: Optional[str] = None
    if config.is_vector_search_enabled():
        embedding_model = config.EMBEDDING_MODEL
        embeddings = ai_service.generate_embeddings(
            [str(chunk["content"]) for chunk in chunks],
            is_query=False,
        )
    elif config.is_hybrid_search_enabled():
        embedding_model = config.EMBEDDING_MODEL
        try:
            embeddings = ai_service.generate_embeddings(
                [str(chunk["content"]) for chunk in chunks],
                is_query=False,
            )
        except ai_service.OllamaError as exc:
            embeddings = None
            embedding_warning = str(exc)

    try:
        document = db.save_document_with_chunks(
            filename=safe_filename,
            file_type=file_type,
            file_hash=file_hash,
            file_size=len(file_bytes),
            page_count=page_count,
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=embedding_model,
        )
    except db.DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document has already been uploaded.",
        ) from exc

    payload: dict[str, Any] = {
        "mode": config.SEARCH_MODE,
        "document": document,
        "chunks_created": document["chunk_count"],
        "chunks_embedded": document.get("embedded_count", 0),
        "extraction_report": extraction_report,
    }
    if extraction_report.get("warnings"):
        payload["warnings"] = extraction_report["warnings"]
    if embedding_warning:
        payload["embedding_warning"] = embedding_warning
    return payload


def _allows_fallback_context(query: str) -> bool:
    """Allow opening/regex fallback only for overview or explicit contact lookups."""
    cleaned = query or ""
    return bool(
        _OVERVIEW_QUERY_RE.search(cleaned)
        or _FALLBACK_CONTACT_QUERY_RE.search(cleaned)
    )


def _format_ambiguity_message(query: str, ambiguous_docs: list[dict[str, Any]]) -> str:
    names = ", ".join(str(d.get("filename", "")) for d in ambiguous_docs[:5])
    if contains_ethiopic(query or ""):
        return f"ተመሳሳይ ስም ያላቸው ብዙ ሰነዶች አሉ፡ {names}። እባክዎ አንድ ሰነድ መርጠው እንደገና ይጠይቁ።"
    return f"Multiple documents match that name: {names}. Please select one document and ask again."


def _run_hybrid_retrieval(
    cleaned_query: str,
    top_k: int,
    scoped_doc_id: Optional[int],
) -> tuple[list[dict[str, Any]], str, Optional[str]]:
    """Run PostgreSQL FTS and Ollama embedding similarity in parallel, fused via RRF."""
    cand_limit = max(top_k * 2, 10)
    model = config.EMBEDDING_MODEL
    embed_stats = db.get_embedding_stats(model)

    if embed_stats["embedded_chunks"] == 0:
        kw_only = db.search_chunks_keyword(
            query=cleaned_query,
            limit=top_k,
            document_id=scoped_doc_id,
            filter_weak_matches=True,
        )
        for item in kw_only:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        warning = (
            "embeddings_missing"
            if embed_stats["total_chunks"] > 0
            else None
        )
        return kw_only, "keyword", warning

    retrieval_warning: Optional[str] = None
    if embed_stats.get("missing_chunks", 0) > 0:
        retrieval_warning = (
            f"partial_embeddings:{embed_stats['embedded_chunks']}/{embed_stats['total_chunks']}"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        kw_future = pool.submit(
            db.search_chunks_keyword,
            cleaned_query,
            cand_limit,
            scoped_doc_id,
            filter_weak_matches=False,
        )
        emb_future = pool.submit(ai_service.embed_query_cached, cleaned_query)
        kw_results = kw_future.result()
        try:
            q_vector = emb_future.result()
        except ai_service.OllamaError:
            q_vector = None

    if q_vector is None:
        filtered_kw = db.search_chunks_keyword(
            query=cleaned_query,
            limit=top_k,
            document_id=scoped_doc_id,
            filter_weak_matches=True,
        )
        for item in filtered_kw:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        return filtered_kw, "keyword", "embedding_unavailable"

    sem_results = db.search_chunks_semantic(
        query_vector=q_vector,
        model_name=model,
        limit=cand_limit,
        document_id=scoped_doc_id,
        min_score=config.HYBRID_MIN_SEMANTIC_SCORE,
    )

    if not kw_results and not sem_results:
        return [], "keyword", retrieval_warning

    fused = db.fuse_hybrid_results(
        keyword_results=kw_results,
        semantic_results=sem_results,
        limit=top_k,
        rrf_k=config.HYBRID_RRF_K,
        filter_weak_matches=True,
    )
    types = {item.get("match_type") for item in fused}
    if "hybrid" in types or ("keyword" in types and "semantic" in types):
        strategy = "hybrid"
    elif "semantic" in types:
        strategy = "semantic"
    else:
        strategy = "keyword"
    return fused, strategy, retrieval_warning


def _retrieve_passages(
    cleaned_query: str,
    top_k: int,
    requested_document_id: Optional[int],
    *,
    use_ai: bool,
) -> tuple[
    list[dict[str, Any]],
    bool,
    Optional[int],
    Optional[str],
    list[dict[str, Any]],
    str,
    Optional[str],
]:
    """Retrieve strictly scoped knowledge-base passages across PDF and Word docs."""
    docs = db.list_documents()
    docs_by_id = {int(d["id"]): d for d in docs}
    scoped_doc_id = requested_document_id
    ambiguous_docs: list[dict[str, Any]] = []

    if scoped_doc_id is None:
        inferred_id, matched_ambiguous = infer_document_scope_from_query(cleaned_query, docs)
        if inferred_id is not None:
            scoped_doc_id = inferred_id
        elif matched_ambiguous and _EXPLICIT_FILE_SCOPE_RE.search(cleaned_query):
            ambiguous_docs = [
                {"id": int(d["id"]), "filename": str(d["filename"])}
                for d in matched_ambiguous
            ]
            return [], False, None, None, ambiguous_docs, "ambiguous", None

    scoped_filename = (
        str(docs_by_id[int(scoped_doc_id)]["filename"])
        if scoped_doc_id is not None and int(scoped_doc_id) in docs_by_id
        else None
    )
    search_query = (
        strip_document_scope_phrase(cleaned_query, scoped_filename)
        if scoped_filename
        else cleaned_query
    )

    def _run_search(doc_id: Optional[int]) -> tuple[list[dict[str, Any]], str, Optional[str]]:
        if use_ai and config.is_hybrid_search_enabled():
            return _run_hybrid_retrieval(search_query, top_k, doc_id)
        kw_hits = db.search_chunks_keyword(
            query=search_query,
            limit=top_k,
            document_id=doc_id,
            filter_weak_matches=use_ai,
        )
        for item in kw_hits:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        return kw_hits, "keyword", None

    # Never silently widen an explicit or uniquely inferred file scope to all documents.
    results, retrieval_mode, retrieval_warning = _run_search(scoped_doc_id)

    used_fallback_context = False
    if use_ai and not results and _allows_fallback_context(cleaned_query):
        results = db.get_ai_fallback_chunks(
            query=cleaned_query,
            limit=config.AI_MAX_CONTEXT_PASSAGES,
            document_id=scoped_doc_id,
        )
        for item in results:
            item.setdefault("match_type", "fallback")
            item.setdefault("semantic_score", None)
        used_fallback_context = bool(results)
        if used_fallback_context:
            retrieval_mode = "fallback"

    return (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
    )


@app.post("/search")
def search(payload: SearchRequest) -> dict[str, Any]:
    """Search indexed PDF chunks and return ranked highlighted passages."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty.",
        )

    top_k = payload.limit if payload.limit is not None else config.SEARCH_TOP_K
    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    history_dicts = (
        [msg.model_dump() for msg in payload.history]
        if payload.history
        else None
    )
    retrieval_query = (
        ai_service.rewrite_followup_query(cleaned_query, history_dicts)
        if use_ai and history_dicts
        else cleaned_query
    )
    (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
    ) = _retrieve_passages(
        cleaned_query=retrieval_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
    )

    if ambiguous_docs:
        msg = _format_ambiguity_message(cleaned_query, ambiguous_docs)
        return {
            "mode": "ai" if use_ai else "keyword",
            "retrieval_mode": retrieval_mode,
            "retrieval_warning": retrieval_warning,
            "scoped_document_id": None,
            "scoped_filename": None,
            "ambiguous_documents": ambiguous_docs,
            "query": cleaned_query,
            "answer_source": "clarification" if use_ai else None,
            "answer": msg if use_ai else None,
            "ai_error": None,
            "used_fallback_context": False,
            "results": [],
        }

    if use_ai:
        response = ai_service.answer_with_ollama(
            query=cleaned_query,
            passages=results,
            used_fallback_context=used_fallback_context,
            scoped=scoped_doc_id is not None,
            history=history_dicts,
        )
        response["retrieval_mode"] = retrieval_mode
        response["retrieval_warning"] = retrieval_warning
        response["scoped_document_id"] = scoped_doc_id
        response["scoped_filename"] = scoped_filename
        response["ambiguous_documents"] = []
        return response

    return {
        "mode": "keyword",
        "retrieval_mode": retrieval_mode,
        "retrieval_warning": retrieval_warning,
        "scoped_document_id": scoped_doc_id,
        "scoped_filename": scoped_filename,
        "ambiguous_documents": [],
        "query": cleaned_query,
        "results": results,
    }


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _make_chat_title(question: str) -> str:
    clean = " ".join(question.split()).strip()
    if len(clean) <= 52:
        return clean
    return clean[:52].rsplit(" ", 1)[0].strip() + "…"


@app.post("/chat/stream")
def chat_stream(payload: SearchRequest) -> StreamingResponse:
    """Stream RAG answer tokens as NDJSON right after returning retrieved sources."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty.",
        )

    history_dicts = (
        [msg.model_dump() for msg in payload.history]
        if payload.history
        else None
    )
    conv_id = payload.conversation_id
    if conv_id is not None:
        existing_conv = db.get_conversation_with_messages(conv_id)
        if existing_conv is None:
            conv_id = None
        else:
            if not payload.skip_save_user:
                db.append_message(conv_id, "user", cleaned_query)
            if existing_conv["title"] == "New chat" and not existing_conv["messages"]:
                db.update_conversation_title(conv_id, _make_chat_title(cleaned_query))

    top_k = payload.limit if payload.limit is not None else config.SEARCH_TOP_K
    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    retrieval_query = (
        ai_service.rewrite_followup_query(cleaned_query, history_dicts)
        if use_ai and history_dicts
        else cleaned_query
    )
    (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
    ) = _retrieve_passages(
        cleaned_query=retrieval_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
    )

    def _event_stream() -> Iterator[str]:
        direct_answer = (
            fact_extractor.try_direct_contact_answer(cleaned_query, results)
            if use_ai and results
            else None
        )
        use_extractive = use_ai and direct_answer is None and not config.ENABLE_LLM_ANSWERS
        if ambiguous_docs:
            answer_source = "clarification"
        elif direct_answer is not None:
            answer_source = "direct"
        elif use_extractive:
            answer_source = "extractive"
        elif use_ai:
            answer_source = "ollama"
        else:
            answer_source = "keyword"

        yield _ndjson_line(
            {
                "type": "meta",
                "mode": "ai" if use_ai else "keyword",
                "retrieval_mode": retrieval_mode,
                "retrieval_warning": retrieval_warning,
                "scoped_document_id": scoped_doc_id,
                "scoped_filename": scoped_filename,
                "ambiguous_documents": ambiguous_docs,
                "query": cleaned_query,
                "model": config.OLLAMA_MODEL if (use_ai and config.ENABLE_LLM_ANSWERS) else None,
                "answer_source": answer_source,
                "used_fallback_context": used_fallback_context,
                "conversation_id": conv_id,
                "results": results,
            }
        )

        collected_tokens: list[str] = []
        stream_err: Optional[str] = None

        if ambiguous_docs:
            clarify = _format_ambiguity_message(cleaned_query, ambiguous_docs)
            collected_tokens.append(clarify)
            yield _ndjson_line({"type": "token", "text": clarify})
            if conv_id is not None:
                db.append_message(
                    conv_id,
                    "assistant",
                    clarify,
                    mode="ai" if use_ai else "keyword",
                    sources=[],
                )
            yield _ndjson_line({"type": "done"})
            return

        if not use_ai:
            kw_summary = (
                f"Found {len(results)} matching {'passage' if len(results) == 1 else 'passages'}."
                if results
                else ai_service.build_no_match_message(
                    cleaned_query, scoped=scoped_doc_id is not None
                )
            )
            if conv_id is not None:
                db.append_message(
                    conv_id,
                    "assistant",
                    kw_summary,
                    mode="keyword",
                    sources=results,
                )
            yield _ndjson_line({"type": "done"})
            return

        if not results:
            no_match = ai_service.build_no_match_message(
                cleaned_query, scoped=scoped_doc_id is not None
            )
            collected_tokens.append(no_match)
            yield _ndjson_line({"type": "token", "text": no_match})
        elif direct_answer is not None:
            collected_tokens.append(direct_answer)
            yield _ndjson_line({"type": "token", "text": direct_answer})
        elif use_extractive:
            extractive = ai_service.build_extractive_answer(
                cleaned_query, results, scoped=scoped_doc_id is not None
            )
            collected_tokens.append(extractive)
            yield _ndjson_line({"type": "token", "text": extractive})
        else:
            try:
                for token in ai_service.stream_answer(
                    query=cleaned_query,
                    passages=results,
                    history=history_dicts,
                ):
                    collected_tokens.append(token)
                    yield _ndjson_line({"type": "token", "text": token})
            except ai_service.OllamaError as exc:
                stream_err = str(exc)
                yield _ndjson_line({"type": "error", "error": stream_err})

        if conv_id is not None:
            final_text = "".join(collected_tokens).strip()
            if not final_text:
                final_text = (
                    "Could not generate an answer right now — here are the matching passages."
                    if results
                    else (stream_err or ai_service.NO_MATCH_ANSWER)
                )
            db.append_message(
                conv_id,
                "assistant",
                final_text,
                mode="ai",
                sources=results,
                ai_error=stream_err,
            )

        yield _ndjson_line({"type": "done"})

    return StreamingResponse(
        _event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
