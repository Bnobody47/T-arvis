"""FastAPI backend for keyword-only PDF search (PostgreSQL Full-Text Search)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
import json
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
    extract_and_chunk_document,
    infer_document_id_from_query,
    validate_document_bytes,
    validate_document_extension,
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
        description="Override SEARCH_MODE per request (true = FTS + Ollama answer, false = keyword only).",
    )
    history: Optional[list[ChatMessage]] = Field(
        default=None,
        description="Optional recent chat messages for multi-turn follow-up questions in AI mode.",
    )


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
            "vector_search": False,
            "model": config.OLLAMA_MODEL,
            "ollama": None,
        }
    return {
        "enabled": True,
        "vector_search": config.ENABLE_VECTOR_SEARCH,
        "model": config.OLLAMA_MODEL,
        "ollama": ai_service.check_ollama_status(),
    }


@app.get("/documents")
def get_documents() -> dict[str, list[dict[str, Any]]]:
    """List uploaded PDFs ordered newest first."""
    return {"documents": db.list_documents()}


@app.delete("/documents/{document_id}")
def remove_document(document_id: int) -> dict[str, Any]:
    """Delete an uploaded PDF and cascade-delete all of its chunks."""
    deleted = db.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return {"deleted": True, "id": document_id}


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
        page_count, chunks = extract_and_chunk_document(
            file_bytes,
            file_type=file_type,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
    except PDFProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # Embeddings are skipped unless ENABLE_VECTOR_SEARCH=true in AI mode.
    # Simple FTS + Ollama mode (SEARCH_MODE=ai) needs zero embeddings or pgvector.
    embeddings: Optional[list[list[float]]] = None
    if config.is_vector_search_enabled():
        embeddings = ai_service.generate_embeddings([str(chunk["content"]) for chunk in chunks])

    try:
        document = db.save_document_with_chunks(
            filename=safe_filename,
            file_type=file_type,
            file_hash=file_hash,
            file_size=len(file_bytes),
            page_count=page_count,
            chunks=chunks,
            embeddings=embeddings,
        )
    except db.DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document has already been uploaded.",
        ) from exc

    return {
        "mode": config.SEARCH_MODE,
        "document": document,
        "chunks_created": document["chunk_count"],
    }


def _retrieve_passages(
    cleaned_query: str,
    top_k: int,
    requested_document_id: Optional[int],
    *,
    use_ai: bool,
) -> tuple[list[dict[str, Any]], bool, Optional[int]]:
    """Retrieve accurately scoped knowledge-base passages across PDF and Word docs."""
    scoped_doc_id = requested_document_id
    auto_scoped = False

    # If the user explicitly names one document (e.g., "in the workers doc"),
    # scope retrieval to that document first.
    if scoped_doc_id is None:
        inferred_id = infer_document_id_from_query(cleaned_query, db.list_documents())
        if inferred_id is not None:
            scoped_doc_id = inferred_id
            auto_scoped = True

    results = db.search_chunks_keyword(
        query=cleaned_query,
        limit=top_k,
        document_id=scoped_doc_id,
        filter_weak_matches=use_ai,
    )

    # Fall back to all documents only if auto-scoping returned zero hits.
    if not results and auto_scoped:
        scoped_doc_id = None
        results = db.search_chunks_keyword(
            query=cleaned_query,
            limit=top_k,
            document_id=None,
            filter_weak_matches=use_ai,
        )

    used_fallback_context = False
    if use_ai and not results:
        results = db.get_ai_fallback_chunks(
            query=cleaned_query,
            limit=config.AI_MAX_CONTEXT_PASSAGES,
            document_id=scoped_doc_id,
        )
        used_fallback_context = bool(results)

    return results, used_fallback_context, scoped_doc_id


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
    results, used_fallback_context, _scoped_doc_id = _retrieve_passages(
        cleaned_query=cleaned_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
    )

    if use_ai:
        history_dicts = (
            [msg.model_dump() for msg in payload.history]
            if payload.history
            else None
        )
        return ai_service.answer_with_ollama(
            query=cleaned_query,
            passages=results,
            used_fallback_context=used_fallback_context,
            history=history_dicts,
        )

    return {
        "mode": "keyword",
        "query": cleaned_query,
        "results": results,
    }


def _ndjson_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


@app.post("/chat/stream")
def chat_stream(payload: SearchRequest) -> StreamingResponse:
    """Stream RAG answer tokens as NDJSON right after returning retrieved PDF sources."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty.",
        )

    top_k = payload.limit if payload.limit is not None else config.SEARCH_TOP_K
    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    results, used_fallback_context, _scoped_doc_id = _retrieve_passages(
        cleaned_query=cleaned_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
    )

    history_dicts = (
        [msg.model_dump() for msg in payload.history]
        if payload.history
        else None
    )

    def _event_stream() -> Iterator[str]:
        direct_answer = (
            fact_extractor.try_direct_contact_answer(cleaned_query, results)
            if use_ai and results
            else None
        )
        answer_source = "direct" if direct_answer is not None else ("ollama" if use_ai else "keyword")

        yield _ndjson_line(
            {
                "type": "meta",
                "mode": "ai" if use_ai else "keyword",
                "query": cleaned_query,
                "model": config.OLLAMA_MODEL if use_ai else None,
                "answer_source": answer_source,
                "used_fallback_context": used_fallback_context,
                "results": results,
            }
        )

        if not use_ai:
            yield _ndjson_line({"type": "done"})
            return

        if not results:
            yield _ndjson_line({"type": "token", "text": ai_service.NO_MATCH_ANSWER})
            yield _ndjson_line({"type": "done"})
            return

        if direct_answer is not None:
            yield _ndjson_line({"type": "token", "text": direct_answer})
            yield _ndjson_line({"type": "done"})
            return

        try:
            for token in ai_service.stream_answer(
                query=cleaned_query,
                passages=results,
                history=history_dicts,
            ):
                yield _ndjson_line({"type": "token", "text": token})
        except ai_service.OllamaError as exc:
            yield _ndjson_line({"type": "error", "error": str(exc)})
        finally:
            yield _ndjson_line({"type": "done"})

    return StreamingResponse(
        _event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
