"""FastAPI backend for keyword-only PDF search (PostgreSQL Full-Text Search)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import ai_service
import config
import db
from pdf_utils import (
    FileTooLargeError,
    PDFProcessingError,
    compute_sha256,
    extract_and_chunk_pdf,
    validate_pdf_bytes,
    validate_pdf_extension,
)

UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB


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
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate, deduplicate, extract page-by-page, chunk, and store a PDF."""
    try:
        # Reject non-.pdf filenames before reading the body.
        validate_pdf_extension(file.filename)
        file_bytes = await _read_upload_with_limit(file, config.MAX_FILE_SIZE_BYTES)
        safe_filename = validate_pdf_bytes(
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
            detail="This PDF has already been uploaded.",
        )

    try:
        page_count, chunks = extract_and_chunk_pdf(
            file_bytes,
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
            file_hash=file_hash,
            file_size=len(file_bytes),
            page_count=page_count,
            chunks=chunks,
            embeddings=embeddings,
        )
    except db.DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This PDF has already been uploaded.",
        ) from exc

    return {
        "mode": config.SEARCH_MODE,
        "document": document,
        "chunks_created": document["chunk_count"],
    }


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

    results = db.search_chunks_keyword(
        query=cleaned_query,
        limit=top_k,
        document_id=payload.document_id,
    )

    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    if use_ai:
        return ai_service.answer_with_ollama(query=cleaned_query, passages=results)

    return {
        "mode": "keyword",
        "query": cleaned_query,
        "results": results,
    }
