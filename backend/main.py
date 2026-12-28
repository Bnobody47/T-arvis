"""FastAPI backend for keyword-only PDF search (PostgreSQL Full-Text Search)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import ai_service
import config
import db
import ocr_utils
from query_engine import (
    analyze_question,
    classify_conversation_dependency,
    expand_query_deterministic,
)
from reranker import (
    detect_conflicting_versions,
    expand_neighbor_passages,
    rerank_candidates,
)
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


class AuthRegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    workspace: Optional[str] = Field(default=None, max_length=64)
    role: Literal["admin", "member"] = "member"


class AuthLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


_INDEX_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_index_executor() -> ThreadPoolExecutor:
    global _INDEX_EXECUTOR
    if _INDEX_EXECUTOR is None:
        _INDEX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tarvis-idx")
    return _INDEX_EXECUTOR


def _extract_bearer_token(authorization: Optional[str]) -> str:
    if not authorization:
        return ""
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def get_current_user(
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Enforce bearer-token auth when AUTH_ENABLED=true; default local user otherwise."""
    if not config.AUTH_ENABLED:
        return {
            "id": None,
            "username": "local",
            "role": "admin",
            "workspace": config.DEFAULT_WORKSPACE,
            "auth_enabled": False,
        }
    token = _extract_bearer_token(authorization)
    user = db.get_user_by_session_token(token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {**user, "auth_enabled": True}


def _scope_workspace(user: dict[str, Any]) -> Optional[str]:
    """Return workspace filter for queries (None only when auth is disabled)."""
    if not config.AUTH_ENABLED:
        return None
    return str(user.get("workspace") or config.DEFAULT_WORKSPACE)


def _save_original_file(doc_id: int, file_hash: str, file_type: str, file_bytes: bytes) -> str:
    config.ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    ext = f".{file_type.lower().lstrip('.')}"
    path = config.ORIGINALS_DIR / f"{doc_id}_{file_hash[:12]}{ext}"
    path.write_bytes(file_bytes)
    return str(path)


def _delete_original_file(original_path: Optional[str]) -> None:
    if not original_path:
        return
    try:
        target = Path(original_path).resolve()
        root = config.ORIGINALS_DIR.resolve()
        if str(target).startswith(str(root)) and target.exists():
            target.unlink(missing_ok=True)
    except Exception:
        pass


def _extraction_version_for(file_type: str) -> str:
    return (
        config.PDF_EXTRACTION_VERSION
        if file_type.lower() == "pdf"
        else config.DOCX_EXTRACTION_VERSION
    )


def _run_document_indexing_job(job_id: int, document_id: int) -> None:
    """Idempotent background worker: embeds only chunks missing vectors."""
    db.update_indexing_job(job_id, status="running", increment_attempts=True)
    db.update_document_metadata(document_id, index_status="indexing")
    model = config.EMBEDDING_MODEL
    embedded_total = 0
    try:
        while True:
            missing = db.get_unembedded_chunks_for_document(
                document_id,
                model_name=model,
                limit=max(1, config.EMBEDDING_BATCH_SIZE * 4),
            )
            if not missing:
                break
            texts = [str(row["content"]) for row in missing]
            vectors = ai_service.generate_embeddings(texts, is_query=False)
            pairs = [(int(row["id"]), vec) for row, vec in zip(missing, vectors)]
            embedded_total += db.save_chunk_embeddings(pairs, model_name=model)
        doc = db.get_document(document_id)
        total_chunks = int(doc["chunk_count"]) if doc else embedded_total
        db.update_indexing_job(
            job_id,
            status="completed",
            embedded_chunks=total_chunks,
            error_message="",
        )
        db.update_document_metadata(document_id, index_status="ready")
    except Exception as exc:
        final_status = "partial" if embedded_total > 0 else "failed"
        db.update_indexing_job(
            job_id,
            status=final_status,
            embedded_chunks=embedded_total,
            error_message=str(exc)[:400],
        )
        db.update_document_metadata(document_id, index_status=final_status)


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
    global _INDEX_EXECUTOR
    if _INDEX_EXECUTOR is not None:
        _INDEX_EXECUTOR.shutdown(wait=False)
        _INDEX_EXECUTOR = None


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


@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def auth_register(
    payload: AuthRegisterRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Bootstrap the first admin user, or let an admin create workspace users."""
    existing = db.count_users()
    role = payload.role
    workspace = (payload.workspace or config.DEFAULT_WORKSPACE).strip()
    if existing == 0:
        role = "admin"
    elif config.AUTH_ENABLED:
        token = _extract_bearer_token(authorization)
        caller = db.get_user_by_session_token(token)
        if caller is None or caller["role"] != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access required to register users.",
            )
    try:
        user = db.create_user(
            username=payload.username,
            password=payload.password,
            role=role,
            workspace=workspace,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Unable to create user: {exc}",
        ) from exc
    return {"user": user}


@app.post("/auth/login")
def auth_login(payload: AuthLoginRequest) -> dict[str, Any]:
    """Authenticate with username/password and issue a bearer session token."""
    user = db.authenticate_user(payload.username, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = db.create_session(user["id"], ttl_hours=config.AUTH_SESSION_TTL_HOURS)
    return {"token": token, "user": user}


@app.post("/auth/logout")
def auth_logout(authorization: Optional[str] = Header(default=None)) -> dict[str, bool]:
    token = _extract_bearer_token(authorization)
    if token:
        db.delete_session(token)
    return {"logged_out": True}


@app.get("/auth/me")
def auth_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"user": user}


@app.get("/ai/status")
def ai_status() -> dict[str, Any]:
    """Report optional Ollama & OCR availability without affecting /health."""
    ocr = ocr_utils.get_ocr_status()
    if not config.is_ai_mode():
        return {
            "enabled": False,
            "hybrid_search": False,
            "vector_search": False,
            "auth_enabled": config.AUTH_ENABLED,
            "ocr": ocr,
            "model": config.OLLAMA_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "ollama": None,
        }
    return {
        "enabled": True,
        "llm_answers": config.ENABLE_LLM_ANSWERS,
        "hybrid_search": config.is_hybrid_search_enabled(),
        "vector_search": config.ENABLE_VECTOR_SEARCH,
        "auth_enabled": config.AUTH_ENABLED,
        "ocr": ocr,
        "model": config.OLLAMA_MODEL if config.ENABLE_LLM_ANSWERS else None,
        "embedding_model": config.EMBEDDING_MODEL,
        "ollama": ai_service.check_ollama_status(),
    }


@app.get("/embeddings/status")
def embeddings_status(
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return indexing counts & model compatibility for Option A local BYTEA embeddings."""
    if not config.is_hybrid_search_enabled():
        return {
            "enabled": False,
            "model": config.EMBEDDING_MODEL,
            "total_chunks": 0,
            "embedded_chunks": 0,
            "missing_chunks": 0,
            "has_mismatch": False,
            "incompatible_models": [],
        }
    ws = _scope_workspace(user)
    stats = db.get_embedding_stats(config.EMBEDDING_MODEL, workspace=ws)
    compat = db.get_embedding_compatibility(
        config.EMBEDDING_MODEL,
        expected_dim=config.EMBEDDING_DIM,
        workspace=ws,
    )
    return {"enabled": True, **stats, **compat}


@app.post("/embeddings/backfill")
def backfill_embeddings(
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Generate missing vectors for already-uploaded documents."""
    if not config.is_hybrid_search_enabled():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Hybrid search is not enabled. Set SEARCH_MODE=ai and ENABLE_HYBRID_SEARCH=true.",
        )

    ws = _scope_workspace(user)
    model = config.EMBEDDING_MODEL
    indexed_now = 0
    try:
        if ws is None:
            while True:
                missing = db.get_unembedded_chunks(model, limit=config.EMBEDDING_BATCH_SIZE * 4)
                if not missing:
                    break
                texts = [str(row["content"]) for row in missing]
                vectors = ai_service.generate_embeddings(texts, is_query=False)
                pairs = [(int(row["id"]), vec) for row, vec in zip(missing, vectors)]
                indexed_now += db.save_chunk_embeddings(pairs, model_name=model)
        else:
            for doc in db.list_documents(workspace=ws):
                while True:
                    missing = db.get_unembedded_chunks_for_document(
                        int(doc["id"]), model_name=model, limit=config.EMBEDDING_BATCH_SIZE * 4
                    )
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

    stats = db.get_embedding_stats(model, workspace=ws)
    return {"indexed_now": indexed_now, **stats}


@app.get("/jobs")
def get_jobs(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, list[dict[str, Any]]]:
    """List background indexing jobs visible to the current workspace."""
    return {"jobs": db.list_indexing_jobs(workspace=_scope_workspace(user))}


@app.get("/jobs/{job_id}")
def get_job(job_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    job = db.get_indexing_job(job_id, workspace=_scope_workspace(user))
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return {"job": job}


@app.post("/jobs/{job_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry_job(job_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    job = db.get_indexing_job(job_id, workspace=_scope_workspace(user))
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    if not config.is_hybrid_search_enabled():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Hybrid indexing is not enabled.",
        )
    db.update_indexing_job(job_id, status="pending", error_message="")
    _get_index_executor().submit(_run_document_indexing_job, job_id, int(job["document_id"]))
    return {"job": db.get_indexing_job(job_id, workspace=_scope_workspace(user))}


@app.get("/documents")
def get_documents(
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, list[dict[str, Any]]]:
    """List uploaded documents ordered newest first within the active workspace."""
    return {"documents": db.list_documents(workspace=_scope_workspace(user))}


@app.get("/documents/{document_id}/original")
def download_original_document(
    document_id: int,
    user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """Download the durable original file for an authorized document."""
    doc = db.get_document(document_id, workspace=_scope_workspace(user))
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    original_path = doc.get("original_path")
    if not original_path or not Path(original_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original file is not stored for this document.",
        )
    return FileResponse(path=original_path, filename=str(doc["filename"]))


@app.post("/documents/{document_id}/reprocess")
def reprocess_document(
    document_id: int,
    async_index: bool = Query(default=False),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Re-extract and atomically replace chunks from the stored original (rollback-safe)."""
    ws = _scope_workspace(user)
    doc = db.get_document(document_id, workspace=ws)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    original_path = doc.get("original_path")
    if not original_path or not Path(original_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original file is not available for reprocessing.",
        )

    file_bytes = Path(original_path).read_bytes()
    file_type = str(doc.get("file_type") or "pdf")
    try:
        page_count, chunks, extraction_report = extract_and_chunk_document_report(
            file_bytes,
            file_type=file_type,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
    except PDFProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    embeddings: Optional[list[list[float]]] = None
    embedding_model: Optional[str] = None
    embedding_warning: Optional[str] = None
    index_status = "ready"
    if config.is_hybrid_search_enabled() and not async_index:
        embedding_model = config.EMBEDDING_MODEL
        try:
            embeddings = ai_service.generate_embeddings(
                [str(c["content"]) for c in chunks],
                is_query=False,
            )
        except ai_service.OllamaError as exc:
            embeddings = None
            embedding_warning = str(exc)
            index_status = "pending"
    elif config.is_hybrid_search_enabled() and async_index:
        index_status = "pending"

    updated = db.replace_document_chunks(
        document_id=document_id,
        page_count=page_count,
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=embedding_model,
        extraction_version=_extraction_version_for(file_type),
        index_status=index_status,
        extraction_warnings=extraction_report.get("warnings") or [],
    )
    job = None
    if config.is_hybrid_search_enabled() and async_index:
        job = db.create_indexing_job(
            document_id=document_id,
            total_chunks=len(chunks),
            workspace=str(doc["workspace"]),
        )
        _get_index_executor().submit(_run_document_indexing_job, int(job["id"]), document_id)

    payload: dict[str, Any] = {
        "document": updated,
        "extraction_report": extraction_report,
    }
    if job is not None:
        payload["job"] = job
    if embedding_warning:
        payload["embedding_warning"] = embedding_warning
    return payload


@app.post("/documents/{document_id}/summarize")
def summarize_document(
    document_id: int,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Summarize the entire document in ordered stages across beginning, middle, and end."""
    ws = _scope_workspace(user)
    doc = db.get_document(document_id, workspace=ws)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    chunks = db.get_all_chunks_for_document(document_id, workspace=ws)
    skipped_pages: list[int] = []
    indexed_pages = {int(c["page_number"]) for c in chunks}
    for pno in range(1, int(doc["page_count"]) + 1):
        if pno not in indexed_pages:
            skipped_pages.append(pno)
    try:
        return ai_service.summarize_document_staged(
            filename=str(doc["filename"]),
            chunks=chunks,
            skipped_pages=skipped_pages,
        )
    except ai_service.OllamaError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.delete("/documents/{document_id}")
def remove_document(
    document_id: int,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete an uploaded document, its chunks, vectors, and durable original file."""
    ws = _scope_workspace(user)
    doc = db.get_document(document_id, workspace=ws)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    deleted = db.delete_document(document_id, workspace=ws)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    _delete_original_file(doc.get("original_path"))
    return {"deleted": True, "id": document_id}


@app.get("/conversations")
def get_conversations(
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, list[dict[str, Any]]]:
    """List saved chat threads newest first within the active workspace."""
    return {"conversations": db.list_conversations(workspace=_scope_workspace(user))}


@app.post("/conversations", status_code=status.HTTP_201_CREATED)
def new_conversation(
    payload: Optional[CreateConversationRequest] = None,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Create a new persistent chat thread."""
    title = payload.title if payload and payload.title else "New chat"
    doc_id = payload.document_id if payload else None
    ws = str(user.get("workspace") or config.DEFAULT_WORKSPACE)
    return {
        "conversation": db.create_conversation(
            title=title,
            document_id=doc_id,
            workspace=ws,
            owner_user_id=user.get("id"),
        )
    }


@app.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return a saved conversation and re-hydrated live authorized source text."""
    conv = db.get_conversation_with_messages(
        conversation_id,
        workspace=_scope_workspace(user),
    )
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return conv


@app.delete("/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a saved chat thread and cascade-delete its messages."""
    deleted = db.delete_conversation(
        conversation_id,
        workspace=_scope_workspace(user),
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return {"deleted": True, "id": conversation_id}


@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    async_index: bool = Query(default=False),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Validate, deduplicate, extract page-by-page, chunk, and store PDF or Word docs."""
    try:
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

    ws = str(user.get("workspace") or config.DEFAULT_WORKSPACE)
    ws_filter = _scope_workspace(user)
    file_hash = compute_sha256(file_bytes)
    if db.document_exists_by_hash(file_hash, workspace=ws_filter):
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

    embeddings: Optional[list[list[float]]] = None
    embedding_model: Optional[str] = None
    embedding_warning: Optional[str] = None
    index_status = "ready"
    if config.is_vector_search_enabled():
        embedding_model = config.EMBEDDING_MODEL
        embeddings = ai_service.generate_embeddings(
            [str(chunk["content"]) for chunk in chunks],
            is_query=False,
        )
    elif config.is_hybrid_search_enabled() and async_index:
        index_status = "pending"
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
            index_status = "pending"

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
            workspace=ws,
            owner_user_id=user.get("id"),
            extraction_version=_extraction_version_for(file_type),
            index_status=index_status,
            extraction_warnings=extraction_report.get("warnings") or [],
        )
    except db.DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document has already been uploaded.",
        ) from exc

    # Persist durable original copy for authorized download & future reprocessing.
    try:
        orig_path = _save_original_file(int(document["id"]), file_hash, file_type, file_bytes)
        db.update_document_metadata(int(document["id"]), original_path=orig_path)
        document["original_path"] = orig_path
    except Exception:
        pass

    job = None
    if config.is_hybrid_search_enabled() and async_index:
        job = db.create_indexing_job(
            document_id=int(document["id"]),
            total_chunks=len(chunks),
            workspace=ws,
        )
        _get_index_executor().submit(_run_document_indexing_job, int(job["id"]), int(document["id"]))

    payload: dict[str, Any] = {
        "mode": config.SEARCH_MODE,
        "document": document,
        "chunks_created": document["chunk_count"],
        "chunks_embedded": document.get("embedded_count", 0),
        "extraction_report": extraction_report,
    }
    if job is not None:
        payload["job"] = job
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
    workspace: Optional[str] = None,
    *,
    expanded_terms: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], str, Optional[str]]:
    """Run FTS + normalized Amharic + expanded keyword + semantic RRF fusion."""
    cand_limit = max(int(config.RETRIEVAL_TOP_K), top_k * 2, 10)
    model = config.EMBEDDING_MODEL
    embed_stats = db.get_embedding_stats(model, workspace=workspace)
    compat = db.get_embedding_compatibility(model, expected_dim=config.EMBEDDING_DIM, workspace=workspace)

    expanded_query = f"{cleaned_query} {' '.join(expanded_terms)}".strip() if expanded_terms else ""

    if embed_stats["embedded_chunks"] == 0:
        kw_only = db.search_chunks_keyword(
            query=cleaned_query,
            limit=cand_limit,
            document_id=scoped_doc_id,
            filter_weak_matches=False,
            workspace=workspace,
        )
        if expanded_query:
            existing_ids = {int(r["chunk_id"]) for r in kw_only}
            for row in db.search_chunks_keyword(
                query=expanded_query,
                limit=cand_limit,
                document_id=scoped_doc_id,
                filter_weak_matches=False,
                workspace=workspace,
            ):
                if int(row["chunk_id"]) not in existing_ids:
                    kw_only.append(row)
                    existing_ids.add(int(row["chunk_id"]))
        for item in kw_only:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        warning = (
            "embedding_model_mismatch"
            if compat.get("has_mismatch")
            else ("embeddings_missing" if embed_stats["total_chunks"] > 0 else None)
        )
        return kw_only[:cand_limit], "keyword", warning

    retrieval_warning: Optional[str] = None
    if compat.get("has_mismatch"):
        retrieval_warning = "embedding_model_mismatch"
    elif embed_stats.get("missing_chunks", 0) > 0:
        retrieval_warning = (
            f"partial_embeddings:{embed_stats['embedded_chunks']}/{embed_stats['total_chunks']}"
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        kw_future = pool.submit(
            db.search_chunks_keyword,
            cleaned_query,
            cand_limit,
            scoped_doc_id,
            filter_weak_matches=False,
            workspace=workspace,
        )
        exp_future = (
            pool.submit(
                db.search_chunks_keyword,
                expanded_query,
                cand_limit,
                scoped_doc_id,
                filter_weak_matches=False,
                workspace=workspace,
            )
            if expanded_query
            else None
        )
        emb_future = pool.submit(ai_service.embed_query_cached, cleaned_query)
        kw_results = kw_future.result()
        if exp_future is not None:
            exp_rows = exp_future.result()
            existing_ids = {int(r["chunk_id"]) for r in kw_results}
            for row in exp_rows:
                cid = int(row["chunk_id"])
                if cid not in existing_ids:
                    kw_results.append(row)
                    existing_ids.add(cid)
        try:
            q_vector = emb_future.result()
        except ai_service.OllamaError:
            q_vector = None

    if q_vector is None:
        for item in kw_results:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        return kw_results[:cand_limit], "keyword", "embedding_unavailable"

    sem_results = db.search_chunks_semantic(
        query_vector=q_vector,
        model_name=model,
        limit=cand_limit,
        document_id=scoped_doc_id,
        min_score=config.HYBRID_MIN_SEMANTIC_SCORE,
        workspace=workspace,
    )

    if not kw_results and not sem_results:
        return [], "keyword", retrieval_warning

    fused = db.fuse_hybrid_results(
        keyword_results=kw_results,
        semantic_results=sem_results,
        limit=cand_limit,
        rrf_k=config.HYBRID_RRF_K,
        filter_weak_matches=False,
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
    workspace: Optional[str] = None,
    analysis: Optional[dict[str, Any]] = None,
    expanded_terms: Optional[list[str]] = None,
) -> tuple[
    list[dict[str, Any]],
    bool,
    Optional[int],
    Optional[str],
    list[dict[str, Any]],
    str,
    Optional[str],
    list[dict[str, Any]],
]:
    """Retrieve, rerank, deduplicate, and scope-lock passages across PDF & Word docs."""
    docs = db.list_documents(workspace=workspace)
    docs_by_id = {int(d["id"]): d for d in docs}
    scoped_doc_id = requested_document_id
    ambiguous_docs: list[dict[str, Any]] = []

    if scoped_doc_id is not None and int(scoped_doc_id) not in docs_by_id and workspace is not None:
        return [], False, scoped_doc_id, None, [], "forbidden", None, []

    if scoped_doc_id is None:
        inferred_id, matched_ambiguous = infer_document_scope_from_query(cleaned_query, docs)
        if inferred_id is not None:
            scoped_doc_id = inferred_id
        elif matched_ambiguous and _EXPLICIT_FILE_SCOPE_RE.search(cleaned_query):
            ambiguous_docs = [
                {"id": int(d["id"]), "filename": str(d["filename"])}
                for d in matched_ambiguous
            ]
            return [], False, None, None, ambiguous_docs, "ambiguous", None, []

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
    q_analysis = analysis or analyze_question(search_query, amharic_answer_mode=config.AMHARIC_ANSWER_MODE)
    exp_terms = (
        expanded_terms
        if expanded_terms is not None
        else (expand_query_deterministic(search_query, q_analysis) if (use_ai and config.ENABLE_QUERY_EXPANSION) else [])
    )

    def _run_search(doc_id: Optional[int]) -> tuple[list[dict[str, Any]], str, Optional[str]]:
        if use_ai and config.is_hybrid_search_enabled():
            return _run_hybrid_retrieval(
                search_query,
                top_k,
                doc_id,
                workspace=workspace,
                expanded_terms=exp_terms,
            )
        kw_hits = db.search_chunks_keyword(
            query=search_query,
            limit=max(top_k, int(config.RETRIEVAL_TOP_K)) if use_ai else top_k,
            document_id=doc_id,
            filter_weak_matches=not use_ai,
            workspace=workspace,
        )
        for item in kw_hits:
            item.setdefault("match_type", "keyword")
            item.setdefault("semantic_score", None)
        return kw_hits, "keyword", None

    # Never silently widen an explicit or uniquely inferred file scope to all documents.
    results, retrieval_mode, retrieval_warning = _run_search(scoped_doc_id)

    if use_ai and results and config.ENABLE_RERANKING:
        results = rerank_candidates(
            results,
            query=search_query,
            analysis=q_analysis,
            expanded_terms=exp_terms,
            top_k=max(top_k, int(config.RERANK_TOP_K)),
        )
        results = expand_neighbor_passages(
            results[: max(top_k, config.AI_MAX_CONTEXT_PASSAGES)],
            fetch_by_ids=lambda ids: db.get_chunks_by_ids(ids, workspace=workspace),
            max_total=max(top_k, config.AI_MAX_CONTEXT_PASSAGES),
        )
    elif use_ai and results:
        results = results[:top_k]

    used_fallback_context = False
    if use_ai and not results and _allows_fallback_context(cleaned_query):
        results = db.get_ai_fallback_chunks(
            query=cleaned_query,
            limit=config.AI_MAX_CONTEXT_PASSAGES,
            document_id=scoped_doc_id,
            workspace=workspace,
        )
        for item in results:
            item.setdefault("match_type", "fallback")
            item.setdefault("semantic_score", None)
        used_fallback_context = bool(results)
        if used_fallback_context:
            retrieval_mode = "fallback"

    # Keep only the final context/display slice (do not dump excess weak chunks).
    if use_ai and len(results) > max(top_k, config.AI_MAX_CONTEXT_PASSAGES):
        results = results[: max(top_k, config.AI_MAX_CONTEXT_PASSAGES)]

    conflicts = detect_conflicting_versions(results) if scoped_doc_id is None else []
    results = ai_service.attach_source_ids(results)
    return (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
        conflicts,
    )


def _build_debug_info(
    *,
    analysis: dict[str, Any],
    dep_info: dict[str, Any],
    expanded_terms: list[str],
    results: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    usage: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return {
        "language": analysis.get("language"),
        "response_language": analysis.get("response_language"),
        "intents": analysis.get("intents"),
        "clause_numbers": analysis.get("clause_numbers"),
        "dependency": dep_info.get("dependency"),
        "used_history": dep_info.get("use_history"),
        "retrieval_query": dep_info.get("retrieval_query"),
        "expanded_terms": expanded_terms,
        "conflicting_versions": conflicts,
        "candidates": [
            {
                "source_id": r.get("source_id"),
                "chunk_id": r.get("chunk_id"),
                "filename": r.get("filename"),
                "page_number": r.get("page_number"),
                "clause_number": r.get("clause_number"),
                "match_type": r.get("match_type"),
                "semantic_score": r.get("semantic_score"),
                "rerank_score": r.get("rerank_score"),
                "rerank_breakdown": r.get("rerank_breakdown"),
            }
            for r in results
        ],
        "usage": usage,
    }


@app.post("/search")
def search(
    payload: SearchRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Unified RAG & keyword search endpoint."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty.",
        )

    ws = _scope_workspace(user)
    top_k = payload.limit if payload.limit is not None else config.SEARCH_TOP_K
    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    history_dicts = [msg.model_dump() for msg in payload.history] if payload.history else None

    dep_info = (
        classify_conversation_dependency(cleaned_query, history_dicts)
        if use_ai
        else {"dependency": "independent", "use_history": False, "retrieval_query": cleaned_query, "relevant_history": []}
    )
    retrieval_query = str(dep_info["retrieval_query"])
    analysis = analyze_question(retrieval_query, amharic_answer_mode=config.AMHARIC_ANSWER_MODE)
    expanded_terms = (
        expand_query_deterministic(retrieval_query, analysis)
        if (use_ai and config.ENABLE_QUERY_EXPANSION)
        else []
    )

    (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
        conflicts,
    ) = _retrieve_passages(
        cleaned_query=retrieval_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
        workspace=ws,
        analysis=analysis,
        expanded_terms=expanded_terms,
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
            "status": "ambiguous",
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
            dependency_info=dep_info,
        )
        response["retrieval_mode"] = retrieval_mode
        response["retrieval_warning"] = retrieval_warning
        response["scoped_document_id"] = scoped_doc_id
        response["scoped_filename"] = scoped_filename
        response["ambiguous_documents"] = []
        if conflicts:
            response["conflicting_versions"] = conflicts
        if config.ENABLE_RAG_DEBUG:
            response["debug"] = _build_debug_info(
                analysis=analysis,
                dep_info=dep_info,
                expanded_terms=expanded_terms,
                results=results,
                conflicts=conflicts,
                usage=response.get("usage"),
            )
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
def chat_stream(
    payload: SearchRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    """Stream validated RAG answer events as NDJSON using the unified pipeline."""
    cleaned_query = payload.query.strip()
    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty.",
        )

    ws = _scope_workspace(user)
    history_dicts = [msg.model_dump() for msg in payload.history] if payload.history else None
    conv_id = payload.conversation_id
    if conv_id is not None:
        existing_conv = db.get_conversation_with_messages(conv_id, workspace=ws)
        if existing_conv is None:
            conv_id = None
        else:
            if not payload.skip_save_user:
                db.append_message(conv_id, "user", cleaned_query)
            if existing_conv["title"] == "New chat" and not existing_conv["messages"]:
                db.update_conversation_title(conv_id, _make_chat_title(cleaned_query))

    top_k = payload.limit if payload.limit is not None else config.SEARCH_TOP_K
    use_ai = payload.use_ai if payload.use_ai is not None else config.is_ai_mode()
    dep_info = (
        classify_conversation_dependency(cleaned_query, history_dicts)
        if use_ai
        else {"dependency": "independent", "use_history": False, "retrieval_query": cleaned_query, "relevant_history": []}
    )
    retrieval_query = str(dep_info["retrieval_query"])
    analysis = analyze_question(retrieval_query, amharic_answer_mode=config.AMHARIC_ANSWER_MODE)
    expanded_terms = (
        expand_query_deterministic(retrieval_query, analysis)
        if (use_ai and config.ENABLE_QUERY_EXPANSION)
        else []
    )
    (
        results,
        used_fallback_context,
        scoped_doc_id,
        scoped_filename,
        ambiguous_docs,
        retrieval_mode,
        retrieval_warning,
        conflicts,
    ) = _retrieve_passages(
        cleaned_query=retrieval_query,
        top_k=top_k,
        requested_document_id=payload.document_id,
        use_ai=use_ai,
        workspace=ws,
        analysis=analysis,
        expanded_terms=expanded_terms,
    )

    def _event_stream() -> Iterator[str]:
        use_extractive = use_ai and not config.ENABLE_LLM_ANSWERS
        if ambiguous_docs:
            answer_source = "clarification"
        elif use_extractive:
            answer_source = "extractive"
        elif use_ai and results:
            answer_source = "ollama"
        elif use_ai:
            answer_source = "retrieval_empty"
        else:
            answer_source = "keyword"

        meta_payload: dict[str, Any] = {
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
        if config.ENABLE_RAG_DEBUG:
            meta_payload["debug"] = _build_debug_info(
                analysis=analysis,
                dep_info=dep_info,
                expanded_terms=expanded_terms,
                results=results,
                conflicts=conflicts,
            )
        yield _ndjson_line(meta_payload)

        collected_tokens: list[str] = []
        stream_err: Optional[str] = None
        usage_meta: Optional[dict[str, Any]] = None

        if ambiguous_docs:
            clarify = _format_ambiguity_message(cleaned_query, ambiguous_docs)
            collected_tokens.append(clarify)
            yield _ndjson_line({"type": "token", "text": clarify})
            if conv_id is not None:
                db.append_message(conv_id, "assistant", clarify, mode="ai" if use_ai else "keyword", sources=[])
            yield _ndjson_line({"type": "done", "usage": None})
            return

        if not use_ai:
            kw_summary = (
                f"Found {len(results)} matching {'passage' if len(results) == 1 else 'passages'}."
                if results
                else ai_service.build_no_match_message(cleaned_query, scoped=scoped_doc_id is not None)
            )
            if conv_id is not None:
                db.append_message(conv_id, "assistant", kw_summary, mode="keyword", sources=results)
            yield _ndjson_line({"type": "done", "usage": None})
            return

        if not results:
            no_match = ai_service.build_no_match_message(cleaned_query, scoped=scoped_doc_id is not None)
            collected_tokens.append(no_match)
            yield _ndjson_line({"type": "token", "text": no_match})
        elif use_extractive:
            extractive = ai_service.build_extractive_answer(
                cleaned_query, results, scoped=scoped_doc_id is not None
            )
            collected_tokens.append(extractive)
            yield _ndjson_line({"type": "token", "text": extractive})
        else:
            try:
                for event in ai_service.stream_answer_events(
                    query=cleaned_query,
                    passages=results,
                    history=history_dicts,
                    dependency_info=dep_info,
                ):
                    if event["type"] == "token":
                        collected_tokens.append(str(event["text"]))
                        yield _ndjson_line({"type": "token", "text": str(event["text"])})
                    elif event["type"] == "usage":
                        usage_meta = {k: v for k, v in event.items() if k != "type"}
                        if usage_meta.get("incomplete"):
                            stream_err = "Response was incomplete (stopped early or reached length limit)."
                            yield _ndjson_line({"type": "error", "error": stream_err})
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
                ai_error=stream_err or (
                    usage_meta.get("validation_reason")
                    if usage_meta and usage_meta.get("withheld")
                    else None
                ),
            )

        yield _ndjson_line({"type": "done", "usage": usage_meta})

    return StreamingResponse(
        _event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
