"""Upload, status, download, reprocess, summarize and delete documents; background jobs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from tarvis.ai import service as ai
from tarvis.ai.gate import AssistantBusy, answer_slot
from tarvis.api.deps import CurrentUser, RecordId, User
from tarvis.core import config
from tarvis.db import documents, jobs, vectors
from tarvis.db.passages import get_all_chunks_for_document
from tarvis.ingestion import storage
from tarvis.ingestion.documents import validate_document_bytes, validate_document_extension
from tarvis.ingestion.pdf import PDFProcessingError

router = APIRouter(tags=["documents"])


def _public(doc: dict[str, Any], user: CurrentUser) -> dict[str, Any]:
    """Storage locations stay on the server."""
    hidden = ("original_path", "file_hash")
    return {
        **{k: v for k, v in doc.items() if k not in hidden},
        "has_original": bool(doc["original_path"]),
        "can_manage": user.can_manage(doc),
    }


def _load(document_id: int, user: CurrentUser, *, manage: bool = False) -> dict[str, Any]:
    doc = documents.get_document(document_id, user.scope)
    if doc is None:
        raise HTTPException(404, "Document not found.")
    if manage and not user.can_manage(doc):
        raise HTTPException(403, "Only the person who added this document or an admin can do this.")
    return doc


@router.get("/documents")
def list_documents(user: User) -> dict[str, Any]:
    return {"documents": [_public(d, user) for d in documents.list_documents(user.scope)]}


@router.post("/documents", status_code=202)
def upload_document(user: User, file: UploadFile = File(...)) -> dict[str, Any]:
    """Store the file and queue it. Reading and indexing happen in a worker."""
    try:
        validate_document_extension(file.filename)
        filename, file_type = validate_document_bytes(file.filename, file.file.read(16))
        file.file.seek(0)
        key, file_hash, size = storage.save_upload(file.file, file_type, config.MAX_FILE_SIZE_BYTES)
    except PDFProcessingError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    try:
        doc, job = documents.create_queued_document(
            filename=filename[:255],
            file_type=file_type,
            file_hash=file_hash,
            file_size=size,
            original_path=key,
            workspace=user.workspace,
            owner_user_id=user.id,
        )
    except documents.DuplicateDocumentError as exc:
        storage.delete(key)
        raise HTTPException(409, str(exc)) from exc
    except BaseException:
        storage.delete(key)
        raise
    return {"document": _public(doc, user), "job": {"id": job["id"], "status": job["status"]}}


@router.get("/documents/{document_id}")
def get_document(document_id: RecordId, user: User) -> dict[str, Any]:
    return {"document": _public(_load(document_id, user), user)}


@router.get("/documents/{document_id}/original")
def download_original(document_id: RecordId, user: User) -> FileResponse:
    doc = _load(document_id, user)
    path = storage.path_for(doc["original_path"])
    if path is None:
        raise HTTPException(404, "The original file is not stored for this document.")
    return FileResponse(path, filename=doc["filename"], headers={"X-Content-Type-Options": "nosniff"})


@router.post("/documents/{document_id}/reprocess", status_code=202)
def reprocess(document_id: RecordId, user: User) -> dict[str, Any]:
    doc = _load(document_id, user, manage=True)
    if storage.path_for(doc["original_path"]) is None:
        raise HTTPException(404, "The original file is not stored for this document.")
    job = documents.requeue_document(document_id, doc["workspace"])
    return {
        "document": _public(_load(document_id, user), user),
        "job": {"id": job["id"], "status": job["status"]},
    }


@router.post("/documents/{document_id}/summarize")
def summarize(document_id: RecordId, user: User) -> dict[str, Any]:
    doc = _load(document_id, user)
    chunks = get_all_chunks_for_document(document_id, user.scope)
    if not chunks:
        raise HTTPException(409, "This document has no readable text yet.")
    covered = {c["page_number"] for c in chunks}
    try:
        with answer_slot(user.id):
            return ai.summarize_document_staged(
                filename=doc["filename"],
                chunks=chunks,
                skipped_pages=[p for p in range(1, doc["page_count"] + 1) if p not in covered],
            )
    except AssistantBusy as exc:
        raise HTTPException(429, str(exc)) from exc
    except ai.OllamaError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.delete("/documents/{document_id}")
def delete_document(document_id: RecordId, user: User) -> dict[str, Any]:
    doc = _load(document_id, user, manage=True)
    if not documents.delete_document(document_id, user.scope):
        raise HTTPException(404, "Document not found.")
    storage.delete(doc["original_path"])
    return {"deleted": True, "id": document_id}


@router.get("/jobs")
def list_jobs(user: User) -> dict[str, Any]:
    return {"jobs": jobs.list_jobs(workspace=user.scope)}


@router.get("/jobs/{job_id}")
def get_job(job_id: RecordId, user: User) -> dict[str, Any]:
    job = jobs.get_job(job_id, user.scope)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return {"job": job}


@router.get("/embeddings/status")
def embeddings_status(user: User) -> dict[str, Any]:
    return {"enabled": config.is_hybrid_search_enabled(), **vectors.get_vector_coverage(user.scope)}


@router.post("/embeddings/backfill", status_code=202)
def backfill(user: User) -> dict[str, Any]:
    """Queue every document the active embedding model does not fully cover."""
    if not config.is_hybrid_search_enabled():
        raise HTTPException(400, "Meaning search is switched off.")
    missing = vectors.documents_missing_vectors(config.EMBEDDING_MODEL, user.scope)
    for doc in missing:
        jobs.queue_embedding(doc["id"], doc["workspace"], doc["chunk_count"])
    return {"queued": len(missing)}
