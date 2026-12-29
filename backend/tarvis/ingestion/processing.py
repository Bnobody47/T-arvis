"""What a worker does with a job: read the file, then embed its text."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

from tarvis.ai import service as ai
from tarvis.core import config
from tarvis.db import documents, jobs, vectors
from tarvis.ingestion import storage
from tarvis.ingestion.documents import extract_and_chunk_document_report
from tarvis.ingestion.pdf import PDFProcessingError

log = logging.getLogger(__name__)


class JobLost(Exception):
    """The lease moved to another worker, so this one must stop."""


def _ingest(job: dict[str, Any]) -> None:
    document_id = int(job["document_id"])
    doc = documents.get_document(document_id)
    if doc is None:
        return
    path = storage.path_for(doc["original_path"])
    if path is None:
        raise PDFProcessingError("The original file is missing. Please upload it again.")
    documents.set_status(document_id, "processing")
    file_type = str(doc["file_type"])
    page_count, chunks, report = extract_and_chunk_document_report(
        path.read_bytes(),
        file_type=file_type,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    documents.replace_document_chunks(
        document_id,
        page_count,
        chunks,
        extraction_version=(
            config.PDF_EXTRACTION_VERSION if file_type == "pdf" else config.DOCX_EXTRACTION_VERSION
        ),
        extraction_warnings=report.get("warnings") or [],
        queue_embedding=config.is_hybrid_search_enabled(),
    )


def _embed(job: dict[str, Any], worker_id: str, still_mine: Callable[[], bool]) -> None:
    document_id, model = int(job["document_id"]), config.EMBEDDING_MODEL
    while True:
        doc = documents.get_document(document_id)
        if doc is None:
            return
        missing = vectors.get_unembedded_chunks(document_id, model, config.EMBEDDING_BATCH_SIZE)
        if not missing:
            documents.set_status(document_id, "ready")
            jobs.set_progress(job["id"], worker_id, doc["chunk_count"], doc["chunk_count"])
            return
        if not still_mine():
            raise JobLost
        embedded = ai.generate_embeddings([str(row["content"]) for row in missing], is_query=False)
        # Each batch is saved at once, so a retry continues where the last attempt stopped.
        vectors.save_chunk_embeddings(
            [(int(row["id"]), vec) for row, vec in zip(missing, embedded, strict=True)], model
        )
        done = max(0, doc["chunk_count"] - len(missing))
        jobs.set_progress(job["id"], worker_id, done, doc["chunk_count"])


def run_job(job: dict[str, Any], worker_id: str, still_mine: Callable[[], bool] = lambda: True) -> None:
    try:
        if job["kind"] == "ingest":
            _ingest(job)
        else:
            _embed(job, worker_id, still_mine)
        jobs.complete(job["id"], worker_id)
    except JobLost:
        log.warning("job %s was taken over by another worker", job["id"])
    except PDFProcessingError as exc:
        # The file itself is the problem, so trying again cannot help.
        jobs.fail(job, worker_id, exc.detail, retry=False)
    except ai.OllamaError as exc:
        jobs.fail(job, worker_id, str(exc), retry=True)
    except Exception:
        log.exception("job %s failed", job["id"])
        jobs.fail(job, worker_id, "Processing failed because of an internal error.", retry=True)
