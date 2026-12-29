"""Health checks and feature status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from tarvis.ai import service as ai
from tarvis.api.deps import User
from tarvis.core import config
from tarvis.db.pool import get_connection
from tarvis.db.schema import current_revision, expected_revision
from tarvis.ingestion import ocr

probes = APIRouter(include_in_schema=False)
router = APIRouter(tags=["system"])


@probes.get("/health/live")
async def live() -> dict[str, str]:
    """The process answers. Uses no thread and no database, so it stays fast under load."""
    return {"status": "ok"}


@probes.get("/health/ready")
def ready() -> dict[str, str]:
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1;")
        revision = current_revision()
    except Exception as exc:
        raise HTTPException(503, "Database is not reachable.") from exc
    if revision != expected_revision():
        raise HTTPException(503, "Database schema is not up to date.")
    return {"status": "ready"}


@router.get("/health")
def health() -> dict[str, Any]:
    """What the sign-in page may know before anyone signs in."""
    return {"status": "ok", "mode": config.SEARCH_MODE, "auth_enabled": config.AUTH_ENABLED}


@router.get("/ai/status")
def ai_status(_user: User) -> dict[str, Any]:
    enabled = config.is_ai_mode()
    return {
        "enabled": enabled,
        "llm_answers": enabled and config.ENABLE_LLM_ANSWERS,
        "hybrid_search": config.is_hybrid_search_enabled(),
        "max_file_size_mb": config.MAX_FILE_SIZE_MB,
        "ocr": ocr.get_ocr_status(),
        "model": config.OLLAMA_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "ollama": ai.check_ollama_status() if enabled else None,
    }
