"""Dormant AI / embedding / Ollama integration module.

Nothing in this module is imported or executed heavily in keyword mode
(SEARCH_MODE="keyword"). Heavy or optional AI clients are lazy-imported only
inside each function when SEARCH_MODE="ai" is explicitly enabled.
"""

from __future__ import annotations

from typing import Any, Optional

import config


def _require_ai_mode() -> None:
    if not config.is_ai_mode():
        raise RuntimeError(
            "AI/Ollama operations are disabled while SEARCH_MODE='keyword'. "
            "Set SEARCH_MODE=ai to enable semantic search and answer generation."
        )


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Placeholder hook for generating chunk embeddings (e.g., via Ollama).

    Called during PDF upload only when SEARCH_MODE == "ai".
    """
    _require_ai_mode()
    if not config.OLLAMA_BASE_URL or not config.EMBEDDING_MODEL:
        raise RuntimeError(
            "OLLAMA_BASE_URL and EMBEDDING_MODEL must be configured for SEARCH_MODE=ai."
        )

    # Lazy import keeps keyword mode free of AI/HTTP runtime dependencies.
    import httpx

    endpoint = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    response = httpx.post(
        endpoint,
        json={"model": config.EMBEDDING_MODEL, "input": texts},
        timeout=60.0,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["embeddings"]


def generate_answer(query: str, passages: list[dict[str, Any]]) -> str:
    """Placeholder hook for generating grounded answers with an LLM in AI mode."""
    _require_ai_mode()
    if not config.OLLAMA_BASE_URL or not config.OLLAMA_MODEL:
        raise RuntimeError(
            "OLLAMA_BASE_URL and OLLAMA_MODEL must be configured for SEARCH_MODE=ai."
        )

    import httpx

    context_blocks = [
        f"[{p['filename']} - Page {p['page_number']}]\n{p['content']}" for p in passages
    ]
    prompt = (
        "Answer the question using only the provided document excerpts.\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {query}\nAnswer:"
    )

    endpoint = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    response = httpx.post(
        endpoint,
        json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def search_chunks_ai(
    query: str,
    limit: int = config.SEARCH_TOP_K,
    document_id: Optional[int] = None,
) -> dict[str, Any]:
    """Entry point reserved for future hybrid/semantic search + AI answers."""
    _require_ai_mode()
    raise NotImplementedError(
        "SEARCH_MODE='ai' vector search is reserved for a future release. "
        "Set SEARCH_MODE=keyword to use PostgreSQL Full-Text Search."
    )
