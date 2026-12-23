"""Optional Ollama integration for direct Q&A over PostgreSQL FTS passages.

Simplest AI setup (default when SEARCH_MODE="ai"):
  PostgreSQL FTS retrieves the top matching passages (no pgvector, no
  embeddings required), and Ollama reads only those passages to write a short,
  cited answer.

Nothing here runs or imports HTTP/AI clients in keyword mode unless explicitly
requested. Optional embedding hooks remain preserved for future vector search
(`ENABLE_VECTOR_SEARCH=true`).
"""

from __future__ import annotations

from typing import Any, Optional

import config

NO_MATCH_ANSWER = (
    "I couldn't find any matching passages in your uploaded PDFs for that question. "
    "Try rephrasing with keywords that appear in the document."
)

SYSTEM_PROMPT = (
    "You are a concise, careful PDF question-answering assistant. "
    "Answer the user's question using ONLY the provided PDF excerpts. "
    "Always cite the source filename and page number in brackets, like [HR_Policy.pdf, Page 1]. "
    "Keep the answer short and direct. "
    "If the excerpts do not contain enough information to answer, say clearly that the "
    "uploaded PDFs do not contain that information. Never guess or invent facts."
)


class OllamaError(RuntimeError):
    """User-facing error raised when Ollama is unreachable or misconfigured."""


def _model_matches(installed_names: list[str], target_model: str) -> bool:
    """Match exact tag (e.g. llama3.2:3b) or bare name against :latest."""
    target = target_model.strip().lower()
    normalized = {name.strip().lower() for name in installed_names}
    if target in normalized:
        return True
    if ":" not in target and f"{target}:latest" in normalized:
        return True
    return False


def check_ollama_status(timeout_seconds: float = 2.5) -> dict[str, Any]:
    """Check whether Ollama is reachable and the configured model is pulled."""
    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    model = config.OLLAMA_MODEL

    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        installed = [
            str(entry.get("name", ""))
            for entry in payload.get("models", [])
            if entry.get("name")
        ]
        model_installed = _model_matches(installed, model)
        error = None
        if not model_installed:
            error = f"Model '{model}' is not pulled yet. Run: ollama pull {model}"
        return {
            "available": True,
            "base_url": base_url,
            "model": model,
            "model_installed": model_installed,
            "installed_models": installed,
            "error": error,
        }
    except Exception:
        return {
            "available": False,
            "base_url": base_url,
            "model": model,
            "model_installed": False,
            "installed_models": [],
            "error": (
                f"Ollama is not reachable at {base_url}. "
                f"Install/start Ollama and run: ollama pull {model}"
            ),
        }


def _build_context_prompt(query: str, passages: list[dict[str, Any]]) -> str:
    blocks = [
        f"[Source {idx} | {p['filename']}, Page {p['page_number']}]\n{p['content']}"
        for idx, p in enumerate(passages, start=1)
    ]
    return (
        "PDF Excerpts:\n\n"
        + "\n\n---\n\n".join(blocks)
        + f"\n\nQuestion: {query}\n\n"
        "Answer concisely using only the excerpts above, citing [filename, Page N]:"
    )


def generate_answer(query: str, passages: list[dict[str, Any]]) -> str:
    """Ask Ollama to write a short, cited answer from the retrieved PDF passages."""
    if not passages:
        return NO_MATCH_ANSWER

    # Lazy import keeps keyword mode free of optional HTTP/AI imports.
    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    model = config.OLLAMA_MODEL
    endpoint = f"{base_url}/api/chat"
    body = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_context_prompt(query, passages)},
        ],
        "options": {
            "temperature": 0.1,
            "num_predict": 320,
        },
    }

    try:
        response = httpx.post(
            endpoint,
            json=body,
            timeout=config.OLLAMA_TIMEOUT_SECONDS,
        )
    except httpx.ConnectError as exc:
        raise OllamaError(
            f"Ollama is not running at {base_url}. Start Ollama and run: ollama pull {model}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise OllamaError(
            f"Ollama timed out after {config.OLLAMA_TIMEOUT_SECONDS:.0f}s while answering. "
            "Try a smaller model (for example, llama3.2:1b)."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Failed to contact Ollama at {base_url}: {exc}") from exc

    if response.status_code == 404:
        raise OllamaError(
            f"Ollama model '{model}' was not found. Pull it first with: ollama pull {model}"
        )

    try:
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise OllamaError(
            f"Ollama returned an unexpected error (HTTP {response.status_code})."
        ) from exc

    message = payload.get("message") or {}
    answer = str(message.get("content") or payload.get("response") or "").strip()
    if not answer:
        raise OllamaError("Ollama returned an empty response.")
    return answer


def answer_with_ollama(query: str, passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate an AI answer over FTS passages while always returning source excerpts."""
    if not passages:
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer": NO_MATCH_ANSWER,
            "ai_error": None,
            "results": [],
        }

    try:
        answer = generate_answer(query, passages)
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer": answer,
            "ai_error": None,
            "results": passages,
        }
    except OllamaError as exc:
        # Degrade gracefully: still return ranked highlighted PDF passages.
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer": None,
            "ai_error": str(exc),
            "results": passages,
        }


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Optional hook for future pgvector semantic search (ENABLE_VECTOR_SEARCH=true)."""
    if not config.is_vector_search_enabled():
        raise RuntimeError(
            "Embedding generation is disabled unless SEARCH_MODE=ai and "
            "ENABLE_VECTOR_SEARCH=true."
        )
    if not config.EMBEDDING_MODEL:
        raise RuntimeError(
            "EMBEDDING_MODEL must be configured when ENABLE_VECTOR_SEARCH=true."
        )

    import httpx

    endpoint = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    response = httpx.post(
        endpoint,
        json={"model": config.EMBEDDING_MODEL, "input": texts},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def search_chunks_ai(
    query: str,
    limit: int = config.SEARCH_TOP_K,
    document_id: Optional[int] = None,
) -> dict[str, Any]:
    """Reserved entry point for future pgvector + hybrid search."""
    if not config.is_vector_search_enabled():
        raise RuntimeError(
            "Vector search is disabled. Use FTS + Ollama via answer_with_ollama() "
            "or set ENABLE_VECTOR_SEARCH=true once pgvector is configured."
        )
    raise NotImplementedError(
        "pgvector hybrid search is reserved for a future release."
    )
