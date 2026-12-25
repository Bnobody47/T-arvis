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

from collections.abc import Iterator
from functools import lru_cache
from typing import Any, Optional
import json
import re

import config
import fact_extractor

NO_MATCH_ANSWER = (
    "I couldn't find any matching passages in your uploaded PDFs for that question. "
    "Try rephrasing with keywords that appear in the document."
)

SYSTEM_PROMPT = (
    "You are a concise bilingual (English and Amharic / አማርኛ) document assistant. "
    "Answer the question directly using the facts written in the user's provided excerpts. "
    "Match the user's language: if asked in Amharic, answer in clear natural Amharic; "
    "if asked in English, answer in English; if mixed, respond naturally in the same language(s). "
    "Preserve exact names, phone numbers, emails, dates, numbers, and [filename, Page N] citations verbatim. "
    "If the requested fact is not present in the excerpts, say it is not found in the uploaded documents."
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
    """Check whether Ollama is reachable and chat + embedding models are pulled."""
    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    model = config.OLLAMA_MODEL
    embedding_model = config.EMBEDDING_MODEL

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
        embedding_installed = (
            _model_matches(installed, embedding_model) if embedding_model else False
        )
        missing_parts: list[str] = []
        if not model_installed:
            missing_parts.append(f"ollama pull {model}")
        if config.is_hybrid_search_enabled() and not embedding_installed:
            missing_parts.append(f"ollama pull {embedding_model}")
        error = None
        if missing_parts:
            error = f"Model not pulled yet. Run: {' && '.join(missing_parts)}"
        return {
            "available": True,
            "base_url": base_url,
            "model": model,
            "model_installed": model_installed,
            "embedding_model": embedding_model,
            "embedding_model_installed": embedding_installed,
            "installed_models": installed,
            "error": error,
        }
    except Exception:
        return {
            "available": False,
            "base_url": base_url,
            "model": model,
            "model_installed": False,
            "embedding_model": embedding_model,
            "embedding_model_installed": False,
            "installed_models": [],
            "error": (
                f"Ollama is not reachable at {base_url}. "
                f"Install/start Ollama and run: ollama pull {model}"
            ),
        }


_UNHELPFUL_REPLY_RE = re.compile(
    r"(?:\b(?:not found|not present|not mentioned|no mention|do not contain|"
    r"doesn't contain|cannot provide|can't provide|unable to provide)\b|"
    r"አልተገኘም|አልተጠቀሰም|መረጃ\s+የለም)",
    re.IGNORECASE,
)

_FOLLOWUP_REFERENT_RE = re.compile(
    r"(?:\b(?:it|its|that|those|these|they|them|their|he|his|him|she|her|"
    r"there|same|more|also|about\s+that|for\s+that|for\s+them|how\s+about|what\s+about)\b|"
    r"እሱ|እሷ|የእሱ|የእሷ|እነሱ|ስለዚህ|ደግሞ|ተጨማሪ)",
    re.IGNORECASE,
)
_REWRITE_STOP_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "whats",
        "when",
        "where",
        "which",
        "whom",
        "from",
        "about",
        "with",
        "does",
        "this",
        "that",
        "these",
        "those",
        "have",
        "many",
        "much",
        "how",
        "tell",
        "show",
        "give",
        "find",
        "list",
        "please",
        "there",
        "their",
        "your",
        "they",
        "them",
        "ምን",
        "ምንድን",
        "ነው",
        "ናት",
        "ናቸው",
        "እና",
        "ወይም",
        "ስንት",
        "መቼ",
        "የት",
        "እንዴት",
    }
)


def rewrite_followup_query(
    query: str,
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Zero-latency follow-up query enrichment for hybrid retrieval.

    When a user asks a short referent question like "and how about for walls?"
    after "what is the concrete curing time?", carries over key topic words from
    the previous user turn so FTS + embeddings fetch the right document.
    """
    cleaned = (query or "").strip()
    if not cleaned or not history:
        return cleaned

    words = cleaned.split()
    looks_like_followup = len(words) <= 9 and bool(_FOLLOWUP_REFERENT_RE.search(cleaned))
    if not looks_like_followup:
        return cleaned

    prev_user_query = ""
    for turn in reversed(history):
        if str(turn.get("role", "")).strip().lower() == "user":
            candidate = str(turn.get("content", "")).strip()
            if candidate and candidate.lower() != cleaned.lower():
                prev_user_query = candidate
                break

    if not prev_user_query:
        return cleaned

    current_lower = cleaned.lower()
    carry_terms: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9\u1200-\u137F]{3,}", prev_user_query):
        low = tok.lower()
        if low in _REWRITE_STOP_WORDS or low in current_lower:
            continue
        if tok not in carry_terms:
            carry_terms.append(tok)
        if len(carry_terms) >= 5:
            break

    if not carry_terms:
        return cleaned
    return f"{cleaned} {' '.join(carry_terms)}"


def _is_unhelpful_reply(role: str, content: str) -> bool:
    """Drop prior 'not found' or refusal replies so small LLMs don't parrot them."""
    if role != "assistant":
        return False
    return bool(_UNHELPFUL_REPLY_RE.search(content))


def _build_context_prompt(query: str, passages: list[dict[str, Any]]) -> str:
    blocks = [
        f"[Source {idx} | {p['filename']}, Page {p['page_number']}]\n{p['content']}"
        for idx, p in enumerate(passages, start=1)
    ]
    hints = fact_extractor.format_fact_hints_for_prompt(passages)
    hint_section = f"\n\n{hints}" if hints else ""
    return (
        "PDF Excerpts:\n\n"
        + "\n\n---\n\n".join(blocks)
        + hint_section
        + f"\n\nQuestion: {query}\n\n"
        "Direct answer:"
    )


def _build_chat_request(
    query: str,
    passages: list[dict[str, Any]],
    history: Optional[list[dict[str, str]]] = None,
    *,
    stream: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build the Ollama /api/chat URL and compact, speed-tuned request body."""
    # Keep context compact so smaller local models (e.g. llama3.2:1b) stay fast and accurate.
    context_passages = passages[: config.AI_MAX_CONTEXT_PASSAGES]
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Keep only the most recent helpful turn so prior "not found" replies never
    # poison later turns and prefill stays fast on CPU / low-VRAM GPUs.
    if history:
        filtered: list[dict[str, str]] = []
        for turn in history:
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                if _is_unhelpful_reply(role, content):
                    # Also drop the paired immediately preceding user message if present.
                    if filtered and filtered[-1]["role"] == "user":
                        filtered.pop()
                    continue
                filtered.append({"role": role, "content": content[:180]})
        messages.extend(filtered[-2:])

    messages.append(
        {"role": "user", "content": _build_context_prompt(query, context_passages)}
    )

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    endpoint = f"{base_url}/api/chat"
    body: dict[str, Any] = {
        "model": config.OLLAMA_MODEL,
        "stream": stream,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "messages": messages,
        "options": {
            "temperature": 0.0,
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_predict": config.OLLAMA_NUM_PREDICT,
        },
    }
    return endpoint, body


def generate_answer(
    query: str,
    passages: list[dict[str, Any]],
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Ask Ollama to write a short, cited answer from the retrieved PDF passages."""
    if not passages:
        return NO_MATCH_ANSWER

    # Lazy import keeps keyword mode free of optional HTTP/AI imports.
    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    model = config.OLLAMA_MODEL
    endpoint, body = _build_chat_request(query, passages, history=history, stream=False)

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


def stream_answer(
    query: str,
    passages: list[dict[str, Any]],
    history: Optional[list[dict[str, str]]] = None,
) -> Iterator[str]:
    """Yield answer tokens from Ollama /api/chat as soon as they are generated."""
    if not passages:
        yield NO_MATCH_ANSWER
        return

    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    model = config.OLLAMA_MODEL
    endpoint, body = _build_chat_request(query, passages, history=history, stream=True)
    emitted_any = False

    try:
        with httpx.stream(
            "POST",
            endpoint,
            json=body,
            timeout=config.OLLAMA_TIMEOUT_SECONDS,
        ) as response:
            if response.status_code == 404:
                raise OllamaError(
                    f"Ollama model '{model}' was not found. Pull it first with: ollama pull {model}"
                )
            if response.status_code >= 400:
                raise OllamaError(
                    f"Ollama returned an unexpected error (HTTP {response.status_code})."
                )

            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if chunk.get("error"):
                    raise OllamaError(str(chunk["error"]))

                message = chunk.get("message") or {}
                token = str(message.get("content") or chunk.get("response") or "")
                if token:
                    emitted_any = True
                    yield token

                if chunk.get("done"):
                    break
    except OllamaError:
        raise
    except httpx.ConnectError as exc:
        raise OllamaError(
            f"Ollama is not running at {base_url}. Start Ollama and run: ollama pull {model}"
        ) from exc
    except httpx.TimeoutException as exc:
        raise OllamaError(
            f"Ollama timed out after {config.OLLAMA_TIMEOUT_SECONDS:.0f}s while answering."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Failed to contact Ollama at {base_url}: {exc}") from exc

    if not emitted_any:
        raise OllamaError("Ollama returned an empty response.")


def answer_with_ollama(
    query: str,
    passages: list[dict[str, Any]],
    *,
    used_fallback_context: bool = False,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Generate an AI answer over FTS passages while always returning source excerpts."""
    if not passages:
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer_source": "direct",
            "answer": NO_MATCH_ANSWER,
            "ai_error": None,
            "used_fallback_context": False,
            "results": [],
        }

    # Instant, exact path for pure contact/identity queries (name, phone, email).
    direct_answer = fact_extractor.try_direct_contact_answer(query, passages)
    if direct_answer is not None:
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer_source": "direct",
            "answer": direct_answer,
            "ai_error": None,
            "used_fallback_context": used_fallback_context,
            "results": passages,
        }

    try:
        answer = generate_answer(query, passages, history=history)
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer_source": "ollama",
            "answer": answer,
            "ai_error": None,
            "used_fallback_context": used_fallback_context,
            "results": passages,
        }
    except OllamaError as exc:
        # Degrade gracefully: still return ranked highlighted PDF passages.
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL,
            "answer_source": "error",
            "answer": None,
            "ai_error": str(exc),
            "used_fallback_context": used_fallback_context,
            "results": passages,
        }


def _apply_embedding_prefix(text: str, *, is_query: bool) -> str:
    """Apply official nomic-embed-text task prefixes for higher retrieval accuracy."""
    model_lower = (config.EMBEDDING_MODEL or "").lower()
    if "nomic" in model_lower:
        prefix = "search_query: " if is_query else "search_document: "
        return prefix + text
    return text


def generate_embeddings(
    texts: list[str],
    *,
    is_query: bool = False,
) -> list[list[float]]:
    """Generate embeddings via Ollama /api/embed in batches (Option A hybrid or pgvector)."""
    if not (config.is_hybrid_search_enabled() or config.is_vector_search_enabled()):
        raise RuntimeError(
            "Embedding generation is disabled while SEARCH_MODE='keyword'."
        )
    if not texts:
        return []
    if not config.EMBEDDING_MODEL:
        raise RuntimeError("EMBEDDING_MODEL must be configured for embeddings.")

    import httpx

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    endpoint = f"{base_url}/api/embed"
    batch_size = max(1, int(config.EMBEDDING_BATCH_SIZE))
    all_vectors: list[list[float]] = []

    try:
        for start in range(0, len(texts), batch_size):
            batch = [
                _apply_embedding_prefix(str(t), is_query=is_query)
                for t in texts[start : start + batch_size]
            ]
            response = httpx.post(
                endpoint,
                json={
                    "model": config.EMBEDDING_MODEL,
                    "input": batch,
                    "keep_alive": config.OLLAMA_KEEP_ALIVE,
                },
                timeout=60.0,
            )
            if response.status_code == 404:
                raise OllamaError(
                    f"Embedding model '{config.EMBEDDING_MODEL}' not found. "
                    f"Run: ollama pull {config.EMBEDDING_MODEL}"
                )
            response.raise_for_status()
            vectors = response.json().get("embeddings") or []
            if len(vectors) != len(batch):
                raise OllamaError(
                    f"Ollama returned {len(vectors)} embeddings for {len(batch)} inputs."
                )
            all_vectors.extend(vectors)
    except OllamaError:
        raise
    except httpx.ConnectError as exc:
        raise OllamaError(
            f"Ollama is not running at {base_url}. "
            f"Start Ollama and run: ollama pull {config.EMBEDDING_MODEL}"
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Embedding request to Ollama failed: {exc}") from exc

    return all_vectors


@lru_cache(maxsize=64)
def _embed_query_cached_impl(query: str, model_name: str) -> tuple[float, ...]:
    _ = model_name  # Part of cache key so model switches invalidate cleanly.
    vectors = generate_embeddings([query], is_query=True)
    return tuple(float(v) for v in vectors[0])


def embed_query_cached(query: str) -> list[float]:
    """Return a cached embedding vector for a normalized user query."""
    key = " ".join((query or "").strip().lower().split())
    return list(_embed_query_cached_impl(key, config.EMBEDDING_MODEL))


def clear_query_embedding_cache() -> None:
    """Clear the LRU cache for query embeddings."""
    _embed_query_cached_impl.cache_clear()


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
