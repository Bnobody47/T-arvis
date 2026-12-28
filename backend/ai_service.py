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

from pdf_utils import contains_ethiopic

NO_MATCH_ANSWER = (
    "I couldn't find any matching passages in your uploaded PDFs for that question. "
    "Try rephrasing with keywords that appear in the document."
)

SYSTEM_PROMPT_BILINGUAL = (
    "You are a concise, accurate bilingual (English and Amharic / አማርኛ) document assistant. "
    "Answer strictly using only the facts written in the provided excerpts. "
    "NEVER invent facts, sections, schedules, or topics not present in the excerpts, and never repeat phrases. "
    "Always match the user's requested language strictly: "
    "if the question is in Amharic (or asks for Amharic), write your ENTIRE answer in clear, natural Amharic (አማርኛ) script ONLY — do NOT answer in English. "
    "If the question is in English, answer in English. "
    "Preserve exact names, phone numbers, emails, dates, numbers, and [filename, Page N] citations verbatim. "
    "If the requested fact is not present in the excerpts, state that briefly in the same language as the question."
)

SYSTEM_PROMPT_ENGLISH = (
    "You are a concise, accurate document assistant that can read both English and Amharic (አማርኛ) excerpts. "
    "Answer strictly using only the facts written in the provided excerpts. "
    "NEVER invent facts, schedules, or topics not present in the excerpts, and never repeat phrases. "
    "Always write your explanation in clear, natural English even when the question or document is in Amharic. "
    "Quote exact Amharic names, party fields, numbers, phone numbers, dates, and key terms verbatim when helpful, "
    "and note if a template field is blank/unfilled. "
    "Cite sources as [filename, Page N]. "
    "If the requested fact is not present in the excerpts, say so briefly."
)

# Backwards-compatible alias
SYSTEM_PROMPT = SYSTEM_PROMPT_BILINGUAL

_STRONG_AMHARIC_MODEL_RE = re.compile(r"(?:qwen3|qwen2\.5|gemma3|aya)", re.IGNORECASE)


def _should_answer_in_amharic(query: str) -> bool:
    """Return True when the LLM should generate its reply in Amharic script."""
    if not _wants_amharic_answer(query):
        return False
    mode = config.AMHARIC_ANSWER_MODE
    if mode == "english":
        return False
    if mode == "amharic":
        return True
    # "auto": enable Amharic generation on models capable of writing it fluently;
    # keep small models like gemma2:2b / llama3.2:* in clear English with verbatim quotes.
    return bool(_STRONG_AMHARIC_MODEL_RE.search(config.OLLAMA_MODEL))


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
        if config.ENABLE_LLM_ANSWERS and not model_installed:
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


_AMHARIC_REQUEST_RE = re.compile(
    r"(?:\b(?:amharic|amaharic|amaric|amhric)\b|አማርኛ)",
    re.IGNORECASE,
)
_AMHARIC_META_RE = re.compile(
    r"^\s*(?:(?:can|could|would|please|pls)\s+you\s+)?(?:please\s+)?"
    r"(?:answer|reply|respond|translate|write|explain|say(?:\s+it|\s+that)?|tell\s+me)?"
    r"\s*(?:it|that|this)?\s*(?:in|to|into)\s+(?:amharic|amaharic|amaric|amhric|አማርኛ)"
    r"[\s.?!።፧]*$|^\s*በአማርኛ(?:\s+(?:መልስ|መልስልኝ|ጻፍ|ተርጉም))?[\s.?!።፧]*$",
    re.IGNORECASE,
)
_CONTACT_QUERY_RE = re.compile(
    r"(?:\b(?:name|phone|number|tel|telephone|mobile|cell|email|e-?mail|mail|"
    r"contact|address|call|reach|cv|resume)\b|"
    r"ስም|ስልክ|ቁጥር|ኢሜይል|ኢሜል|አድራሻ|እውቂያ)",
    re.IGNORECASE,
)


def _wants_amharic_answer(query: str) -> bool:
    """Return True if the user asked in Amharic or explicitly requested Amharic."""
    cleaned = query or ""
    return contains_ethiopic(cleaned) or bool(_AMHARIC_REQUEST_RE.search(cleaned))


def _is_amharic_meta_request(query: str) -> bool:
    """Return True for follow-ups like 'can you answer in amharic?' / 'በአማርኛ መልስ'."""
    return bool(_AMHARIC_META_RE.match((query or "").strip()))


def _asks_for_contact_info(query: str) -> bool:
    """Only attach structured contact hints when the question actually involves them."""
    return bool(_CONTACT_QUERY_RE.search(query or ""))


def _last_other_user_query(
    cleaned: str,
    history: Optional[list[dict[str, str]]],
) -> str:
    if not history:
        return ""
    for turn in reversed(history):
        if str(turn.get("role", "")).strip().lower() == "user":
            candidate = str(turn.get("content", "")).strip()
            if (
                candidate
                and candidate.lower() != cleaned.lower()
                and not _is_amharic_meta_request(candidate)
            ):
                return candidate
    return ""


def rewrite_followup_query(
    query: str,
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Zero-latency follow-up query enrichment for hybrid retrieval.

    When a user asks a short referent question like "and how about for walls?"
    after "what is the concrete curing time?", or says "can you answer in amharic?",
    carries over the previous question's topic so retrieval fetches the right document.
    """
    cleaned = (query or "").strip()
    if not cleaned or not history:
        return cleaned

    if _is_amharic_meta_request(cleaned):
        prev_q = _last_other_user_query(cleaned, history)
        return prev_q if prev_q else cleaned

    words = cleaned.split()
    looks_like_followup = len(words) <= 9 and bool(_FOLLOWUP_REFERENT_RE.search(cleaned))
    if not looks_like_followup:
        return cleaned

    prev_user_query = _last_other_user_query(cleaned, history)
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


def _build_context_prompt(
    query: str,
    passages: list[dict[str, Any]],
    *,
    effective_query: Optional[str] = None,
    amharic_output: bool = False,
) -> str:
    target_query = (effective_query or query).strip()
    blocks = [
        f"[Source {idx} | {p['filename']}, Page {p['page_number']}]\n{p['content']}"
        for idx, p in enumerate(passages, start=1)
    ]
    hint_section = ""
    if _asks_for_contact_info(target_query):
        hints = fact_extractor.format_fact_hints_for_prompt(passages)
        if hints:
            hint_section = f"\n\n{hints}"

    if amharic_output:
        return (
            "የሰነድ ጥቅሶች:\n\n"
            + "\n\n---\n\n".join(blocks)
            + hint_section
            + "\n\nመመሪያ: ከላይ ባሉት ጥቅሶች ውስጥ ያለውን እውነታ ብቻ በመጠቀም "
            "መልስህን በግልጽ፣ አጭር እና ትክክለኛ አማርኛ (ግዕዝ ፊደል) ብቻ ጻፍ። "
            "በእንግሊዝኛ አትመልስ። ቃላትን አትድገም። ያልተጠቀሰ መረጃ አትፍጠር።\n\n"
            f"ጥያቄ: {target_query}\n\n"
            "መልስ (በአማርኛ ብቻ):"
        )

    reading_amharic = contains_ethiopic(target_query) or any(
        contains_ethiopic(str(p.get("content", ""))) for p in passages
    )
    if reading_amharic:
        return (
            "Document Excerpts (may be in Amharic — read carefully; words may lack spaces):\n\n"
            + "\n\n---\n\n".join(blocks)
            + hint_section
            + "\n\nInstructions: Answer the question accurately in clear, structured English "
            "using ONLY the facts in the excerpts above. Quote exact Amharic company names, "
            "headings, or numbers verbatim where helpful. Do not invent missing details.\n\n"
            f"Question: {target_query}\n\n"
            "Clear English answer:"
        )

    return (
        "Document Excerpts:\n\n"
        + "\n\n---\n\n".join(blocks)
        + hint_section
        + f"\n\nQuestion: {target_query}\n\n"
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
    # Keep context compact so smaller local models stay fast and accurate.
    context_passages = passages[: config.AI_MAX_CONTEXT_PASSAGES]
    is_meta_am = _is_amharic_meta_request(query)
    amharic_output = _should_answer_in_amharic(query)
    system_prompt = SYSTEM_PROMPT_BILINGUAL if amharic_output else SYSTEM_PROMPT_ENGLISH
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    effective_query = (
        _last_other_user_query(query.strip(), history) if is_meta_am else ""
    ) or query

    # Keep only the most recent helpful turn so prior "not found" replies or
    # English replies to an Amharic question never poison later turns.
    if history and not is_meta_am:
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
                if amharic_output and role == "assistant" and not contains_ethiopic(content):
                    # Don't let an earlier English reply pull the model back into English
                    # (and drop its paired user turn so roles stay alternating).
                    if filtered and filtered[-1]["role"] == "user":
                        filtered.pop()
                    continue
                filtered.append({"role": role, "content": content[:180]})
        messages.extend(filtered[-2:])

    messages.append(
        {
            "role": "user",
            "content": _build_context_prompt(
                query,
                context_passages,
                effective_query=effective_query,
                amharic_output=amharic_output,
            ),
        }
    )

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    endpoint = f"{base_url}/api/chat"
    has_ethiopic_context = contains_ethiopic(effective_query) or any(
        contains_ethiopic(str(p.get("content", ""))) for p in context_passages
    )
    if amharic_output:
        num_predict = max(config.OLLAMA_NUM_PREDICT, 420)
    elif has_ethiopic_context:
        num_predict = max(config.OLLAMA_NUM_PREDICT, 360)
    else:
        num_predict = config.OLLAMA_NUM_PREDICT
    body: dict[str, Any] = {
        "model": config.OLLAMA_MODEL,
        "stream": stream,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "messages": messages,
        "options": {
            "temperature": 0.0,
            "repeat_penalty": 1.15,
            "repeat_last_n": 128,
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_predict": num_predict,
        },
    }
    # Disable slow <think> traces on Qwen3 models so local RAG chat stays snappy.
    if "qwen3" in config.OLLAMA_MODEL.lower():
        body["think"] = False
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


def _best_excerpt_window(text: str, query: str, max_chars: int = 420) -> str:
    """Return the most query-relevant substring window of `text` (strips [[HL]] tags)."""
    plain = re.sub(r"\[\[/?HL\]\]", "", text or "").strip()
    plain = re.sub(r"\n{3,}", "\n\n", plain)
    if len(plain) <= max_chars:
        return plain

    # Extract meaningful Latin/Ethiopic terms (and 3-char prefixes for unspaced Amharic PDFs).
    tokens = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9\u1200-\u137F]{2,}", query or "")
        if t.lower() not in _REWRITE_STOP_WORDS
    ]
    if not tokens:
        cut = plain[:max_chars].rsplit(" ", 1)[0].strip() or plain[:max_chars]
        return f"{cut}…"

    best_pos = 0
    best_score = -1
    step = 80
    low = plain.lower()
    for start in range(0, max(1, len(plain) - max_chars + step), step):
        window = low[start : start + max_chars]
        score = 0
        for tok in tokens:
            if tok in window:
                score += 3
            elif len(tok) >= 4 and contains_ethiopic(tok) and tok[1:] in window:
                score += 2
            elif len(tok) >= 3 and tok[:3] in window:
                score += 1
        if score > best_score:
            best_score = score
            best_pos = start

    if best_pos > 0:
        # Snap backward slightly to a line break or space for cleaner reading.
        nl = plain.rfind("\n", max(0, best_pos - 40), best_pos + 1)
        sp = plain.rfind(" ", max(0, best_pos - 40), best_pos + 1)
        best_pos = max(nl, sp) + 1 if max(nl, sp) >= 0 else best_pos

    end = min(len(plain), best_pos + max_chars)
    if end < len(plain):
        sp = plain.rfind(" ", best_pos + int(max_chars * 0.6), end)
        if sp > best_pos:
            end = sp
    snippet = plain[best_pos:end].strip()
    prefix = "…" if best_pos > 0 else ""
    suffix = "…" if end < len(plain) else ""
    return f"{prefix}{snippet}{suffix}"


def build_no_match_message(query: str, *, scoped: bool = False) -> str:
    """Return a clear, honest missing-evidence message matching query language & scope."""
    if contains_ethiopic(query or ""):
        if scoped:
            return "በተመረጠው ሰነድ ውስጥ ለዚህ ጥያቄ መልስ የሚሰጥ መረጃ አላገኘሁም።"
        return "በሰነዶችዎ ውስጥ ለዚህ ጥያቄ መልስ የሚሰጥ መረጃ አላገኘሁም።"
    if scoped:
        return "I couldn't find any passage in the selected document that answers this question."
    return NO_MATCH_ANSWER


def build_extractive_answer(
    query: str,
    passages: list[dict[str, Any]],
    max_passages: int = 3,
    max_chars: int = 420,
    *,
    scoped: bool = False,
) -> str:
    """Format exact matching excerpts verbatim with clickable [filename, Page N] citations."""
    is_am = contains_ethiopic(query or "")
    if not passages:
        return build_no_match_message(query, scoped=scoped)

    header = (
        "**ከሰነዶችዎ የተገኙ በጣም ተዛማጅ ክፍሎች:**"
        if is_am
        else "**Most relevant excerpts from your documents:**"
    )
    items: list[str] = []
    for p in passages[:max_passages]:
        cite = f"[{p['filename']}, Page {p['page_number']}]"
        raw_snippet = str(p.get("snippet") or "")
        raw_content = str(p.get("content") or "")
        plain_snippet = re.sub(r"\[\[/?HL\]\]", "", raw_snippet).strip()
        if (
            "[[HL]]" in raw_snippet
            and 100 <= len(plain_snippet) <= max_chars + 40
        ):
            excerpt = plain_snippet
        else:
            excerpt = _best_excerpt_window(raw_content, query, max_chars=max_chars)
        compact = " ".join(line.strip() for line in excerpt.splitlines() if line.strip())
        items.append(f"- {cite} {compact}")
    return header + "\n\n" + "\n\n".join(items)


def answer_with_ollama(
    query: str,
    passages: list[dict[str, Any]],
    *,
    used_fallback_context: bool = False,
    scoped: bool = False,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Generate an AI answer over FTS passages while always returning source excerpts."""
    if not passages:
        return {
            "mode": "ai",
            "query": query,
            "model": config.OLLAMA_MODEL if config.ENABLE_LLM_ANSWERS else None,
            "answer_source": "direct",
            "answer": build_no_match_message(query, scoped=scoped),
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
            "model": config.OLLAMA_MODEL if config.ENABLE_LLM_ANSWERS else None,
            "answer_source": "direct",
            "answer": direct_answer,
            "ai_error": None,
            "used_fallback_context": used_fallback_context,
            "results": passages,
        }

    # Option 3: Instant offline extractive mode (no LLM rewriting / zero hallucinations).
    if not config.ENABLE_LLM_ANSWERS:
        return {
            "mode": "ai",
            "query": query,
            "model": None,
            "answer_source": "extractive",
            "answer": build_extractive_answer(query, passages),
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

    def _embed_batch(batch: list[str]) -> list[list[float]]:
        response = httpx.post(
            endpoint,
            json={
                "model": config.EMBEDDING_MODEL,
                "input": batch,
                "truncate": False,
                "keep_alive": config.OLLAMA_KEEP_ALIVE,
            },
            timeout=60.0,
        )
        if response.status_code == 404:
            raise OllamaError(
                f"Embedding model '{config.EMBEDDING_MODEL}' not found. "
                f"Run: ollama pull {config.EMBEDDING_MODEL}"
            )
        if response.status_code == 400:
            detail = (response.text or "")[:240]
            if "length" in detail.lower() or "context" in detail.lower() or "token" in detail.lower():
                if len(batch) > 1:
                    mid = len(batch) // 2
                    return _embed_batch(batch[:mid]) + _embed_batch(batch[mid:])
                raise OllamaError(
                    f"Passage exceeds embedding model '{config.EMBEDDING_MODEL}' context limit "
                    "(truncate=false). Split oversized chunks and retry."
                )
            raise OllamaError(f"Embedding request rejected (HTTP 400): {detail}")
        response.raise_for_status()
        vectors = response.json().get("embeddings") or []
        if len(vectors) != len(batch):
            raise OllamaError(
                f"Ollama returned {len(vectors)} embeddings for {len(batch)} inputs."
            )
        expected_dim = int(config.EMBEDDING_DIM)
        for vec in vectors:
            if len(vec) != expected_dim:
                raise OllamaError(
                    f"Embedding dimension mismatch for '{config.EMBEDDING_MODEL}': "
                    f"got {len(vec)}, expected {expected_dim}."
                )
        return vectors

    try:
        for start in range(0, len(texts), batch_size):
            batch = [
                _apply_embedding_prefix(str(t), is_query=is_query)
                for t in texts[start : start + batch_size]
            ]
            all_vectors.extend(_embed_batch(batch))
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
