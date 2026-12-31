"""Reusable structured-output schema & grounding validator for bilingual RAG answers.

IMPORTANT:
- Contains ZERO hardcoded answers and ZERO document-specific bypass functions.
- Normal document questions are ALWAYS composed by the configured LLM (gemma4:e2b).
- Validates answers strictly for:
  1. Valid JSON matching {"answer", "sources", "status"}
  2. Non-empty final answer and allowed status enum
  3. Target response language compliance (Amharic vs English)
  4. No leaked internal reasoning, thinking tags, raw JSON, or prompt instructions
  5. No echoed current question or previous user question (normalized similarity)
  6. Valid cited source IDs existing in supplied evidence
  7. Agreement with the cited sources: numbers, units, names, contacts, parties, negation and
     subject (grounding.py)
"""

from __future__ import annotations

import json
import re
from typing import Any, Final

from tarvis.nlp import grounding
from tarvis.nlp.amharic_nlp import (
    contains_ethiopic,
    ethiopic_ratio,
    normalize_for_comparison,
    tokenize_searchable,
)

ALLOWED_STATUSES: Final[tuple[str, ...]] = (
    "answered",
    "insufficient_evidence",
    "blank_field",
    "ambiguous",
)

# Phrases that leak internal reasoning, thinking traces, or prompt instructions.
_REASONING_OR_PROMPT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:<[/]?think[^>]*>|"
    r"\b(?:okay,?\s*let'?s|let\s+me\s+(?:reconsider|check|analyze|break|read)|"
    r"wait,?\s*let\s+me|the\s+user\s+(?:is\s+asking|asked|wants)|"
    r"breaking\s+down\s+the|first,?\s*i\s+need\s+to|according\s+to\s+my\s+instructions|"
    r"system\s+prompt|json\s+schema|return\s+json)\b|"
    r"ተጠቃሚው|እስቲ\s*እን|በመጀመሪያ\s*ጥያቄ|እያሰብኩ|ጥያቄውን\s*እን|"
    r"የሰነድ\s*ጥቅሶች|ከላይ\s*ባሉት\s*ጥቅሶች|በግልጽ፣?\s*አጭር|ትክክለኛ\s*አማር|"
    r"ያልተጠቀሰ\s*መረጃ|ቃላትን\s*አትድገም|መመሪያ\s*[:፡])",
    re.IGNORECASE,
)


def answer_schema(source_ids: list[str]) -> dict[str, Any]:
    """Structured JSON schema enforcing answer + supporting source IDs + status."""
    sid_list = source_ids if source_ids else ["S1"]
    return {
        "type": "object",
        "required": ["answer", "sources", "status"],
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": sid_list},
            },
            "status": {
                "type": "string",
                "enum": list(ALLOWED_STATUSES),
            },
        },
    }


def _looks_like_question_echo(answer: str, candidate_questions: list[str]) -> bool:
    """Detect verbatim or near-verbatim question repetition without banning shared terms."""
    norm_ans = normalize_for_comparison(answer)
    if not norm_ans:
        return False

    ans_tokens = set(tokenize_searchable(answer, drop_stop_words=True))
    for raw_q in candidate_questions:
        q = (raw_q or "").strip()
        if not q:
            continue
        norm_q = normalize_for_comparison(q)
        if len(norm_q) < 8:
            continue
        # Exact match or question repeated with tiny trailing filler.
        if norm_ans == norm_q:
            return True
        if norm_q in norm_ans and len(norm_ans) <= len(norm_q) + 12:
            return True
        # Answer starts by literally repeating the full user question.
        if norm_ans.startswith(norm_q) and len(norm_q) >= 16:
            return True
        # High token-set overlap when answer ends with a question mark (echoed question).
        if answer.rstrip().endswith(("?", "፧")):
            q_tokens = set(tokenize_searchable(q, drop_stop_words=True))
            if q_tokens and ans_tokens:
                overlap = len(q_tokens & ans_tokens) / max(len(q_tokens | ans_tokens), 1)
                if overlap >= 0.72:
                    return True
    return False


def validate_structured_response(
    raw: str,
    allowed: dict[str, str],
    *,
    response_language: str = "am",
    query: str = "",
    history_questions: list[str] | None = None,
    allow_plain_text_fallback: bool = False,
) -> dict[str, Any]:
    """Validate an LLM response and return a structured result dict.

    Returns:
      {
        "valid": bool,
        "reason": str | None,         # internal diagnostic code on failure
        "status": str,                # answered | insufficient_evidence | blank_field | ambiguous
        "answer": str,                # cleaned answer text WITH [S#] citations (when valid)
        "sources": list[str],         # validated source IDs
      }
    """
    raw_text = (raw or "").strip()
    if not raw_text:
        return {"valid": False, "reason": "empty_response", "status": "answered", "answer": "", "sources": []}

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, dict):
            parsed = obj
    except (TypeError, ValueError):
        # Attempt to unwrap stray markdown ```json fences if present.
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
        if fence:
            try:
                obj = json.loads(fence.group(1))
                if isinstance(obj, dict):
                    parsed = obj
            except (TypeError, ValueError):
                parsed = None

    if parsed is None:
        if allow_plain_text_fallback:
            return {"valid": False, "reason": "invalid_json", "status": "answered", "answer": "", "sources": []}
        return {"valid": False, "reason": "invalid_json", "status": "answered", "answer": "", "sources": []}

    if not {"answer", "sources"}.issubset(parsed.keys()):
        return {"valid": False, "reason": "missing_fields", "status": "answered", "answer": "", "sources": []}

    raw_answer = parsed.get("answer")
    raw_sources = parsed.get("sources")
    raw_status = str(parsed.get("status") or "answered").strip()
    if raw_status not in ALLOWED_STATUSES:
        raw_status = "answered"

    if not isinstance(raw_answer, str) or not isinstance(raw_sources, list):
        return {"valid": False, "reason": "bad_field_types", "status": raw_status, "answer": "", "sources": []}

    # Validate source IDs strictly against supplied passages.
    clean_sources: list[str] = []
    seen_sids: set[str] = set()
    for ref in raw_sources:
        if not isinstance(ref, str) or ref not in allowed:
            return {"valid": False, "reason": "invalid_source_id", "status": raw_status, "answer": "", "sources": []}
        if ref not in seen_sids:
            seen_sids.add(ref)
            clean_sources.append(ref)

    # Keep line breaks, so lists stay lists.
    answer = "\n".join(line for line in (" ".join(ln.split()) for ln in raw_answer.splitlines()) if line)
    # Strip any duplicate inline [S#] brackets inside answer before re-appending canonical citations.
    answer = re.sub(r"\s*\[S\d+(?:\s*,\s*S\d+)*\]", "", answer).strip()

    if raw_status == "insufficient_evidence":
        if not clean_sources and not answer:
            return {"valid": True, "reason": None, "status": "insufficient_evidence", "answer": "", "sources": []}
        if answer and _REASONING_OR_PROMPT_RE.search(answer):
            return {"valid": False, "reason": "reasoning_or_prompt_leak", "status": raw_status, "answer": "", "sources": []}
        # Never return an echoed user question as an insufficient_evidence reply.
        if answer and _looks_like_question_echo(answer, [query, *(history_questions or [])]):
            return {"valid": True, "reason": None, "status": "insufficient_evidence", "answer": "", "sources": []}
        return {"valid": True, "reason": None, "status": "insufficient_evidence", "answer": answer, "sources": clean_sources}

    if raw_status == "blank_field":
        if not answer or _REASONING_OR_PROMPT_RE.search(answer):
            return {"valid": False, "reason": "invalid_blank_field_msg", "status": raw_status, "answer": "", "sources": []}
        if not clean_sources:
            return {"valid": False, "reason": "missing_sources", "status": raw_status, "answer": "", "sources": []}
        if response_language == "am" and ethiopic_ratio(answer) < 0.45:
            return {"valid": False, "reason": "wrong_language_expected_am", "status": raw_status, "answer": "", "sources": []}
        if response_language == "en" and ethiopic_ratio(answer) > 0.45:
            return {"valid": False, "reason": "wrong_language_expected_en", "status": raw_status, "answer": "", "sources": []}
        cited = " ".join(f"[{s}]" for s in clean_sources)
        return {"valid": True, "reason": None, "status": "blank_field", "answer": f"{answer} {cited}", "sources": clean_sources}

    if not answer:
        return {"valid": False, "reason": "empty_answer", "status": raw_status, "answer": "", "sources": []}

    if len(answer) > 1600:
        return {"valid": False, "reason": "answer_too_long", "status": raw_status, "answer": "", "sources": []}

    if not clean_sources:
        # Model gave an answer claiming facts with zero citations -> reject.
        return {"valid": False, "reason": "missing_sources", "status": raw_status, "answer": "", "sources": []}

    if _REASONING_OR_PROMPT_RE.search(answer):
        return {"valid": False, "reason": "reasoning_or_prompt_leak", "status": raw_status, "answer": "", "sources": []}

    # Reject echoed raw JSON markers or bracket artifacts.
    if any(tok in answer for tok in ("{", "}", "```", "<think>", "</think>")):
        return {"valid": False, "reason": "artifact_leak", "status": raw_status, "answer": "", "sources": []}

    # Check question echo (current question OR any prior user question in conversation).
    all_questions = [query, *(history_questions or [])]
    if _looks_like_question_echo(answer, all_questions):
        return {"valid": False, "reason": "question_echo", "status": raw_status, "answer": "", "sources": []}

    evidence = " ".join(allowed[s] for s in clean_sources)

    # "60" or "47,500 Birr" is right in every language. Write its unit in the language of the answer.
    only_number = grounding.is_only_number(answer)
    if only_number:
        completed = grounding.complete_number(answer, evidence, response_language)
        if completed is None:
            return {"valid": False, "reason": "bare_number", "status": raw_status, "answer": "", "sources": []}
        answer = completed

    # Language compliance check.
    if only_number:
        pass
    elif response_language == "am":
        if not re.search(r"[\u1200-\u135A]{2,}", answer):
            return {"valid": False, "reason": "wrong_language_expected_am", "status": raw_status, "answer": "", "sources": []}
        # Allow source-backed Latin identifiers/emails/names, disallow English prose commentary.
        ans_latin = set(re.findall(r"[A-Za-z]+", answer))
        ev_latin = set(re.findall(r"[A-Za-z]+", evidence))
        unknown_latin = ans_latin - ev_latin
        if len(unknown_latin) >= 3 or ethiopic_ratio(answer) < 0.45:
            return {"valid": False, "reason": "wrong_language_expected_am", "status": raw_status, "answer": "", "sources": []}
    elif response_language == "en":
        # Allow quoting short Amharic names/terms verbatim from evidence, disallow full Amharic answers.
        if ethiopic_ratio(answer) > 0.45:
            return {"valid": False, "reason": "wrong_language_expected_en", "status": raw_status, "answer": "", "sources": []}
        if not re.search(r"[A-Za-z]{2,}", answer):
            return {"valid": False, "reason": "wrong_language_expected_en", "status": raw_status, "answer": "", "sources": []}

    problem = grounding.find_problem(answer, evidence, query)
    if problem:
        # The sources tell the caller which passages misled the model.
        return {"valid": False, "reason": problem, "status": raw_status, "answer": "", "sources": clean_sources}

    # Reject bare article/section headings returned instead of an actual answer.
    if (
        len(answer.split()) <= 9
        and re.match(r"^(?:አንቀ[ጽፅ]|article|section|chapter)\s*\d+\b", answer, re.IGNORECASE)
        and not re.search(r"[.!?።፧]|ነው|ይሆናል|አለበት|አለው|is\b|are\b|must\b|shall\b", answer, re.IGNORECASE)
    ):
        return {"valid": False, "reason": "bare_heading_answer", "status": raw_status, "answer": "", "sources": []}

    # Reject dangling incomplete trailing punctuation/conjunctions.
    if re.search(r"(?:,\s*|:\s*|፤\s*|ወይም\s*|እና\s*|\band\s*|\bor\s*)$", answer, re.IGNORECASE):
        return {"valid": False, "reason": "incomplete_sentence", "status": raw_status, "answer": "", "sources": []}

    cited = " ".join(f"[{s}]" for s in clean_sources)
    return {
        "valid": True,
        "reason": None,
        "status": raw_status,
        "answer": f"{answer} {cited}",
        "sources": clean_sources,
    }


def validate(
    raw: str,
    allowed: dict[str, str],
    *,
    query: str = "",
    history_questions: list[str] | None = None,
    response_language: str = "am",
) -> str | None:
    """Compatibility wrapper returning final answer, '' for abstention, or None if invalid."""
    res = validate_structured_response(
        raw,
        allowed,
        response_language=response_language,
        query=query,
        history_questions=history_questions,
    )
    if not res["valid"]:
        return None
    if res["status"] == "insufficient_evidence" and not res["sources"]:
        return ""
    return res["answer"]


def corrective_instruction(reason: str, response_language: str = "am") -> str:
    """Return a concise single-retry corrective hint targeted at the specific failure reason."""
    reason = reason.split(":")[0]
    if response_language == "am":
        hints = {
            "wrong_language_expected_am": "መልስህን በግልጽ አማርኛ ብቻ ጻፍ። በእንግሊዝኛ አትጻፍ።",
            "question_echo": "ጥያቄውን አትድገም። በሰነዱ ላይ ያለውን ቀጥተኛ መልስ ብቻ ጻፍ።",
            "reasoning_or_prompt_leak": "የአስተሳሰብ ሂደትህን ወይም መመሪያውን አታሳይ። የመጨረሻውን መልስ ብቻ ስጥ።",
            "role_reversal": "የተለያዩ ወገኖችን ሚና እና ግዴታ በሰነዱ መሠረት በትክክል ጠብቅ።",
            "negation_mismatch": "ሰነዱ የሚፈቅደውን እና የሚከለክለውን በትክክል ጠብቅ፤ አሉታዊውን ወደ አዎንታዊ አትቀይር።",
            "ungrounded_numbers": "በምንጮቹ ውስጥ ያሉትን ቁጥሮች ብቻ ተጠቀም።",
            "wrong_unit": "ከቁጥሩ ጋር ያለውን መለኪያ ከምንጩ በትክክል ገልብጥ (ለምሳሌ የስራ ቀናት፣ ተከታታይ ቀናት፣ ወራት፣ ብር)።",
            "bare_number": "ቁጥሩን ከነመለኪያው ጻፍ (ለምሳሌ ቀናት፣ ወራት፣ ብር)።",
            "off_topic": "የተጠየቀውን ብቻ መልስ። መልሱ በምንጮቹ ውስጥ ከሌለ status ን insufficient_evidence አድርግ።",
            "ungrounded_name": "በምንጮቹ ውስጥ ያሉትን ስሞች ብቻ ተጠቀም።",
            "ungrounded_contact": "አድራሻዎችን ከምንጮቹ ላይ በትክክል ገልብጥ።",
            "missing_sources": "በ sources ውስጥ መልሱን የሚደግፉትን የምንጭ መለያዎች (ለምሳሌ S1) አስገባ።",
            "invalid_source_id": "ከቀረቡት የምንጭ መለያዎች ብቻ ተጠቀም።",
            "incomplete_sentence": "ሙሉና አጭር ዓረፍተ ነገር ብቻ ጻፍ።",
            "bare_heading_answer": "የአንቀጹን ርዕስ ብቻ አትመልስ፤ በውስጡ ያለውን ይዘት በአጭሩ ግለጽ።",
        }
        return hints.get(reason, "ከቀረቡት የሰነድ ክፍሎች ብቻ በመመስረት አጭርና ትክክለኛ የአማርኛ መልስ ስጥ።")
    hints_en = {
        "wrong_language_expected_en": "Write the answer clearly in English only.",
        "question_echo": "Do not repeat the question. Write only the direct factual answer.",
        "reasoning_or_prompt_leak": "Do not show reasoning or instructions. Return only the final answer.",
        "role_reversal": "Preserve each party's exact role and responsibility from the evidence.",
        "negation_mismatch": "Keep every 'not' and every prohibition exactly as in the evidence.",
        "ungrounded_numbers": "Use only numbers that appear in the evidence.",
        "wrong_unit": "Copy the unit of each number exactly from the evidence (e.g. working days, consecutive days, months, Birr).",
        "bare_number": "Write the number together with its unit (e.g. days, months, Birr).",
        "off_topic": "Answer only what was asked. If the evidence does not contain it, set status to insufficient_evidence.",
        "ungrounded_name": "Use only names that appear in the evidence.",
        "ungrounded_contact": "Copy email and web addresses exactly from the evidence.",
        "missing_sources": "Include supporting source IDs (e.g. S1) inside sources.",
        "invalid_source_id": "Use only the source IDs supplied in the prompt.",
        "incomplete_sentence": "Write one complete, concise factual answer.",
        "bare_heading_answer": "Do not return only the article heading; state the actual rule or fact concisely.",
    }
    return hints_en.get(reason, "Provide a concise, accurate English answer supported strictly by the excerpts.")


def is_amharic_text(text: str) -> bool:
    return contains_ethiopic(text)
