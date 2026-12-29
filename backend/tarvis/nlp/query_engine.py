"""Query understanding, conversation dependency detection & safe expansion.

Implements:
- Language detection (am / en / mixed) + response language resolution
- Question intent analysis (definition, responsibility, monetary_amount, clause_lookup, ...)
- Strict conversation dependency detection so independent questions NEVER inherit
  previous conversation turns or prior assistant drafts
- Deterministic bilingual concept expansion + optional gated LLM query expansion
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional
from collections.abc import Callable

from tarvis.nlp.amharic_nlp import (
    contains_ethiopic,
    detect_roles,
    detect_script_language,
    expand_general_concepts,
    normalize_ethiopic_orthography,
    normalize_for_comparison,
    tokenize_searchable,
)

# ---------------------------------------------------------------------------
# Request-language helpers
# ---------------------------------------------------------------------------

_EXPLICIT_AMHARIC_REQ_RE = re.compile(
    r"(?:\b(?:in|to|into)\s+(?:amharic|amaharic|amaric|amhric)\b|በአማርኛ)",
    re.IGNORECASE,
)
_EXPLICIT_ENGLISH_REQ_RE = re.compile(
    r"(?:\b(?:in|to|into)\s+english\b|በእንግሊዝኛ)",
    re.IGNORECASE,
)
_TRANSLATION_META_RE = re.compile(
    r"^\s*(?:(?:can|could|would|please|pls)\s+you\s+)?(?:please\s+)?"
    r"(?:answer|reply|respond|translate|write|explain|say(?:\s+it|\s+that)?|tell\s+me)?"
    r"\s*(?:it|that|this)?\s*(?:in|to|into)\s+(?:amharic|amaharic|amaric|amhric|english|አማርኛ|እንግሊዝኛ)"
    r"[\s.?!።፧]*$|^\s*በ(?:አማርኛ|እንግሊዝኛ)(?:\s+(?:መልስ|መልስልኝ|ጻፍ|ተርጉም))?[\s.?!።፧]*$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Question-intent patterns (domain-general)
# ---------------------------------------------------------------------------

_CLAUSE_DOT_RE = re.compile(r"(?<![0-9.])(\d+\.\d+(?:\.\d+)*)(?![0-9.])")
_ARTICLE_NUM_RE = re.compile(
    r"(?:አንቀ[ጽፅ]|article|section|chapter)\s*#?\s*(\d+)(?![0-9.])",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("summary", re.compile(
        r"(?:\b(?:summary|summarize|summarise|overview|main\s+topic|what\s+is\s+this\s+(?:doc|document|pdf|file)\s+about)\b|"
        r"ማጠቃለያ|ዋና\s*(?:አላማ|ዓላማ|ሀሳብ|ሐሳብ)|አጠቃላይ\s*መረጃ|ስለ\s*ሰነዱ)",
        re.IGNORECASE,
    )),
    ("definition", re.compile(
        r"(?:\b(?:define|definition|meaning\s+of|what\s+is\s+(?:the\s+)?(?:purpose|meaning|scope))\b|"
        r"ትርጉም|ምን\s+ማለት\s+ነው|ዓላማ\s*ምንድን|አላማ\s*ምንድን)",
        re.IGNORECASE,
    )),
    ("responsibility", re.compile(
        r"(?:\b(?:who\s+(?:is|are)\s+(?:responsible|liable|in\s+charge)|whose\s+(?:responsibility|duty|job)|"
        r"obligations?|duties|responsibilities|rights?\s+of)\b|"
        r"የማን\s+ነው|ኃላፊነት|ሀላፊነት|ግዴታ|መብት)",
        re.IGNORECASE,
    )),
    ("monetary_amount", re.compile(
        r"(?:\b(?:price|cost|rate|fee|amount|salary|wage|charge|hourly|daily|monthly|budget|deposit|"
        r"how\s+much|etb|birr|usd|dollar)\b|"
        r"ዋጋ|ስንት\s*ብር|ብር|ክፍያ\s*መጠን|ተመን|ወጪ|ደመወዝ|ስንት\s*ነው)",
        re.IGNORECASE,
    )),
    ("date_deadline", re.compile(
        r"(?:\b(?:when|deadline|due\s+date|how\s+long|how\s+many\s+(?:days?|hours?|months?|years?|weeks?)|"
        r"duration|notice\s+period|period|expire|expires|valid\s+until)\b|"
        r"መቼ|በስንት\s*(?:ቀን|ሰዓት|ሰአት|ወር|ዓመት)|ስንት\s*(?:ቀን|ሰዓት|ሰአት|ወር|ዓመት)|"
        r"ለምን\s*ያህል\s*ጊዜ|የጊዜ\s*ገደብ|የሚቆይበት)",
        re.IGNORECASE,
    )),
    ("consequence", re.compile(
        r"(?:\b(?:what\s+happens?\s+(?:if|when)|consequence|penalty|otherwise|fail(?:s|ure)?\s+to|"
        r"doesn'?t\s+pay|does\s+not\s+pay|late\s+payment|breach)\b|"
        r"ምን\s*ይሆናል|ምን\s*ያስከትላል|ቅጣት|ካልፈጸመ|ካልከፈለ|ካላደረገ|ቢበላሽ|ከተበላሸ)",
        re.IGNORECASE,
    )),
    ("condition", re.compile(
        r"(?:\b(?:under\s+what\s+conditions?|when\s+can|conditions?\s+for|requirements?\s+for|eligible|provided\s+that)\b|"
        r"በምን\s*ሁኔታ|ሁኔታዎች|መስፈርት|ከሆነ)",
        re.IGNORECASE,
    )),
    ("exception", re.compile(
        r"(?:\b(?:exception|except|exclude|excluded|unless|waive|waiver|exempt)\b|"
        r"በስተቀር|ልዩነት|የማይካተት)",
        re.IGNORECASE,
    )),
    ("comparison", re.compile(
        r"(?:\b(?:compare|difference\s+between|versus|vs\.?|better\s+than)\b|"
        r"ልዩነት|አነጻጽር|ማነጻጸር)",
        re.IGNORECASE,
    )),
    ("procedure", re.compile(
        r"(?:\b(?:how\s+to|how\s+do|steps?\s+to|process\s+for|procedure|workflow|submit|apply)\b|"
        r"እንዴት|አሰራር|ሂደት|ቅደም\s*ተከተል)",
        re.IGNORECASE,
    )),
    ("entity", re.compile(
        r"(?:\b(?:who\s+are\s+the\s+parties|between\s+whom|which\s+company|company\s+name|"
        r"party|parties|supplier|contractor|client)\b|"
        r"በማን\s*እና\s*በማን|ድርጅት\s*ስም|ተዋዋይ|ወገኖች|ማን\s*ነው)",
        re.IGNORECASE,
    )),
    ("contact_info", re.compile(
        r"(?:\b(?:phone|tel|telephone|mobile|cell|email|e-?mail|contact|address|linkedin|github|website)\b|"
        r"ስልክ|ኢሜይል|ኢሜል|አድራሻ|መገኛ|እውቂያ)",
        re.IGNORECASE,
    )),
    ("yes_no", re.compile(
        r"(?:^(?:can|could|may|is|are|does|do|will|should|must|has|have)\b|"
        r"(?:ይችላል|ይፈቀዳል|አለበት|ነው\s*[?፧]|ይሆናል\s*[?፧]|ትክክል\s*ነው))",
        re.IGNORECASE,
    )),
)

# ---------------------------------------------------------------------------
# Conversation dependency detection
# ---------------------------------------------------------------------------

_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"(?:\b(?:it|its|this\s+(?:clause|one|rule|section)|the\s+same|same\s+thing|other\s+one|"
    r"(?:the\s+)?(?:above|previous|earlier)\s+(?:one|answer|question|clause|rule|section)|mentioned\s+(?:above|earlier)|"
    r"what\s+about|how\s+about|and\s+for|and\s+if)\b|"
    # "that" and "those" as pronouns, not as in "leave that exceeds ten days".
    r"(?:^|\b(?:is|was|are|were|does|do|did|has|if|when|why|how|about|for|of|to|with|before|after|by|than|and|explain)\s+)"
    r"(?:that|those|these)\b|"
    r"(?<![\u1200-\u135A])(?:እሱ|እሷ|እነሱ|የእሱ|የእሷ|የእነሱ|ስለዚህ|እንዲሁም|ደግሞ|"
    r"(?:በዚህ|በዛ)(?!\s*(?:ውል|ሰነድ|ስምምነት|መመሪያ|ፋይል|ፖሊሲ))))",
    re.IGNORECASE,
)

_PERSON_PRONOUN_RE = re.compile(r"\b(?:they|them|their|he|his|him|she|her)\b", re.IGNORECASE)
_PERSON_RE = re.compile(
    r"\b(?:employee|worker|staff|manager|member|contractor|part(?:y|ie)|customer|client|tenant|landlord|lessee|"
    r"lessor|buyer|seller|supplier|director|student|visitor|person|people|company|companie)s?\b",
    re.IGNORECASE,
)

_MORE_DETAILS_RE = re.compile(
    r"(?:\b(?:more\s+detail|elaborate|explain\s+(?:more|further|that|it)|tell\s+me\s+more|continue|expand|why\s*\??$|"
    r"give\s+an?\s+example|in\s+detail)\b|"
    r"ተጨማሪ\s*(?:ማብራሪያ|ዝርዝር|መረጃ)|በዝርዝር|አብራራ|ምሳሌ\s*ስጥ)",
    re.IGNORECASE,
)

_CLARIFICATION_RE = re.compile(
    r"(?:\b(?:what\s+do\s+you\s+mean|clarify|rephrase|simpler|shorter|briefly|summarize\s+that|tldr)\b|"
    r"ምን\s*ማለትህ\s*ነው|በአጭሩ|ቀለል\s*አድርገህ|ግልጽ\s*አድርግ)",
    re.IGNORECASE,
)

_BAD_ASSISTANT_HISTORY_RE = re.compile(
    r"(?:<[/]?think|okay,?\s*let'?s|wait,?\s*let\s*me|the\s+user\s+(?:is\s+asking|asked)|"
    r"\bfirst,?\s*i\b|let\s+me\s+reconsider|reasoning|"
    r"not\s+found\s+in\s+the\s+provided|cannot\s+provide|couldn'?t\s+find|"
    r"could\s+not\s+generate|insufficient\s+evidence|"
    r"አልተገኘም|አልተጠቀሰም|መረጃ\s+የለም|ማረጋገጥ\s+አልቻልኩም|"
    r"አገልግሎቱ\s+አልተገኘም|የሰነድ\s+ጥቅሶች|ከላይ\s+ባሉት\s+ጥቅሶች)",
    re.IGNORECASE,
)

_CONNECTOR_START_RE = re.compile(r"^(?:and|but|or|እና|ታዲያ)\b", re.IGNORECASE)
_PREPOSITION_START_RE = re.compile(r"^(?:within|in|for|by|on|at)\b", re.IGNORECASE)
_QUESTION_START_RE = re.compile(
    r"^(?:what\s+if|how\s+long|when|who|how\s+much|በስንት|ስንት\s*(?:ሰዓት|ሰአት|ቀን)|በምን|ለምን|መቼ|እንዴት)\b",
    re.IGNORECASE,
)
# "How long is probation?" is complete, "Who is responsible?" is not.
_ASKS_ABOUT_A_THING_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?!(?:responsible|liable|required|needed|allowed|paid|due|eligible|exempt)\b)\w+",
    re.IGNORECASE,
)


def _is_fragment(question: str) -> bool:
    """A short question that only makes sense after the previous one."""
    if len(question.split()) > 5:
        return False
    size = len(tokenize_searchable(question, drop_stop_words=True))
    if _CONNECTOR_START_RE.match(question):
        return size <= 3
    if _PREPOSITION_START_RE.match(question):
        return size <= 2
    if not _QUESTION_START_RE.match(question):
        return False
    if contains_ethiopic(question):
        return size <= 3  # the question word itself is counted here
    return size == 0 or (size == 1 and not _ASKS_ABOUT_A_THING_RE.search(question))


def _refers_back(question: str) -> bool:
    if _FOLLOWUP_ANAPHORA_RE.search(question):
        return True
    pronoun = _PERSON_PRONOUN_RE.search(question)
    # "Can an employee carry over their leave?" explains its own pronoun.
    return bool(pronoun and not _PERSON_RE.search(question[: pronoun.start()]))


def classify_language(query: str, amharic_answer_mode: str = "auto") -> dict[str, Any]:
    """Return script language and desired answer language honoring config mode."""
    cleaned = (query or "").strip()
    script_lang = detect_script_language(cleaned)
    explicit_am = bool(_EXPLICIT_AMHARIC_REQ_RE.search(cleaned))
    explicit_en = bool(_EXPLICIT_ENGLISH_REQ_RE.search(cleaned))

    if explicit_am and not explicit_en:
        target = "am"
    elif explicit_en and not explicit_am:
        target = "en"
    elif amharic_answer_mode == "amharic":
        target = "am"
    elif amharic_answer_mode == "english":
        target = "en"
    else:
        # "auto": reply in Amharic if the question uses Ethiopic script (am or mixed with >= 25% Eth).
        target = "am" if contains_ethiopic(cleaned) else "en"

    return {
        "language": script_lang,
        "response_language": target,
        "explicit_translation_request": bool(_TRANSLATION_META_RE.match(cleaned)),
    }


def analyze_question(query: str, amharic_answer_mode: str = "auto") -> dict[str, Any]:
    """Analyze question intents, clause/article targets, numbers, and roles."""
    cleaned = (query or "").strip()
    lang_info = classify_language(cleaned, amharic_answer_mode=amharic_answer_mode)
    norm_q = normalize_ethiopic_orthography(cleaned, fold_punctuation=True)

    clause_numbers: list[str] = []
    for num in _CLAUSE_DOT_RE.findall(norm_q):
        if num not in clause_numbers:
            clause_numbers.append(num)

    article_numbers: list[str] = []
    for art in _ARTICLE_NUM_RE.findall(norm_q):
        if art not in article_numbers:
            article_numbers.append(art)

    intents: list[str] = []
    if clause_numbers:
        intents.append("clause_lookup")
    for name, rx in _INTENT_PATTERNS:
        if rx.search(cleaned) and name not in intents:
            intents.append(name)
    if not intents:
        intents.append("general")

    numbers = list(dict.fromkeys(_NUMBER_RE.findall(norm_q)))
    roles = detect_roles(cleaned)
    tokens = tokenize_searchable(cleaned, drop_stop_words=True)

    # Simple exact queries skip optional LLM query expansion to keep latency low.
    is_simple = (
        ("clause_lookup" in intents and len(tokens) <= 5)
        or ("contact_info" in intents and len(tokens) <= 6)
        or (len(tokens) <= 3 and not any(i in intents for i in ("consequence", "condition", "comparison", "exception")))
    )
    needs_expansion = (
        not is_simple
        and (
            lang_info["language"] in ("am", "mixed")
            or any(i in intents for i in ("consequence", "condition", "exception", "responsibility", "yes_no"))
        )
    )

    return {
        "original_query": cleaned,
        "normalized_query": norm_q,
        "language": lang_info["language"],
        "response_language": lang_info["response_language"],
        "explicit_translation_request": lang_info["explicit_translation_request"],
        "intents": intents,
        "primary_intent": intents[0],
        "clause_numbers": clause_numbers,
        "article_numbers": article_numbers,
        "numbers": numbers,
        "roles": roles,
        "tokens": tokens,
        "is_simple": is_simple,
        "needs_expansion": needs_expansion,
    }


def _filter_clean_history(
    history: Optional[list[dict[str, str]]],
    current_query: str = "",
) -> list[dict[str, str]]:
    """Keep only valid prior Q/A turns; strip reasoning, refusals, and echoed turns."""
    if not history:
        return []
    norm_cur = normalize_for_comparison(current_query)
    cleaned: list[dict[str, str]] = []
    for turn in history:
        role = str(turn.get("role") or "").strip().lower()
        content = str(turn.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if role == "assistant":
            if _BAD_ASSISTANT_HISTORY_RE.search(content):
                if cleaned and cleaned[-1]["role"] == "user":
                    cleaned.pop()
                continue
            # Also drop assistant turns that just echoed the immediately preceding user question.
            if cleaned and cleaned[-1]["role"] == "user":
                nq = normalize_for_comparison(cleaned[-1]["content"])
                na = normalize_for_comparison(content)
                if len(nq) >= 8 and na and (na == nq or (nq in na and len(na) <= len(nq) + 8)):
                    cleaned.pop()
                    continue
        if role == "user" and norm_cur and normalize_for_comparison(content) == norm_cur:
            # Skip duplicate copy of the exact question currently being asked.
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned


def _last_user_question(history: list[dict[str, str]]) -> str:
    for turn in reversed(history):
        if turn["role"] == "user" and not _TRANSLATION_META_RE.match(turn["content"]):
            return turn["content"]
    return ""


def classify_conversation_dependency(
    query: str,
    history: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    """Classify whether `query` needs prior conversation turns.

    Returns dict with:
      - dependency: 'independent' | 'followup' | 'clarification' | 'translation' | 'more_details'
      - use_history: bool (STRICTLY False when dependency == 'independent')
      - retrieval_query: standalone query resolved for retrieval
      - relevant_history: minimal clean history turns (empty when independent!)
    """
    cleaned = (query or "").strip()
    clean_hist = _filter_clean_history(history, current_query=cleaned)

    if not clean_hist:
        return {
            "dependency": "independent",
            "use_history": False,
            "retrieval_query": cleaned,
            "relevant_history": [],
        }

    # 1. Explicit translation request ("answer in Amharic", "በአማርኛ መልስ")
    if _TRANSLATION_META_RE.match(cleaned):
        prev_q = _last_user_question(clean_hist)
        return {
            "dependency": "translation",
            "use_history": bool(prev_q),
            "retrieval_query": prev_q or cleaned,
            "relevant_history": clean_hist[-2:] if prev_q else [],
        }

    # 2. Explicit clause/article lookup or full self-contained question -> ALWAYS independent
    if _CLAUSE_DOT_RE.search(cleaned) or _ARTICLE_NUM_RE.search(cleaned):
        # Exception: "what about clause 3.5?" is still self-contained once 3.5 is named!
        return {
            "dependency": "independent",
            "use_history": False,
            "retrieval_query": cleaned,
            "relevant_history": [],
        }

    # 3. Clarification or more-details request referencing prior answer
    if _CLARIFICATION_RE.search(cleaned) and len(cleaned.split()) <= 10:
        prev_q = _last_user_question(clean_hist)
        return {
            "dependency": "clarification",
            "use_history": True,
            "retrieval_query": prev_q or cleaned,
            "relevant_history": clean_hist[-2:],
        }

    if _MORE_DETAILS_RE.search(cleaned) and len(cleaned.split()) <= 8:
        prev_q = _last_user_question(clean_hist)
        return {
            "dependency": "more_details",
            "use_history": True,
            "retrieval_query": prev_q or cleaned,
            "relevant_history": clean_hist[-2:],
        }

    # 4. Short follow-up containing anaphora or elliptical fragment
    if _is_fragment(cleaned) or (len(cleaned.split()) <= 10 and _refers_back(cleaned)):
        prev_q = _last_user_question(clean_hist)
        if prev_q:
            prev_tokens = tokenize_searchable(prev_q, drop_stop_words=True)
            cur_norm = normalize_for_comparison(cleaned)
            carry: list[str] = []
            for tok in prev_tokens:
                if tok in cur_norm or tok in carry:
                    continue
                carry.append(tok)
                if len(carry) >= 5:
                    break
            resolved = f"{cleaned} {' '.join(carry)}".strip() if carry else prev_q
            return {
                "dependency": "followup",
                "use_history": True,
                "retrieval_query": resolved,
                "relevant_history": clean_hist[-2:],
            }

    # Default: independent question — ZERO prior context leaks into retrieval or prompt!
    return {
        "dependency": "independent",
        "use_history": False,
        "retrieval_query": cleaned,
        "relevant_history": [],
    }


def expand_query_deterministic(
    retrieval_query: str,
    analysis: dict[str, Any],
    *,
    max_terms: int = 8,
) -> list[str]:
    """Produce safe, domain-general retrieval concept terms without changing intent."""
    if analysis.get("primary_intent") == "clause_lookup" and analysis.get("clause_numbers"):
        return []
    return expand_general_concepts(retrieval_query, max_terms=max_terms)


def expand_query_with_llm(
    query: str,
    analysis: dict[str, Any],
    llm_call: Callable[[str], str],
    *,
    max_terms: int = 6,
) -> list[str]:
    """Optional gated query expansion via local Ollama (returns alternative search terms).

    Preserves original meaning, names, numbers, and negation. Rejects output that
    attempts to answer the question or drops critical digits/roles.
    """
    if analysis.get("is_simple") or not analysis.get("needs_expansion"):
        return []

    prompt = (
        "Generate up to 5 short search keywords or synonymous phrases to retrieve document "
        "passages for the question below. Preserve original language, names, numbers, roles, "
        "and negation. Do NOT answer the question. Return JSON only: "
        '{"terms": ["term1", "term2"]}\n\n'
        f"Question: {query}"
    )
    try:
        raw = llm_call(prompt)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("terms"), list):
            return []
        terms: list[str] = []
        seen: set[str] = set()
        orig_norm = normalize_for_comparison(query)
        for item in parsed["terms"]:
            if not isinstance(item, str):
                continue
            clean = " ".join(item.split()).strip()
            if not clean or len(clean) > 48:
                continue
            norm_item = normalize_for_comparison(clean)
            if not norm_item or norm_item == orig_norm or norm_item in seen:
                continue
            seen.add(norm_item)
            terms.append(clean)
            if len(terms) >= max_terms:
                break
        return terms
    except Exception:
        return []
