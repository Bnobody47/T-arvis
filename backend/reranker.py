"""Evidence-based multilingual candidate reranker, deduplicator & neighbor selector.

Evaluates whether each retrieved chunk actually *supports answering* the question
rather than merely sharing a subject word or document header.
Works across English, Amharic, and mixed documents with zero hardcoded answers.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from amharic_nlp import (
    contains_ethiopic,
    detect_roles,
    has_blank_field_indicator,
    has_conditional,
    has_negation,
    has_obligation,
    normalize_ethiopic_orthography,
    tokenize_searchable,
)

_AMOUNT_VALUE_RE = re.compile(
    r"(?:\d[\d,.]*\s*(?:birr|etb|usd|eur|\$|ብር|ዶላር|%)|(?:birr|etb|usd|\$|ብር)\s*\d[\d,.]*)",
    re.IGNORECASE,
)
_TIME_VALUE_RE = re.compile(
    r"\b\d+\s*(?:hours?|hrs?|days?|weeks?|months?|years?|ቀን|ቀናት|ሰዓት|ሰአት|ወር|ዓመት)\b|\d+\s*(?:ቀን|ቀናት|ሰዓት|ሰአት|ወር|ዓመት)",
    re.IGNORECASE,
)
_CONTACT_HEADER_RE = re.compile(
    r"(?:(?:tin|vat|tax\s*id|p\.?o\.?\s*box|ፖ\.?ሳ\.?ቁ|የግብር|መለያ)|tel\s*[:.]|ስልክ\s*[:.]|@|\+\d{3})",
    re.IGNORECASE,
)
_CLAUSE_DEF_RE = re.compile(r"(?<!\d)(\d+\.\d+(?:\.\d+)*)(?!\d)")


def _token_set(text: str) -> set[str]:
    return set(tokenize_searchable(text or "", drop_stop_words=True))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _score_candidate(
    cand: dict[str, Any],
    *,
    query_tokens: set[str],
    expanded_tokens: set[str],
    analysis: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Compute a transparent multi-signal rerank score for one candidate chunk."""
    content = str(cand.get("original_text") or cand.get("content") or "")
    norm_text = str(cand.get("normalized_text") or normalize_ethiopic_orthography(content))
    section_title = str(cand.get("section_title") or "")
    clause_num = str(cand.get("clause_number") or "")
    article_num = str(cand.get("article_number") or "")
    content_type = str(cand.get("content_type") or "prose")

    doc_tokens = _token_set(norm_text)
    heading_tokens = _token_set(section_title)
    primary_intent = analysis.get("primary_intent", "general")
    intents = set(analysis.get("intents") or [])

    # 1. Base retrieval signals (RRF & semantic cosine)
    sem = float(cand.get("semantic_score") or 0.0)
    rrf = float(cand.get("rrf_score") or 0.0)
    sig_sem = sem * 1.4
    sig_rrf = min(rrf * 18.0, 1.0)

    # 2. Keyword & expanded concept coverage
    if query_tokens:
        direct_hits = len(query_tokens & doc_tokens)
        # Substring fallback for agglutinated Amharic tokens inside chunk text
        norm_lower = norm_text.lower()
        sub_hits = sum(
            1
            for qt in query_tokens
            if qt not in doc_tokens and len(qt) >= 3 and qt in norm_lower
        )
        sig_kw = min((direct_hits + 0.7 * sub_hits) / max(len(query_tokens), 1), 1.0) * 1.3
    else:
        sig_kw = 0.0

    sig_exp = 0.0
    if expanded_tokens:
        exp_hits = sum(
            1 for et in expanded_tokens if et in doc_tokens or (len(et) >= 3 and et in norm_text.lower())
        )
        sig_exp = min(exp_hits / max(len(expanded_tokens), 1), 1.0) * 0.55

    # 3. Exact clause / article match (highest precision signal!)
    sig_clause = 0.0
    target_clauses = set(analysis.get("clause_numbers") or [])
    target_articles = set(analysis.get("article_numbers") or [])
    found_clauses = set(_CLAUSE_DEF_RE.findall(content))
    if clause_num:
        found_clauses.add(clause_num)
    if target_clauses:
        if target_clauses & found_clauses:
            sig_clause += 3.0 if clause_num in target_clauses else 2.2
        elif any(tc.split(".")[0] == article_num for tc in target_clauses if article_num):
            sig_clause += 0.25
    if target_articles:
        if article_num and article_num in target_articles:
            sig_clause += 1.4
        elif any(re.search(rf"(?:አንቀ[ጽፅ]|article|section)\s*{re.escape(ta)}(?![0-9])", content, re.IGNORECASE) for ta in target_articles):
            sig_clause += 1.1

    # 4. Heading relevance
    sig_heading = 0.0
    if heading_tokens and (query_tokens or expanded_tokens):
        h_overlap = len(heading_tokens & (query_tokens | expanded_tokens))
        if h_overlap:
            sig_heading = min(h_overlap * 0.35, 0.75)

    # 5. Numeric & table relevance
    sig_num = 0.0
    sig_table = 0.0
    target_nums = set(analysis.get("numbers") or [])
    if target_nums:
        hit_nums = sum(1 for n in target_nums if n in norm_text)
        sig_num += min(hit_nums * 0.4, 0.8)
    if "monetary_amount" in intents:
        if _AMOUNT_VALUE_RE.search(content):
            sig_num += 0.6
        if content_type == "table" or "|" in content:
            sig_table += 0.9
            if has_blank_field_indicator(content):
                sig_table += 0.45
    if "date_deadline" in intents and _TIME_VALUE_RE.search(content):
        sig_num += 0.55

    # 6. Intent-specific linguistic cues (domain-general)
    sig_intent = 0.0
    q_raw = str(analysis.get("original_query") or "")
    q_has_neg = has_negation(q_raw)
    if "consequence" in intents or "condition" in intents or "exception" in intents:
        if has_conditional(content) and has_negation(content):
            sig_intent += 1.05
        elif has_conditional(content) or has_negation(content):
            sig_intent += 0.45
        # When user asks what happens on non-performance / non-payment, boost explicit remedy/right clauses.
        if q_has_neg and re.search(
            r"(?:ካልፈጸመ|ካልከፈለ|የማይፈጽሙ|የማይከፍል|fails?\s+to|failure\s+to|non-?payment)",
            content,
            re.IGNORECASE,
        ):
            sig_intent += 1.1
        if q_has_neg and re.search(
            r"(?:መብት|ማፍረስ|ማቋረጥ|አቁሞ|ማስወጣት|terminate|rescind|stop|suspend|right\s+to)",
            content,
            re.IGNORECASE,
        ):
            sig_intent += 0.85
    # Distinguish termination/cancellation questions from extension/renewal notices.
    asks_terminate = bool(re.search(r"(?:ሊቋረጥ|ማቋረጥ|ማፍረስ|ሊፈርስ|መሰረዝ|\bterminat|\bcancel|\brescind)", q_raw, re.IGNORECASE))
    asks_extend = bool(re.search(r"(?:ማራዘም|እድሳት|ማደስ|\bextend|\brenew)", q_raw, re.IGNORECASE))
    if asks_terminate and not asks_extend:
        if re.search(r"(?:ማፍረስ|ማቋረጥ|ተቋርጦ|ይቋረጣል|ላልተወሰነ|\bterminat|\bindefinite|\brescind)", content, re.IGNORECASE):
            sig_intent += 1.1
        elif re.search(r"(?:ማራዘም|እድሳት|\bextend|\brenew)", content, re.IGNORECASE):
            sig_intent -= 0.75
    if "responsibility" in intents and has_obligation(content):
        sig_intent += 0.55
    if "yes_no" in intents and (has_conditional(content) or has_obligation(content)):
        sig_intent += 0.35
    if ("definition" in intents or "summary" in intents) and article_num == "1":
        sig_intent += 0.45

    # 7. Exact role alignment (without merging opposing roles!)
    sig_role = 0.0
    q_roles = analysis.get("roles") or {}
    if q_roles:
        c_roles = detect_roles(content)
        for pair_key, q_sides in q_roles.items():
            c_sides = c_roles.get(pair_key, set())
            if q_sides & c_sides:
                sig_role += 0.3

    # 8. Answer-bearing completeness vs header/address penalty
    sig_answer = 0.0
    plain_len = len(content.strip())
    if plain_len >= 60 and any(ch in content for ch in (".", "።", "፡፡", "|", "\n")):
        sig_answer += 0.25
    # Penalize pure contact/address/TIN header blocks on non-contact/non-party questions.
    if (
        "contact_info" not in intents
        and "entity" not in intents
        and len(_CONTACT_HEADER_RE.findall(content)) >= 2
        and not target_clauses
        and sig_kw < 0.6
    ):
        sig_answer -= 0.75

    # Penalize bare heading-only chunks if they carry almost no body text.
    if plain_len < 40 and "|" not in content:
        sig_answer -= 0.35

    total = sig_sem + sig_rrf + sig_kw + sig_exp + sig_clause + sig_heading + sig_num + sig_table + sig_intent + sig_role + sig_answer
    breakdown = {
        "total": round(total, 4),
        "semantic": round(sig_sem, 4),
        "rrf": round(sig_rrf, 4),
        "keyword": round(sig_kw, 4),
        "expanded": round(sig_exp, 4),
        "clause": round(sig_clause, 4),
        "heading": round(sig_heading, 4),
        "numeric": round(sig_num, 4),
        "table": round(sig_table, 4),
        "intent": round(sig_intent, 4),
        "role": round(sig_role, 4),
        "answer_bearing": round(sig_answer, 4),
    }
    return total, breakdown


def rerank_candidates(
    candidates: list[dict[str, Any]],
    *,
    query: str,
    analysis: dict[str, Any],
    expanded_terms: Optional[list[str]] = None,
    top_k: int = 10,
    dedupe_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Score, deduplicate, and rank candidate chunks by evidence quality."""
    if not candidates:
        return []

    query_tokens = _token_set(query)
    expanded_tokens: set[str] = set()
    for term in expanded_terms or []:
        expanded_tokens.update(_token_set(term))
    expanded_tokens -= query_tokens

    scored: list[dict[str, Any]] = []
    for item in candidates:
        copy = dict(item)
        total, breakdown = _score_candidate(
            copy,
            query_tokens=query_tokens,
            expanded_tokens=expanded_tokens,
            analysis=analysis,
        )
        copy["rerank_score"] = float(round(total, 4))
        copy["rerank_breakdown"] = breakdown
        scored.append(copy)

    scored.sort(
        key=lambda r: (
            float(r.get("rerank_score") or 0.0),
            float(r.get("semantic_score") or 0.0),
            int(r.get("matched_terms") or 0),
            -int(r.get("page_number") or 0),
        ),
        reverse=True,
    )

    # Deduplicate near-identical chunks (e.g. overlapping copies of the same clause).
    deduped: list[dict[str, Any]] = []
    seen_token_sets: list[tuple[int, set[str]]] = []
    for item in scored:
        doc_id = int(item.get("document_id") or 0)
        toks = _token_set(str(item.get("original_text") or item.get("content") or ""))
        is_dup = False
        for prev_doc_id, prev_toks in seen_token_sets:
            if prev_doc_id == doc_id and toks and prev_toks and _jaccard(toks, prev_toks) >= dedupe_threshold:
                is_dup = True
                break
        if is_dup:
            continue
        seen_token_sets.append((doc_id, toks))
        deduped.append(item)
        if len(deduped) >= top_k:
            break

    return deduped


def expand_neighbor_passages(
    selected: list[dict[str, Any]],
    fetch_by_ids: Callable[[list[int]], dict[int, dict[str, Any]]],
    *,
    max_total: int = 6,
) -> list[dict[str, Any]]:
    """Pull immediate adjacent chunk(s) only when a top passage signals continuation/exception."""
    if not selected or len(selected) >= max_total:
        return selected

    existing_ids = {int(p["chunk_id"]) for p in selected if p.get("chunk_id") is not None}
    needed_ids: list[int] = []

    for p in selected[:2]:
        text = str(p.get("content") or "")
        wants_next = bool(
            re.search(
                r"(?:\b(?:however|except|unless|provided\s+that|continued|see\s+below)\b|ሆኖም|በስተቀር|የሚከተሉት)",
                text,
                re.IGNORECASE,
            )
            or ("|" in text and p.get("content_type") == "table")
        )
        next_id = p.get("next_chunk_id")
        if wants_next and next_id is not None and int(next_id) not in existing_ids:
            needed_ids.append(int(next_id))
            existing_ids.add(int(next_id))

        prev_id = p.get("previous_chunk_id")
        starts_dependent = bool(
            re.match(
                r"^\s*(?:however|therefore|thus|otherwise|this|these|it|ሆኖም|ስለዚህ|በስተቀር|ይህ)\b",
                text,
                re.IGNORECASE,
            )
        )
        if starts_dependent and prev_id is not None and int(prev_id) not in existing_ids:
            needed_ids.append(int(prev_id))
            existing_ids.add(int(prev_id))

    if not needed_ids:
        return selected

    room = max(0, max_total - len(selected))
    fetched = fetch_by_ids(needed_ids[:room])
    out = list(selected)
    for nid in needed_ids[:room]:
        row = fetched.get(nid)
        if row is not None:
            row_copy = dict(row)
            row_copy["match_type"] = "neighbor"
            row_copy.setdefault("semantic_score", None)
            out.append(row_copy)
    return out


def detect_conflicting_versions(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect when unscoped results span multiple documents sharing a similar base name."""
    docs: dict[int, str] = {}
    for p in passages:
        did = p.get("document_id")
        fname = str(p.get("filename") or "")
        if did is not None and fname:
            docs[int(did)] = fname
    if len(docs) < 2:
        return []

    def _stem_base(name: str) -> str:
        s = re.sub(r"\.[^.]+$", "", name.lower())
        s = re.sub(r"[_\-\s]+(v\d+|final|draft|clean|new|old|copy|\d+)$", "", s)
        return re.sub(r"[^a-z0-9\u1200-\u135A]+", "", s)

    groups: dict[str, list[dict[str, Any]]] = {}
    for did, fname in docs.items():
        base = _stem_base(fname)
        if len(base) >= 4:
            groups.setdefault(base, []).append({"id": did, "filename": fname})

    conflicts: list[dict[str, Any]] = []
    for base, items in groups.items():
        if len(items) >= 2:
            conflicts.append({"group": base, "documents": items})
    return conflicts


def _is_relevant_amharic_hint(text: str) -> bool:
    return contains_ethiopic(text)
