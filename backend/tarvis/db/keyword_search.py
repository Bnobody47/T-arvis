"""Keyword search: PostgreSQL full-text search in English, Amharic and mixed text."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any, Optional

from tarvis.core import config
from tarvis.db.passages import PASSAGE_COLUMNS, passage_fields, plain_passage
from tarvis.db.pool import get_connection
from tarvis.ingestion.pdf import (
    contains_ethiopic,
    ethiopic_morphology_regex,
    extract_best_snippet,
    replace_ethiopic_punctuation,
)
from tarvis.nlp.amharic_nlp import normalize_ethiopic_orthography

# Common Amharic function/question words skipped during keyword matching.
_AMHARIC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "ነው",
        "ናት",
        "ናቸው",
        "ነበር",
        "ነበሩ",
        "እና",
        "ወይም",
        "ግን",
        "ነገር",
        "ላይ",
        "ውስጥ",
        "ጋር",
        "ወደ",
        "ስለ",
        "ከ",
        "በ",
        "ለ",
        "የ",
        "ምን",
        "ምንድን",
        "ማን",
        "የት",
        "መቼ",
        "እንዴት",
        "ስንት",
        "ይህ",
        "ያ",
        "እነዚህ",
        "እነዚያ",
        "የሆነ",
        "ሆኖ",
        "እባክህ",
        "እባክዎ",
        "ንገረኝ",
        "አሳየኝ",
        "ስጠኝ",
        "እሱ",
        "እሷ",
        "እነሱ",
        "የእሱ",
        "የእሷ",
        "የእነሱ",
        "በዚህ",
        "ከዚህ",
        "ስለዚህ",
    }
)


def _split_bilingual_query(query: str) -> tuple[list[str], str]:
    """Split a mixed Amharic+English query into (amharic_terms, english_subquery)."""
    cleaned = replace_ethiopic_punctuation(query, " ")
    amharic_terms: list[str] = []
    seen_am: set[str] = set()
    latin_parts: list[str] = []

    for raw_tok in re.split(r"[\s.,;:!?()\[\]{}\"'/\\|]+", cleaned):
        tok = raw_tok.strip()
        if not tok:
            continue
        if contains_ethiopic(tok):
            if tok in _AMHARIC_STOP_WORDS or len(tok) < 2:
                continue
            if tok not in seen_am:
                seen_am.add(tok)
                amharic_terms.append(tok)
        else:
            latin_parts.append(tok)

    return amharic_terms, " ".join(latin_parts).strip()


def _highlight_ethiopic_terms(text: str, terms: Sequence[str]) -> str:
    """Wrap matched Amharic tokens (and containing words) in [[HL]]...[[/HL]]."""
    if not text or not terms:
        return text

    result = text
    # Sort longer terms first so shorter substrings don't fracture longer markers.
    for term in sorted({t for t in terms if t}, key=len, reverse=True):
        morph_rx = ethiopic_morphology_regex(term)
        # Match full Ethiopic word containing the term (incl. final-fidel inflections like ፈቃድ->ፈቃዱ).
        pattern = re.compile(
            rf"(?<!\[\[HL\]\])([\u1200-\u137F]*{morph_rx}[\u1200-\u137F]*)(?!\[\[/HL\]\])"
        )
        # Only wrap spans that aren't already inside [[HL]]...[[/HL]].
        parts = re.split(r"(\[\[HL\]\].*?\[\[/HL\]\])", result, flags=re.DOTALL)
        for idx in range(0, len(parts), 2):
            parts[idx] = pattern.sub(r"[[HL]]\1[[/HL]]", parts[idx])
        result = "".join(parts)
    return result


_CLAUSE_NUM_QUERY_RE = re.compile(r"(?<![0-9.])\d+(?:\.\d+)+(?![0-9.])")


def _extract_clause_numbers(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for num in _CLAUSE_NUM_QUERY_RE.findall(query or ""):
        if num not in seen:
            seen.add(num)
            out.append(num)
    return out


def _highlight_clause_numbers(text: str, clause_nums: Sequence[str]) -> str:
    if not text or not clause_nums:
        return text
    result = text
    for num in clause_nums:
        pat = re.compile(rf"(?<!\[\[HL\]\])(?<![0-9.]){re.escape(num)}(?![0-9.])(?![^\[]*\[\[/HL\]\])")
        result = pat.sub(f"[[HL]]{num}[[/HL]]", result)
    return result


def _search_chunks_bilingual(
    cleaned_query: str,
    amharic_terms: list[str],
    english_query: str,
    limit: int,
    document_id: Optional[int],
    filter_weak_matches: bool,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Search Amharic and mixed Amharic+English content cleanly.

    Combines:
    - PostgreSQL 'english' FTS for Latin tokens (stemming & stop words)
    - PostgreSQL 'simple' FTS for exact Ethiopic tokens (Ethiopic punctuation stripped)
    - Parameterized ILIKE substring match for Amharic terms so morphological forms
      (e.g. 'ቤት' matching 'ቤቶች' / 'ከቤቱ', 'ፈቃድ' matching 'ፈቃዱ') are found.
    """
    norm_am_terms = [normalize_ethiopic_orthography(t, fold_punctuation=True) for t in amharic_terms]
    norm_am_terms = [t for t in norm_am_terms if t]
    params: dict[str, Any] = {
        "english_query": english_query,
        "simple_query": " ".join(dict.fromkeys(amharic_terms + norm_am_terms)),
        "norm_query": " ".join(dict.fromkeys(norm_am_terms)),
        "document_id": document_id,
        "limit": int(limit),
    }

    match_clauses: list[str] = []
    hit_sum_parts: list[str] = []

    if english_query:
        match_clauses.append("(pq.tsq_en IS NOT NULL AND c.search_vector @@ pq.tsq_en)")
        hit_sum_parts.append(
            """
            COALESCE((
                SELECT COUNT(*)::integer
                FROM unnest(string_to_array(pq.tsq_en_and::text, ' & ')) AS tok
                WHERE tok <> '' AND c.search_vector @@ tok::tsquery
            ), 0)
            """
        )

    if amharic_terms:
        match_clauses.append("(pq.tsq_simple IS NOT NULL AND c.search_vector_simple @@ pq.tsq_simple)")
        match_clauses.append(
            "(pq.tsq_norm IS NOT NULL AND to_tsvector('simple', COALESCE(c.normalized_text, '')) @@ pq.tsq_norm)"
        )
        for idx, term in enumerate(amharic_terms):
            pkey = f"am_rx_{idx}"
            params[pkey] = ethiopic_morphology_regex(term)
            match_clauses.append(f"c.content ~ %({pkey})s::text")
            hit_sum_parts.append(
                f"(CASE WHEN c.content ~ %({pkey})s::text THEN 1 ELSE 0 END)"
            )

    clause_nums = _extract_clause_numbers(cleaned_query)
    if clause_nums:
        for idx, cnum in enumerate(clause_nums):
            pkey = f"cl_rx_{idx}"
            pval = f"cl_eq_{idx}"
            params[pkey] = rf"(?<![0-9.]){re.escape(cnum)}(?![0-9.])"
            params[pval] = cnum
            match_clauses.append(f"(c.clause_number = %({pval})s::text OR c.content ~ %({pkey})s::text)")
            # Strongly prioritize exact dotted clause numbers (e.g. 3.5 over 3.2 / 3.7).
            hit_sum_parts.append(
                f"(CASE WHEN c.clause_number = %({pval})s::text THEN 8 "
                f"WHEN c.content ~ %({pkey})s::text THEN 6 ELSE 0 END)"
            )

    if not match_clauses:
        return []

    where_match = " OR ".join(match_clauses)
    matched_terms_expr = " + ".join(hit_sum_parts) if hit_sum_parts else "0"

    sql = f"""
        WITH parsed_query AS (
            SELECT
                plainto_tsquery('english', %(english_query)s::text) AS tsq_en_and,
                NULLIF(
                    replace(plainto_tsquery('english', %(english_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_en,
                NULLIF(
                    replace(plainto_tsquery('simple', %(simple_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_simple,
                NULLIF(
                    replace(plainto_tsquery('simple', %(norm_query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq_norm
        )
        SELECT
            {PASSAGE_COLUMNS},
            CASE
                WHEN pq.tsq_en IS NOT NULL AND c.search_vector @@ pq.tsq_en THEN
                    ts_headline(
                        'english',
                        c.content,
                        pq.tsq_en,
                        'StartSel=[[HL]], StopSel=[[/HL]], HighlightAll=true'
                    )
                ELSE c.content
            END AS highlighted_content,
            (
                CASE WHEN pq.tsq_en IS NOT NULL THEN ts_rank_cd(c.search_vector, pq.tsq_en, 1) ELSE 0.0 END
                + CASE WHEN pq.tsq_simple IS NOT NULL THEN ts_rank_cd(c.search_vector_simple, pq.tsq_simple, 1) ELSE 0.0 END
                + CASE WHEN pq.tsq_norm IS NOT NULL THEN ts_rank_cd(to_tsvector('simple', COALESCE(c.normalized_text, '')), pq.tsq_norm, 1) ELSE 0.0 END
            ) AS score,
            ({matched_terms_expr})::integer AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE ({where_match})
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
          AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """
    params["workspace"] = workspace

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = _highlight_clause_numbers(
            _highlight_ethiopic_terms(row["highlighted_content"], amharic_terms),
            clause_nums,
        )
        snippet, is_truncated = extract_best_snippet(highlighted, query=cleaned_query)
        matched_count = int(row["matched_terms"])
        # Ensure pure substring Amharic matches still report a positive relevance score.
        score = float(row["score"])
        if score == 0.0 and matched_count > 0:
            score = round(0.15 * matched_count, 4)
        results.append(
            {
                **passage_fields(row),
                "highlighted_content": highlighted,
                "snippet": snippet,
                "is_truncated": is_truncated,
                "matched_terms": matched_count,
                "score": score,
            }
        )

    if filter_weak_matches and len(results) > 1:
        best_hits = results[0]["matched_terms"]
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            filtered = [item for item in results if item["matched_terms"] >= min_hits]
            if filtered:
                results = filtered

    return results


def search_chunks_keyword(
    query: str,
    limit: int = config.SEARCH_TOP_K,
    document_id: Optional[int] = None,
    *,
    filter_weak_matches: bool = False,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run OR-based, stemmed PostgreSQL FTS ranked by matched term coverage + proximity.

    Automatically switches to bilingual Amharic + English search when the query
    contains Ethiopic (አማርኛ) characters. When `filter_weak_matches=True`, weak
    1-term accidental overlaps from unrelated documents are dropped when stronger
    multi-term matches exist.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query or limit <= 0:
        return []

    if contains_ethiopic(cleaned_query):
        amharic_terms, english_query = _split_bilingual_query(cleaned_query)
        return _search_chunks_bilingual(
            cleaned_query=cleaned_query,
            amharic_terms=amharic_terms,
            english_query=english_query,
            limit=limit,
            document_id=document_id,
            filter_weak_matches=filter_weak_matches,
            workspace=workspace,
        )

    clause_nums = _extract_clause_numbers(cleaned_query)
    params: dict[str, Any] = {
        "query": cleaned_query,
        "document_id": document_id,
        "workspace": workspace,
        "limit": int(limit),
    }
    clause_match_parts: list[str] = []
    clause_hit_parts: list[str] = []
    for idx, cnum in enumerate(clause_nums):
        pkey = f"cl_rx_{idx}"
        pval = f"cl_eq_{idx}"
        params[pkey] = rf"(?<![0-9.]){re.escape(cnum)}(?![0-9.])"
        params[pval] = cnum
        clause_match_parts.append(f"(c.clause_number = %({pval})s::text OR c.content ~ %({pkey})s::text)")
        clause_hit_parts.append(
            f"(CASE WHEN c.clause_number = %({pval})s::text THEN 8 "
            f"WHEN c.content ~ %({pkey})s::text THEN 6 ELSE 0 END)"
        )

    where_extra = f" OR {' OR '.join(clause_match_parts)}" if clause_match_parts else ""
    hits_extra = f" + {' + '.join(clause_hit_parts)}" if clause_hit_parts else ""

    sql = f"""
        WITH parsed_query AS (
            SELECT
                plainto_tsquery('english', %(query)s::text) AS tsq_and,
                NULLIF(
                    replace(plainto_tsquery('english', %(query)s::text)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq
        )
        SELECT
            {PASSAGE_COLUMNS},
            CASE
                WHEN pq.tsq IS NOT NULL AND c.search_vector @@ pq.tsq THEN
                    ts_headline(
                        'english',
                        c.content,
                        pq.tsq,
                        'StartSel=[[HL]], StopSel=[[/HL]], HighlightAll=true'
                    )
                ELSE c.content
            END AS highlighted_content,
            CASE WHEN pq.tsq IS NOT NULL THEN ts_rank_cd(c.search_vector, pq.tsq, 1) ELSE 0.0 END AS score,
            (
                COALESCE((
                    SELECT COUNT(*)::integer
                    FROM unnest(string_to_array(pq.tsq_and::text, ' & ')) AS tok
                    WHERE tok <> '' AND c.search_vector @@ tok::tsquery
                ), 0){hits_extra}
            )::integer AS matched_terms
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN parsed_query pq
        WHERE ((pq.tsq IS NOT NULL AND c.search_vector @@ pq.tsq){where_extra})
          AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
          AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
        ORDER BY matched_terms DESC, score DESC, d.filename ASC, c.page_number ASC, c.chunk_index ASC
        LIMIT %(limit)s::integer;
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        highlighted = _highlight_clause_numbers(row["highlighted_content"], clause_nums)
        snippet, is_truncated = extract_best_snippet(
            highlighted,
            query=cleaned_query,
        )
        results.append(
            {
                **passage_fields(row),
                "highlighted_content": highlighted,
                "snippet": snippet,
                "is_truncated": is_truncated,
                "matched_terms": int(row["matched_terms"]),
                "score": float(row["score"]),
            }
        )

    if filter_weak_matches and len(results) > 1:
        best_hits = results[0]["matched_terms"]
        best_score = results[0]["score"]
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            top_doc_id = results[0]["document_id"]
            filtered = [
                item
                for item in results
                if item["matched_terms"] >= min_hits
                and (
                    item["document_id"] == top_doc_id
                    or item["matched_terms"] == best_hits
                    or item["score"] >= best_score * 0.35
                )
            ]
            if filtered:
                results = filtered

    return results


_EMAIL_QUERY_RE = re.compile(
    r"(?:\b(?:e-?mail|emial|mail|gmail)\b|ኢሜይል|ኢሜል|ሜይል|ኢሜይሉ|ኢሜይሏ)",
    re.IGNORECASE,
)
_PHONE_QUERY_RE = re.compile(
    r"(?:\b(?:phone|phoen|fone|number|numbers|num|tel|telephone|mobile|cell|call|whatsapp|contact)\b|ስልክ|ስልኩ|ስልኳ|ቁጥር|ቁጥሩ|ቁጥሯ|ሞባይል|ቴሌፎን|አድራሻ|መገኛ|ኮንታክት)",
    re.IGNORECASE,
)
_LINK_QUERY_RE = re.compile(
    r"(?:\b(?:website|url|link|github|linkedin|portfolio)\b|ድረ-ገጽ|ድረገጽ|ሊንክ|ጊትሃብ|ሊንክድኢን)",
    re.IGNORECASE,
)

_EMAIL_CONTENT_REGEX = r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
_PHONE_CONTENT_REGEX = r"\+?[0-9][0-9\s().-]{6,}[0-9]"
_LINK_CONTENT_REGEX = r"(https?://|www\.|linkedin|github|portfolio)"


def get_ai_fallback_chunks(
    query: str,
    limit: int = config.AI_MAX_CONTEXT_PASSAGES,
    document_id: Optional[int] = None,
    workspace: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve pattern-matched or opening chunks when FTS finds 0 literal hits.

    Used only in AI mode so questions like "what is the name or phone number"
    or "what is the email" still find CVs, invoices, and headers that contain
    the value (e.g., "+251 940819290") without the literal label word ("phone").
    """
    if limit <= 0:
        return []

    patterns: list[str] = []
    if _EMAIL_QUERY_RE.search(query):
        patterns.append(_EMAIL_CONTENT_REGEX)
    if _PHONE_QUERY_RE.search(query):
        patterns.append(_PHONE_CONTENT_REGEX)
    if _LINK_QUERY_RE.search(query):
        patterns.append(_LINK_CONTENT_REGEX)

    rows: list[dict[str, Any]] = []
    with get_connection() as conn:
        with conn.cursor() as cur:
            if patterns:
                combined_pattern = "|".join(f"(?:{p})" for p in patterns)
                cur.execute(
                    f"""
                    SELECT {PASSAGE_COLUMNS}
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.content ~* %(pattern)s::text
                      AND (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
                      AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "pattern": combined_pattern,
                        "document_id": document_id,
                        "workspace": workspace,
                        "limit": int(limit),
                    },
                )
                rows = cur.fetchall()

            if not rows:
                cur.execute(
                    f"""
                    SELECT {PASSAGE_COLUMNS}
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE (%(document_id)s::integer IS NULL OR c.document_id = %(document_id)s::integer)
                      AND (%(workspace)s::text IS NULL OR d.workspace = %(workspace)s::text)
                    ORDER BY d.created_at DESC, c.page_number ASC, c.chunk_index ASC
                    LIMIT %(limit)s::integer;
                    """,
                    {
                        "document_id": document_id,
                        "workspace": workspace,
                        "limit": int(limit),
                    },
                )
                rows = cur.fetchall()

    return [plain_passage(row) for row in rows]
