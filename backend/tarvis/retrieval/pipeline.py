"""From a question to ranked passages: scope, search, fuse, rerank."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import re
from typing import Any, Optional

from tarvis.ai import service as ai
from tarvis.core import config
from tarvis.db.documents import list_documents
from tarvis.db.keyword_search import get_ai_fallback_chunks, search_chunks_keyword
from tarvis.db.passages import get_chunks_by_ids
from tarvis.db.vectors import get_vector_coverage, search_chunks_semantic
from tarvis.ingestion.documents import infer_document_scope_from_query, strip_document_scope_phrase
from tarvis.nlp.query_engine import (
    analyze_question,
    classify_conversation_dependency,
    expand_query_deterministic,
)
from tarvis.retrieval.fusion import fuse_hybrid_results
from tarvis.retrieval.reranker import (
    detect_conflicting_versions,
    expand_neighbor_passages,
    rerank_candidates,
)

_OVERVIEW_QUERY_RE = re.compile(
    r"(?:\b(?:summary|summarize|summarise|overview|about\s+this\s+(?:doc|document|pdf|file)|"
    r"main\s+topic|what\s+is\s+this\s+(?:doc|document|pdf|file)\s+about)\b|"
    r"ማጠቃለያ|ስለ\s*ሰነዱ|አጠቃላይ\s*መረጃ)",
    re.IGNORECASE,
)
_FALLBACK_CONTACT_QUERY_RE = re.compile(
    r"(?:\b(?:name|phone|phoen|fone|tel|telephone|mobile|cell|whatsapp|"
    r"email|e-?mail|mail|contact|linkedin|github|portfolio|website|url|link)\b|"
    r"ስም|ስልክ|ቁጥር|ኢሜይል|ኢሜል|አድራሻ|እውቂያ)",
    re.IGNORECASE,
)
_EXPLICIT_FILE_SCOPE_RE = re.compile(
    r"(?:\b(?:in|from|inside)\s+(?:the\s+)?[a-z0-9_.\- ]{2,40}\s+(?:file|doc|docx|pdf|document|contract|manual|agreement)\b|"
    r"በ.{1,30}(?:ሰነድ|ፋይል|ውል))",
    re.IGNORECASE,
)

_search_threads = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tarvis-search")


@dataclass
class Retrieval:
    results: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "keyword"
    warning: Optional[str] = None
    used_fallback_context: bool = False
    scoped_document_id: Optional[int] = None
    scoped_filename: Optional[str] = None
    ambiguous_documents: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PreparedQuestion:
    query: str
    use_ai: bool
    history: Optional[list[dict[str, Any]]]
    dependency: dict[str, Any]
    analysis: dict[str, Any]
    expanded_terms: list[str]
    retrieval: Retrieval

    @property
    def scoped(self) -> bool:
        return self.retrieval.scoped_document_id is not None

    def debug_info(self, usage: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        candidate_keys = (
            "source_id", "chunk_id", "filename", "page_number", "clause_number",
            "match_type", "semantic_score", "rerank_score", "rerank_breakdown",
        )  # fmt: skip
        return {
            "language": self.analysis.get("language"),
            "response_language": self.analysis.get("response_language"),
            "intents": self.analysis.get("intents"),
            "clause_numbers": self.analysis.get("clause_numbers"),
            "dependency": self.dependency.get("dependency"),
            "used_history": self.dependency.get("use_history"),
            "retrieval_query": self.dependency.get("retrieval_query"),
            "expanded_terms": self.expanded_terms,
            "conflicting_versions": self.retrieval.conflicts,
            "candidates": [{k: r.get(k) for k in candidate_keys} for r in self.retrieval.results],
            "usage": usage,
        }


def prepare_question(
    query: str,
    *,
    use_ai: bool,
    top_k: int,
    document_id: Optional[int],
    workspace: Optional[str],
    history: Optional[list[dict[str, Any]]],
) -> PreparedQuestion:
    """Everything that happens before an answer is written. Shared by /search and /chat/stream."""
    dependency = (
        classify_conversation_dependency(query, history)
        if use_ai
        else {
            "dependency": "independent",
            "use_history": False,
            "retrieval_query": query,
            "relevant_history": [],
        }
    )
    retrieval_query = str(dependency["retrieval_query"])
    analysis = analyze_question(retrieval_query, amharic_answer_mode=config.AMHARIC_ANSWER_MODE)
    expanded = (
        expand_query_deterministic(retrieval_query, analysis)
        if use_ai and config.ENABLE_QUERY_EXPANSION
        else []
    )
    retrieval = retrieve_passages(
        retrieval_query,
        top_k,
        document_id,
        use_ai=use_ai,
        workspace=workspace,
        analysis=analysis,
        expanded_terms=expanded,
    )
    return PreparedQuestion(query, use_ai, history, dependency, analysis, expanded, retrieval)


def _allows_fallback_context(query: str) -> bool:
    """Opening passages are only a fair answer to overview and contact questions."""
    return bool(_OVERVIEW_QUERY_RE.search(query) or _FALLBACK_CONTACT_QUERY_RE.search(query))


def _as_keyword_hits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        row.setdefault("match_type", "keyword")
        row.setdefault("semantic_score", None)
    return rows


def _merge_new(rows: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {row["chunk_id"] for row in rows}
    return rows + [row for row in extra if row["chunk_id"] not in seen]


def _hybrid_search(
    query: str, top_k: int, document_id: Optional[int], workspace: Optional[str], expanded_terms: list[str]
) -> tuple[list[dict[str, Any]], str, Optional[str]]:
    """Keyword and meaning search side by side, fused by rank."""
    limit = max(int(config.RETRIEVAL_TOP_K), top_k * 2, 10)
    coverage = get_vector_coverage(workspace)
    has_vectors = coverage["embedded_chunks"] > 0

    def keyword(text: str) -> list[dict[str, Any]]:
        return search_chunks_keyword(text, limit, document_id, workspace=workspace)

    vector_job = _search_threads.submit(ai.embed_query_cached, query) if has_vectors else None
    expanded_job = (
        _search_threads.submit(keyword, f"{query} {' '.join(expanded_terms)}") if expanded_terms else None
    )
    keyword_hits = keyword(query)
    if expanded_job is not None:
        keyword_hits = _merge_new(keyword_hits, expanded_job.result())

    warning: Optional[str] = None
    if coverage["has_mismatch"]:
        warning = "embedding_model_mismatch"
    elif not has_vectors:
        warning = "embeddings_missing" if coverage["total_chunks"] > 0 else None
    elif coverage["missing_chunks"] > 0:
        warning = f"partial_embeddings:{coverage['embedded_chunks']}/{coverage['total_chunks']}"
    if vector_job is None:
        return _as_keyword_hits(keyword_hits)[:limit], "keyword", warning
    try:
        query_vector = vector_job.result()
    except ai.OllamaError:
        return _as_keyword_hits(keyword_hits)[:limit], "keyword", "embedding_unavailable"

    semantic_hits = search_chunks_semantic(
        query_vector,
        config.EMBEDDING_MODEL,
        limit=limit,
        document_id=document_id,
        min_score=config.HYBRID_MIN_SEMANTIC_SCORE,
        workspace=workspace,
    )
    if not keyword_hits and not semantic_hits:
        return [], "keyword", warning
    fused = fuse_hybrid_results(
        keyword_hits, semantic_hits, limit=limit, rrf_k=config.HYBRID_RRF_K, filter_weak_matches=False
    )
    types = {item["match_type"] for item in fused}
    mode = "hybrid" if "hybrid" in types or len(types) > 1 else types.pop()
    return fused, mode, warning


def retrieve_passages(
    query: str,
    top_k: int,
    requested_document_id: Optional[int],
    *,
    use_ai: bool,
    workspace: Optional[str],
    analysis: dict[str, Any],
    expanded_terms: list[str],
) -> Retrieval:
    docs = list_documents(workspace)
    names = {int(d["id"]): str(d["filename"]) for d in docs}
    scoped_id = requested_document_id
    if scoped_id is not None and scoped_id not in names:
        return Retrieval(mode="forbidden", scoped_document_id=scoped_id)
    if scoped_id is None:
        scoped_id, ambiguous = infer_document_scope_from_query(query, docs)
        if scoped_id is None and ambiguous and _EXPLICIT_FILE_SCOPE_RE.search(query):
            return Retrieval(
                mode="ambiguous",
                ambiguous_documents=[{"id": int(d["id"]), "filename": str(d["filename"])} for d in ambiguous],
            )

    scoped_filename = names[int(scoped_id)] if scoped_id is not None else None
    search_query = strip_document_scope_phrase(query, scoped_filename) if scoped_filename else query
    context_size = max(top_k, config.AI_MAX_CONTEXT_PASSAGES)

    # A document the user chose or named is never silently widened to all documents.
    if use_ai and config.is_hybrid_search_enabled():
        results, mode, warning = _hybrid_search(search_query, top_k, scoped_id, workspace, expanded_terms)
    else:
        results = _as_keyword_hits(
            search_chunks_keyword(
                search_query,
                max(top_k, int(config.RETRIEVAL_TOP_K)) if use_ai else top_k,
                scoped_id,
                filter_weak_matches=use_ai,
                workspace=workspace,
            )
        )
        mode, warning = "keyword", None

    if use_ai and results and config.ENABLE_RERANKING:
        results = rerank_candidates(
            results,
            query=search_query,
            analysis=analysis,
            expanded_terms=expanded_terms,
            top_k=max(top_k, int(config.RERANK_TOP_K)),
        )
        results = expand_neighbor_passages(
            results[:context_size],
            fetch_by_ids=lambda ids: get_chunks_by_ids(ids, workspace=workspace),
            max_total=context_size,
        )
    elif use_ai:
        results = results[:top_k]

    used_fallback = False
    if use_ai and not results and _allows_fallback_context(query):
        results = get_ai_fallback_chunks(
            query, limit=config.AI_MAX_CONTEXT_PASSAGES, document_id=scoped_id, workspace=workspace
        )
        for item in results:
            item.update(match_type="fallback", semantic_score=None)
        if results:
            used_fallback, mode = True, "fallback"
    if use_ai:
        results = results[:context_size]

    return Retrieval(
        results=ai.attach_source_ids(results),
        mode=mode,
        warning=warning,
        used_fallback_context=used_fallback,
        scoped_document_id=scoped_id,
        scoped_filename=scoped_filename,
        conflicts=detect_conflicting_versions(results) if scoped_id is None else [],
    )
