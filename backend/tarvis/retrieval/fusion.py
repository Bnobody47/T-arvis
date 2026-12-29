"""Combine keyword and vector results with Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any

from tarvis.core import config


def fuse_hybrid_results(
    keyword_results: list[dict[str, Any]],
    semantic_results: list[dict[str, Any]],
    limit: int = config.SEARCH_TOP_K,
    rrf_k: int = config.HYBRID_RRF_K,
    filter_weak_matches: bool = True,
) -> list[dict[str, Any]]:
    """Combine PostgreSQL FTS and semantic vector hits using Reciprocal Rank Fusion."""
    merged: dict[int, dict[str, Any]] = {}
    rrf_scores: dict[int, float] = {}
    has_kw: set[int] = set()
    has_sem: set[int] = set()

    for rank, item in enumerate(keyword_results, start=1):
        cid = int(item["chunk_id"])
        copy = dict(item)
        copy.setdefault("semantic_score", None)
        merged[cid] = copy
        has_kw.add(cid)
        hits = int(item.get("matched_terms") or 0)
        # Prevent a single generic shared word (e.g. "days" / "ቀናት") from outranking
        # a much stronger multilingual semantic match, while keeping it as a tiebreaker
        # when semantic scores are close and keeping full weight for multi-term hits.
        strong_kw = hits >= 2 or not semantic_results
        kw_weight = 1.0 if strong_kw else 0.25
        term_bonus = (min(hits, 5) * 0.0015) if strong_kw else 0.0
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (kw_weight / (rrf_k + rank)) + term_bonus

    for rank, item in enumerate(semantic_results, start=1):
        cid = int(item["chunk_id"])
        sem_score = float(item.get("semantic_score") or 0.0)
        has_sem.add(cid)
        if cid in merged:
            merged[cid]["semantic_score"] = sem_score
        else:
            copy = dict(item)
            copy.setdefault("matched_terms", 0)
            merged[cid] = copy
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank)) + (sem_score * 0.06)

    ranked_ids = sorted(
        merged.keys(),
        key=lambda cid: (
            rrf_scores[cid],
            int(merged[cid].get("matched_terms") or 0),
            float(merged[cid].get("semantic_score") or 0.0),
        ),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for cid in ranked_ids:
        item = merged[cid]
        if cid in has_kw and cid in has_sem:
            item["match_type"] = "hybrid"
        elif cid in has_kw:
            item["match_type"] = "keyword"
        else:
            item["match_type"] = "semantic"
        item["rrf_score"] = float(rrf_scores[cid])
        results.append(item)

    if filter_weak_matches and len(results) > 1:
        top = results[0]
        top_doc_id = top["document_id"]
        best_hits = int(top.get("matched_terms") or 0)
        best_sem = float(top.get("semantic_score") or 0.0)

        # Keep strong hybrid/keyword matches strictly pure across unrelated documents.
        if best_hits >= 2:
            min_hits = max(2, best_hits - 1)
            filtered = [
                item
                for item in results
                if (
                    item["match_type"] == "hybrid"
                    and (
                        item["document_id"] == top_doc_id
                        or int(item.get("matched_terms") or 0) >= min_hits
                    )
                )
                or int(item.get("matched_terms") or 0) >= min_hits
                or (
                    item["document_id"] == top_doc_id
                    and item["match_type"] == "semantic"
                    and float(item.get("semantic_score") or 0.0) >= best_sem * 0.85
                )
            ]
            if filtered:
                results = filtered
        elif top["match_type"] == "semantic" and best_sem > 0.0:
            filtered = [
                item
                for item in results
                if item["match_type"] == "hybrid"
                or item["document_id"] == top_doc_id
                or float(item.get("semantic_score") or 0.0) >= best_sem * 0.88
            ]
            if filtered:
                results = filtered

    return results[:limit]
