"""Reusable Bilingual RAG Evaluation Runner for T-arvis.

Measures retrieval quality (Recall@1, Recall@5, MRR) independently from
generation quality (answer correctness, citation accuracy, language compliance,
question repetition, unsupported claims, missing-info handling, conversation
contamination, and latency).

Never mutates production documents. Use `--mode retrieval` for fast retrieval
metrics or `--mode full` for live end-to-end verification with the local model.

Usage:
  python tests/rag_evaluation/run_evaluation.py --mode full --max-questions 10
  python tests/rag_evaluation/run_evaluation.py --mode retrieval --corpus machinery
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from tarvis.ai import service as ai_service  # noqa: E402
from tarvis.nlp.amharic_nlp import ethiopic_ratio, normalize_for_comparison  # noqa: E402
from tarvis.core import config  # noqa: E402
from tarvis.db.documents import list_documents  # noqa: E402
from tarvis.retrieval.pipeline import retrieve_passages  # noqa: E402
from tarvis.nlp.query_engine import (  # noqa: E402
    analyze_question,
    classify_conversation_dependency,
    expand_query_deterministic,
)


def _load_questions() -> list[dict[str, Any]]:
    all_q: list[dict[str, Any]] = []
    for fname in ("amharic_questions.json", "english_questions.json", "multilingual_questions.json"):
        path = HERE / fname
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            all_q.extend(data)
    return all_q


def _hit_rank(results: list[dict[str, Any]], expected_clauses: list[str], expected_pages: list[int]) -> int | None:
    if not expected_clauses and not expected_pages:
        return None
    for idx, r in enumerate(results, start=1):
        cl = str(r.get("clause_number") or "")
        art = str(r.get("article_number") or "")
        content = str(r.get("content") or "")
        pg = int(r.get("page_number") or 0)
        clause_ok = False
        if expected_clauses:
            for exp in expected_clauses:
                if exp == cl or exp == art:
                    clause_ok = True
                    break
                if "." in exp and re.search(rf"(?<![0-9.]){re.escape(exp)}(?![0-9.])", content):
                    clause_ok = True
                    break
                if "." not in exp and re.search(rf"(?:አንቀ[ጽፅ]|article|section)\s*{re.escape(exp)}(?![0-9.])", content, re.IGNORECASE):
                    clause_ok = True
                    break
        else:
            clause_ok = True
        page_ok = (not expected_pages) or (pg in expected_pages)
        if clause_ok and page_ok:
            return idx
    return None


def _is_question_echo(answer: str, question: str, history: list[dict[str, str]] | None) -> bool:
    norm_ans = normalize_for_comparison(answer)
    if not norm_ans:
        return False
    cands = [question] + [str(h.get("content") or "") for h in (history or []) if h.get("role") == "user"]
    for q in cands:
        nq = normalize_for_comparison(q)
        if len(nq) >= 8 and (norm_ans == nq or (nq in norm_ans and len(norm_ans) <= len(nq) + 12) or (norm_ans.startswith(nq) and len(nq) >= 16)):
            return True
    return False


def _language_ok(answer: str, expected_lang: str) -> bool:
    if not answer.strip():
        return False
    ratio = ethiopic_ratio(answer)
    return (ratio >= 0.45) if expected_lang == "am" else (ratio <= 0.45)


def _check_concepts(answer: str, expected: list[str], forbidden: list[str]) -> tuple[bool, bool]:
    low = answer.lower()
    norm_ans = normalize_for_comparison(answer)
    if expected:
        ok = any(
            (c.lower() in low) or (normalize_for_comparison(c) in norm_ans)
            for c in expected
        )
    else:
        ok = True
    bad = any(
        (f.lower() in low) or (normalize_for_comparison(f) in norm_ans)
        for f in forbidden
    )
    return ok, bad


def evaluate_question(
    item: dict[str, Any],
    *,
    doc_id: int | None,
    mode: str,
    ollama_ready: bool,
) -> dict[str, Any]:
    q = str(item["question"])
    hist = item.get("history")
    dep = classify_conversation_dependency(q, hist)
    retrieval_q = str(dep["retrieval_query"])
    analysis = analyze_question(retrieval_q, amharic_answer_mode=config.AMHARIC_ANSWER_MODE)
    exp_terms = expand_query_deterministic(retrieval_q, analysis) if config.ENABLE_QUERY_EXPANSION else []

    t0 = time.time()
    found = retrieve_passages(
        retrieval_q,
        top_k=max(config.SEARCH_TOP_K, config.AI_MAX_CONTEXT_PASSAGES),
        requested_document_id=doc_id,
        use_ai=True,
        workspace=None,
        analysis=analysis,
        expanded_terms=exp_terms,
    )
    results, scoped_id, scoped_name = found.results, found.scoped_document_id, found.scoped_filename
    ret_dt = time.time() - t0

    rank = _hit_rank(
        results,
        list(item.get("expected_clauses") or []),
        list(item.get("expected_pages") or []),
    )
    record: dict[str, Any] = {
        "id": item["id"],
        "corpus": item["corpus"],
        "original_question": q,
        "detected_language": analysis["language"],
        "response_language": analysis["response_language"],
        "dependency": dep["dependency"],
        "used_history": dep["use_history"],
        "retrieval_query": retrieval_q,
        "expanded_terms": exp_terms,
        "selected_document": scoped_name or (results[0]["filename"] if results else None),
        "retrieval_mode": found.mode,
        "retrieval_warning": found.warning,
        "retrieved_chunk_ids": [r["chunk_id"] for r in results],
        "retrieved_page_numbers": [r["page_number"] for r in results],
        "retrieved_clause_numbers": [r.get("clause_number") for r in results],
        "retrieval_scores": [round(float(r.get("semantic_score") or r.get("score") or 0.0), 4) for r in results],
        "reranking_scores": [round(float(r.get("rerank_score") or 0.0), 4) for r in results],
        "hit_rank": rank,
        "retrieval_latency_s": round(ret_dt, 3),
        "expect_status": item.get("expect_status", "answered"),
        "dependency_ok": (
            (dep["dependency"] == item["expect_dependency"])
            if item.get("expect_dependency")
            else True
        ),
    }

    if mode != "full" or not ollama_ready:
        record["answer_source"] = "skipped"
        record["final_answer"] = None
        record["validation_result"] = "not_run"
        record["response_time_s"] = round(ret_dt, 3)
        return record

    t1 = time.time()
    resp = ai_service.answer_with_ollama(
        query=q,
        passages=results,
        used_fallback_context=found.used_fallback_context,
        scoped=scoped_id is not None,
        history=hist,
        dependency_info=dep,
    )
    gen_dt = time.time() - t1
    answer = str(resp.get("answer") or "")
    usage = resp.get("usage") or {}
    concept_ok, has_forbidden = _check_concepts(
        answer,
        list(item.get("expected_concepts") or []),
        list(item.get("forbidden_concepts") or []),
    )
    status = str(resp.get("status") or "")
    expect_status = str(item.get("expect_status") or "answered")
    if expect_status == "insufficient_evidence":
        correct = status in ("insufficient_evidence", "retrieval_failed") and not has_forbidden
    elif expect_status == "blank_field":
        correct = (status == "blank_field" or concept_ok) and not has_forbidden
    else:
        correct = (status == "answered" and concept_ok and not has_forbidden)

    has_reasoning = bool(re.search(r"<[/]?think|okay,?\s*let'?s|the\s+user\s+is\s+asking", answer, re.IGNORECASE))
    echoed = _is_question_echo(answer, q, hist)
    lang_ok = _language_ok(answer, item["language"]) if answer else False
    cited_cids = set(resp.get("cited_chunk_ids") or [])
    valid_cids = {int(r["chunk_id"]) for r in results}
    cite_ok = (not cited_cids) or cited_cids.issubset(valid_cids)
    contamination = bool(
        item.get("expect_dependency") == "independent"
        and (dep["use_history"] or has_forbidden)
    )

    record.update({
        "final_evidence_sent": [
            {
                "source_id": r.get("source_id"),
                "chunk_id": r["chunk_id"],
                "page": r["page_number"],
                "clause": r.get("clause_number"),
            }
            for r in results[: config.AI_MAX_CONTEXT_PASSAGES]
        ],
        "model_name": resp.get("model"),
        "final_answer": answer,
        "answer_source": resp.get("answer_source"),
        "status": status,
        "validation_result": (
            "passed"
            if usage.get("validation_passed")
            else (usage.get("validation_reason") or status)
        ),
        "attempts": usage.get("attempts"),
        "answer_correct": bool(correct),
        "language_ok": bool(lang_ok),
        "citation_ok": bool(cite_ok),
        "question_echoed": bool(echoed),
        "exposed_reasoning": bool(has_reasoning),
        "forbidden_hit": bool(has_forbidden),
        "conversation_contamination": bool(contamination),
        "response_time_s": round(ret_dt + gen_dt, 2),
    })
    return record


def _summarize(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    ret_targets = [r for r in records if r["expect_status"] != "insufficient_evidence"]
    r1 = sum(1 for r in ret_targets if r["hit_rank"] == 1)
    r5 = sum(1 for r in ret_targets if r["hit_rank"] is not None and r["hit_rank"] <= 5)
    mrr = sum((1.0 / r["hit_rank"]) for r in ret_targets if r["hit_rank"]) / max(len(ret_targets), 1)
    summary: dict[str, Any] = {
        "total_questions": len(records),
        "retrieval_evaluated": len(ret_targets),
        "recall_at_1": round(r1 / max(len(ret_targets), 1), 4),
        "recall_at_5": round(r5 / max(len(ret_targets), 1), 4),
        "mrr": round(mrr, 4),
        "dependency_accuracy": round(
            sum(1 for r in records if r["dependency_ok"]) / max(len(records), 1), 4
        ),
    }
    gen = [r for r in records if r.get("answer_source") == "ollama"]
    if mode == "full" and gen:
        absent = [r for r in gen if r["expect_status"] == "insufficient_evidence"]
        indep = [r for r in gen if r.get("dependency") == "independent"]
        summary.update({
            "ollama_answered_count": len(gen),
            "answer_correctness": round(sum(1 for r in gen if r.get("answer_correct")) / len(gen), 4),
            "citation_accuracy": round(sum(1 for r in gen if r.get("citation_ok")) / len(gen), 4),
            "language_accuracy": round(sum(1 for r in gen if r.get("language_ok")) / len(gen), 4),
            "question_repetition_rate": round(sum(1 for r in gen if r.get("question_echoed")) / len(gen), 4),
            "exposed_reasoning_count": sum(1 for r in gen if r.get("exposed_reasoning")),
            "unsupported_claim_rate": round(sum(1 for r in gen if r.get("forbidden_hit")) / len(gen), 4),
            "missing_info_accuracy": (
                round(sum(1 for r in absent if r.get("answer_correct")) / len(absent), 4)
                if absent else None
            ),
            "conversation_contamination_rate": (
                round(sum(1 for r in indep if r.get("conversation_contamination")) / len(indep), 4)
                if indep else 0.0
            ),
            "avg_response_latency_s": round(sum(r["response_time_s"] for r in gen) / len(gen), 2),
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run T-arvis bilingual RAG evaluation suite.")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--corpus", default="machinery", help="Target corpus filter (or 'all').")
    parser.add_argument("--doc-name", default="Machinery_Rental_Agreement_Clean.pdf")
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--ids", default="", help="Optional comma-separated question IDs to run.")
    parser.add_argument("--out", default=str(HERE / "evaluation_report.json"))
    args = parser.parse_args()

    docs = list_documents()
    target_doc = next((d for d in docs if d["filename"] == args.doc_name), None)
    doc_id = int(target_doc["id"]) if target_doc else None

    st = ai_service.check_ollama_status(timeout_seconds=3.0)
    ollama_ready = bool(st.get("available") and st.get("model_installed"))

    questions = _load_questions()
    if args.corpus != "all":
        questions = [q for q in questions if q.get("corpus") == args.corpus]
    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        questions = [q for q in questions if q.get("id") in wanted]
    if args.max_questions > 0:
        questions = questions[: args.max_questions]

    print(
        f"Evaluating {len(questions)} questions | mode={args.mode} | "
        f"doc={args.doc_name} (id={doc_id}) | ollama_ready={ollama_ready} | model={config.OLLAMA_MODEL}"
    )

    records: list[dict[str, Any]] = []
    for item in questions:
        rec = evaluate_question(item, doc_id=doc_id, mode=args.mode, ollama_ready=ollama_ready)
        records.append(rec)
        print(
            f"  [{rec['id']}] rank={rec['hit_rank']} dep={rec['dependency']} "
            f"src={rec.get('answer_source')} status={rec.get('status', rec.get('retrieval_mode'))} "
            f"ok={rec.get('answer_correct')} lang_ok={rec.get('language_ok')} "
            f"echo={rec.get('question_echoed')} dt={rec['response_time_s']}s"
        )
        if rec.get("final_answer"):
            print(f"      ANS: {rec['final_answer'][:180]}")

    summary = _summarize(records, args.mode)
    report = {
        "mode": args.mode,
        "corpus": args.corpus,
        "database_doc": args.doc_name,
        "model": config.OLLAMA_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "ollama_ready": ollama_ready,
        "summary": summary,
        "results": records,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
