"""End-to-end verification tests for the keyword-only PDF Search app.

Requires DATABASE_URL to point at a writable PostgreSQL database (no pgvector
and no Ollama required).
"""

from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SEARCH_MODE", "keyword")
os.environ.setdefault("ENABLE_LLM_ANSWERS", "true")
os.environ.setdefault("AMHARIC_ANSWER_MODE", "auto")
os.environ.setdefault("ENABLE_RESPONSE_VALIDATION", "true")

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import ai_service  # noqa: E402
import config  # noqa: E402
import db  # noqa: E402
import fact_extractor  # noqa: E402
from main import app  # noqa: E402
from pdf_utils import (  # noqa: E402
    EMPTY_PDF_MESSAGE,
    _strip_repeating_headers_footers,
    chunk_text,
    extract_and_chunk_pdf,
    extract_best_snippet,
)


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid PDF in memory containing the supplied text pages."""
    doc = fitz.open()
    try:
        for text in pages:
            page = doc.new_page(width=612, height=792)
            if text:
                rect = fitz.Rect(50, 50, 562, 742)
                page.insert_textbox(rect, text, fontsize=10.5, fontname="helv")
        return doc.tobytes()
    finally:
        doc.close()


def _build_blank_pdf_bytes() -> bytes:
    """Create a PDF with a blank page and zero selectable text (simulates scanned PDF)."""
    doc = fitz.open()
    try:
        doc.new_page(width=612, height=792)
        return doc.tobytes()
    finally:
        doc.close()


@pytest.fixture()
def client() -> TestClient:
    """Reset the test database cleanly and yield a FastAPI TestClient."""
    db.reset_database()
    with TestClient(app) as test_client:
        yield test_client


def test_health_keyword_mode_without_ai(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "keyword"}
    assert config.SEARCH_MODE == "keyword"
    assert config.MAX_FILE_SIZE_MB == 25
    assert config.CHUNK_SIZE == 1200
    assert config.CHUNK_OVERLAP == 150
    assert config.SEARCH_TOP_K == 5


def test_schema_has_fts_table_generated_column_and_gin_index(client: TestClient) -> None:
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            # Confirm documents & chunks exist and pgvector is NOT installed/required
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_name IN ('documents', 'chunks');
                """
            )
            tables = {row["table_name"] for row in cur.fetchall()}
            assert tables == {"documents", "chunks"}

            # Confirm search_vector is a stored generated tsvector column
            cur.execute(
                """
                SELECT data_type, is_generated
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'chunks'
                  AND column_name = 'search_vector';
                """
            )
            col = cur.fetchone()
            assert col is not None
            assert col["data_type"] == "tsvector"
            assert col["is_generated"] == "ALWAYS"

            # Confirm GIN index exists
            cur.execute(
                """
                SELECT indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND tablename = 'chunks'
                  AND indexname = 'idx_chunks_search_vector';
                """
            )
            idx = cur.fetchone()
            assert idx is not None
            assert "using gin" in idx["indexdef"].lower()

            # Confirm pgvector extension is NOT required or created
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            assert cur.fetchone() is None


def test_chunk_text_prefers_sentence_boundaries_and_overlaps() -> None:
    sentences = [
        f"Sentence number {i} explains company policy regarding annual leave allowances clearly."
        for i in range(1, 45)
    ]
    long_text = " ".join(sentences)
    chunks = chunk_text(long_text, chunk_size=1200, chunk_overlap=150)

    assert len(chunks) >= 3
    for chunk in chunks[:-1]:
        assert 600 <= len(chunk) <= 1200
        assert chunk.endswith(".")

    # Consecutive chunks should share meaningful overlapping text
    for prev, curr in zip(chunks, chunks[1:]):
        tail_words = prev[-180:].split()
        overlap_probe = " ".join(tail_words[-6:])
        assert overlap_probe in curr


def test_upload_validation_and_deduplication(client: TestClient) -> None:
    # 1. Reject non-PDF extension
    r = client.post(
        "/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert r.status_code == 400

    # 2. Reject spoofed .pdf missing %PDF- magic header
    r = client.post(
        "/upload",
        files={"file": ("fake.pdf", io.BytesIO(b"NOT A PDF FILE"), "application/pdf")},
    )
    assert r.status_code == 400
    assert "%PDF-" in r.json()["detail"]

    # 3. Reject file exceeding 25 MB
    oversized = b"%PDF-1.4\n" + (b"0" * config.MAX_FILE_SIZE_BYTES)
    r = client.post(
        "/upload",
        files={"file": ("huge.pdf", io.BytesIO(oversized), "application/pdf")},
    )
    assert r.status_code == 413
    assert "25 MB" in r.json()["detail"]

    # 4. Reject scanned/blank PDF with 422
    blank_pdf = _build_blank_pdf_bytes()
    r = client.post(
        "/upload",
        files={"file": ("scanned.pdf", io.BytesIO(blank_pdf), "application/pdf")},
    )
    assert r.status_code == 422
    assert r.json()["detail"] == EMPTY_PDF_MESSAGE

    # 5. Accept valid multi-page PDF and verify chunking metadata
    long_page_1 = " ".join(
        [
            f"Paragraph {i}: Employees receive clear guidance on workplace conduct and benefits."
            for i in range(1, 30)
        ]
    )
    page_2 = "Full-time staff are entitled to 16 days of annual leave every calendar year."
    pdf_bytes = _build_pdf_bytes([long_page_1, page_2])

    r = client.post(
        "/upload",
        files={"file": ("HR_Policy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert r.status_code == 201
    payload = r.json()
    assert payload["mode"] == "keyword"
    doc = payload["document"]
    assert doc["filename"] == "HR_Policy.pdf"
    assert doc["page_count"] == 2
    assert payload["chunks_created"] >= 3

    # 6. Duplicate upload returns 409 Conflict
    dup = client.post(
        "/upload",
        files={"file": ("HR_Policy_copy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert dup.status_code == 409
    assert dup.json()["detail"] == "This document has already been uploaded."

    # 7. GET /documents lists uploaded file
    docs_resp = client.get("/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["id"] == doc["id"]
    assert docs[0]["filename"] == "HR_Policy.pdf"
    assert docs[0]["page_count"] == 2
    assert docs[0]["file_size"] == len(pdf_bytes)
    assert docs[0]["created_at"] is not None

    # 8. DELETE cascades chunks
    del_resp = client.delete(f"/documents/{doc['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "id": doc["id"]}
    assert client.get("/documents").json()["documents"] == []
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*)::int AS cnt FROM chunks;")
            assert cur.fetchone()["cnt"] == 0

    # Deleting again returns 404
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_keyword_search_or_stemming_stopwords_ranking_and_top_k(client: TestClient) -> None:
    pages = [
        # Page 1: matches ALL key terms ("day", "annual", "leave") closely -> should rank #1
        "Annual leave policy: every employee is entitled to 16 days of annual leave each year, and unused annual leave day balances may carry over.",
        # Page 2: matches "annual" and "leave" (no "days")
        "Requests for annual leave must be submitted through the HR portal two weeks in advance.",
        # Page 3: matches stemmed singular "day" only
        "Each working day begins at 9:00 AM and includes a scheduled lunch break.",
        # Page 4: matches "leave" only (variant A)
        "Parental leave forms are filed directly with payroll operations.",
        # Page 5: matches "leave" only (variant B)
        "Sick leave documentation is required after three consecutive absences.",
        # Page 6: matches "leave" only (variant C)
        "Bereavement leave provides paid time away for immediate family emergencies.",
        # Page 7: unrelated content
        "IT hardware refreshes occur every thirty-six months for engineering workstations.",
    ]
    pdf_bytes = _build_pdf_bytes(pages)
    upload = client.post(
        "/upload",
        files={"file": ("Employee_Handbook.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document"]["id"]

    # Multi-word question with stop words ("how", "of") and plural ("days")
    resp = client.post("/search", json={"query": "how many days of annual leave"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "keyword"
    assert data["query"] == "how many days of annual leave"
    results = data["results"]

    # Capped at SEARCH_TOP_K = 5
    assert len(results) == 5

    # Multi-term match on Page 1 must rank first
    assert results[0]["page_number"] == 1
    assert results[0]["filename"] == "Employee_Handbook.pdf"
    assert results[0]["score"] >= results[1]["score"]

    # Highlight markers present and stop words ("how", "of") NOT highlighted
    hl_top = results[0]["highlighted_content"]
    assert "[[HL]]annual[[/HL]]" in hl_top or "[[HL]]Annual[[/HL]]" in hl_top
    assert "[[HL]]days[[/HL]]" in hl_top
    assert "[[HL]]day[[/HL]]" in hl_top
    assert "[[HL]]leave[[/HL]]" in hl_top
    assert "[[HL]]of[[/HL]]" not in hl_top
    assert "[[HL]]how[[/HL]]" not in hl_top

    # Single-word stemmed search ("day" matches "days" on page 1 AND "day" on page 3)
    stem_resp = client.post("/search", json={"query": "day"})
    assert stem_resp.status_code == 200
    stem_pages = {item["page_number"] for item in stem_resp.json()["results"]}
    assert {1, 3}.issubset(stem_pages)

    # Stop words only & punctuation only return [] cleanly without SQL errors
    for empty_semantic_query in ("how of the and", "??? !!! ---"):
        sw_resp = client.post("/search", json={"query": empty_semantic_query})
        assert sw_resp.status_code == 200
        assert sw_resp.json()["results"] == []

    # Nonsense query returns []
    miss = client.post("/search", json={"query": "zxqvbnm plokijuhy"})
    assert miss.status_code == 200
    assert miss.json()["results"] == []

    # Whitespace-only query returns 400
    blank = client.post("/search", json={"query": "   \t  "})
    assert blank.status_code == 400

    # document_id filter works for future single-file search
    other_pdf = _build_pdf_bytes(["Annual leave bonus rules for contractors."])
    other_upload = client.post(
        "/upload",
        files={"file": ("Contractors.pdf", io.BytesIO(other_pdf), "application/pdf")},
    )
    assert other_upload.status_code == 201
    other_id = other_upload.json()["document"]["id"]

    filtered = client.post(
        "/search",
        json={"query": "annual leave", "document_id": other_id},
    )
    assert filtered.status_code == 200
    filtered_results = filtered.json()["results"]
    assert len(filtered_results) == 1
    assert filtered_results[0]["document_id"] == other_id
    assert filtered_results[0]["filename"] == "Contractors.pdf"
    assert all(r["document_id"] != doc_id for r in filtered_results)


def test_extract_best_snippet_unit_and_edge_cases() -> None:
    # 1. Pulls the exact answer sentence out of a long multi-sentence chunk
    long_highlighted = (
        "Welcome to the company handbook for global operations. "
        "Please read all sections carefully before signing the acknowledgment form. "
        "Office kitchens are stocked with tea and coffee every morning. "
        "Employees may submit [[HL]]annual[[/HL]] [[HL]]leave[[/HL]] requests inside the portal. "
        "Full-time staff are entitled to 16 [[HL]]days[[/HL]] of [[HL]]annual[[/HL]] [[HL]]leave[[/HL]] per calendar year. "
        "Security badges must remain visible while inside the building. "
        "Parking permits are renewed each January by facilities."
    )
    snippet, is_truncated = extract_best_snippet(
        long_highlighted, query="how many days of annual leave"
    )
    assert is_truncated is True
    assert "16 [[HL]]days[[/HL]] of [[HL]]annual[[/HL]] [[HL]]leave[[/HL]]" in snippet
    assert "Office kitchens" not in snippet
    assert "Parking permits" not in snippet

    # 2. Numeric tie-breaker prefers the factual answer sentence for "how many"
    tied_text = (
        "Staff may discuss [[HL]]days[[/HL]] of [[HL]]annual[[/HL]] [[HL]]leave[[/HL]] with managers. "
        "Permanent staff receive 20 [[HL]]days[[/HL]] of [[HL]]annual[[/HL]] [[HL]]leave[[/HL]] annually."
    )
    tied_snippet, tied_truncated = extract_best_snippet(
        tied_text,
        query="how many days of annual leave",
        max_sentences=1,
    )
    assert tied_truncated is True
    assert "20 [[HL]]days[[/HL]]" in tied_snippet

    # 3. Does not split on abbreviations (Dr., e.g.) or decimal numbers (16.5)
    abbrev_text = (
        "Contact Dr. Smith (e.g. via email) for 16.5 [[HL]]days[[/HL]] of [[HL]]leave[[/HL]]. "
        "All other requests go to reception."
    )
    abbrev_snippet, abbrev_truncated = extract_best_snippet(
        abbrev_text, query="days of leave", max_sentences=1
    )
    assert abbrev_truncated is True
    assert abbrev_snippet.startswith("Contact Dr. Smith (e.g. via email) for 16.5")
    assert "reception" not in abbrev_snippet

    # 4. Short single-sentence text is not truncated
    single = "Each working [[HL]]day[[/HL]] starts at 9:00 AM."
    single_snippet, single_truncated = extract_best_snippet(single, query="day")
    assert single_truncated is False
    assert single_snippet == single

    # 5. Short colon heading pairs with the following detail line
    heading_text = (
        "[[HL]]Carryover[[/HL]] rules:\n"
        "Up to 5 unused days roll over into Q1.\n"
        "Unrelated footer text sits here."
    )
    heading_snippet, heading_truncated = extract_best_snippet(
        heading_text, query="carryover"
    )
    assert heading_truncated is True
    assert "[[HL]]Carryover[[/HL]] rules:" in heading_snippet
    assert "Up to 5 unused days roll over into Q1." in heading_snippet
    assert "Unrelated footer" not in heading_snippet


def test_search_api_returns_snippet_and_expandable_flag(client: TestClient) -> None:
    long_page = (
        "Welcome to the company handbook covering workplace norms and culture. "
        "Please retain a copy of this policy for your personal records. "
        "Conference rooms must be reserved through the shared calendar system. "
        "Full-time staff are entitled to 16 days of annual leave each calendar year. "
        "Office badge replacements are issued by building security on floor two. "
        "Travel expense receipts are due within fourteen days of returning from a trip. "
        "Hardware refreshes happen every three years for standard developer laptops."
    )
    pdf_bytes = _build_pdf_bytes([long_page])
    upload = client.post(
        "/upload",
        files={"file": ("Policy_Long.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 201

    resp = client.post("/search", json={"query": "how many days of annual leave"})
    assert resp.status_code == 200
    top = resp.json()["results"][0]
    assert top["is_truncated"] is True
    assert "16 [[HL]]days[[/HL]] of [[HL]]annual[[/HL]] [[HL]]leave[[/HL]]" in top["snippet"]
    assert "Conference rooms" not in top["snippet"]
    assert "Conference rooms" in top["highlighted_content"]
    assert len(top["snippet"]) < len(top["highlighted_content"])


def test_ollama_ai_mode_answer_fallback_and_no_match(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_bytes = _build_pdf_bytes(
        ["Full-time employees are entitled to 16 days of annual leave per calendar year."]
    )
    upload = client.post(
        "/upload",
        files={"file": ("HR_Policy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 201

    # 1. Mocked Ollama success returns grounded answer + source excerpts
    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "error",
                    request=httpx.Request("POST", "http://localhost:11434/api/chat"),
                    response=httpx.Response(self.status_code),
                )

        def json(self) -> dict:
            return self._payload

    captured: dict = {}

    def _fake_post(url: str, json: dict, timeout: float) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        return _FakeResponse(
            200,
            {
                "done": True,
                "done_reason": "stop",
                "message": {
                    "content": '{"answer":"Full-time employees get 16 days of annual leave per year.","sources":["S1"],"status":"answered"}'
                },
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    resp = client.post(
        "/search",
        json={
            "query": "how many days of annual leave",
            "use_ai": True,
            "history": [
                {"role": "user", "content": "Hi, checking HR policy."},
                {"role": "assistant", "content": "Sure, ask about HR policy."},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "ai"
    assert data["answer_source"] == "ollama"
    assert data["ai_error"] is None
    assert "16 days" in data["answer"]
    assert "[S1]" in data["answer"]
    assert len(data["results"]) == 1
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["model"] == config.OLLAMA_MODEL
    # Independent question receives ZERO prior conversation history.
    roles = [m["role"] for m in captured["json"]["messages"]]
    assert roles == ["system", "user"]

    # 2. When FTS finds 0 literal matches on a CV/header query in AI mode,
    #    fallback retrieval pulls matching contact/opening excerpts (e.g. phone/email)
    cv_pdf = _build_pdf_bytes(
        [
            "JANE DOE\nSoftware Engineer | Addis Ababa",
            "Reach out anytime: +251 911223344 | jane.doe@example.com",
        ]
    )
    cv_upload = client.post(
        "/upload",
        files={"file": ("Jane_CV.pdf", io.BytesIO(cv_pdf), "application/pdf")},
    )
    assert cv_upload.status_code == 201
    cv_doc_id = cv_upload.json()["document"]["id"]

    # Pure keyword mode stays strict (0 matches when literal word "phone" is absent)
    kw_strict = client.post(
        "/search",
        json={"query": "what is the phone number", "document_id": cv_doc_id, "use_ai": False},
    )
    assert kw_strict.status_code == 200
    assert kw_strict.json()["results"] == []

    # AI mode uses regex fallback + LLM composition with contact hints (no hardcoded bypass)
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_kw: _FakeResponse(
            200,
            {
                "done": True,
                "done_reason": "stop",
                "message": {
                    "content": '{"answer":"The phone number is +251 911223344.","sources":["S1"],"status":"answered"}'
                },
            },
        ),
    )
    fb_resp = client.post(
        "/search",
        json={"query": "what is the phone number", "document_id": cv_doc_id, "use_ai": True},
    )
    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()
    assert fb_data["mode"] == "ai"
    assert fb_data["answer_source"] == "ollama"
    assert fb_data["used_fallback_context"] is True
    assert "+251 911223344" in fb_data["answer"]
    assert any("+251 911223344" in r["content"] for r in fb_data["results"])

    # Offline extractive mode (ENABLE_LLM_ANSWERS=false) still answers contact directly
    monkeypatch.setattr(config, "ENABLE_LLM_ANSWERS", False)
    email_resp = client.post(
        "/search",
        json={"query": "what is the email", "document_id": cv_doc_id, "use_ai": True},
    )
    monkeypatch.setattr(config, "ENABLE_LLM_ANSWERS", True)
    assert email_resp.status_code == 200
    assert email_resp.json()["answer_source"] == "direct"
    assert email_resp.json()["used_fallback_context"] is True
    assert "The email address is jane.doe@example.com" in email_resp.json()["answer"]
    assert any("jane.doe@example.com" in r["content"] for r in email_resp.json()["results"])

    # 3. With 0 uploaded documents, AI mode skips calling Ollama completely
    db.reset_database()

    def _should_not_call(*_args, **_kwargs):
        raise AssertionError("Ollama must not be called when database has 0 documents")

    monkeypatch.setattr(httpx, "post", _should_not_call)
    empty_ai = client.post(
        "/search",
        json={"query": "what is the phone number", "use_ai": True},
    )
    assert empty_ai.status_code == 200
    empty_data = empty_ai.json()
    assert empty_data["mode"] == "ai"
    assert empty_data["results"] == []
    assert empty_data["used_fallback_context"] is False
    assert empty_data["answer"] == ai_service.NO_MATCH_ANSWER

    # Re-upload a sample PDF for offline/404 fallback checks
    re_up = client.post(
        "/upload",
        files={"file": ("HR_Policy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert re_up.status_code == 201

    # 4. Ollama offline degrades gracefully: returns passages + actionable ai_error
    def _fake_connect_error(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", _fake_connect_error)
    offline = client.post(
        "/search",
        json={"query": "annual leave", "use_ai": True},
    )
    assert offline.status_code == 200
    offline_data = offline.json()
    assert offline_data["mode"] == "ai"
    assert offline_data["answer"] is None
    assert "ollama pull" in offline_data["ai_error"]
    assert len(offline_data["results"]) == 1

    # 5. Model missing (404) gives exact pull command
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: _FakeResponse(404, {"error": "model not found"}),
    )
    missing = client.post(
        "/search",
        json={"query": "annual leave", "use_ai": True},
    )
    assert missing.status_code == 200
    assert missing.json()["answer"] is None
    assert f"ollama pull {config.OLLAMA_MODEL}" in missing.json()["ai_error"]

    # 6. Keyword mode /ai/status reports disabled cleanly without network calls
    status_resp = client.get("/ai/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["enabled"] is False
    assert status_resp.json()["vector_search"] is False

    # 7. ENABLE_VECTOR_SEARCH stays false by default in simple Ollama mode
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    monkeypatch.setattr(config, "ENABLE_VECTOR_SEARCH", False)
    assert config.is_ai_mode() is True
    assert config.is_vector_search_enabled() is False


def test_chat_stream_ndjson_events_and_speed_options(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_bytes = _build_pdf_bytes(
        ["Full-time employees receive 16 days of annual leave each calendar year."]
    )
    upload = client.post(
        "/upload",
        files={"file": ("HR_Policy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 201

    captured: dict = {}

    class _FakeStreamCtx:
        def __init__(self, method: str, url: str, json: dict, timeout: float):
            captured["url"] = url
            captured["json"] = json
            self.status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_lines(self):
            yield json.dumps({"message": {"content": "Full-time staff get "}, "done": False})
            yield json.dumps({"message": {"content": "16 days."}, "done": False})
            yield json.dumps({"done": True})

    monkeypatch.setattr(config, "ENABLE_RESPONSE_VALIDATION", False)
    monkeypatch.setattr(httpx, "stream", _FakeStreamCtx)

    # AI streaming emits meta -> token -> token -> done
    resp = client.post(
        "/chat/stream",
        json={"query": "how many days of annual leave", "use_ai": True},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in resp.text.strip().splitlines()]
    assert events[0]["type"] == "meta"
    assert events[0]["mode"] == "ai"
    assert len(events[0]["results"]) == 1
    assert [e["text"] for e in events if e["type"] == "token"] == [
        "Full-time staff get ",
        "16 days.",
    ]
    assert events[-1]["type"] == "done"

    # Confirm speed-tuning parameters are sent to Ollama
    assert captured["json"]["stream"] is True
    assert captured["json"]["keep_alive"] == config.OLLAMA_KEEP_ALIVE
    assert captured["json"]["options"]["num_ctx"] == config.OLLAMA_NUM_CTX
    assert captured["json"]["options"]["num_predict"] == config.OLLAMA_NUM_PREDICT

    # Keyword streaming returns meta + done immediately without touching Ollama
    def _must_not_stream(*_args, **_kwargs):
        raise AssertionError("Ollama must not be called in keyword mode")

    monkeypatch.setattr(httpx, "stream", _must_not_stream)
    kw_resp = client.post(
        "/chat/stream",
        json={"query": "annual leave", "use_ai": False},
    )
    assert kw_resp.status_code == 200
    kw_events = [json.loads(line) for line in kw_resp.text.strip().splitlines()]
    assert [e["type"] for e in kw_events] == ["meta", "done"]
    assert kw_events[0]["mode"] == "keyword"
    assert len(kw_events[0]["results"]) == 1


def test_fact_extractor_natural_answers_guards_and_history_filter() -> None:
    cv_passages = [
        {
            "filename": "Sample_CV.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": (
                "BEAMLAK ADANE FULL-STACK SOFTWARE DEVELOPER Addis Ababa, Ethiopia "
                "| +251 940819290 | beamlakadaneb@gmail.com | LinkedIn "
                "Experience 2024 – 2026. Updated 2026-12-23."
            ),
        }
    ]
    facts = fact_extractor.extract_contact_facts(cv_passages)
    assert facts["name"] == "Beamlak Adane"
    assert facts["phones"] == ["+251 940819290"]
    assert facts["emails"] == ["beamlakadaneb@gmail.com"]

    assert (
        fact_extractor.try_direct_contact_answer("hwta is his email and phone number", cv_passages)
        == "His email address is beamlakadaneb@gmail.com, and his phone number is +251 940819290 [Sample_CV.pdf, Page 1]."
    )
    assert (
        fact_extractor.try_direct_contact_answer("what is his name?", cv_passages)
        == "His name is Beamlak Adane [Sample_CV.pdf, Page 1]."
    )
    assert (
        fact_extractor.try_direct_contact_answer("phone number and his email", cv_passages)
        == "His phone number is +251 940819290, and his email address is beamlakadaneb@gmail.com [Sample_CV.pdf, Page 1]."
    )
    assert (
        fact_extractor.try_direct_contact_answer("number", cv_passages)
        == "The phone number is +251 940819290 [Sample_CV.pdf, Page 1]."
    )
    assert (
        fact_extractor.try_direct_contact_answer("contact info", cv_passages)
        == "The name is Beamlak Adane, the phone number is +251 940819290, and the email address is beamlakadaneb@gmail.com [Sample_CV.pdf, Page 1]."
    )

    # Mixed and non-contact queries must NOT trigger the direct contact shortcut
    assert fact_extractor.get_pure_contact_fields("what is his name and projects?") == []
    assert fact_extractor.get_pure_contact_fields("what is the policy number?") == []

    # Non-person document header must NOT be mistaken for a person name
    policy_passages = [
        {
            "filename": "HR_Policy.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Annual Leave Policy Overview Full-time employees receive 16 days.",
        }
    ]
    assert fact_extractor.extract_contact_facts(policy_passages)["name"] is None

    # Unhelpful 'not found' or refusal assistant turns are stripped from Ollama history,
    # and contact hints are only injected when the question actually involves contact info.
    _url, body, _lang, _hqs = ai_service._build_chat_request(
        "what about his projects?",
        cv_passages,
        history=[
            {"role": "user", "content": "email?"},
            {"role": "assistant", "content": "The email address is not found in the provided PDF excerpts."},
            {"role": "user", "content": "name?"},
            {"role": "assistant", "content": "His name is Beamlak Adane."},
        ],
    )
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["messages"][2]["content"] == "His name is Beamlak Adane."
    assert "Key contact facts detected" not in body["messages"][-1]["content"]

    _url, contact_body, _lang, _hqs = ai_service._build_chat_request(
        "what is his phone and email?",
        cv_passages,
    )
    assert "Key contact facts detected" in contact_body["messages"][-1]["content"]
    assert "beamlakadaneb@gmail.com" in contact_body["messages"][-1]["content"]

    # Tax IDs (TIN) must not be mislabeled as phone numbers, and "between whom" queries
    # must not inject contact hints.
    assert fact_extractor._extract_phones("ስልክቁጥር0913-417831 የግብርከፋይመለያቁጥር0078809552") == ["0913-417831"]
    _url, party_body, _lang, _hqs = ai_service._build_chat_request(
        "የመሣሪያ ኪራይ ውሉ በማን እና በማን መካከል ነው?",
        [{"filename": "Contract.pdf", "page_number": 1, "chunk_index": 0, "content": "ስልክ 0913-417831"}],
    )
    assert "Key contact facts detected" not in party_body["messages"][-1]["content"]

    # Option 3: ENABLE_LLM_ANSWERS=false returns instant cited extractive excerpts with zero LLM calls
    old_llm = config.ENABLE_LLM_ANSWERS
    try:
        config.ENABLE_LLM_ANSWERS = False
        ext_resp = ai_service.answer_with_ollama(
            "የውሉ ዋና ዓላማ ምንድን ነው?",
            [
                {
                    "chunk_id": 77,
                    "filename": "Contract.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "content": ("መግቢያ " * 90) + "አንቀፅ 1 የውሉዓላማ ይህ ውል ማሽነሪ ለመከራየት ነው።",
                    "snippet": "",
                }
            ],
        )
        assert ext_resp["answer_source"] == "extractive"
        assert ext_resp["model"] is None
        assert "[S1]" in ext_resp["answer"]
        assert ext_resp["cited_chunk_ids"] == [77]
        assert "የውሉዓላማ" in ext_resp["answer"]
        assert "ከሰነዶችዎ የተገኙ በጣም ተዛማጅ ክፍሎች" in ext_resp["answer"]
    finally:
        config.ENABLE_LLM_ANSWERS = old_llm

    # Meta 'answer in amharic' follow-up carries over previous question.
    prior_hist = [
        {"role": "user", "content": "የአከራዩ ግዴታዎች ምንድን ናቸው?"},
        {"role": "assistant", "content": "The lessor must provide a qualified operator."},
    ]
    assert (
        ai_service.rewrite_followup_query("can you answer in amaharic", history=prior_hist)
        == "የአከራዩ ግዴታዎች ምንድን ናቸው?"
    )

    # Strong multilingual model (e.g. qwen3:4b) in auto mode locks output to Amharic
    # and drops prior English assistant turns.
    old_model = config.OLLAMA_MODEL
    old_am_mode = config.AMHARIC_ANSWER_MODE
    try:
        config.OLLAMA_MODEL = "qwen3:4b"
        config.AMHARIC_ANSWER_MODE = "auto"
        _url, am_body, am_lang, _hqs = ai_service._build_chat_request(
            "can you answer in amaharic",
            cv_passages,
            history=prior_hist,
        )
        assert am_lang == "am"
        assert [m["role"] for m in am_body["messages"]] == ["system", "user"]
        assert "Response language: Amharic" in am_body["messages"][-1]["content"]
        assert "የአከራዩ ግዴታዎች ምንድን ናቸው?" in am_body["messages"][-1]["content"]
        assert am_body["options"]["repeat_penalty"] >= 1.05
        assert am_body["options"]["num_predict"] >= 512
        assert am_body["think"] is False

        # Auto respects the question language regardless of model family.
        config.OLLAMA_MODEL = "gemma2:2b"
        _, small, small_lang, _ = ai_service._build_chat_request("የአከራዩ ግዴታዎች ምንድን ናቸው?", cv_passages)
        assert small_lang == "am"
        assert "Response language: Amharic" in small["messages"][-1]["content"]
        assert "format" in small
        # The explicit language override is still available.
        config.AMHARIC_ANSWER_MODE = "english"
        _url, en_body, en_lang, _ = ai_service._build_chat_request(
            "የአከራዩ ግዴታዎች ምንድን ናቸው?",
            cv_passages,
        )
        assert en_lang == "en"
        assert "Response language: Clear English" in en_body["messages"][-1]["content"]
        assert en_body["options"]["repeat_penalty"] >= 1.05
        assert "think" not in en_body
    finally:
        config.OLLAMA_MODEL = old_model
        config.AMHARIC_ANSWER_MODE = old_am_mode


def _build_docx_bytes(
    body_xml: str,
) -> bytes:
    """Create a minimal valid OOXML .docx archive containing the supplied <w:body> XML."""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
      <Default Extension="xml" ContentType="application/xml"/>
      <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
      <Override PartName="/word/document.xml"
        ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
    </Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1"
        Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
        Target="word/document.xml"/>
    </Relationships>"""
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>{body_xml}</w:body>
    </w:document>"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def test_knowledge_base_100_page_pdf_and_workers_docx_isolation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Build a 100-page Construction PDF (with concrete curing specs on page 73)
    construction_pages = [
        f"Construction manual section {p}. General site overview and standard time logs for project phase {p}."
        for p in range(1, 101)
    ]
    construction_pages[72] = (
        "Structural Concrete Specification: Reinforced concrete foundation slabs "
        "require a minimum curing time of 28 days under wet burlap protection before loading."
    )
    construction_pdf = _build_pdf_bytes(construction_pages)

    up_pdf = client.post(
        "/upload",
        files={
            "file": (
                "Construction_Manual_100p.pdf",
                io.BytesIO(construction_pdf),
                "application/pdf",
            )
        },
    )
    assert up_pdf.status_code == 201
    assert up_pdf.json()["document"]["file_type"] == "pdf"
    assert up_pdf.json()["document"]["page_count"] == 100
    assert up_pdf.json()["chunks_created"] == 100

    # 2. Build a multi-page Workers .docx containing paragraphs, a table, and a page break
    workers_body = """
      <w:p><w:r><w:t>Workers Handbook and Shift Policy</w:t></w:r></w:p>
      <w:p><w:r><w:t>Every worker receives standard overtime pay at 1.5x rate after normal working time.</w:t></w:r></w:p>
      <w:tbl>
        <w:tr>
          <w:tc><w:p><w:r><w:t>Worker Name</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Department</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Phone</w:t></w:r></w:p></w:tc>
        </w:tr>
        <w:tr>
          <w:tc><w:p><w:r><w:t>Abebe Kebede</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Masonry Crew</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>+251 911556677</w:t></w:r></w:p></w:tc>
        </w:tr>
      </w:tbl>
      <w:p><w:r><w:br w:type="page"/></w:r></w:p>
      <w:p><w:r><w:t>Night shift workers must wear reflective vests and check in with the foreman.</w:t></w:r></w:p>
    """
    workers_docx = _build_docx_bytes(workers_body)

    up_docx = client.post(
        "/upload",
        files={
            "file": (
                "Workers_Handbook.docx",
                io.BytesIO(workers_docx),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up_docx.status_code == 201
    docx_doc = up_docx.json()["document"]
    assert docx_doc["file_type"] == "docx"
    assert docx_doc["page_count"] == 2

    # Duplicate .docx upload returns 409 Conflict
    dup_docx = client.post(
        "/upload",
        files={
            "file": (
                "Workers_Handbook_copy.docx",
                io.BytesIO(workers_docx),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert dup_docx.status_code == 409

    # Spoofed .docx missing ZIP magic header returns 400
    bad_docx = client.post(
        "/upload",
        files={"file": ("fake.docx", io.BytesIO(b"not a zip"), "application/octet-stream")},
    )
    assert bad_docx.status_code == 400

    # Mock Ollama so we can inspect the exact source chunks passed to the LLM
    captured_prompts: list[str] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"message": {"content": "Grounded mock reply."}}

    def _fake_post(_url: str, json: dict, timeout: float) -> _FakeResp:
        captured_prompts.append(json["messages"][-1]["content"])
        return _FakeResp()

    monkeypatch.setattr(httpx, "post", _fake_post)

    # 3. Construction question -> ONLY Construction_Manual_100p.pdf page 73 (zero Workers leak!)
    c_resp = client.post(
        "/search",
        json={"query": "what is the concrete curing time for slabs?", "use_ai": True},
    )
    assert c_resp.status_code == 200
    c_results = c_resp.json()["results"]
    assert len(c_results) >= 1
    assert all(r["filename"] == "Construction_Manual_100p.pdf" for r in c_results)
    assert c_results[0]["page_number"] == 73
    assert "28 days" in c_results[0]["content"]
    assert "Workers_Handbook.docx" not in captured_prompts[-1]

    # 4. Workers question -> ONLY Workers_Handbook.docx (including table text, zero Construction leak!)
    w_resp = client.post(
        "/search",
        json={"query": "what is Abebe Kebede masonry crew overtime?", "use_ai": True},
    )
    assert w_resp.status_code == 200
    w_results = w_resp.json()["results"]
    assert len(w_results) >= 1
    assert all(r["filename"] == "Workers_Handbook.docx" for r in w_results)
    assert "Abebe Kebede" in w_results[0]["content"]
    assert "+251 911556677" in w_results[0]["content"]
    assert "Construction_Manual_100p.pdf" not in captured_prompts[-1]

    # 5. Explicit filename scoping ("in the workers doc") narrows even generic queries
    scoped_resp = client.post(
        "/search",
        json={"query": "what about night shift in the workers doc?", "use_ai": True},
    )
    assert scoped_resp.status_code == 200
    s_results = scoped_resp.json()["results"]
    assert len(s_results) >= 1
    assert all(r["filename"] == "Workers_Handbook.docx" for r in s_results)
    assert s_results[0]["page_number"] == 2


def test_option_a_hybrid_search_bytea_cache_rrf_and_isolation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Upload two separate docs: Construction PDF + HR/Leave Word docx
    c_pdf = _build_pdf_bytes(
        ["Reinforced concrete foundation curing requires 28 days before structural loading."]
    )
    hr_docx = _build_docx_bytes(
        "<w:p><w:r><w:t>Full-time staff receive 16 days of annual leave every calendar year.</w:t></w:r></w:p>"
    )
    assert (
        client.post(
            "/upload",
            files={"file": ("Construction.pdf", io.BytesIO(c_pdf), "application/pdf")},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/upload",
            files={
                "file": (
                    "HR_Benefits.docx",
                    io.BytesIO(hr_docx),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        ).status_code
        == 201
    )

    # Enable Option A hybrid mode without pgvector
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    monkeypatch.setattr(config, "ENABLE_HYBRID_SEARCH", True)
    monkeypatch.setattr(config, "ENABLE_VECTOR_SEARCH", False)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 4)
    ai_service.clear_query_embedding_cache()

    # Deterministic 4-dim orthogonal embeddings simulating semantic meaning
    # axis 0 = concrete/building, axis 1 = vacation/annual leave
    def _fake_embed(texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if any(w in low for w in ("concrete", "slab", "foundation", "building")):
                out.append([1.0, 0.0, 0.0, 0.0])
            elif any(w in low for w in ("annual leave", "vacation", "paid time off", "holiday")):
                out.append([0.0, 1.0, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0, 0.0])
        return out

    monkeypatch.setattr(ai_service, "generate_embeddings", _fake_embed)

    # Before backfill: missing_chunks == 2
    st_before = client.get("/embeddings/status").json()
    assert st_before["enabled"] is True
    assert st_before["total_chunks"] == 2
    assert st_before["embedded_chunks"] == 0
    assert st_before["missing_chunks"] == 2

    # Backfill persists BYTEA float32 vectors in PostgreSQL without pgvector
    bf = client.post("/embeddings/backfill")
    assert bf.status_code == 200
    assert bf.json()["indexed_now"] == 2
    assert bf.json()["missing_chunks"] == 0

    # Pure synonym query ("vacation time") has 0 literal FTS hits, yet semantic finds HR_Benefits.docx!
    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"message": {"content": "Full-time staff get 16 days [HR_Benefits.docx, Page 1]."}}

    monkeypatch.setattr(httpx, "post", lambda *_a, **_kw: _FakeResp())
    monkeypatch.setattr(config, "ENABLE_QUERY_EXPANSION", False)

    syn_resp = client.post(
        "/search",
        json={"query": "vacation holiday allowance", "use_ai": True},
    )
    monkeypatch.setattr(config, "ENABLE_QUERY_EXPANSION", True)
    assert syn_resp.status_code == 200
    syn_data = syn_resp.json()
    assert syn_data["retrieval_mode"] == "semantic"
    assert len(syn_data["results"]) == 1
    assert syn_data["results"][0]["filename"] == "HR_Benefits.docx"
    assert syn_data["results"][0]["match_type"] == "semantic"
    assert syn_data["results"][0]["semantic_score"] > 0.99

    # Combined exact + semantic query -> "hybrid" match strictly isolated to Construction.pdf!
    hyb_resp = client.post(
        "/search",
        json={"query": "concrete foundation curing", "use_ai": True},
    )
    assert hyb_resp.status_code == 200
    hyb_data = hyb_resp.json()
    assert hyb_data["retrieval_mode"] == "hybrid"
    assert len(hyb_data["results"]) == 1
    assert hyb_data["results"][0]["filename"] == "Construction.pdf"
    assert hyb_data["results"][0]["match_type"] == "hybrid"

    # Confirm pgvector extension is still NOT required or installed
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            assert cur.fetchone() is None


def test_amharic_and_mixed_english_amharic_pipeline(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify Ethiopic sentence terminator (።) chunking & snippet extraction
    am_text = (
        "የድርጅቱ መግቢያ መረጃ እዚህ ተቀምጧል። "
        "ሁሉም ቋሚ ሰራተኞች በዓመት 16 ቀናት የ[[HL]]ዓመት[[/HL]] [[HL]]ፈቃድ[[/HL]] ያገኛሉ። "
        "የቢሮ ሰዓት ከጠዋቱ 3 ሰዓት ይጀምራል።"
    )
    am_snippet, am_trunc = extract_best_snippet(am_text, query="ስንት ቀናት ዓመት ፈቃድ")
    assert am_trunc is True
    assert "16 ቀናት" in am_snippet
    assert "የቢሮ ሰዓት" not in am_snippet

    long_am = " ".join(
        [f"ዓረፍተ ነገር {i} ስለ ግንባታ እና ኮንክሪት ጥራት ይገልጻል።" for i in range(1, 40)]
    )
    am_chunks = chunk_text(long_am, chunk_size=400, chunk_overlap=60)
    assert len(am_chunks) >= 3
    assert all(ch.endswith("።") for ch in am_chunks[:-1])

    # 2. Verify search_vector_simple generated column & GIN index exist
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT data_type, is_generated
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'chunks'
                  AND column_name = 'search_vector_simple';
                """
            )
            col = cur.fetchone()
            assert col is not None
            assert col["data_type"] == "tsvector"
            assert col["is_generated"] == "ALWAYS"

    # 3. Upload a mixed Amharic + English Construction .docx and an Amharic Workers .docx
    am_construction_docx = _build_docx_bytes(
        "<w:p><w:r><w:t>የግንባታ መመሪያ። የኮንክሪት መሰረት (concrete slab) ቢያንስ 28 ቀናት መድረቅ አለበት።</w:t></w:r></w:p>"
    )
    am_workers_docx = _build_docx_bytes(
        "<w:p><w:r><w:t>በአምላክ አዳነ | +251 940819290 | beamlak@example.com</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>የሰራተኞች የዓመት ፈቃዱ 16 ቀናት ነው። ቤቶች እና ቢሮዎች በጠዋት ይከፈታሉ።</w:t></w:r></w:p>"
    )
    assert (
        client.post(
            "/upload",
            files={
                "file": (
                    "Construction_AM.docx",
                    io.BytesIO(am_construction_docx),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/upload",
            files={
                "file": (
                    "Workers_AM.docx",
                    io.BytesIO(am_workers_docx),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        ).status_code
        == 201
    )

    # 4. Amharic morphological substring match: 'ፈቃድ' matches 'ፈቃዱ', 'ቤት' matches 'ቤቶች'
    am_search = client.post("/search", json={"query": "የዓመት ፈቃድ", "use_ai": False})
    assert am_search.status_code == 200
    am_hits = am_search.json()["results"]
    assert len(am_hits) == 1
    assert am_hits[0]["filename"] == "Workers_AM.docx"
    assert "[[HL]]ፈቃዱ[[/HL]]" in am_hits[0]["highlighted_content"]

    # 5. Mixed Amharic + English query highlights BOTH scripts & isolates Construction doc
    mixed = client.post("/search", json={"query": "የኮንክሪት concrete slab", "use_ai": False})
    assert mixed.status_code == 200
    m_hits = mixed.json()["results"]
    assert len(m_hits) == 1
    assert m_hits[0]["filename"] == "Construction_AM.docx"
    assert "[[HL]]concrete[[/HL]]" in m_hits[0]["highlighted_content"]
    assert "[[HL]]slab[[/HL]]" in m_hits[0]["highlighted_content"]
    assert "[[HL]]የኮንክሪት[[/HL]]" in m_hits[0]["highlighted_content"]

    # 6. Amharic contact queries return instant natural Amharic answers
    am_cv_passages = [
        {
            "filename": "Workers_AM.docx",
            "page_number": 1,
            "chunk_index": 0,
            "content": "በአምላክ አዳነ | +251 940819290 | beamlak@example.com",
        }
    ]
    am_ans = fact_extractor.try_direct_contact_answer(
        "ስሙ እና ስልክ ቁጥሩ ምንድን ነው?", am_cv_passages
    )
    assert am_ans == "ስሙ በአምላክ አዳነ ነው፣ ስልክ ቁጥሩ +251 940819290 ነው [Workers_AM.docx, Page 1]።"

    am_email_ans = fact_extractor.try_direct_contact_answer("ኢሜይሉ", am_cv_passages)
    assert am_email_ans == "ኢሜይሉ beamlak@example.com ነው [Workers_AM.docx, Page 1]።"

    # Mixed English + Amharic contact query routes through offline direct extractor when LLM off
    monkeypatch.setattr(config, "ENABLE_LLM_ANSWERS", False)
    api_am_contact = client.post(
        "/search",
        json={"query": "ስሙ እና ስልክ ቁጥሩ", "use_ai": True},
    )
    monkeypatch.setattr(config, "ENABLE_LLM_ANSWERS", True)
    assert api_am_contact.status_code == 200
    assert api_am_contact.json()["answer_source"] == "direct"
    assert "በአምላክ አዳነ" in api_am_contact.json()["answer"]
    assert "+251 940819290" in api_am_contact.json()["answer"]

    # Ensure unhelpful Amharic replies are stripped from Ollama history on follow-ups
    _url, body, _lang, _hqs = ai_service._build_chat_request(
        "ስለ እሱ ቀጣይ ጥያቄ",
        am_cv_passages,
        history=[
            {"role": "user", "content": "ኢሜይል?"},
            {"role": "assistant", "content": "ኢሜይል በተጫኑት ሰነዶች ውስጥ አልተገኘም።"},
            {"role": "user", "content": "ስም?"},
            {"role": "assistant", "content": "ስሙ በአምላክ አዳነ ነው።"},
        ],
    )
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert "በአምላክ አዳነ" in body["messages"][2]["content"]


def test_batch1_headers_headings_rewrite_rrf_and_conversations(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Repeated header/footer stripping on 4+ page PDFs
    raw_pages = [
        f"ACME Engineering Manual - Confidential\nSection content for chapter {p} with unique details.\nPage {p} of 5"
        for p in range(1, 6)
    ]
    cleaned = _strip_repeating_headers_footers(raw_pages)
    assert all("ACME Engineering Manual" not in pg for pg in cleaned)
    assert all("Page " not in pg for pg in cleaned)
    assert "chapter 3" in cleaned[2]

    # 2. Heading-aware continuation chunking
    long_section = (
        "CONCRETE CURING SPECIFICATION\n"
        + " ".join(
            [
                f"Requirement {i} states slabs must stay moist during early structural strength gain."
                for i in range(1, 28)
            ]
        )
    )
    pdf_bytes = _build_pdf_bytes([long_section])
    _pc, pdf_chunks = extract_and_chunk_pdf(pdf_bytes, chunk_size=600, chunk_overlap=80)
    assert len(pdf_chunks) >= 2
    assert str(pdf_chunks[1]["content"]).startswith("[CONCRETE CURING SPECIFICATION]")

    # 3. Follow-up query rewriting carries topic keywords cleanly at zero latency
    rewritten = ai_service.rewrite_followup_query(
        "and how about for walls?",
        history=[
            {"role": "user", "content": "What is the concrete curing time for slabs?"},
            {"role": "assistant", "content": "Minimum 28 days."},
        ],
    )
    assert "concrete" in rewritten.lower()
    assert "curing" in rewritten.lower()
    assert "walls" in rewritten.lower()

    # Non-follow-up standalone question stays untouched
    standalone = ai_service.rewrite_followup_query(
        "Explain the complete employee annual leave approval workflow step by step",
        history=[{"role": "user", "content": "What is concrete curing?"}],
    )
    assert "concrete" not in standalone.lower()

    # 4. Cross-lingual RRF tuning: strong semantic hit beats weak 1-word generic FTS overlap
    kw_hits = [
        {
            "chunk_id": 10,
            "document_id": 2,
            "filename": "HR_EN.docx",
            "page_number": 1,
            "chunk_index": 0,
            "content": "16 days annual leave",
            "matched_terms": 1,
            "score": 0.1,
        }
    ]
    sem_hits = [
        {
            "chunk_id": 20,
            "document_id": 1,
            "filename": "Construction_AM.docx",
            "page_number": 1,
            "chunk_index": 0,
            "content": "የኮንክሪት መሰረት 28 ቀናት",
            "semantic_score": 0.65,
        },
        {
            "chunk_id": 10,
            "document_id": 2,
            "filename": "HR_EN.docx",
            "page_number": 1,
            "chunk_index": 0,
            "content": "16 days annual leave",
            "semantic_score": 0.36,
        },
    ]
    fused = db.fuse_hybrid_results(kw_hits, sem_hits, limit=5)
    assert fused[0]["filename"] == "Construction_AM.docx"

    # 5. Persistent conversations CRUD + streaming persistence + skip_save_user regenerate
    up = client.post(
        "/upload",
        files={"file": ("Policy.pdf", io.BytesIO(_build_pdf_bytes(["Annual leave is 16 days per year."])), "application/pdf")},
    )
    assert up.status_code == 201

    conv_resp = client.post("/conversations", json={"title": "New chat"})
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["conversation"]["id"]

    class _FakeStreamCtx:
        def __init__(self, *_a, **_kw):
            self.status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def iter_lines(self):
            yield json.dumps({"message": {"content": "16 days [Policy.pdf, Page 1]."}, "done": False})
            yield json.dumps({"done": True})

    monkeypatch.setattr(config, "ENABLE_RESPONSE_VALIDATION", False)
    monkeypatch.setattr(httpx, "stream", _FakeStreamCtx)

    s1 = client.post(
        "/chat/stream",
        json={"query": "how many days of annual leave?", "use_ai": True, "conversation_id": conv_id},
    )
    assert s1.status_code == 200

    # Regenerate with skip_save_user=True does not duplicate user message
    s2 = client.post(
        "/chat/stream",
        json={
            "query": "how many days of annual leave?",
            "use_ai": True,
            "conversation_id": conv_id,
            "skip_save_user": True,
        },
    )
    assert s2.status_code == 200

    loaded = client.get(f"/conversations/{conv_id}")
    assert loaded.status_code == 200
    loaded_data = loaded.json()
    assert loaded_data["title"].startswith("how many days of annual leave")
    roles = [m["role"] for m in loaded_data["messages"]]
    assert roles == ["user", "assistant", "assistant"]
    assert loaded_data["messages"][1]["content"] == "16 days [Policy.pdf, Page 1]."
    assert len(loaded_data["messages"][1]["sources"]) == 1

    listed = client.get("/conversations").json()["conversations"]
    assert len(listed) == 1
    assert listed[0]["id"] == conv_id
    assert listed[0]["message_count"] == 3

    assert client.delete(f"/conversations/{conv_id}").status_code == 200
    assert client.get(f"/conversations/{conv_id}").status_code == 404


def test_phase1_scope_lock_no_fallback_clauses_spacing_warnings_and_guards(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdf_utils import (
        _analyze_text_quality,
        _should_prefer_pdfplumber,
        extract_and_chunk_pdf_report,
    )

    # 1. Scope lock: failed auto-scoped query must NOT leak hits from another document
    up_mach = client.post(
        "/upload",
        files={
            "file": (
                "Machinery_Rental.pdf",
                io.BytesIO(_build_pdf_bytes(["Article 1 Rental Purpose. Machinery lease terms."])),
                "application/pdf",
            )
        },
    )
    assert up_mach.status_code == 201
    mach_id = up_mach.json()["document"]["id"]

    up_cost = client.post(
        "/upload",
        files={
            "file": (
                "Cost_Sheet.pdf",
                io.BytesIO(_build_pdf_bytes(["Annual insurance premium is 45,000 ETB."])),
                "application/pdf",
            )
        },
    )
    assert up_cost.status_code == 201

    scoped_resp = client.post(
        "/search",
        json={"query": "what is the insurance premium in the machinery file?", "use_ai": True},
    )
    assert scoped_resp.status_code == 200
    sdata = scoped_resp.json()
    assert sdata["scoped_document_id"] == mach_id
    assert sdata["scoped_filename"] == "Machinery_Rental.pdf"
    assert sdata["results"] == []
    assert sdata["used_fallback_context"] is False
    assert "selected document" in sdata["answer"].lower()

    # 2. Blind opening-page fallback must NOT fire for absent/unrelated questions
    absent_am = client.post(
        "/search",
        json={"query": "የወሊድ ፈቃድ ስንት ቀን ነው?", "document_id": mach_id, "use_ai": True},
    )
    assert absent_am.status_code == 200
    adata = absent_am.json()
    assert adata["results"] == []
    assert adata["used_fallback_context"] is False
    assert "በተመረጠው ሰነድ ውስጥ" in adata["answer"]

    # 3. Ambiguous filename scope returns clarification instead of mixing versions
    up_mach2 = client.post(
        "/upload",
        files={
            "file": (
                "Machinery_V2.pdf",
                io.BytesIO(_build_pdf_bytes(["Notice period is 14 days."])),
                "application/pdf",
            )
        },
    )
    assert up_mach2.status_code == 201
    ambig = client.post(
        "/search",
        json={"query": "what is the notice period in the machinery file?", "use_ai": True},
    )
    assert ambig.status_code == 200
    amb_data = ambig.json()
    assert amb_data["retrieval_mode"] == "ambiguous"
    assert len(amb_data["ambiguous_documents"]) == 2
    assert amb_data["results"] == []
    assert "Multiple documents match" in amb_data["answer"]

    # 4. Empty/image-only page warning
    doc = fitz.open()
    try:
        p1 = doc.new_page(width=612, height=792)
        p1.insert_textbox(fitz.Rect(50, 50, 560, 200), "Selectable contract text on page one.")
        doc.new_page(width=612, height=792)  # Blank / image-only page 2
        mixed_pdf = doc.tobytes()
    finally:
        doc.close()

    pc, ch, report = extract_and_chunk_pdf_report(mixed_pdf)
    assert pc == 2
    assert len(ch) == 1
    assert report["skipped_pages"] == [2]
    assert any("no selectable text" in w.lower() for w in report["warnings"])

    up_mixed = client.post(
        "/upload",
        files={"file": ("Mixed_Scan.pdf", io.BytesIO(mixed_pdf), "application/pdf")},
    )
    assert up_mixed.status_code == 201
    assert up_mixed.json()["extraction_report"]["skipped_pages"] == [2]
    assert up_mixed.json()["warnings"]

    # 5. Structured Amharic clause chunking with cross-page article heading carry-over
    from pdf_utils import _chunk_structured_page, _is_structured_document

    pages_am = [
        "አንቀፅ 1\nየውሉ ዓላማ\nይህ ውል ማሽነሪ ለመከራየት ነው።\nአንቀፅ 3\nየአከራይ ግዴታዎች\n3.4 የ7 ቀን ቅድሚያ ማስጠንቀቂያ በፅሑፍ ይሰጣል፡፡",
        "3.12 አከራይ ለ24 ስዓት 2 ኦፕሬተር ማቅረብ አለበት፡፡",
        "አንቀጽ 8\nውሉ ፀንቶ የሚቆይበት ጊዜ\n8.1 ይህ ውል ላልተወሰነ ጊዜ ይሆናል፡፡",
    ]
    assert _is_structured_document(pages_am) is True
    active = ""
    all_chunks: list[tuple[int, str]] = []
    for pno, txt in enumerate(pages_am, start=1):
        p_chunks, active = _chunk_structured_page(txt, active, chunk_size=1200, chunk_overlap=150)
        for item in p_chunks:
            all_chunks.append((pno, item))
    assert any("አንቀፅ 1" in c and "የውሉ ዓላማ" in c for p, c in all_chunks if p == 1)
    assert any("አንቀፅ 3" in c and "3.12" in c for p, c in all_chunks if p == 2)
    assert any("አንቀጽ 8" in c and "8.1" in c for p, c in all_chunks if p == 3)

    # 6. Spacing quality heuristic & collapsed-glyph corruption detection
    unspaced = "ይህውልየተፈረመውተከራይለሚሰራውሥራአገልግሎትእንዲውልበአንቀፅላይባለውሰንጠረዥውስጥየተጠቀሰውንመሳሪያለመከራየትናአከራይምይህንኑለማከራየትነው፡፡"
    spaced = "ይህ ውል የተፈረመው ተከራይ ለሚሰራው ሥራ አገልግሎት እንዲውል በአንቀፅ ላይ ባለው ሰንጠረዥ ውስጥ የተጠቀሰውን መሳሪያ ለመከራየትና አከራይም ይህንኑ ለማከራየት ነው፡፡"
    assert _should_prefer_pdfplumber(unspaced, spaced) is True
    assert _should_prefer_pdfplumber(spaced, "ይህ ውል") is False
    garbled = "ይ" * 60 + "ቀ" * 40
    assert _analyze_text_quality(garbled)["corrupted"] is True
    assert _analyze_text_quality(spaced)["corrupted"] is False

    # 7. Embedding truncate=False + dimension check + hybrid degradation warning
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    monkeypatch.setattr(config, "ENABLE_HYBRID_SEARCH", True)
    monkeypatch.setattr(config, "ENABLE_VECTOR_SEARCH", False)
    monkeypatch.setattr(config, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "fake-embed")
    ai_service.clear_query_embedding_cache()

    deg_resp = client.post(
        "/search",
        json={"query": "machinery lease", "use_ai": True},
    )
    assert deg_resp.status_code == 200
    assert deg_resp.json()["retrieval_mode"] == "keyword"
    assert deg_resp.json()["retrieval_warning"] == "embeddings_missing"

    captured_embed: dict = {}

    class _FakeEmbedResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self._payload

    def _fake_embed_post(url: str, json: dict, timeout: float):
        captured_embed["url"] = url
        captured_embed["json"] = json
        return _FakeEmbedResp(200, {"embeddings": [[1.0, 0.0, 0.0, 0.0]]})

    monkeypatch.setattr(httpx, "post", _fake_embed_post)
    vecs = ai_service.generate_embeddings(["hello world"])
    assert captured_embed["json"]["truncate"] is False
    assert len(vecs) == 1 and len(vecs[0]) == 4

    with pytest.raises(ValueError, match="dimension mismatch"):
        db.save_chunk_embeddings([(1, [1.0, 0.0])], model_name="fake-embed")

    def _fake_bad_dim_post(url: str, json: dict, timeout: float):
        return _FakeEmbedResp(200, {"embeddings": [[1.0, 0.0]]})

    monkeypatch.setattr(httpx, "post", _fake_bad_dim_post)
    with pytest.raises(ai_service.OllamaError, match="dimension mismatch"):
        ai_service.generate_embeddings(["hello"])

    # 8. reset_database() refuses to drop non-test databases without explicit force/env
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://postgres@127.0.0.1:5433/pdf_search")
    monkeypatch.delenv("ALLOW_DB_RESET", raising=False)
    with pytest.raises(RuntimeError, match="Refusing to reset non-test database"):
        db.reset_database()


def test_phase2_and_phase3_citations_privacy_auth_jobs_docx_and_summary(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ocr_utils
    from doc_utils import extract_and_chunk_docx_report

    # Isolate durable originals inside pytest tmp_path
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ORIGINALS_DIR", tmp_path / "originals")

    # 1. Phase 2: Short immutable [S#] citation validation strips fake IDs
    passages = [
        {"source_id": "S1", "chunk_id": 101, "filename": "A.pdf", "page_number": 1, "content": "Fact one."},
        {"source_id": "S2", "chunk_id": 102, "filename": "A.pdf", "page_number": 1, "content": "Fact two."},
    ]
    cleaned, cited_cids, dropped = ai_service.resolve_and_validate_citations(
        "Rent is indefinite [S1, S2] and deposit is zero [S99].", passages
    )
    assert "[S1]" in cleaned and "[S2]" in cleaned
    assert "[S99]" not in cleaned
    assert cited_cids == [101, 102]
    assert dropped == ["S99"]

    # 2. Phase 2: Prompt token budget drops excess passages cleanly
    big_passages = [
        {"source_id": f"S{i}", "chunk_id": i, "filename": "B.pdf", "page_number": i, "content": "word " * 300}
        for i in range(1, 5)
    ]
    selected, est_tokens, dropped_count = ai_service._fit_passages_to_budget(
        big_passages, system_prompt="Be concise.", effective_query="What?", max_input_tokens=600
    )
    assert len(selected) < 4
    assert dropped_count >= 1
    assert est_tokens > 0

    # 3. Phase 2: Telemetry detects length truncation and interrupted streams
    class _FakeTruncResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {
                "message": {"content": "Partial answer"},
                "done_reason": "length",
                "prompt_eval_count": 120,
                "eval_count": 220,
            }

    monkeypatch.setattr(config, "ENABLE_RESPONSE_VALIDATION", False)
    monkeypatch.setattr(httpx, "post", lambda *_a, **_kw: _FakeTruncResp())
    ans, usage = ai_service.generate_answer_with_meta("q", passages)
    assert ans == "Partial answer"
    assert usage["done_reason"] == "length"
    assert usage["incomplete"] is True

    class _FakeInterruptedStream:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def iter_lines(self):
            yield json.dumps({"message": {"content": "Cut off..."}, "done": False})

    monkeypatch.setattr(httpx, "stream", lambda *_a, **_kw: _FakeInterruptedStream())
    events = list(ai_service.stream_answer_events("q", passages))
    assert events[-1]["type"] == "usage"
    assert events[-1]["incomplete"] is True
    assert events[-1]["done_reason"] == "interrupted"
    monkeypatch.setattr(config, "ENABLE_RESPONSE_VALIDATION", True)

    # 4. Phase 3: Privacy — messages.sources never stores full text; deleted doc returns empty text
    secret_bytes = _build_pdf_bytes(["TOP SECRET PROJECT OMEGA budget is 999 million."])
    up = client.post(
        "/upload",
        files={"file": ("Secret_Omega.pdf", io.BytesIO(secret_bytes), "application/pdf")},
    )
    assert up.status_code == 201
    secret_doc_id = up.json()["document"]["id"]

    # Durable original download matches exact uploaded bytes
    dl = client.get(f"/documents/{secret_doc_id}/original")
    assert dl.status_code == 200
    assert dl.content == secret_bytes

    # Rollback-safe reprocess works without hitting 409 duplicate error
    rp = client.post(f"/documents/{secret_doc_id}/reprocess")
    assert rp.status_code == 200
    assert rp.json()["document"]["id"] == secret_doc_id

    # Staged whole-document summary covers indexed pages
    sm = client.post(f"/documents/{secret_doc_id}/summarize")
    assert sm.status_code == 200
    assert sm.json()["pages_covered"] == [1]
    assert "Secret_Omega.pdf" in sm.json()["summary"]

    conv_id = client.post("/conversations", json={"title": "Privacy test"}).json()["conversation"]["id"]
    sr = client.post(
        "/chat/stream",
        json={"query": "omega budget", "use_ai": False, "conversation_id": conv_id},
    )
    assert sr.status_code == 200

    # Raw DB messages.sources must NOT store full document content
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT sources FROM messages WHERE conversation_id = %s AND role = 'assistant';",
                (conv_id,),
            )
            raw_sources = cur.fetchone()["sources"]
    assert raw_sources and "content" not in raw_sources[0]

    # After deleting document, reloading chat returns deleted=True and empty content
    assert client.delete(f"/documents/{secret_doc_id}").status_code == 200
    reloaded = client.get(f"/conversations/{conv_id}").json()
    src_after = reloaded["messages"][-1]["sources"][0]
    assert src_after["deleted"] is True
    assert src_after["content"] == ""

    # 5. Phase 3: DOCX numbering.xml preserves ordered numbers & flags estimated pages
    numbering_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:abstractNum w:abstractNumId="1">
        <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/></w:lvl>
      </w:abstractNum>
      <w:num w:numId="5"><w:abstractNumId w:val="1"/></w:num>
    </w:numbering>"""
    doc_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Safety Rules</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="5"/></w:numPr></w:pPr><w:r><w:t>Wear helmets.</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="5"/></w:numPr></w:pPr><w:r><w:t>Wear boots.</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/numbering.xml", numbering_xml)
        zf.writestr("word/document.xml", doc_xml)
    _pc, d_chunks, d_report = extract_and_chunk_docx_report(buf.getvalue())
    joined = "\n".join(str(c["content"]) for c in d_chunks)
    assert "1. Wear helmets." in joined
    assert "2. Wear boots." in joined
    assert d_report["page_source"] == "estimated"

    # 6. Phase 3: Optional OCR status check never crashes without Tesseract
    ocr_info = ocr_utils.get_ocr_status()
    assert "available" in ocr_info and "enabled" in ocr_info

    # 7. Phase 3: Async background indexing job queue
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    monkeypatch.setattr(config, "ENABLE_HYBRID_SEARCH", True)
    monkeypatch.setattr(config, "ENABLE_VECTOR_SEARCH", False)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "job-embed")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(
        ai_service,
        "generate_embeddings",
        lambda texts, **_kw: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    up_job = client.post(
        "/upload?async_index=true",
        files={"file": ("Job_Doc.pdf", io.BytesIO(_build_pdf_bytes(["Background indexed text."])), "application/pdf")},
    )
    assert up_job.status_code == 201
    job_id = up_job.json()["job"]["id"]
    import time
    for _ in range(30):
        j_resp = client.get(f"/jobs/{job_id}").json()["job"]
        if j_resp["status"] in ("completed", "failed", "partial"):
            break
        time.sleep(0.05)
    assert j_resp["status"] == "completed"
    assert j_resp["embedded_chunks"] == 1

    # 8. Phase 3: Multi-user auth & workspace isolation
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    assert client.get("/documents").status_code == 401

    r_admin = client.post(
        "/auth/register",
        json={"username": "alice", "password": "password123", "workspace": "alpha"},
    )
    assert r_admin.status_code == 201
    alice_tok = client.post(
        "/auth/login", json={"username": "alice", "password": "password123"}
    ).json()["token"]
    alice_hdr = {"Authorization": f"Bearer {alice_tok}"}

    r_bob = client.post(
        "/auth/register",
        json={"username": "bob", "password": "password123", "workspace": "beta", "role": "member"},
        headers=alice_hdr,
    )
    assert r_bob.status_code == 201
    bob_tok = client.post(
        "/auth/login", json={"username": "bob", "password": "password123"}
    ).json()["token"]
    bob_hdr = {"Authorization": f"Bearer {bob_tok}"}

    up_a = client.post(
        "/upload",
        headers=alice_hdr,
        files={"file": ("Alpha_Only.pdf", io.BytesIO(_build_pdf_bytes(["Confidential alpha formula 777."])), "application/pdf")},
    )
    assert up_a.status_code == 201
    alpha_id = up_a.json()["document"]["id"]

    # Bob (workspace beta) cannot list, search, download, or delete Alice's (alpha) doc
    assert client.get("/documents", headers=bob_hdr).json()["documents"] == []
    bob_search = client.post(
        "/search",
        headers=bob_hdr,
        json={"query": "confidential alpha formula", "use_ai": False},
    )
    assert bob_search.json()["results"] == []
    assert client.get(f"/documents/{alpha_id}/original", headers=bob_hdr).status_code == 404
    assert client.delete(f"/documents/{alpha_id}", headers=bob_hdr).status_code == 404

    # Alice sees her own doc
    assert len(client.get("/documents", headers=alice_hdr).json()["documents"]) == 1


def test_rag_pipeline_generalization_nlp_reranker_metadata_and_compat(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NO hardcoded bypasses, reusable Amharic NLP, metadata, reranking & compatibility."""
    import amharic_nlp
    import amharic_qa
    import query_engine
    import reranker

    # 1. Confirm document-specific bypass functions were removed from amharic_qa.
    assert not hasattr(amharic_qa, "direct_answer")
    assert not hasattr(amharic_qa, "topic")
    assert not hasattr(amharic_qa, "supplement")

    # 2. Amharic normalization folds spelling variants while keeping opposing roles & negation intact!
    assert amharic_nlp.normalize_ethiopic_orthography("ሥራ") == amharic_nlp.normalize_ethiopic_orthography("ስራ")
    assert amharic_nlp.normalize_ethiopic_orthography("መሣሪያ") == amharic_nlp.normalize_ethiopic_orthography("መሳሪያ")
    assert amharic_nlp.normalize_ethiopic_orthography("አንቀፅ") == amharic_nlp.normalize_ethiopic_orthography("አንቀጽ")
    assert amharic_nlp.normalize_ethiopic_orthography("ኃላፊነት") == amharic_nlp.normalize_ethiopic_orthography("ሀላፊነት")
    assert amharic_nlp.normalize_ethiopic_orthography("ስዓት") == amharic_nlp.normalize_ethiopic_orthography("ሰዓት")
    assert amharic_nlp.ethiopic_numerals_to_ascii("፳፬") == "24"
    # Opposing roles MUST stay distinct!
    assert amharic_nlp.normalize_ethiopic_orthography("አከራይ") != amharic_nlp.normalize_ethiopic_orthography("ተከራይ")
    assert "አከራይ" not in amharic_nlp.amharic_stem_variants("ተከራይ")
    assert "ተከራይ" not in amharic_nlp.amharic_stem_variants("አከራይ")
    assert amharic_nlp.has_negation("ካልፈጸመ") is True
    assert amharic_nlp.has_negation("የማይፈጽሙ") is True

    # 3. Conversation dependency detection isolates independent questions cleanly!
    hist = [
        {"role": "user", "content": "የመሣሪያው የአንድ ሰዓት ኪራይ ዋጋ ስንት ብር ነው?"},
        {"role": "assistant", "content": "የአንድ ሰዓት ኪራይ ዋጋ አልተሞላም።"},
    ]
    indep = query_engine.classify_conversation_dependency("በአንቀጽ 3.5 ላይ ምን ተገልጿል?", hist)
    assert indep["dependency"] == "independent"
    assert indep["use_history"] is False
    assert indep["relevant_history"] == []

    followup = query_engine.classify_conversation_dependency(
        "በስንት ሰዓት ውስጥ?",
        [
            {"role": "user", "content": "የጥገና ኃላፊነቱ የማን ነው?"},
            {"role": "assistant", "content": "የጥገና ኃላፊነቱ የአከራዩ ነው።"},
        ],
    )
    assert followup["dependency"] == "followup"
    assert followup["use_history"] is True
    assert "የጥገና" in followup["retrieval_query"]

    # 4. Upload synthetic unseen contract with SWAPPED roles/prices/clauses & verify chunk metadata.
    xml = (
        "<w:p><w:r><w:t>አንቀፅ 2 የኪራይ ዋጋ</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>2.1 የአንድ ሰዓት ዋጋ 3,200 ብር ነው።</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>አንቀፅ 4 የጥገና ግዴታ</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>4.1 ማሽን በስራ ላይ ቢበላሽ የማሰራት ኃላፊነት የተከራይ ነው።</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>4.2 ተከራዩ ክፍያ ካልፈጸመ አከራይ ውሉን የማፍረስ መብት አለው።</w:t></w:r></w:p>"
    )
    up = client.post("/upload", files={"file": ("Synthetic_Contract.docx", _build_docx_bytes(xml))})
    assert up.status_code == 201
    did = up.json()["document"]["id"]
    stored = db.get_all_chunks_for_document(did)
    assert len(stored) >= 1
    assert stored[0]["original_text"] is not None
    assert stored[0]["normalized_text"] is not None
    assert stored[0]["language"] == "am"

    # Normal Amharic question MUST call Ollama (answer_source == "ollama"), never hardcoded shortcut!
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setattr(config, "AMHARIC_ANSWER_MODE", "auto")
    called = []

    def _fake_qwen(url, json, timeout):
        called.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "done": True, "done_reason": "stop",
            "message": {"content": '{"answer":"የጥገና ኃላፊነቱ የተከራይ ነው።","sources":["S1"],"status":"answered"}'},
        })

    monkeypatch.setattr(httpx, "post", _fake_qwen)
    res = client.post(
        "/search",
        json={"query": "የተከራየው መሣሪያ ቢበላሽ የጥገና ኃላፊነቱ የማን ነው?", "document_id": did, "use_ai": True},
    ).json()
    assert len(called) == 1
    assert res["answer_source"] == "ollama"
    assert "የተከራይ" in res["answer"]

    # 5. Reranker boosts exact clause match & detects conflicting versions.
    ranked = reranker.rerank_candidates(
        [
            {"chunk_id": 1, "document_id": 1, "filename": "C_v1.pdf", "page_number": 1, "clause_number": "3.2", "content": "3.2 ነዳጅ ጌጅ አለበት።", "semantic_score": 0.7},
            {"chunk_id": 2, "document_id": 1, "filename": "C_v1.pdf", "page_number": 1, "clause_number": "3.5", "content": "3.5 አከራይ በ24 ሰዓት ያስጠግናል።", "semantic_score": 0.65},
        ],
        query="በአንቀጽ 3.5 ላይ ምን ተገልጿል?",
        analysis=query_engine.analyze_question("በአንቀጽ 3.5 ላይ ምን ተገልጿል?"),
    )
    assert ranked[0]["clause_number"] == "3.5"
    conflicts = reranker.detect_conflicting_versions([
        {"document_id": 1, "filename": "Contract_v1.pdf"},
        {"document_id": 2, "filename": "Contract_v2.pdf"},
    ])
    assert len(conflicts) == 1

    # 6. Embedding model compatibility mismatch detection prevents silent cross-model mixing.
    monkeypatch.setattr(config, "EMBEDDING_DIM", 4)
    first_chunk_id = stored[0]["chunk_id"]
    db.save_chunk_embeddings([(first_chunk_id, [1.0, 0.0, 0.0, 0.0])], model_name="old-embed")
    compat = db.get_embedding_compatibility("bge-m3", expected_dim=1024)
    assert compat["has_mismatch"] is True
    assert compat["active_embedded_chunks"] == 0
    assert compat["incompatible_models"][0]["model_name"] == "old-embed"


@pytest.mark.parametrize("bad_reply,reason", [
    ("<think>private draft</think>", "stop"),
    ('{"answer":"ዋጋው 25 ብር ነው።","sources":["S1"],"status":"answered"}', "length"),
    ('{"answer":"Okay, let us analyze this ዋጋ","sources":["S1"],"status":"answered"}', "stop"),
    ('{"answer":"ዋጋው 25 ብር ነው።","sources":["S99"],"status":"answered"}', "stop"),
    ('{"answer":"ዋጋው 99 ብር ነው።","sources":["S1"],"status":"answered"}', "stop"),
])
def test_amharic_reject_before_display_and_save(client, monkeypatch, bad_reply, reason):
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setattr(config, "AMHARIC_ANSWER_MODE", "auto")
    doc = _build_docx_bytes("<w:p><w:r><w:t>የውሃ ዋጋ 25 ብር ነው።</w:t></w:r></w:p>")
    r = client.post("/upload", files={"file": ("prices.docx", doc)})
    did = r.json()["document"]["id"]
    conv = client.post("/conversations", json={"document_id": did}).json()["conversation"]["id"]
    valid = '{"answer":"ዋጋው 25 ብር ነው።","sources":["S1"],"status":"answered"}'
    attempts = []

    def fake(url, json, timeout):
        assert json["think"] is False and json["stream"] is False
        assert json["format"]["properties"]["sources"]["items"]["enum"] == ["S1"]
        assert "status" in json["format"]["properties"]
        attempts.append(1)
        retry = len(attempts) == 2
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "done": True, "done_reason": "stop" if retry else reason,
            "message": {"thinking": "hidden", "content": valid if retry else bad_reply},
        })

    monkeypatch.setattr(httpx, "post", fake)
    payload = {"query": "የውሃ ዋጋ ስንት ብር ነው?", "document_id": did,
               "conversation_id": conv, "use_ai": True}
    events = [json.loads(line) for line in client.post("/chat/stream", json=payload).text.splitlines()]
    assert len(attempts) == 2
    expected = "ዋጋው 25 ብር ነው። [S1]"
    assert [e["text"] for e in events if e["type"] == "token"] == [expected]
    assert client.get(f"/conversations/{conv}").json()["messages"][-1]["content"] == expected
    withheld = client.post("/search", json=payload).json()
    assert len(attempts) == 4
    assert withheld["usage"]["withheld"] and withheld["status"] == "model_validation_failed"
    assert "hidden" not in str(withheld) and bad_reply not in str(withheld)


def test_amharic_abstention_budget_role_reversal_and_history(monkeypatch):
    import amharic_qa

    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setattr(config, "AMHARIC_ANSWER_MODE", "amharic")
    monkeypatch.setattr(config, "OLLAMA_NUM_CTX", 1536)
    monkeypatch.setattr(config, "AI_MAX_CONTEXT_PASSAGES", 2)
    question = "የግዢ ዋጋው ስንት ነው?"
    passages = [{"chunk_id": n, "content": "የኪራይ መረጃ " * 180} for n in (1, 2)]
    calls = []

    def fake(url, json, timeout):
        assert json["format"]["properties"]["sources"]["items"]["enum"] == ["S1"]
        assert "The user" not in str(json["messages"])
        calls.append(1)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "done": True, "done_reason": "stop",
            "message": {"content": '{"answer":"","sources":[],"status":"insufficient_evidence"}'},
        })

    monkeypatch.setattr(httpx, "post", fake)
    history = [{"role": "assistant", "content": "The user asked about ኪራይ."}]
    data = ai_service.answer_with_ollama(question, passages, history=history)
    assert calls == [1] and data["usage"]["no_evidence"]
    assert data["status"] == "insufficient_evidence"
    assert data["cited_chunk_ids"] == []

    # Reject prompt echo, question echo, prior question echo, and role reversal
    allowed = {"S1": "አንቀፅ 3.7 ማሽኑ ከተበላሸ የማሰራት ኃላፊነት የአከራይ ነው።"}
    assert amharic_qa.validate(
        '{"answer":"የሰነድ ጥቅሶች፡ ከላይ ባሉት ጥቅሶች ውስጥ ያለውን እውነታ ብቻ","sources":["S1"],"status":"answered"}',
        allowed,
    ) is None
    assert amharic_qa.validate(
        '{"answer":"ተከራዩ ክፍያውን ካልፈጸመ ምን ይሆናል?","sources":["S1"],"status":"answered"}',
        allowed,
        query="ተከራዩ ክፍያውን ካልፈጸመ ምን ይሆናል?",
    ) is None
    assert amharic_qa.validate(
        '{"answer":"የመሣሪያው የአንድ ሰዓት ኪራይ ዋጋ ስንት ብር ነው?","sources":["S1"],"status":"answered"}',
        allowed,
        query="በአንቀጽ 3.5 ላይ ምን ተገልጿል?",
        history_questions=["የመሣሪያው የአንድ ሰዓት ኪራይ ዋጋ ስንት ብር ነው?"],
    ) is None
    assert amharic_qa.validate(
        '{"answer":"የማሰራት ኃላፊነቱ የተከራይ ነው።","sources":["S1"],"status":"answered"}',
        allowed,
        query="የማሰራት ኃላፊነቱ የማን ነው?",
    ) is None
    # Blank field status is accepted with valid citation & correct language
    blank_res = amharic_qa.validate_structured_response(
        '{"answer":"የአንድ ሰዓት ኪራይ ዋጋ አልተሞላም።","sources":["S1"],"status":"blank_field"}',
        {"S1": "1 | Excavator | | "},
        response_language="am",
        query="የአንድ ሰዓት ኪራይ ዋጋ ስንት ብር ነው?",
    )
    assert blank_res["valid"] is True and blank_res["status"] == "blank_field"
