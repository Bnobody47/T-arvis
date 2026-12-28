# T-arvis — Bilingual Local Document Knowledge Assistant

A 100% local, privacy-preserving **PDF & Word knowledge assistant** built with **Next.js**, **Python + FastAPI**, **PyMuPDF + pdfplumber**, **PostgreSQL Full-Text Search (FTS)**, extension-free **NumPy + BYTEA semantic vectors (`bge-m3`)**, and local **Ollama (`qwen3:4b`)**. Zero paid or external AI APIs are required.

---

## RAG Architecture

```text
User Question
  → Language Detection (am / en / mixed) & Question Analysis (intent, clauses, numbers, roles)
  → Conversation Dependency Detection (independent questions receive ZERO prior history)
  → Safe Amharic & English Normalization (preserves opposing roles & negation)
  → Domain-General Query Expansion (bilingual concept terms)
  → Hybrid Retrieval (PostgreSQL FTS + normalized Amharic + exact clause/article + bge-m3 vectors, RRF)
  → Evidence-Based Reranking, Deduplication & Neighbor Expansion
  → Token-Budgeted Context Construction (original text + article/clause/table metadata)
  → Local Qwen3 4B Generation (native /api/chat, structured JSON schema)
  → Strict Validation (language, echo, reasoning, citations, numbers, opposing roles) + 1 retry
  → Final Answer with File · Page · Article/Clause Citations
```

### Key Safeguards
- **No hardcoded answers:** Normal document questions are always composed by `qwen3:4b` (`answer_source == "ollama"`).
- **Document & workspace isolation:** Selected documents and workspaces are strictly enforced across retrieval, reranking, neighbor expansion, downloads, and conversations.
- **Original vs normalized text:** Original wording, opposing roles (`አከራይ` vs `ተከራይ`), negations, and blank table cells are preserved verbatim in `original_text`; orthographic normalization (`ሥ`/`ስ`, `ፀ`/`ጸ`, `ኃ`/`ሀ`, `ስዓት`/`ሰዓት`) lives only in `normalized_text` for retrieval.
- **Embedding compatibility:** Stored vectors carry `(model_name, dim)` and are never mixed across models.
- **Conversation privacy:** `messages.sources` stores metadata references only (never full document text); deleted documents return `deleted: true`.

---

## Requirements

- **Python 3.10+** (verified on 3.12)
- **Node.js 18+** (verified on Node 22)
- **PostgreSQL 13+** (`pgvector` is **not** required)
- **Ollama** (optional for `SEARCH_MODE=keyword`; required for `SEARCH_MODE=ai`):
  ```bash
  ollama pull qwen3:4b
  ollama pull bge-m3
  ```
- **Optional legacy `.doc` support:** Microsoft Word + `pywin32` (Windows) or LibreOffice (`soffice` on `PATH`). `.pdf` and `.docx` work out of the box.
- **Optional local OCR:** Tesseract + `eng`/`amh` traineddata (`ENABLE_OCR=true`).

---

## Installation

### Backend
```bash
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional, for pytest
```

### Frontend
```bash
cd frontend
npm install
```

---

## Configuration (`backend/.env`)

Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` (never commit `.env`):

```env
SEARCH_MODE=ai
DATABASE_URL=postgresql://postgres:your_password@127.0.0.1:5433/pdf_search
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:4b
OLLAMA_THINK=false
OLLAMA_TEMPERATURE=0.1
OLLAMA_TOP_P=0.85
OLLAMA_REPEAT_PENALTY=1.08
OLLAMA_NUM_CTX=8192
OLLAMA_NUM_PREDICT=768
OLLAMA_TIMEOUT_SECONDS=120

ENABLE_HYBRID_SEARCH=true
ENABLE_LLM_ANSWERS=true
ENABLE_QUERY_EXPANSION=true
ENABLE_RERANKING=true
ENABLE_RESPONSE_VALIDATION=true
ENABLE_RAG_DEBUG=false

AMHARIC_ANSWER_MODE=auto
RETRIEVAL_TOP_K=20
RERANK_TOP_K=10
AI_MAX_CONTEXT_PASSAGES=6

EMBEDDING_MODEL=bge-m3
EMBEDDING_DIM=1024
HYBRID_MIN_SEMANTIC_SCORE=0.36
ENABLE_VECTOR_SEARCH=false
```

Set `SEARCH_MODE=keyword` to run pure PostgreSQL FTS with zero Ollama/AI calls.

Frontend (`frontend/.env.local`):
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Safe Database Migration & Reprocessing

On FastAPI startup, `db.init_db()` runs **additive, non-destructive** migrations (`ADD COLUMN IF NOT EXISTS` and `CREATE INDEX IF NOT EXISTS`). Existing users, documents, conversations, and embeddings are preserved.

To refresh chunk metadata (`section_title`, `article_number`, `clause_number`, `language`, `content_type`, `original_text`, `normalized_text`, `previous_chunk_id`, `next_chunk_id`) for an already-uploaded document without losing it:

```bash
# Re-extract & re-embed one document atomically (rollback-safe)
curl -X POST "http://localhost:8000/documents/<DOCUMENT_ID>/reprocess"

# Backfill missing embeddings for the active EMBEDDING_MODEL
cd backend
python backfill_embeddings.py
```

---

## Running on Windows

Quick start (PostgreSQL + Ollama + FastAPI + Next.js in one terminal):
```powershell
.\start.ps1
```

Or run manually:
```powershell
# Terminal 1 — Backend
cd backend
python -m uvicorn main:app --reload --port 8000

# Terminal 2 — Frontend
cd frontend
npm run dev
```

Frontend build check:
```powershell
cd frontend
npm run build
```

---

## Testing & Evaluation

### Automated Tests (use a separate disposable test DB)
```powershell
$env:DATABASE_URL="postgresql://postgres@127.0.0.1:55432/pdf_search_test"
pytest tests/test_api.py -v
```

### Reusable Bilingual RAG Evaluation Suite
```powershell
# Fast retrieval-only metrics (Recall@1, Recall@5, MRR)
python tests/rag_evaluation/run_evaluation.py --mode retrieval

# Full end-to-end live Qwen3 4B evaluation (logs every required field)
python tests/rag_evaluation/run_evaluation.py --mode full --doc-name Machinery_Rental_Agreement_Clean.pdf
```

Results are saved to `tests/rag_evaluation/evaluation_report.json`.
