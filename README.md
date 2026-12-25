# T-arvis — Keyword-Only PDF Search

A fast, deterministic **keyword-only PDF search app** built with **Next.js**, **Python + FastAPI**, **PyMuPDF (`fitz`)**, and **PostgreSQL Full-Text Search (FTS)**.

- **Multi-format knowledge base:** Supports **PDF (`.pdf`)** and **Word (`.docx` with paragraphs & tables in exact order + page breaks; legacy `.doc` via Word/LibreOffice if installed)** with SHA-256 deduplication and automatic `file_type` tracking.
- **Multi-document precision:** Ranks by distinct matched query terms + `ts_rank_cd` proximity, auto-scopes when a query names a file (e.g., *"in the workers doc"*), offers a document scope dropdown / clickable sidebar filter, and drops weak 1-term cross-document noise in AI mode so answers stay strictly grounded in the right document.
- **Hybrid search (Option A — no `pgvector` required):** In `SEARCH_MODE=ai`, combines PostgreSQL FTS keywords with local semantic vectors stored as compact L2-normalized `BYTEA` `float32` blobs in `chunk_embeddings_local`, cached in memory via NumPy and fused with **Reciprocal Rank Fusion (RRF)** in parallel.
- **Bilingual English + Amharic (አማርኛ):** Handles Ethiopic sentence punctuation (`።`, `፧`, `፣`, `፤`, `፡`) during chunking & snippet extraction, maintains both `'english'` and `'simple'` GIN-indexed FTS vectors plus Amharic substring fallback (so `ቤት` matches `ቤቶች`), extracts Amharic contact queries (`ስም`, `ስልክ`, `ኢሜይል`) in Amharic, and supports multilingual Ollama models (`bge-m3` embeddings + `gemma2:2b` / `gemma3:4b` chat).
- **No AI runtime required in keyword mode:** Runs with zero LLM calls, zero embedding models, and zero vector database extensions (`pgvector` is not required).
- **Exact & stemmed matching:** Uses PostgreSQL's `'english'` text search configuration so stop words (e.g., *how*, *of*, *the*) are dropped and word forms stem naturally (e.g., *day* matches *days*).
- **Ranked OR-matching with extractive snippets:** Matches passages containing *any* important query word, ranks passages with more matching terms / closer proximity higher via `ts_rank_cd`, extracts the best-matching sentence(s) per result (with a **Show full passage** toggle), and highlights every match in the UI with safe React `<mark>` rendering.
- **Dormant AI mode preserved:** AI/embedding/Ollama hooks remain cleanly isolated in `backend/ai_service.py` behind `SEARCH_MODE=ai` (off by default).

---

## Project Structure

```text
T-arvis/
├── backend/
│   ├── config.py          # Environment settings, SEARCH_MODE, size/chunk/search constants
│   ├── db.py              # PostgreSQL FTS schema, GIN index, CRUD, OR-matching search SQL
│   ├── pdf_utils.py       # PDF validation, PyMuPDF extraction, sentence-aware chunking
│   ├── ai_service.py      # Dormant AI / embedding / Ollama hooks (lazy-imported in ai mode only)
│   ├── main.py            # FastAPI endpoints (/health, /documents, /upload, /search)
│   ├── reset_db.py        # One-time CLI to drop and recreate FTS tables
│   ├── requirements.txt   # Core Python dependencies (keyword mode only)
│   └── .env.example       # Backend environment template
├── frontend/
│   ├── src/app/
│   │   ├── layout.js      # Root layout & metadata
│   │   ├── globals.css    # Responsive two-column styling & highlight styles
│   │   └── page.js        # PDF management panel + search & highlighted results UI
│   ├── package.json
│   ├── next.config.mjs
│   └── .env.local.example # Frontend environment template
└── tests/
    └── test_api.py        # End-to-end pytest suite covering API, FTS, and edge cases
```

---

## Prerequisites

- **Python 3.10+**
- **Node.js 18+** (with `npm`)
- **PostgreSQL 13+** (standard install — `pgvector` is **not** needed)

---

## Environment Variables

### Backend (`backend/.env`)

Copy `backend/.env.example` to `backend/.env`:

```env
SEARCH_MODE=keyword
DATABASE_URL=postgresql://postgres:your_password@localhost:5432/pdf_search
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

Optional overrides (defaults shown):

| Variable | Default | Description |
| --- | --- | --- |
| `SEARCH_MODE` | `keyword` | `keyword` (active FTS mode) or `ai` (reserved for later) |
| `MAX_FILE_SIZE_MB` | `25` | Maximum upload size per PDF in MB |
| `CHUNK_SIZE` | `1200` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks in characters |
| `SEARCH_TOP_K` | `5` | Default maximum results returned per search |

### Frontend (`frontend/.env.local`)

Copy `frontend/.env.local.example` to `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Database Setup & One-Time Reset

Ensure the target PostgreSQL database exists (for example, `createdb pdf_search`). When the FastAPI backend starts, it automatically creates:

- `documents` (`id`, `filename`, `file_hash` UNIQUE SHA-256, `file_size`, `page_count`, `created_at`)
- `chunks` (`id`, `document_id` FK with `ON DELETE CASCADE`, `page_number`, `chunk_index`, `content`, generated `search_vector TSVECTOR`)
- `idx_chunks_search_vector` (`GIN` index on `search_vector`)
- `idx_chunks_document_id` (B-tree index on `document_id`)

### Upgrading from the previous vector/pgvector version

If your database still contains tables from an older vector-based version, run the one-time reset script from `backend/` to drop and recreate the clean FTS schema:

```bash
cd backend
python reset_db.py
```

Pass `--yes` to skip the interactive confirmation prompt:

```bash
python reset_db.py --yes
```

> **Note:** `reset_db.py` drops existing `chunk_embeddings`, `chunks`, and `documents` tables and recreates them cleanly.

---

## Running the App

### Quick Start (Windows PowerShell — one command)

```powershell
.\start.ps1
```

This starts PostgreSQL (`5433`), Ollama (`11434`, if installed), FastAPI (`8000`), and Next.js (`3000`), then opens http://127.0.0.1:3000.

### Manual Start

#### 1. Start the FastAPI backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Verify health at `http://localhost:8000/health` → `{"status":"ok","mode":"keyword"}`.

### 2. Start the Next.js frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

### 3. Run automated tests

With `DATABASE_URL` pointing at a test PostgreSQL database:

```bash
pytest tests/test_api.py -v
```

---

## API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns `{"status": "ok", "mode": "keyword"}` |
| `GET` | `/documents` | Lists uploaded PDFs newest first (`id`, `filename`, `page_count`, `file_size`, `chunk_count`, `created_at`) |
| `DELETE` | `/documents/{document_id}` | Deletes a PDF and cascades its chunks |
| `POST` | `/upload` | Validates `.pdf` + `%PDF-` magic bytes + 25 MB cap + SHA-256 deduplication (`409`) + page-by-page PyMuPDF extraction (`422` if scanned/no text) + ~1,200-char overlapping chunks |
| `POST` | `/search` | Accepts `{"query": "...", "document_id": null, "limit": 5}` and returns top ranked passages with `[[HL]]...[[/HL]]` highlight markers |

---

## Optional: Enable Simple Ollama Q&A (FTS + Ollama)

The simplest AI upgrade keeps your exact PostgreSQL FTS database (no `pgvector`, no embeddings, no re-uploading PDFs) and sends the top matching excerpts to a small local Ollama model to write a cited answer.

1. Install Ollama (Windows: `winget install Ollama.Ollama`, or from https://ollama.com/download).
2. Pull a small model (`llama3.2:3b` ≈ 2 GB for better grounded answers, or `llama3.2:1b` ≈ 1.3 GB if you want faster CPU responses):
   ```powershell
   ollama pull llama3.2:3b
   ```
3. Set in `backend/.env`:
   ```env
   SEARCH_MODE=ai
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.2:3b
   ENABLE_VECTOR_SEARCH=false
   ```
4. Restart FastAPI. The UI shows an **Answer** card above the highlighted PDF excerpts plus an **AI answer (Ollama)** toggle to switch back to instant keyword-only mode per query. If Ollama is stopped or the model isn't pulled yet, searches still return highlighted PDF excerpts with a clear status notice.

---

## Roadmap

- **Vector / hybrid semantic search (`ENABLE_VECTOR_SEARCH=true`):** Plug in `pgvector` embeddings using the preserved hooks in `backend/ai_service.py` and `init_ai_schema()` in `backend/db.py` so synonyms (*vacation* ↔ *annual leave*) also match.
- **Single-file search & PDF page viewer:** Filter searches via `document_id` (already supported by `/search`) and open the matched PDF directly to `page_number`.
- **Additional formats & OCR:** Plug DOCX, plain text, and OCR parsers for scanned PDFs into `backend/pdf_utils.py`.
- **Auth & multi-user workspaces:** Per-user document isolation and access control.
