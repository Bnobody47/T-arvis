# T-arvis — Keyword-Only PDF Search

A fast, deterministic **keyword-only PDF search app** built with **Next.js**, **Python + FastAPI**, **PyMuPDF (`fitz`)**, and **PostgreSQL Full-Text Search (FTS)**.

- **No AI runtime required:** Runs with zero LLM calls, zero embedding models, and zero vector database extensions (`pgvector` is not required).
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

### 1. Start the FastAPI backend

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

## Roadmap

- **Dormant AI mode (`SEARCH_MODE=ai`):** Re-enable vector/hybrid semantic search and grounded answer generation using the preserved hooks in `backend/ai_service.py` and `init_ai_schema()` in `backend/db.py`.
- **Single-file search & PDF page viewer:** Filter searches via `document_id` (already supported by `/search`) and open the matched PDF directly to `page_number`.
- **Additional formats & OCR:** Plug DOCX, plain text, and OCR parsers for scanned PDFs into `backend/pdf_utils.py`.
- **Auth & multi-user workspaces:** Per-user document isolation and access control.
