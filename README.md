# T-arvis — Bilingual Document Knowledge Base

A fast, local-first **PDF & Word knowledge base** built with **Next.js**, **Python + FastAPI**, **PyMuPDF**, and **PostgreSQL Full-Text Search (FTS)** — with optional local **Ollama** grounded chat and extension-free hybrid search (no `pgvector` required).

- **Multi-format ingestion:** Supports **PDF (`.pdf`)** with table extraction, repeated header/footer stripping, and heading-aware continuation chunking, plus **Word (`.docx` paragraphs & tables in order with page breaks; legacy `.doc` via Microsoft Word or LibreOffice if installed)**. SHA-256 deduplication prevents duplicate uploads.
- **Bilingual English + Amharic (አማርኛ):** Handles Ethiopic punctuation (`።`, `፧`, `፣`, `፤`, `፡`), maintains both `'english'` and `'simple'` GIN-indexed FTS columns with Ethiopic morphology matching (e.g., `ፈቃድ` ↔ `ፈቃዱ`, `ቤት` ↔ `ቤቶች`), answers bilingual contact queries (`ስም`, `ስልክ`, `ኢሜይል`) deterministically, and pairs naturally with multilingual Ollama models (`bge-m3` + `gemma2:2b`).
- **Two modes (switch via `SEARCH_MODE`):**
  - `keyword` (code default): Pure deterministic PostgreSQL FTS with zero AI / Ollama calls.
  - `ai`: Combines PostgreSQL FTS keywords with local semantic vectors (`BYTEA` L2-normalized `float32` + in-memory NumPy cache + RRF fusion), zero-latency follow-up query rewriting, streaming chat answers with clickable `[filename, Page N]` citations, and persistent saved conversations.
- **Clean dark UI:** Multi-file upload queue, `Documents | Chats` sidebar tabs, collapsible sidebar, document filter chip, safe React Markdown renderer (no `dangerouslySetInnerHTML`), auto-growing composer (`Ctrl+K`), and answer retry/regenerate.

---

## Requirements

### 1. Required System Software

- **Python 3.10+** (verified on 3.12)
- **Node.js 18+** (with `npm`; verified on Node 22)
- **PostgreSQL 13+** (standard install — `pgvector` is **not** required)

### 2. Backend Python Packages

Install from [`backend/requirements.txt`](backend/requirements.txt):

```bash
cd backend
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

To also run the automated test suite, install [`backend/requirements-dev.txt`](backend/requirements-dev.txt):

```bash
pip install -r requirements-dev.txt
```

Key Python packages installed: `fastapi`, `uvicorn[standard]`, `pymupdf`, `psycopg[binary]`, `python-dotenv`, `python-multipart`, `pydantic`, `numpy`, and `httpx` (plus `pytest` in `requirements-dev.txt`).

### 3. Frontend Node Packages

Install from [`frontend/package.json`](frontend/package.json) (locked in `frontend/package-lock.json`):

```bash
cd frontend
npm install   # or `npm ci` for reproducible lockfile installs
```

Key frontend packages: `next` (`^15.2.0`), `react` (`^19.0.0`), `react-dom` (`^19.0.0`).

### 4. Optional: Ollama (for AI Answers & Hybrid Search)

Not needed if you stay on `SEARCH_MODE=keyword`. For `SEARCH_MODE=ai`:

1. Install Ollama (Windows: `winget install Ollama.Ollama`, or https://ollama.com/download).
2. Pull one model pair:
   - **Recommended bilingual (English + Amharic, ~2.8 GB disk):**
     ```bash
     ollama pull gemma2:2b
     ollama pull bge-m3
     ```
   - **Lighter English-only (~1.6–2.3 GB disk):**
     ```bash
     ollama pull llama3.2:1b   # or llama3.2:3b for higher quality
     ollama pull nomic-embed-text
     ```

### 5. Optional: Legacy `.doc` File Support

Modern **`.docx`** and **`.pdf`** files work out of the box with zero extra software. Legacy binary **`.doc`** files require either:

- **Windows:** Microsoft Word installed + `pip install pywin32`, **or**
- **Cross-platform:** LibreOffice (`soffice` available on `PATH`).

---

## Project Structure

```text
T-arvis/
├── backend/
│   ├── config.py                # Env settings, SEARCH_MODE, upload/chunk/search/AI defaults
│   ├── db.py                    # FTS schema, BYTEA vector cache, RRF fusion, conversation CRUD
│   ├── pdf_utils.py             # PDF extraction (with tables), header/footer stripping, chunking
│   ├── doc_utils.py             # Unified PDF / DOCX / DOC validation & extraction
│   ├── fact_extractor.py        # Instant bilingual contact/identity extraction
│   ├── ai_service.py            # Ollama streaming chat, embeddings, follow-up rewriting
│   ├── main.py                  # FastAPI routes
│   ├── reset_db.py              # CLI to drop and recreate all tables cleanly
│   ├── backfill_embeddings.py   # CLI to generate embeddings for existing chunks
│   ├── requirements.txt         # Runtime Python dependencies
│   ├── requirements-dev.txt     # Test dependencies (includes requirements.txt + pytest)
│   └── .env.example             # Backend environment template
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.js        # Root layout & Ethiopic-ready font stack
│   │   │   ├── globals.css      # Dark theme & responsive workspace styling
│   │   │   └── page.js          # Multi-file upload, saved chats, streaming Q&A UI
│   │   └── components/
│   │       └── MarkdownMessage.js # XSS-safe Markdown & clickable citation pill renderer
│   ├── package.json
│   ├── package-lock.json
│   ├── next.config.mjs
│   └── .env.local.example       # Frontend environment template
├── tests/
│   └── test_api.py              # End-to-end pytest suite
└── start.ps1                    # One-command Windows launcher (runs API & UI in same terminal)
```

---

## Environment Variables

### Backend (`backend/.env`)

Copy `backend/.env.example` to `backend/.env`:

```env
# Use "keyword" (no AI / Ollama) or "ai" (Ollama + local hybrid search)
SEARCH_MODE=keyword
DATABASE_URL=postgresql://postgres:your_password@localhost:5432/pdf_search
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

Common optional settings (code defaults shown):

| Variable | Default | Description |
| --- | --- | --- |
| `SEARCH_MODE` | `keyword` | `keyword` (FTS only) or `ai` (Ollama + hybrid search) |
| `MAX_FILE_SIZE_MB` | `25` | Maximum upload size per file in MB |
| `CHUNK_SIZE` | `1200` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks in characters |
| `SEARCH_TOP_K` | `5` | Default maximum results returned per search |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Chat model (use `gemma2:2b` for English + Amharic) |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Request timeout for Ollama calls |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keep loaded model warm in memory |
| `OLLAMA_NUM_CTX` | `1536` | Context window size |
| `OLLAMA_NUM_PREDICT` | `220` | Max tokens per generated answer |
| `AI_MAX_CONTEXT_PASSAGES` | `2` | Max retrieved passages included in prompt |
| `ENABLE_HYBRID_SEARCH` | `true` | Combines FTS + local embeddings in `ai` mode |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model (use `bge-m3` for English + Amharic) |
| `EMBEDDING_DIM` | `768` | Vector dimension (`1024` for `bge-m3`, `768` for `nomic-embed-text`) |
| `EMBEDDING_BATCH_SIZE` | `16` | Batch size when generating embeddings |
| `HYBRID_MIN_SEMANTIC_SCORE` | `0.36` | Minimum cosine similarity for semantic hits |
| `ENABLE_VECTOR_SEARCH` | `false` | Optional `pgvector` opt-in (keep `false` unless installed) |

For **bilingual English + Amharic** AI mode, set in `backend/.env`:

```env
SEARCH_MODE=ai
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=gemma2:2b
ENABLE_HYBRID_SEARCH=true
EMBEDDING_MODEL=bge-m3
EMBEDDING_DIM=1024
HYBRID_MIN_SEMANTIC_SCORE=0.36
ENABLE_VECTOR_SEARCH=false
```

### Frontend (`frontend/.env.local`)

Copy `frontend/.env.local.example` to `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Database Setup & Maintenance

Ensure your PostgreSQL database exists (e.g., `createdb pdf_search`). On startup, FastAPI automatically creates/migrates:

- `documents` (`id`, `filename`, `file_type`, `file_hash` UNIQUE SHA-256, `file_size`, `page_count`, `created_at`)
- `chunks` (`id`, `document_id` FK `ON DELETE CASCADE`, `page_number`, `chunk_index`, `content`, generated `search_vector` + `search_vector_simple`)
- `chunk_embeddings_local` (`chunk_id`, `model_name`, `dim`, `vector` `BYTEA`, `created_at`)
- `conversations` (`id`, `title`, `created_at`, `updated_at`)
- `messages` (`id`, `conversation_id` FK `ON DELETE CASCADE`, `role`, `content`, `sources` `JSONB`, `ai_error`, `created_at`)
- GIN indexes (`idx_chunks_search_vector`, `idx_chunks_search_vector_simple`) and B-tree indexes for documents, vectors, and messages.

### Reset database (drops all tables & data)

```bash
cd backend
python reset_db.py         # interactive confirmation
python reset_db.py --yes   # skip prompt
```

### Backfill embeddings after switching embedding models

```bash
cd backend
python backfill_embeddings.py
```

---

## Running the App

### Quick Start (Windows PowerShell — one command)

```powershell
.\start.ps1
```

Starts PostgreSQL (`5433`, hidden) and Ollama (`11434`, hidden if installed), runs FastAPI (`8000`) and Next.js (`3000`) directly in the current terminal (no extra popup windows), and opens http://127.0.0.1:3000 once the UI is ready. Press `Ctrl+C` to stop FastAPI and Next.js. Pass `-NoBrowser` to skip opening the browser.

### Manual Start

Terminal 1 (backend):

```bash
cd backend
python -m uvicorn main:app --reload --port 8000
```

Terminal 2 (frontend):

```bash
cd frontend
npm run dev
```

Open http://localhost:3000. Check backend health at http://localhost:8000/health.

### Run Automated Tests

Point `DATABASE_URL` at a dedicated test PostgreSQL database, then run:

```bash
pytest tests/test_api.py -v
```

---

## API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns server status and active `SEARCH_MODE` |
| `GET` | `/ai/status` | Checks Ollama reachability and installed chat/embedding models |
| `GET` | `/embeddings/status` | Reports embedded vs total chunks for the active embedding model |
| `POST` | `/embeddings/backfill` | Generates missing embeddings for stored chunks |
| `GET` | `/documents` | Lists uploaded documents newest first |
| `DELETE` | `/documents/{document_id}` | Deletes a document and cascades its chunks & vectors |
| `GET` | `/conversations` | Lists saved chat conversations |
| `POST` | `/conversations` | Creates a new conversation |
| `GET` | `/conversations/{conversation_id}` | Fetches a conversation and its persisted messages |
| `DELETE` | `/conversations/{conversation_id}` | Deletes a conversation and its messages |
| `POST` | `/upload` | Validates `.pdf`/`.docx`/`.doc`, checks 25 MB cap & SHA-256 duplicate (`409`), extracts & chunks (`422` if empty text), embeds in `ai` mode |
| `POST` | `/search` | Returns ranked passages (FTS or hybrid) and optional non-streaming AI answer |
| `POST` | `/chat/stream` | Streams NDJSON events (`meta`, `token`, `done`) and persists messages to a conversation |

---

## Roadmap

- **Batch 2 (Scale & Reliability):** Background non-blocking indexing on upload, incremental vector cache updates, document categories/tags, and automated bilingual retrieval eval suite.
- **Batch 3 (Assistant Actions):** Extensible action/tool registry so the assistant can execute approved workflows on top of the knowledge base.
- **OCR & Auth:** OCR for scanned PDFs / legacy non-Unicode Amharic PDFs, plus multi-user auth & workspace isolation.
