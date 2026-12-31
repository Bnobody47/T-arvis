# T-arvis

Ask questions about your own PDF and Word files in English or Amharic. Everything runs on your own
computers: documents, search and the AI model (Ollama). No outside AI service is used.

## Start

You need [Docker](https://docs.docker.com/get-docker/) and [Ollama](https://ollama.com) with two models:

```bash
ollama pull gemma4:e2b
ollama pull bge-m3
```

Then:

```powershell
.\start.ps1      # Windows
```
```bash
./start.sh       # Linux, macOS
```

Open http://localhost:8088. The first run creates `.env`, which holds your sign-in name and password
(`ADMIN_USERNAME`, `ADMIN_PASSWORD`). Add other people under **People**.

People in the same *workspace* share documents. Chats are private to each person. Only the person who
added a document, or an admin, can delete it.

## Files you can add

PDF (also scanned), Word `.docx` and old Word `.doc`, up to 25 MB each. You can add several at once, in any
mix. Every chat searches all documents of the workspace, or only the one you select. Password-protected
files are refused. Page numbers of `.doc` files are estimates, because that format does not store them.

## How it fits together

```text
Browser -> Caddy -> /api -> API (FastAPI, several processes) -> PostgreSQL + pgvector
                 -> /    -> interface (Next.js)              \-> Ollama
                            Worker (one or more copies)      -> reads and indexes uploaded files
                            Backup (daily)                   -> database and original files
```

| Folder | Content |
|---|---|
| `backend/tarvis/api` | HTTP routes, login, permissions |
| `backend/tarvis/db` | All SQL, one module per group of tables |
| `backend/tarvis/ingestion` | Reading PDF and Word files, OCR, file storage, job steps |
| `backend/tarvis/retrieval` | Finding and ranking passages |
| `backend/tarvis/ai`, `nlp` | Prompts, answer checks, language rules |
| `backend/tarvis/worker.py`, `cli.py` | Background worker, maintenance commands |
| `backend/migrations` | Database schema history |
| `frontend/src` | `components`, `hooks` (state) and `lib/api.js` (all server calls) |
| `deploy`, `compose*.yaml` | Proxy, backup and restore, container setup |

Running, scaling, backups, HTTPS and upgrades: [docs/OPERATIONS.md](docs/OPERATIONS.md).
Design decisions: [docs/FOUNDATION_PLAN.md](docs/FOUNDATION_PLAN.md).

## How an answer is made

```text
User Question
  → Language Detection (am / en / mixed) & Question Analysis (intent, clauses, numbers, roles)
  → Conversation Dependency Detection (independent questions receive ZERO prior history)
  → Safe Amharic & English Normalization (preserves opposing roles & negation)
  → Domain-General Query Expansion (bilingual concept terms)
  → Hybrid Retrieval (PostgreSQL FTS + normalized Amharic + exact clause/article + bge-m3 vectors, RRF)
  → Evidence-Based Reranking, Deduplication & Neighbor Expansion
  → Token-Budgeted Context Construction (original text + article/clause/table metadata)
  → Local Gemma 4 E2B Generation (native /api/chat, structured JSON schema)
  → Strict Validation (language, echo, reasoning, citations, numbers, names, negation, opposing roles) + 1 retry
  → Final Answer with File · Page · Article/Clause Citations
```

### Key Safeguards
- **No hardcoded answers:** Normal document questions are always composed by `gemma4:e2b` (`answer_source == "ollama"`).
- **Document & workspace isolation:** Selected documents and workspaces are strictly enforced across retrieval, reranking, neighbor expansion, downloads, and conversations.
- **Original vs normalized text:** Original wording, opposing roles (`አከራይ` vs `ተከራይ`), negations, and blank table cells are preserved verbatim in `original_text`; orthographic normalization (`ሥ`/`ስ`, `ፀ`/`ጸ`, `ኃ`/`ሀ`, `ስዓት`/`ሰዓት`) lives only in `normalized_text` for retrieval.
- **Embedding compatibility:** Stored vectors carry `(model_name, dim)` and are never mixed across models.
- **Conversation privacy:** `messages.sources` stores metadata references only (never full document text); deleted documents return `deleted: true`.

## Develop

Needs Python 3.13 and Node.js 24.

```bash
docker compose -f compose.dev.yaml up -d            # database on port 5439
cd backend
pip install -r requirements-dev.txt
python -m tarvis.cli migrate
uvicorn tarvis.main:app --reload                    # API on 8000, docs at /api/docs
python -m tarvis.worker                             # second terminal
cd ../frontend && npm ci && npm run dev             # third terminal, http://localhost:3000
```

Run this way, login is off (`AUTH_ENABLED=false`) and search is exact words only. Settings go in
`backend/.env`; see [backend/.env.example](backend/.env.example).

```bash
pytest                                              # needs the development database
ruff check .
cd frontend && npm run lint && npm run build
python tests/stack/smoke.py                         # against a stack started with start.ps1 / start.sh
python tests/stack/load.py                          # speed with many people; only on a test stack
```

Answer quality is measured separately, with real models:

```bash
python tests/rag_evaluation/run_evaluation.py --mode retrieval
python tests/rag_evaluation/run_evaluation.py --mode full --doc-name Machinery_Rental_Agreement_Clean.pdf
```
