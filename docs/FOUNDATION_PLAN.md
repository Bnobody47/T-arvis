# T-arvis foundation plan

Goal: turn a single-PC app into a multi-user service that starts with one command, survives restarts,
and scales by adding processes. Answer-quality bugs are **out of scope** here and come next; the
language and answer rules are moved, not rewritten, so their behaviour stays the same.

## Target design

```text
Browser -> Caddy (one address, HTTPS) -> /api/*  -> API (N processes, stateless)
                                      -> /*      -> Next.js
API ----> PostgreSQL + pgvector : text, vectors, users, sessions, chats, job queue
      \-> Ollama                : questions and answers, with a concurrency limit
Worker (N copies) -> takes jobs from PostgreSQL -> reads file -> extracts -> embeds
Migrate (once per start) -> Alembic          Backup (daily) -> database + original files
```

## Decisions

| Topic | Choice | Why |
|---|---|---|
| Vectors | pgvector with an HNSW index | Replaces a per-process memory cache that went stale with 2+ processes |
| Job queue | PostgreSQL, `FOR UPDATE SKIP LOCKED`, leases, retries | Survives restarts; no Redis to run |
| Upload | Save, queue, answer `202` at once | Upload used to freeze every user for up to 43 s |
| Schema | Alembic; the first migration accepts old databases | Existing data can be upgraded |
| Login | HttpOnly cookie for browsers, bearer token for scripts | Page scripts cannot read the session |
| First admin | Created from the command line or `.env` | Before, the first visitor to register became admin |
| Chats | Private to their owner | Before, anyone in a workspace could read or delete them |
| Documents | Shared in a workspace; owner or admin may delete | Same reason |
| API | `/api/v1`, split by topic | Room to change later without breaking clients |
| Answer load | Limited running and waiting answers, and a per-user cap | One busy user cannot block everyone |
| Not used | Kubernetes, Redis, microservices, separate vector database | No current need |

## Phases and exit checks

1. **Structure**: `backend/tarvis/` package split by responsibility. *Existing tests pass.*
2. **Data**: migrations, connection pool, pgvector. *A database made by the old code upgrades with its data.*
3. **Worker**: durable queue, retries, crash recovery. *Killing a worker mid-job loses nothing.*
4. **Multi-user**: login, ownership, limits, input checks. *Isolation tests pass; earlier HTTP 500s are gone.*
5. **Interface**: components, login, live document status, user management. *Build, lint and browser run pass.*
6. **Operations**: Docker, HTTPS proxy, health checks, logs, backup and restore, GitHub checks. *Clean start
   works; a restore is tested.*
7. **Proof**: load test with 2 API processes and 2 workers, compared with the old numbers.

## Results (29 December 2026)

Measured on one Windows computer with Docker, 2 API processes and 2 workers. A stand-in replaced Ollama
(0.3 s per embedding batch, instant answers), so these numbers describe T-arvis itself, not the model.

| Check | Before | Now |
|---|---|---|
| Uploading 150 pages: time until the upload answers | 42.8 s | under 0.3 s |
| Slowest other request during that time | 42.7 s | under 1 s (95% under 50 ms) |
| The same 150 pages fully searchable | 42.8 s | 35 s |
| 20 people using exact search at once | not measured | about 120 per second, no failures |
| 20 people asking smart questions at once | not measured | about 40 per second, no failures |

- A worker killed in the middle of a job: the other worker finished it, with every passage indexed once.
- Database restarted under traffic: no failed requests; the slowest waited 1 s.
- Backup restored into an empty installation, and into a running one: documents, chats and accounts came back.

**Not tested:** answer quality and speed with the real models, a public server with a real HTTPS
certificate, and the GitHub checks (they run after the first push).
