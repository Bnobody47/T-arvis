# Running T-arvis

Commands are run in the main folder. Settings are in `.env`; apply a change with `docker compose up -d`.

## Check that it works

```bash
docker compose ps                    # everything should be "healthy" ("migrate" exits when done)
docker compose logs -f api worker    # one JSON object per line
```

An error message in the app ends with a reference number. Find it with `docker compose logs api | grep NUMBER`.

## Ollama

T-arvis expects Ollama on the same computer. To run it elsewhere, set `OLLAMA_BASE_URL`.
On Linux, Ollama must listen on more than localhost (`OLLAMA_HOST=0.0.0.0`), protected by a firewall.

To run it in Docker, set `OLLAMA_BASE_URL=http://ollama:11434` and:

```bash
docker compose --profile ollama up -d
docker compose exec ollama ollama pull gemma4:e2b
docker compose exec ollama ollama pull bge-m3
```

Without Ollama, uploads and exact word search still work. Files show "Exact words only"; when Ollama is
back, choose **Update** in Documents.

## Let others use it

- **Your office network:** set `BIND_ADDRESS=0.0.0.0`. Passwords then cross the network unencrypted, so
  prefer HTTPS.
- **A server with a domain name:** set `SITE_ADDRESS=tarvis.example.com`, open ports 80 and 443, and start
  with `docker compose -f compose.yaml -f compose.https.yaml up -d --build`. Certificates are automatic.

## More capacity

| Slow part | Change |
|---|---|
| Files wait long before they are ready | `WORKER_REPLICAS` |
| Many people browsing and searching | `API_WORKERS` |
| Answers | A GPU for Ollama first. Then raise `LLM_MAX_CONCURRENT` together with Ollama's `OLLAMA_NUM_PARALLEL` |

Each API process uses up to 10 database connections and each worker up to 3, out of 100.
The database and uploaded files live on one server. To spread over several servers, use a managed
PostgreSQL with pgvector, and replace `backend/tarvis/ingestion/storage.py` with object storage.

## Backups

A backup runs at start and then daily, into `BACKUP_DIR` (default `./backups`), and is kept for 14 days.
**Copy that folder to another computer**; a backup on the same disk does not survive a broken disk. It
contains all documents, unencrypted.

```bash
docker compose run --rm backup once                        # back up now
docker compose stop proxy api worker backup                # restore: stop, restore, start
docker compose --profile tools run --rm restore 20270101-030000
docker compose up -d
```

## Upgrade

```bash
docker compose run --rm backup once
git pull
docker compose up -d --build --wait
```

The database is updated before the new version starts. There is no automatic way back: to return to an
older version, restore the backup.

### From the first version (before Docker)

1. With the old database running: `pg_dump -Fc -d OLD_DATABASE_URL -f old.dump`
2. Start the new version once, then `docker compose stop proxy api worker backup`
3. `docker compose cp old.dump db:/tmp/old.dump`
4. `docker compose exec db sh -c "dropdb -U tarvis tarvis && createdb -U tarvis tarvis && pg_restore -U tarvis --no-owner -d tarvis /tmp/old.dump"`
5. `docker compose cp backend/storage/originals/. api:/data/originals/` (from the old folder)
6. `docker compose up -d`

Documents, vectors, chats and accounts are kept. If the old version had no accounts, the first admin
receives the existing chats and documents.

## Maintenance commands

```bash
docker compose exec api python -m tarvis.cli create-admin NAME   # also the way back in if locked out
docker compose exec api python -m tarvis.cli reindex             # after changing EMBEDDING_MODEL
docker compose exec api python -m tarvis.cli reread              # after an upgrade that improves reading
```

## Changing the code

- **Database:** `cd backend && alembic revision -m "what changes"`, then fill in `upgrade()`.
  Never edit a migration that has already been used.
- **Python packages:** edit `backend/requirements.txt`, then in `backend` run
  `uv pip compile requirements.txt --generate-hashes --python-version 3.13 --universal -o requirements.lock`
