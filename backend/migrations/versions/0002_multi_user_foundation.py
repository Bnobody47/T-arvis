"""Multi-user foundation: shared pgvector index, durable job queue, ownership, login limits."""

import struct

from alembic import op
from sqlalchemy import text

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

# Indexed vector sizes: bge-m3 (1024) and nomic-embed-text (768). Other sizes work without an index.
INDEXED_DIMS = (1024, 768)

STATEMENTS = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    """
    CREATE TABLE chunk_vectors (
        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        workspace TEXT NOT NULL,
        model_name TEXT NOT NULL,
        dim INTEGER NOT NULL,
        embedding vector NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CHECK (vector_dims(embedding) = dim)
    );
    """,
    "CREATE INDEX idx_chunk_vectors_document ON chunk_vectors (document_id);",
    "CREATE INDEX idx_chunk_vectors_scope ON chunk_vectors (workspace, model_name, dim);",
    *(
        f"""
        CREATE INDEX idx_chunk_vectors_hnsw_{dim} ON chunk_vectors
        USING hnsw ((embedding::vector({dim})) vector_cosine_ops) WHERE dim = {dim};
        """
        for dim in INDEXED_DIMS
    ),
    # Documents: the same file may exist in two workspaces, and status is visible to users.
    "ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_file_hash_key;",
    "ALTER TABLE documents ADD CONSTRAINT documents_workspace_hash_key UNIQUE (workspace, file_hash);",
    "ALTER TABLE documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0;",
    "ALTER TABLE documents ADD COLUMN error_message TEXT NULL;",
    """
    UPDATE documents d SET chunk_count = c.n
    FROM (SELECT document_id, COUNT(*) AS n FROM chunks GROUP BY document_id) c
    WHERE c.document_id = d.id;
    """,
    # Ownership becomes a real relationship.
    "UPDATE documents SET owner_user_id = NULL WHERE owner_user_id NOT IN (SELECT id FROM users);",
    "UPDATE conversations SET owner_user_id = NULL WHERE owner_user_id NOT IN (SELECT id FROM users);",
    """
    ALTER TABLE documents ADD CONSTRAINT documents_owner_fk
    FOREIGN KEY (owner_user_id) REFERENCES users(id) ON DELETE SET NULL;
    """,
    """
    ALTER TABLE conversations ADD CONSTRAINT conversations_owner_fk
    FOREIGN KEY (owner_user_id) REFERENCES users(id) ON DELETE CASCADE;
    """,
    """
    CREATE INDEX idx_conversations_owner
    ON conversations (workspace, owner_user_id, updated_at DESC);
    """,
    # Accounts
    "ALTER TABLE users ADD COLUMN is_active BOOLEAN NOT NULL DEFAULT TRUE;",
    "CREATE INDEX idx_sessions_user ON sessions (user_id);",
    """
    CREATE TABLE login_failures (
        id BIGSERIAL PRIMARY KEY,
        username TEXT NOT NULL,
        client_ip TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    "CREATE INDEX idx_login_failures ON login_failures (client_ip, created_at);",
    # Durable queue
    "ALTER TABLE indexing_jobs ADD COLUMN kind TEXT NOT NULL DEFAULT 'embed' CHECK (kind IN ('ingest', 'embed'));",
    "ALTER TABLE indexing_jobs ADD COLUMN run_after TIMESTAMPTZ NOT NULL DEFAULT NOW();",
    "ALTER TABLE indexing_jobs ADD COLUMN locked_by TEXT NULL;",
    "ALTER TABLE indexing_jobs ADD COLUMN lease_expires_at TIMESTAMPTZ NULL;",
    # Work the old in-memory executor lost: keep the newest unfinished job per document.
    """
    UPDATE indexing_jobs j SET status = 'failed', error_message = 'Replaced by a newer job.'
    WHERE status IN ('pending', 'running') AND EXISTS (
        SELECT 1 FROM indexing_jobs n
        WHERE n.document_id = j.document_id AND n.id > j.id AND n.status IN ('pending', 'running')
    );
    """,
    "UPDATE indexing_jobs SET status = 'pending', attempts = 0 WHERE status = 'running';",
    """
    CREATE UNIQUE INDEX uq_indexing_jobs_one_pending
    ON indexing_jobs (document_id, kind) WHERE status = 'pending';
    """,
    """
    CREATE INDEX idx_indexing_jobs_open
    ON indexing_jobs (run_after, id) WHERE status IN ('pending', 'running');
    """,
)


def _copy_old_vectors() -> None:
    """Move float32 BYTEA vectors into pgvector so nothing has to be embedded again."""
    conn = op.get_bind()
    last_id = 0
    while True:
        rows = conn.execute(
            text(
                "SELECT e.chunk_id, c.document_id, d.workspace, e.model_name, e.dim, e.vector "
                "FROM chunk_embeddings_local e JOIN chunks c ON c.id = e.chunk_id "
                "JOIN documents d ON d.id = c.document_id "
                "WHERE e.chunk_id > :last ORDER BY e.chunk_id LIMIT 500"
            ),
            {"last": last_id},
        ).fetchall()
        if not rows:
            return
        conn.execute(
            text(
                "INSERT INTO chunk_vectors (chunk_id, document_id, workspace, model_name, dim, embedding) "
                "VALUES (:chunk_id, :document_id, :workspace, :model_name, :dim, CAST(:embedding AS vector))"
            ),
            [
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "workspace": r.workspace,
                    "model_name": r.model_name,
                    "dim": r.dim,
                    "embedding": "[" + ",".join(map(repr, struct.unpack(f"<{r.dim}f", bytes(r.vector)))) + "]",
                }
                for r in rows
            ],
        )
        last_id = rows[-1].chunk_id


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)
    _copy_old_vectors()
    op.execute("DROP TABLE chunk_embeddings_local;")


def downgrade() -> None:
    raise NotImplementedError("Restore the backup taken before this upgrade.")
