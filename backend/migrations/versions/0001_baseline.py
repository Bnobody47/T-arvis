"""Baseline: the schema of the first T-arvis release.

Every statement is idempotent, so this runs safely on an empty database and on one that the
first release created at startup.
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        id SERIAL PRIMARY KEY,
        filename TEXT NOT NULL,
        file_type TEXT NOT NULL DEFAULT 'pdf',
        file_hash TEXT NOT NULL UNIQUE,
        file_size INTEGER NOT NULL,
        page_count INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS file_type TEXT NOT NULL DEFAULT 'pdf';
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS workspace TEXT NOT NULL DEFAULT 'default';
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS owner_user_id INTEGER NULL;
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS original_path TEXT NULL;
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS extraction_version TEXT NULL;
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS index_status TEXT NOT NULL DEFAULT 'ready';
    """,
    """
    ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS extraction_warnings JSONB NULL;
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id SERIAL PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page_number INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        content TEXT NOT NULL,
        search_vector TSVECTOR GENERATED ALWAYS AS (
            to_tsvector('english', content)
        ) STORED,
        search_vector_simple TSVECTOR GENERATED ALWAYS AS (
            to_tsvector(
                'simple',
                replace(
                    replace(
                        replace(
                            replace(
                                replace(
                                    replace(
                                        replace(
                                            replace(content, '።', ' '),
                                            '፣', ' '
                                        ),
                                        '፤', ' '
                                    ),
                                    '፥', ' '
                                ),
                                '፦', ' '
                            ),
                            '፧', ' '
                        ),
                        '፨', ' '
                    ),
                    '፡', ' '
                )
            )
        ) STORED
    );
    """,
    """
    ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS search_vector_simple TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            replace(
                replace(
                    replace(
                        replace(
                            replace(
                                replace(
                                    replace(
                                        replace(content, '።', ' '),
                                        '፣', ' '
                                    ),
                                    '፤', ' '
                                ),
                                '፥', ' '
                            ),
                            '፦', ' '
                        ),
                        '፧', ' '
                    ),
                    '፨', ' '
                ),
                '፡', ' '
            )
        )
    ) STORED;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
    ON chunks USING GIN (search_vector);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_simple
    ON chunks USING GIN (search_vector_simple);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON chunks (document_id);
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_title TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS article_number TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS clause_number TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS language TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_type TEXT NOT NULL DEFAULT 'prose';
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS original_text TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS normalized_text TEXT NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS previous_chunk_id INTEGER NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS next_chunk_id INTEGER NULL;
    """,
    """
    ALTER TABLE chunks ADD COLUMN IF NOT EXISTS extraction_version TEXT NULL;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_doc_clause
    ON chunks (document_id, clause_number);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_doc_article
    ON chunks (document_id, article_number);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_norm_fts
    ON chunks USING GIN (to_tsvector('simple', COALESCE(normalized_text, '')));
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_doc_page_idx
    ON chunks (document_id, page_number, chunk_index);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_documents_created_at
    ON documents (created_at DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS chunk_embeddings_local (
        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
        model_name TEXT NOT NULL,
        dim INTEGER NOT NULL,
        vector BYTEA NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_local_model
    ON chunk_embeddings_local (model_name);
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id SERIAL PRIMARY KEY,
        title TEXT NOT NULL,
        document_id INTEGER NULL REFERENCES documents(id) ON DELETE SET NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id SERIAL PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        mode TEXT NULL,
        sources JSONB NULL,
        ai_error TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
    ON messages (conversation_id, id);
    """,
    """
    ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS workspace TEXT NOT NULL DEFAULT 'default';
    """,
    """
    ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS owner_user_id INTEGER NULL;
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('admin', 'member')),
        workspace TEXT NOT NULL DEFAULT 'default',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        expires_at TIMESTAMPTZ NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS indexing_jobs (
        id SERIAL PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        workspace TEXT NOT NULL DEFAULT 'default',
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'running', 'completed', 'partial', 'failed')),
        total_chunks INTEGER NOT NULL DEFAULT 0,
        embedded_chunks INTEGER NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        error_message TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_indexing_jobs_doc
    ON indexing_jobs (document_id, id DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_documents_workspace
    ON documents (workspace, created_at DESC);
    """,
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    raise NotImplementedError("Restore a backup instead of downgrading below the baseline.")
