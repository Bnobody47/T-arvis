"""Schema lifecycle. Alembic migrations are the only place tables are created or changed."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from tarvis.core import config
from tarvis.db.pool import close_pool, get_connection


def _alembic_config() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(config.BACKEND_DIR / "migrations"))
    return cfg


def migrate() -> None:
    """Bring the database to the newest schema. Safe to run repeatedly and concurrently."""
    command.upgrade(_alembic_config(), "head")


def current_revision() -> str | None:
    with get_connection() as conn:
        if conn.execute("SELECT to_regclass('public.alembic_version') AS t;").fetchone()["t"] is None:
            return None
        row = conn.execute("SELECT version_num FROM alembic_version;").fetchone()
        return row["version_num"] if row else None


def expected_revision() -> str:
    return str(ScriptDirectory.from_config(_alembic_config()).get_current_head())


def database_name() -> str:
    return urlparse(config.DATABASE_URL or "").path.lstrip("/").strip()


def reset_database(*, force: bool = False) -> None:
    """Drop every table and migrate again. Refuses on databases not named as test databases."""
    name = database_name()
    if not (force or os.getenv("ALLOW_DB_RESET", "").strip() == "1" or "test" in name.lower()):
        raise RuntimeError(
            f"Refusing to reset non-test database {name!r}. Use a database name containing 'test', "
            "set ALLOW_DB_RESET=1, or pass force=True explicitly."
        )
    with get_connection() as conn:
        tables = conn.execute(
            "SELECT quote_ident(tablename) AS t FROM pg_tables WHERE schemaname = 'public';"
        ).fetchall()
        if tables:
            conn.execute(f"DROP TABLE {', '.join(r['t'] for r in tables)} CASCADE;")
    close_pool()
    migrate()
