"""One connection pool per process."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import threading
from typing import Any, Optional

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from tarvis.core import config

_lock = threading.Lock()
_pool: Optional[ConnectionPool] = None
_pool_url: Optional[str] = None


def _get_pool() -> ConnectionPool:
    global _pool, _pool_url
    with _lock:
        if _pool is None or _pool_url != config.DATABASE_URL:
            if _pool is not None:
                _pool.close()
            _pool = ConnectionPool(
                config.DATABASE_URL,
                min_size=min(config.DB_POOL_MIN_SIZE, config.DB_POOL_MAX_SIZE),
                max_size=config.DB_POOL_MAX_SIZE,
                timeout=10,
                # Give up on a failed attempt quickly. The next request then starts a new one at once,
                # so the app is back as soon as the database is.
                reconnect_timeout=3,
                max_lifetime=1800,
                check=ConnectionPool.check_connection,
                kwargs={
                    "row_factory": dict_row,
                    "connect_timeout": 5,
                    "options": f"-c statement_timeout={config.DB_STATEMENT_TIMEOUT_MS}",
                },
                open=True,
            )
            _pool_url = config.DATABASE_URL
        return _pool


@contextmanager
def get_connection() -> Iterator[psycopg.Connection[dict[str, Any]]]:
    """Borrow a connection. Commits on success and rolls back on error."""
    with _get_pool().connection() as conn:
        yield conn


def close_pool() -> None:
    global _pool, _pool_url
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool, _pool_url = None, None
