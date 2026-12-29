"""Accounts, sessions and login limits."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Any, Optional

from psycopg.errors import UniqueViolation

from tarvis.core import config
from tarvis.db.pool import get_connection

_PUBLIC = "id, username, role, workspace, is_active, created_at"


class UserError(ValueError):
    """A problem the person managing accounts can fix."""


def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=bytes.fromhex(salt_hex), n=16384, r=8, p=1
        )
        return hmac.compare_digest(actual, bytes.fromhex(digest_hex))
    except ValueError:
        return False


# Checked when the username is unknown, so both cases take the same time.
_DUMMY_HASH = _hash_password(secrets.token_hex(16))


def _check_password_rules(password: str) -> None:
    if len(password or "") < config.MIN_PASSWORD_LENGTH:
        raise UserError(f"The password must have at least {config.MIN_PASSWORD_LENGTH} characters.")


def count_users() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) AS n FROM users;").fetchone()["n"])


def create_user(
    username: str, password: str, *, role: str = "member", workspace: Optional[str] = None
) -> dict[str, Any]:
    name = (username or "").strip().lower()
    if len(name) < 2:
        raise UserError("The username must have at least 2 characters.")
    _check_password_rules(password)
    try:
        with get_connection() as conn:
            return dict(
                conn.execute(
                    f"""
                    INSERT INTO users (username, password_hash, role, workspace)
                    VALUES (%s, %s, %s, %s) RETURNING {_PUBLIC};
                    """,
                    (
                        name,
                        _hash_password(password),
                        role,
                        (workspace or "").strip() or config.DEFAULT_WORKSPACE,
                    ),
                ).fetchone()
            )
    except UniqueViolation as exc:
        raise UserError(f"The username '{name}' is already taken.") from exc


def adopt_unowned_records(user_id: int, workspace: str) -> None:
    """Give chats and files from before login existed to the first admin."""
    with get_connection() as conn:
        for table in ("documents", "conversations"):
            conn.execute(
                f"UPDATE {table} SET owner_user_id = %s WHERE owner_user_id IS NULL AND workspace = %s;",
                (user_id, workspace),
            )


def list_users() -> list[dict[str, Any]]:
    with get_connection() as conn:
        return [dict(r) for r in conn.execute(f"SELECT {_PUBLIC} FROM users ORDER BY username;")]


def update_user(
    user_id: int,
    *,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
    password: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Change an account. Disabling it or setting a new password signs it out everywhere."""
    if password is not None:
        _check_password_rules(password)
    with get_connection() as conn:
        # Lock the admins so two admins cannot demote each other at the same moment.
        admins = conn.execute(
            "SELECT id FROM users WHERE role = 'admin' AND is_active ORDER BY id FOR UPDATE;"
        ).fetchall()
        loses_admin = role == "member" or is_active is False
        if loses_admin and [a["id"] for a in admins] == [user_id]:
            raise UserError("This is the last active admin.")
        row = conn.execute(
            f"""
            UPDATE users SET role = COALESCE(%s, role), is_active = COALESCE(%s, is_active),
                   password_hash = COALESCE(%s, password_hash)
            WHERE id = %s RETURNING {_PUBLIC};
            """,
            (role, is_active, _hash_password(password) if password is not None else None, user_id),
        ).fetchone()
        if row and (is_active is False or password is not None):
            conn.execute("DELETE FROM sessions WHERE user_id = %s;", (user_id,))
        return dict(row) if row else None


def authenticate_user(username: str, password: str) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT {_PUBLIC}, password_hash FROM users WHERE username = %s;",
            ((username or "").strip().lower(),),
        ).fetchone()
    valid = _verify_password(password or "", row["password_hash"] if row else _DUMMY_HASH)
    if row is None or not valid or not row["is_active"]:
        return None
    return {k: v for k, v in row.items() if k != "password_hash"}


def login_blocked(username: str, client_ip: str) -> bool:
    """Too many recent failures for this name from this address, or from this address overall."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) FILTER (WHERE username = %s) AS for_user, COUNT(*) AS for_ip
            FROM login_failures
            WHERE client_ip = %s AND created_at > NOW() - make_interval(mins => %s);
            """,
            (username.strip().lower(), client_ip, config.LOGIN_WINDOW_MINUTES),
        ).fetchone()
    return row["for_user"] >= config.LOGIN_MAX_FAILURES or row["for_ip"] >= config.LOGIN_MAX_FAILURES * 5


def record_login_failure(username: str, client_ip: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO login_failures (username, client_ip) VALUES (%s, %s);",
            (username.strip().lower(), client_ip),
        )


def clear_login_failures(username: str, client_ip: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM login_failures WHERE username = %s AND client_ip = %s;",
            (username.strip().lower(), client_ip),
        )


def purge_expired() -> None:
    """Housekeeping, run by the worker."""
    with get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < NOW();")
        conn.execute("DELETE FROM login_failures WHERE created_at < NOW() - INTERVAL '1 day';")


def _token_hash(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(user_id: int) -> str:
    raw_token = secrets.token_urlsafe(32)
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO sessions (token_hash, user_id, expires_at)
            VALUES (%s, %s, NOW() + make_interval(hours => %s));
            """,
            (_token_hash(raw_token), user_id, config.AUTH_SESSION_TTL_HOURS),
        )
    return raw_token


def get_user_by_session_token(raw_token: str) -> Optional[dict[str, Any]]:
    if not raw_token:
        return None
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.role, u.workspace, u.is_active, u.created_at
            FROM sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = %s AND s.expires_at > NOW() AND u.is_active;
            """,
            (_token_hash(raw_token),),
        ).fetchone()
        return dict(row) if row else None


def delete_session(raw_token: str) -> None:
    if raw_token:
        with get_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = %s;", (_token_hash(raw_token),))
