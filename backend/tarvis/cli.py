"""Maintenance commands: python -m tarvis.cli --help"""

from __future__ import annotations

import argparse
import getpass
import os
import sys

from tarvis.core import config
from tarvis.db import documents, jobs, schema, users, vectors
from tarvis.db.pool import close_pool
from tarvis.ingestion import storage


def _create_first_admin() -> None:
    """Create the admin named in the environment, once, on an empty user table."""
    username, password = os.getenv("ADMIN_USERNAME", "").strip(), os.getenv("ADMIN_PASSWORD", "")
    if not config.AUTH_ENABLED or users.count_users() > 0:
        return
    if not (username and password):
        print("No users yet. Set ADMIN_USERNAME and ADMIN_PASSWORD, or run: create-admin")
        return
    _make_admin(username, password)


def _make_admin(username: str, password: str) -> None:
    first = users.count_users() == 0
    user = users.create_user(username, password, role="admin")
    if first:
        users.adopt_unowned_records(user["id"], user["workspace"])
    print(f"Created admin '{user['username']}' in workspace '{user['workspace']}'.")


def main() -> int:
    parser = argparse.ArgumentParser(prog="tarvis")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="update the database schema and create the first admin")
    admin = sub.add_parser("create-admin", help="add an admin account")
    admin.add_argument("username")
    sub.add_parser("reindex", help="queue every document that the embedding model does not cover")
    sub.add_parser("reread", help="read files again that an older version of T-arvis has read")
    reset = sub.add_parser("reset-database", help="delete ALL data")
    reset.add_argument("--confirm", metavar="DATABASE_NAME", required=True)
    args = parser.parse_args()

    try:
        if args.command == "migrate":
            schema.migrate()
            print(f"Database is at revision {schema.current_revision()}.")
            _create_first_admin()
        elif args.command == "create-admin":
            _make_admin(args.username, getpass.getpass("Password: "))
        elif args.command == "reindex":
            missing = vectors.documents_missing_vectors(config.EMBEDDING_MODEL)
            for doc in missing:
                jobs.queue_embedding(doc["id"], doc["workspace"], doc["chunk_count"])
            print(f"Queued {len(missing)} document(s).")
        elif args.command == "reread":
            outdated = documents.read_by_older_version()
            available = [doc for doc in outdated if storage.path_for(doc["original_path"])]
            for doc in available:
                documents.requeue_document(doc["id"], doc["workspace"])
            print(f"Queued {len(available)} document(s).")
            if len(outdated) > len(available):
                print(f"{len(outdated) - len(available)} have no stored original. Please upload them again.")
        elif args.command == "reset-database":
            if args.confirm != schema.database_name():
                print(f"Not reset: the database is named '{schema.database_name()}'.", file=sys.stderr)
                return 1
            schema.reset_database(force=True)
            print("Database reset.")
    except users.UserError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        close_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
