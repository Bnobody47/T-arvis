"""Standalone CLI to drop and recreate the PostgreSQL FTS schema cleanly.

Useful when migrating from an older pgvector/AI schema or resetting local data.
"""

from __future__ import annotations

import argparse

import config
import db


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Drop and recreate PostgreSQL tables for the PDF Search app."
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt.",
    )
    args = parser.parse_args()

    if not args.yes:
        print(f"This will DROP all documents and chunks in: {config.DATABASE_URL}")
        answer = input("Type 'yes' to continue: ").strip().lower()
        if answer != "yes":
            print("Aborted. No changes were made.")
            return 1

    db.reset_database(force=True)
    print(f"Database reset complete (SEARCH_MODE={config.SEARCH_MODE}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
