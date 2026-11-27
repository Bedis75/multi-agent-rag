"""Stop early when Python's sqlite3 is too old for ChromaDB."""

import sqlite3

# ChromaDB refuses to run on sqlite older than 3.35.0.
MINIMUM_SQLITE_VERSION = (3, 35, 0)


def require_sqlite_version() -> None:
    """Exit with a clear message if the sqlite3 library is older than ChromaDB needs."""
    if sqlite3.sqlite_version_info < MINIMUM_SQLITE_VERSION:
        required = ".".join(str(number) for number in MINIMUM_SQLITE_VERSION)
        raise SystemExit(
            f"sqlite3 {sqlite3.sqlite_version} is too old: ChromaDB needs {required} or newer. "
            "Install a recent Python 3.11 or 3.12 from python.org."
        )
