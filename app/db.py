"""SQLite persistence for uploaded document metadata."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from .config import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    filetype TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    stored_path TEXT NOT NULL,
    status TEXT NOT NULL,
    num_pages INTEGER,
    num_chunks INTEGER,
    error TEXT,
    created_at TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    settings = get_settings()
    conn = sqlite3.connect(settings.database_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with _connection() as conn:
        conn.executescript(_SCHEMA)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
        


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_document(
    *,
    document_id: str,
    filename: str,
    filetype: str,
    size_bytes: int,
    stored_path: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with _connection() as conn: 
        conn.execute(
            """
            INSERT INTO documents
                (id, filename, filetype, size_bytes, stored_path, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'processing', ?)
            """,
            (document_id, filename, filetype, size_bytes, stored_path, now),
        )
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return _row_to_dict(row)  # type: ignore[return-value]


def update_document_status(
    document_id: str,
    status: str,
    *,
    num_pages: int | None = None,
    num_chunks: int | None = None,
    error: str | None = None,
) -> dict[str, Any] | None:
    with _connection() as conn:
        conn.execute(
            """
            UPDATE documents
               SET status = ?, num_pages = ?, num_chunks = ?, error = ?
             WHERE id = ?
            """,
            (status, num_pages, num_chunks, error, document_id),
        )
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return _row_to_dict(row)


def list_documents() -> list[dict[str, Any]]:
    with _connection() as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_document(document_id: str) -> dict[str, Any] | None:
    with _connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return _row_to_dict(row)


def delete_document(document_id: str) -> None:
    with _connection() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
