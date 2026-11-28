from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_FILE = PROJECT_ROOT / "database" / "summaries.db"


def get_connection() -> sqlite3.Connection:
    """Open the application database independently of the process cwd."""
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_type TEXT NOT NULL,
                title TEXT,
                original_text TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                method TEXT NOT NULL,
                length_mode TEXT NOT NULL,
                original_words INTEGER,
                summary_words INTEGER,
                reduction_percent REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_summaries_timestamp ON summaries(timestamp DESC)"
        )
        # These tables are additive: existing summary data and APIs remain unchanged.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'text',
                source_url TEXT,
                folder_id INTEGER REFERENCES folders(id) ON DELETE SET NULL,
                metadata TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_updated ON documents(updated_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_folder ON documents(folder_id)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS favorites (
                document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                position INTEGER NOT NULL DEFAULT 0,
                note TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_bookmarks_document ON bookmarks(document_id)")


def save_summary(
    source_type: str,
    title: str,
    original_text: str,
    summary_text: str,
    method: str,
    length_mode: str,
    original_words: int,
    summary_words: int,
    reduction_percent: float,
) -> int:
    init_db()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO summaries (
                source_type, title, original_text, summary_text, method,
                length_mode, original_words, summary_words, reduction_percent, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_type, title, original_text, summary_text, method, length_mode,
                original_words, summary_words, reduction_percent,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        return int(cursor.lastrowid)


def get_all_summaries() -> list[dict]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM summaries ORDER BY timestamp DESC, id DESC").fetchall()
        return [dict(row) for row in rows]


def delete_summary(summary_id: int) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM summaries WHERE id = ?", (summary_id,))


def clear_all_summaries() -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM summaries")


# Document, folder, favorite, and bookmark persistence APIs.
def create_folder(name: str, description: str | None = None) -> int:
    init_db()
    with get_connection() as conn:
        cursor = conn.execute("INSERT INTO folders (name, description) VALUES (?, ?)", (name.strip(), description))
        return int(cursor.lastrowid)


def get_folders() -> list[dict]:
    init_db()
    with get_connection() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM folders ORDER BY name COLLATE NOCASE")]


def update_folder(folder_id: int, name: str | None = None, description: str | None = None) -> None:
    init_db()
    fields, values = [], []
    if name is not None:
        fields.append("name = ?"); values.append(name.strip())
    if description is not None:
        fields.append("description = ?"); values.append(description)
    if fields:
        fields.extend(["updated_at = ?"]); values.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        values.append(folder_id)
        with get_connection() as conn:
            conn.execute(f"UPDATE folders SET {', '.join(fields)} WHERE id = ?", values)


def delete_folder(folder_id: int) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))


def create_document(title: str, content: str, source_type: str = "text", source_url: str | None = None,
                    folder_id: int | None = None, metadata: str | None = None) -> int:
    init_db()
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO documents (title, content, source_type, source_url, folder_id, metadata) VALUES (?, ?, ?, ?, ?, ?)",
            (title.strip() or "Untitled", content, source_type, source_url, folder_id, metadata),
        )
        return int(cursor.lastrowid)


def get_documents(folder_id: int | None = None, favorites_only: bool = False) -> list[dict]:
    init_db()
    query = "SELECT d.*, (f.document_id IS NOT NULL) AS is_favorite FROM documents d LEFT JOIN favorites f ON f.document_id = d.id"
    conditions, params = [], []
    if folder_id is not None:
        conditions.append("d.folder_id = ?"); params.append(folder_id)
    if favorites_only:
        conditions.append("f.document_id IS NOT NULL")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY d.updated_at DESC, d.id DESC"
    with get_connection() as conn:
        return [dict(row) for row in conn.execute(query, params)]


def get_document(document_id: int) -> dict | None:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT d.*, (f.document_id IS NOT NULL) AS is_favorite FROM documents d LEFT JOIN favorites f ON f.document_id = d.id WHERE d.id = ?", (document_id,)).fetchone()
        return dict(row) if row else None


def update_document(document_id: int, **fields) -> None:
    allowed = {"title", "content", "source_type", "source_url", "folder_id", "metadata"}
    values = [(key, value) for key, value in fields.items() if key in allowed]
    if not values:
        return
    init_db()
    assignments = ", ".join(f"{key} = ?" for key, _ in values) + ", updated_at = ?"
    params = [value for _, value in values] + [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), document_id]
    with get_connection() as conn:
        conn.execute(f"UPDATE documents SET {assignments} WHERE id = ?", params)


def delete_document(document_id: int) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))


def set_favorite(document_id: int, favorite: bool = True) -> None:
    init_db()
    with get_connection() as conn:
        if favorite:
            conn.execute("INSERT OR IGNORE INTO favorites (document_id) VALUES (?)", (document_id,))
        else:
            conn.execute("DELETE FROM favorites WHERE document_id = ?", (document_id,))


def get_bookmarks(document_id: int) -> list[dict]:
    init_db()
    with get_connection() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM bookmarks WHERE document_id = ? ORDER BY position, id", (document_id,))]


def create_bookmark(document_id: int, position: int, note: str | None = None) -> int:
    init_db()
    with get_connection() as conn:
        cursor = conn.execute("INSERT INTO bookmarks (document_id, position, note) VALUES (?, ?, ?)", (document_id, position, note))
        return int(cursor.lastrowid)


def update_bookmark(bookmark_id: int, position: int | None = None, note: str | None = None) -> None:
    init_db()
    fields, values = [], []
    if position is not None: fields.extend(["position = ?"]); values.append(position)
    if note is not None: fields.extend(["note = ?"]); values.append(note)
    if fields:
        values.append(bookmark_id)
        with get_connection() as conn:
            conn.execute(f"UPDATE bookmarks SET {', '.join(fields)} WHERE id = ?", values)


def delete_bookmark(bookmark_id: int) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM bookmarks WHERE id = ?", (bookmark_id,))
