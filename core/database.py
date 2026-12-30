from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class ChatDatabase:
    """SQLite history shared by everyone in a VK peer/conversation."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _session(self):
        db = self._connect()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _initialize(self) -> None:
        with self._lock, self._session() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    peer_id INTEGER NOT NULL,
                    vk_message_id INTEGER,
                    user_id INTEGER,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_vk_message
                ON messages(peer_id, vk_message_id)
                WHERE vk_message_id IS NOT NULL
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_peer_id ON messages(peer_id, id)"
            )

    def add_user_message(
        self,
        peer_id: int,
        user_id: int,
        username: str,
        content: str,
        vk_message_id: int | None,
    ) -> bool:
        content = (content or "").strip()
        if not content:
            return False
        with self._lock, self._session() as db:
            cursor = db.execute(
                """
                INSERT OR IGNORE INTO messages
                (peer_id, vk_message_id, user_id, username, role, content, created_at)
                VALUES (?, ?, ?, ?, 'user', ?, ?)
                """,
                (peer_id, vk_message_id, user_id, username, content, time.time()),
            )
            return cursor.rowcount == 1

    def add_assistant_message(self, peer_id: int, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        with self._lock, self._session() as db:
            db.execute(
                """
                INSERT INTO messages
                (peer_id, vk_message_id, user_id, username, role, content, created_at)
                VALUES (?, NULL, NULL, 'SpoilernayaAI', 'assistant', ?, ?)
                """,
                (peer_id, content, time.time()),
            )

    def get_history(self, peer_id: int, limit: int = 24) -> list[dict[str, Any]]:
        with self._lock, self._session() as db:
            rows = db.execute(
                """
                SELECT user_id, username, role, content, created_at
                FROM messages
                WHERE peer_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (peer_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def clear_peer(self, peer_id: int) -> int:
        with self._lock, self._session() as db:
            cursor = db.execute("DELETE FROM messages WHERE peer_id = ?", (peer_id,))
            return cursor.rowcount

    def has_message(self, peer_id: int, vk_message_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.execute(
                "SELECT 1 FROM messages WHERE peer_id = ? AND vk_message_id = ?",
                (peer_id, vk_message_id),
            ).fetchone()
        return row is not None
