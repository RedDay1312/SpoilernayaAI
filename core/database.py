from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class ChatDatabase:
    """Persistent conversation history and long-term memory, isolated by VK peer."""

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
            db.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    peer_id INTEGER NOT NULL,
                    vk_message_id INTEGER,
                    event_key TEXT,
                    user_id INTEGER,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "event_key" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN event_key TEXT")
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS uq_vk_message
                ON messages(peer_id, vk_message_id)
                WHERE vk_message_id IS NOT NULL
            """)
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS uq_vk_event
                ON messages(peer_id, event_key)
                WHERE event_key IS NOT NULL
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS processed_vk_events (
                    peer_id INTEGER NOT NULL,
                    event_key TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY(peer_id, event_key)
                )
            """)
            db.execute(
                "DELETE FROM processed_vk_events WHERE created_at < ?",
                (time.time() - 30 * 24 * 60 * 60,),
            )
            db.execute("""
                CREATE TABLE IF NOT EXISTS message_images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    mime_type TEXT NOT NULL,
                    image_data BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(message_id, position)
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_message_images_message "
                "ON message_images(message_id, position)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_peer_id ON messages(peer_id, id)"
            )
            db.execute("""
                CREATE TABLE IF NOT EXISTS chat_settings (
                    peer_id INTEGER PRIMARY KEY,
                    proactive_enabled INTEGER NOT NULL DEFAULT 0,
                    daily_date TEXT NOT NULL DEFAULT '',
                    daily_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
            """)
            setting_columns = {
                row["name"] for row in db.execute("PRAGMA table_info(chat_settings)").fetchall()
            }
            if "daily_date" not in setting_columns:
                db.execute("ALTER TABLE chat_settings ADD COLUMN daily_date TEXT NOT NULL DEFAULT ''")
            if "daily_count" not in setting_columns:
                db.execute("ALTER TABLE chat_settings ADD COLUMN daily_count INTEGER NOT NULL DEFAULT 0")
            db.execute("""
                CREATE TABLE IF NOT EXISTS chat_memory (
                    peer_id INTEGER PRIMARY KEY,
                    summary TEXT NOT NULL DEFAULT '',
                    through_message_id INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS user_memory (
                    peer_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL,
                    memory TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(peer_id, user_id)
                )
            """)

    def set_proactive_enabled(self, peer_id: int, enabled: bool) -> None:
        with self._lock, self._session() as db:
            db.execute("""
                INSERT INTO chat_settings(peer_id, proactive_enabled, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(peer_id) DO UPDATE SET
                    proactive_enabled = excluded.proactive_enabled,
                    updated_at = excluded.updated_at
            """, (peer_id, int(enabled), time.time()))

    def is_proactive_enabled(self, peer_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.execute(
                "SELECT proactive_enabled FROM chat_settings WHERE peer_id = ?",
                (peer_id,),
            ).fetchone()
        return bool(row["proactive_enabled"]) if row else False

    def get_proactive_daily_count(self, peer_id: int, day_key: str) -> int:
        with self._lock, self._session() as db:
            row = db.execute(
                "SELECT daily_date, daily_count FROM chat_settings WHERE peer_id = ?",
                (peer_id,),
            ).fetchone()
            if row is None:
                return 0
            if row["daily_date"] != day_key:
                db.execute(
                    "UPDATE chat_settings SET daily_date = ?, daily_count = 0, updated_at = ? "
                    "WHERE peer_id = ?",
                    (day_key, time.time(), peer_id),
                )
                return 0
            return int(row["daily_count"])

    def increment_proactive_daily_count(self, peer_id: int, day_key: str) -> None:
        with self._lock, self._session() as db:
            db.execute(
                "UPDATE chat_settings SET daily_count = "
                "CASE WHEN daily_date = ? THEN daily_count + 1 ELSE 1 END, "
                "daily_date = ?, updated_at = ? WHERE peer_id = ?",
                (day_key, day_key, time.time(), peer_id),
            )

    def add_user_message(
        self,
        peer_id: int,
        user_id: int,
        username: str,
        content: str,
        vk_message_id: int | None,
        event_key: str | None = None,
        images: list[dict[str, bytes | str]] | None = None,
    ) -> bool:
        content = (content or "").strip()
        if not content:
            return False
        with self._lock, self._session() as db:
            if event_key is not None:
                now = time.time()
                db.execute(
                    "DELETE FROM processed_vk_events WHERE created_at < ?",
                    (now - 30 * 24 * 60 * 60,),
                )
                event_cursor = db.execute("""
                    INSERT OR IGNORE INTO processed_vk_events(peer_id, event_key, created_at)
                    VALUES (?, ?, ?)
                """, (peer_id, event_key, now))
                if event_cursor.rowcount != 1:
                    return False

            cursor = db.execute("""
                INSERT OR IGNORE INTO messages
                (peer_id, vk_message_id, event_key, user_id, username, role, content, created_at)
                VALUES (?, ?, ?, ?, ?, 'user', ?, ?)
            """, (
                peer_id, vk_message_id, event_key, user_id, username, content, time.time()
            ))
            if cursor.rowcount != 1:
                if event_key is not None:
                    db.execute(
                        "DELETE FROM processed_vk_events WHERE peer_id = ? AND event_key = ?",
                        (peer_id, event_key),
                    )
                return False

            message_id = int(cursor.lastrowid)
            for position, image in enumerate(images or []):
                data = image.get("data")
                mime_type = str(image.get("mime_type") or "")
                if not isinstance(data, bytes) or not data or not mime_type.startswith("image/"):
                    continue
                db.execute("""
                    INSERT INTO message_images
                    (message_id, position, mime_type, image_data, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (message_id, position, mime_type, sqlite3.Binary(data), time.time()))
            return True

    def add_assistant_message(self, peer_id: int, content: str) -> None:
        content = (content or "").strip()
        if not content:
            return
        with self._lock, self._session() as db:
            db.execute("""
                INSERT INTO messages
                (peer_id, vk_message_id, user_id, username, role, content, created_at)
                VALUES (?, NULL, NULL, 'SpoilernayaAI', 'assistant', ?, ?)
            """, (peer_id, content, time.time()))

    def get_history(
        self,
        peer_id: int,
        limit: int = 24,
        image_limit: int = 4,
    ) -> list[dict[str, Any]]:
        with self._lock, self._session() as db:
            rows = db.execute("""
                SELECT id, user_id, username, role, content, created_at
                FROM messages WHERE peer_id = ?
                ORDER BY id DESC LIMIT ?
            """, (peer_id, limit)).fetchall()
            history = [dict(row) for row in reversed(rows)]
            for item in history:
                item["images"] = []

            message_ids = [int(item["id"]) for item in history]
            if message_ids and image_limit > 0:
                placeholders = ",".join("?" for _ in message_ids)
                image_rows = db.execute(f"""
                    SELECT message_id, mime_type, image_data
                    FROM (
                        SELECT message_id, position, mime_type, image_data
                        FROM message_images
                        WHERE message_id IN ({placeholders})
                        ORDER BY message_id DESC, position ASC
                        LIMIT ?
                    )
                    ORDER BY message_id ASC, position ASC
                """, (*message_ids, image_limit)).fetchall()
                by_id = {int(item["id"]): item for item in history}
                for image in image_rows:
                    by_id[int(image["message_id"])]["images"].append({
                        "mime_type": str(image["mime_type"]),
                        "data": bytes(image["image_data"]),
                    })
        return history

    def get_memory_state(self, peer_id: int) -> dict[str, Any]:
        with self._lock, self._session() as db:
            row = db.execute(
                "SELECT summary, through_message_id FROM chat_memory WHERE peer_id = ?",
                (peer_id,),
            ).fetchone()
        return dict(row) if row else {"summary": "", "through_message_id": 0}

    def get_memory_batch(
        self, peer_id: int, after_id: int, keep_recent: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Get unsummarized older messages, keeping the newest N out of the summary."""
        with self._lock, self._session() as db:
            cutoff = db.execute("""
                SELECT id FROM messages WHERE peer_id = ?
                ORDER BY id DESC LIMIT 1 OFFSET ?
            """, (peer_id, max(0, keep_recent))).fetchone()
            if cutoff is None:
                return [], after_id
            cutoff_id = int(cutoff["id"])
            rows = db.execute("""
                SELECT id, user_id, username, role, content, created_at
                FROM messages
                WHERE peer_id = ? AND id > ? AND id <= ?
                ORDER BY id ASC
            """, (peer_id, after_id, cutoff_id)).fetchall()
        return [dict(row) for row in rows], cutoff_id

    def get_user_memories(self, peer_id: int) -> list[dict[str, Any]]:
        with self._lock, self._session() as db:
            rows = db.execute("""
                SELECT user_id, username, memory FROM user_memory
                WHERE peer_id = ? ORDER BY username COLLATE NOCASE
            """, (peer_id,)).fetchall()
        return [dict(row) for row in rows]

    def save_memory(
        self,
        peer_id: int,
        summary: str,
        through_message_id: int,
        user_memories: list[dict[str, Any]],
    ) -> None:
        now = time.time()
        with self._lock, self._session() as db:
            db.execute("""
                INSERT INTO chat_memory(peer_id, summary, through_message_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(peer_id) DO UPDATE SET
                    summary = excluded.summary,
                    through_message_id = excluded.through_message_id,
                    updated_at = excluded.updated_at
            """, (peer_id, summary.strip(), through_message_id, now))
            for item in user_memories:
                try:
                    user_id = int(item["user_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                memory = str(item.get("memory") or "").strip()
                username = str(item.get("username") or f"id{user_id}").strip()
                if not memory:
                    continue
                db.execute("""
                    INSERT INTO user_memory(peer_id, user_id, username, memory, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(peer_id, user_id) DO UPDATE SET
                        username = excluded.username,
                        memory = excluded.memory,
                        updated_at = excluded.updated_at
                """, (peer_id, user_id, username, memory, now))

    def get_memory_context(self, peer_id: int) -> dict[str, Any]:
        state = self.get_memory_state(peer_id)
        return {
            "summary": state["summary"],
            "participants": self.get_user_memories(peer_id),
        }

    def clear_peer(self, peer_id: int) -> int:
        with self._lock, self._session() as db:
            cursor = db.execute("DELETE FROM messages WHERE peer_id = ?", (peer_id,))
            db.execute("DELETE FROM chat_memory WHERE peer_id = ?", (peer_id,))
            db.execute("DELETE FROM user_memory WHERE peer_id = ?", (peer_id,))
            return cursor.rowcount

    def has_message(self, peer_id: int, vk_message_id: int) -> bool:
        with self._lock, self._session() as db:
            row = db.execute(
                "SELECT 1 FROM messages WHERE peer_id = ? AND vk_message_id = ?",
                (peer_id, vk_message_id),
            ).fetchone()
        return row is not None
