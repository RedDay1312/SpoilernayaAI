from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MAX_STORED_IMAGES_PER_CHAT = 4


class ChatDatabase:
    """Persistent conversation history and long-term memory, isolated by VK peer."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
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
            db.execute("PRAGMA journal_mode=WAL")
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
            # The UNIQUE(message_id, position) constraint already creates this index.
            db.execute("DROP INDEX IF EXISTS idx_message_images_message")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_peer_id ON messages(peer_id, id)"
            )
            # Remove legacy long-term memory; recent messages remain as context.
            db.execute("DROP TABLE IF EXISTS chat_memory")
            db.execute("DROP TABLE IF EXISTS user_memory")
            """)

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

            # Only the newest four images are ever passed to the model.
            # Discard older BLOBs so the database does not grow with old photos.
            db.execute("""
                DELETE FROM message_images
                WHERE id IN (
                    SELECT image.id
                    FROM message_images AS image
                    JOIN messages AS message ON message.id = image.message_id
                    WHERE message.peer_id = ?
                    ORDER BY message.id DESC, image.position ASC
                    LIMIT -1 OFFSET ?
                )
            """, (peer_id, MAX_STORED_IMAGES_PER_CHAT))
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
        image_limit: int = MAX_STORED_IMAGES_PER_CHAT,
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

    def clear_peer(self, peer_id: int) -> int:
        with self._lock, self._session() as db:
            cursor = db.execute("DELETE FROM messages WHERE peer_id = ?", (peer_id,))
            return cursor.rowcount

