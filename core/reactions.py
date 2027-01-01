from __future__ import annotations

import random
import re


class ChatParticipation:
    """Let the bot occasionally join group chats without spamming them."""

    def __init__(self, min_messages: int = 20, max_messages: int = 30) -> None:
        if min_messages < 1 or max_messages < min_messages:
            raise ValueError("Invalid spontaneous reply message interval")
        self.min_messages = min_messages
        self.max_messages = max_messages
        self._counts: dict[int, int] = {}
        self._thresholds: dict[int, int] = {}

    def should_join(self, peer_id: int) -> bool:
        """Return True once per random interval of 20–30 incoming messages."""
        threshold = self._thresholds.get(peer_id)
        if threshold is None:
            threshold = random.randint(self.min_messages, self.max_messages)
            self._thresholds[peer_id] = threshold

        count = self._counts.get(peer_id, 0) + 1
        if count < threshold:
            self._counts[peer_id] = count
            return False

        self.reset(peer_id)
        return True

    def reset(self, peer_id: int) -> None:
        """Start a fresh interval after the bot has been addressed directly."""
        self._counts.pop(peer_id, None)
        self._thresholds.pop(peer_id, None)


def _get(value, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def is_directly_addressed(message, group_id: int = 0) -> bool:
    """Check whether a group message explicitly addresses this bot."""
    text = str(_get(message, "text", "") or "")
    reply = _get(message, "reply_message")
    if reply is not None:
        try:
            reply_from_id = int(_get(reply, "from_id", 0))
            if reply_from_id < 0 and (
                not group_id or abs(reply_from_id) == abs(int(group_id))
            ):
                return True
        except (TypeError, ValueError):
            pass

    if group_id and re.search(rf"\[club{abs(int(group_id))}\|", text, re.IGNORECASE):
        return True

    return re.search(r"(?i)(?<!\w)(спойлерная|spoilernaya)(?!\w)", text) is not None
