from __future__ import annotations

import random
import re


def _get(value, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def is_directly_addressed(
    message,
    group_id: int,
    passive_reply_chance: float = 0.0,
) -> bool:
    """Decide whether a group message is intended for this bot.

    Private messages are handled by the caller and always count as addressed.
    """
    text = str(_get(message, "text", "") or "")
    reply = _get(message, "reply_message")
    if reply is not None:
        try:
            if int(_get(reply, "from_id", 0)) == -abs(int(group_id)):
                return True
        except (TypeError, ValueError):
            pass

    if group_id and re.search(rf"\[club{abs(int(group_id))}\|", text, re.IGNORECASE):
        return True

    if re.search(r"(?i)(?<!\w)(спойлерная|spoilernaya)(?!\w)", text):
        return True

    chance = min(1.0, max(0.0, float(passive_reply_chance)))
    return chance > 0 and random.random() < chance
