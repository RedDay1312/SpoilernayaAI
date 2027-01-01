from __future__ import annotations

import re


def _get(value, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def is_directly_addressed(message, group_id: int = 0) -> bool:
    """Return whether a group message explicitly addresses this bot.

    Private messages are handled by the caller. There are no random or
    unsolicited replies: group messages must mention the bot or reply to it.
    """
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
