from __future__ import annotations

import hashlib


def incoming_event_key(message) -> str | None:
    """Return a stable, peer-scoped key for a VK message_new event.

    conversation_message_id is stable inside a conversation and is preferred
    because it is available for group-chat messages even when global id is 0.
    """
    for attribute, prefix in (
        ("conversation_message_id", "cmid"),
        ("id", "id"),
    ):
        value = getattr(message, attribute, None)
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return f"{prefix}:{number}"

    # Older/unusual event payloads may omit both IDs. This fallback makes
    # repeated deliveries of the same timestamped text event idempotent.
    peer_id = getattr(message, "peer_id", None)
    from_id = getattr(message, "from_id", None)
    date = getattr(message, "date", None)
    text = str(getattr(message, "text", "") or "").strip()
    if peer_id is None or from_id is None or date is None or not text:
        return None

    signature = "\\0".join((str(peer_id), str(from_id), str(date), text))
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    return f"fallback:{digest}"
