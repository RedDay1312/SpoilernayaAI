from __future__ import annotations

import re
from dataclasses import dataclass


MAX_SERIES_MESSAGES = 10
DEFAULT_SERIES_MESSAGES = 5


@dataclass(frozen=True, slots=True)
class ChatCommand:
    name: str
    count: int = DEFAULT_SERIES_MESSAGES
    text: str = ""
    enabled: bool | None = None


def parse_chat_command(text: str) -> ChatCommand | None:
    """Parse an explicit chat-control command. Non-command text is ignored."""
    value = (text or "").strip()
    if not value.startswith("!"):
        return None

    parts = value.split(maxsplit=1)
    name = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if name in {"!стоп", "!stop"}:
        return ChatCommand("stop")
    if name in {"!статус", "!status"}:
        return ChatCommand("status")
    if name in {"!команды", "!help", "!помощь"}:
        return ChatCommand("help")
    if name in {"!инициатива", "!initiative"}:
        setting = argument.lower()
        if setting in {"вкл", "on", "включить"}:
            return ChatCommand("initiative", enabled=True)
        if setting in {"выкл", "off", "выключить"}:
            return ChatCommand("initiative", enabled=False)
        return ChatCommand("initiative_help")

    if name in {"!спам", "!spam"}:
        match = re.fullmatch(r"(.+?)(?:\s+(\d+))?", argument, flags=re.DOTALL)
        if not match or not match.group(1).strip():
            return ChatCommand("usage_spam")
        count = int(match.group(2) or DEFAULT_SERIES_MESSAGES)
        if not 1 <= count <= MAX_SERIES_MESSAGES:
            return ChatCommand("invalid_count")
        return ChatCommand("spam", count=count, text=match.group(1).strip())

    series_names = {
        "!флуд": "flood",
        "!болталка": "chat",
        "!монолог": "monologue",
        "!вопросы": "questions",
        "!шутки": "jokes",
        "!flood": "flood",
        "!chat": "chat",
        "!monologue": "monologue",
        "!questions": "questions",
        "!jokes": "jokes",
    }
    if name in series_names:
        if not argument:
            count = DEFAULT_SERIES_MESSAGES
        elif argument.isdigit():
            count = int(argument)
        else:
            return ChatCommand("usage_count")
        if not 1 <= count <= MAX_SERIES_MESSAGES:
            return ChatCommand("invalid_count")
        return ChatCommand(series_names[name], count=count)

    return None
