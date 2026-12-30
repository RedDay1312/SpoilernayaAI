from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _float_env(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _peer_ids() -> frozenset[int]:
    raw = os.getenv("VK_PEER_IDS", "").strip()
    if not raw:
        return frozenset()
    try:
        return frozenset(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError("VK_PEER_IDS must contain comma-separated integers") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    vk_token: str
    vk_group_id: int
    allowed_peer_ids: frozenset[int]
    ollama_host: str
    ollama_model: str
    ollama_timeout: float
    ollama_temperature: float
    ollama_num_predict: int
    context_messages: int
    passive_reply_chance: float
    max_message_length: int
    database_path: Path
    log_level: str


def load_settings() -> Settings:
    token = os.getenv("VK_TOKEN", "").strip()
    if not token:
        raise ValueError("VK_TOKEN is missing. Put the community token in .env")

    group_id = _int_env("VK_GROUP_ID", 0)
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        raise ValueError("OLLAMA_HOST must start with http:// or https://")

    database_path = Path(os.getenv("DATABASE_PATH", "data/spoilernaya.db"))
    database_path.parent.mkdir(parents=True, exist_ok=True)

    return Settings(
        vk_token=token,
        vk_group_id=group_id,
        allowed_peer_ids=_peer_ids(),
        ollama_host=host,
        ollama_model=os.getenv("OLLAMA_MODEL", "dolphin3:8b").strip(),
        ollama_timeout=_float_env("OLLAMA_TIMEOUT", 240.0, 5.0, 1800.0),
        ollama_temperature=_float_env("OLLAMA_TEMPERATURE", 0.7, 0.0, 2.0),
        ollama_num_predict=_int_env("OLLAMA_NUM_PREDICT", 700),
        context_messages=_int_env("CONTEXT_MESSAGES", 24),
        passive_reply_chance=_float_env("PASSIVE_REPLY_CHANCE", 0.0, 0.0, 1.0),
        max_message_length=_int_env("MAX_MESSAGE_LENGTH", 3500),
        database_path=database_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
