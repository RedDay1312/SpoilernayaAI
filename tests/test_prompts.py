from __future__ import annotations

import pytest

from core.ollama_client import OllamaClient, OllamaError


def make_client() -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", "qwen3.5:9b")


def test_build_messages_uses_only_recent_real_history():
    history = [
        {"role": "user", "username": "Саша", "content": "Привет", "images": []},
        {"role": "assistant", "content": "Здравствуйте!"},
    ]
    assert make_client()._build_messages(history) == [
        {"role": "user", "content": "[Участник: Саша]\nПривет"},
        {"role": "assistant", "content": "Здравствуйте!"},
    ]


def test_build_messages_keeps_real_photo_payload_and_order():
    history = [
        {"role": "user", "username": "Саша", "content": "Посмотри на фото.",
         "images": [{"mime_type": "image/jpeg", "data": b"image-bytes"}]},
        {"role": "assistant", "content": "На фото вижу предмет."},
        {"role": "user", "username": "Саша", "content": "Какого он цвета?", "images": []},
    ]
    messages = make_client()._build_messages(history)
    assert [item["role"] for item in messages] == ["user", "assistant", "user"]
    assert messages[0]["images"] == ["aW1hZ2UtYnl0ZXM="]
    assert messages[-1]["content"].endswith("Какого он цвета?")


def test_build_messages_rejects_empty_history():
    with pytest.raises(OllamaError, match="История диалога пуста"):
        make_client()._build_messages([])
