from __future__ import annotations

import pytest

from core.ollama_client import OllamaClient, OllamaError
from core.prompts import STYLE_EXAMPLES, SYSTEM_PROMPT


def make_client() -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", "qwen3.5:9b")


def test_system_prompt_sets_short_participant_style():
    assert "обычно одна фраза или 1–2 предложения" in SYSTEM_PROMPT
    assert "обычный участник беседы" in SYSTEM_PROMPT
    assert "не отвечай на каждое сообщение" in SYSTEM_PROMPT


def test_system_prompt_preserves_multi_user_attribution():
    assert "метка «Участник» показывает автора" in SYSTEM_PROMPT
    assert "Не смешивай чужие реплики" in SYSTEM_PROMPT
    assert "Не переноси данные между разными беседами" in SYSTEM_PROMPT


def test_system_prompt_discourages_repetition_and_hallucinations():
    assert "Не выдумывай факты" in SYSTEM_PROMPT
    assert "Не пересказывай сообщение собеседника" in SYSTEM_PROMPT


def test_style_examples_are_two_balanced_pairs():
    assert len(STYLE_EXAMPLES) == 4
    assert [item["role"] for item in STYLE_EXAMPLES] == [
        "user", "assistant", "user", "assistant"
    ]


def test_build_messages_places_examples_before_real_history():
    history = [{
        "role": "user",
        "username": "Саша",
        "content": "А теперь объясни короче.",
        "images": [],
    }]
    messages = make_client()._build_messages(
        history,
        memory_context={
            "summary": "Ранее обсуждали настройку бота.",
            "through_message_id": 12,
            "participants": [],
        },
    )

    assert messages[0]["role"] == "system"
    assert "Ранее обсуждали настройку бота." in messages[0]["content"]
    assert messages[1:5] == STYLE_EXAMPLES
    assert messages[-1]["content"] == "[Участник: Саша]\nА теперь объясни короче."


def test_build_messages_keeps_real_photo_payload_and_order():
    history = [
        {
            "role": "user",
            "username": "Саша",
            "content": "Посмотри на фото.",
            "images": [{"mime_type": "image/jpeg", "data": b"image-bytes"}],
        },
        {"role": "assistant", "content": "На фото вижу предмет."},
        {"role": "user", "username": "Саша", "content": "Какого он цвета?", "images": []},
    ]
    messages = make_client()._build_messages(history)
    actual_history = messages[5:]

    assert [item["role"] for item in actual_history] == ["user", "assistant", "user"]
    assert actual_history[0]["images"] == ["aW1hZ2UtYnl0ZXM="]
    assert actual_history[-1]["content"].endswith("Какого он цвета?")


def test_build_messages_rejects_empty_real_history():
    with pytest.raises(OllamaError, match="История диалога пуста"):
        make_client()._build_messages([])


def test_spontaneous_mode_allows_model_to_stay_silent():
    history = [{
        "role": "user",
        "username": "Саша",
        "content": "Продолжайте, я просто читаю.",
    }]
    messages = make_client()._build_messages(history, spontaneous=True)

    assert "[[SILENT]]" in messages[0]["content"]


def test_direct_reply_does_not_add_spontaneous_silence_instruction():
    history = [{
        "role": "user",
        "username": "Саша",
        "content": "Ответь мне.",
    }]
    messages = make_client()._build_messages(history)

    assert "[[SILENT]]" not in messages[0]["content"]
