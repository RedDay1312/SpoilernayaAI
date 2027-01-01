from __future__ import annotations

import pytest

from core.ollama_client import OllamaClient, OllamaError
from core.prompts import STYLE_EXAMPLES, SYSTEM_PROMPT


def make_client() -> OllamaClient:
    return OllamaClient(
        host="http://127.0.0.1:11434",
        model="qwen3.5:9b",
    )


def test_system_prompt_sets_natural_conversational_style():
    assert "естественным современным русским" in SYSTEM_PROMPT
    assert "не заканчивай каждое сообщение" in SYSTEM_PROMPT
    assert "Разговорная грубость и мат допустимы" in SYSTEM_PROMPT
    assert "не в каждом сообщении" in SYSTEM_PROMPT


def test_system_prompt_preserves_multi_user_attribution():
    assert "Не смешивай людей" in SYSTEM_PROMPT
    assert "Метка «Участник»" in SYSTEM_PROMPT
    assert "не переноси данные между разными беседами" in SYSTEM_PROMPT


def test_system_prompt_discourages_hallucinations_and_repetition():
    assert "Не выдумывай факты" in SYSTEM_PROMPT
    assert "Не пересказывай вопрос" in SYSTEM_PROMPT


def test_style_examples_are_balanced_user_assistant_pairs():
    assert len(STYLE_EXAMPLES) >= 4
    assert len(STYLE_EXAMPLES) % 2 == 0
    expected_roles = ["user", "assistant"] * (len(STYLE_EXAMPLES) // 2)
    assert [item["role"] for item in STYLE_EXAMPLES] == expected_roles
    assert all(item["content"].strip() for item in STYLE_EXAMPLES)


def test_build_messages_places_examples_before_real_history():
    client = make_client()
    history = [
        {
            "role": "user",
            "username": "Саша",
            "content": "А теперь объясни короче.",
            "images": [],
        }
    ]

    messages = client._build_messages(
        history,
        memory_context={
            "summary": "Ранее обсуждали настройку бота.",
            "participants": [],
        },
    )

    assert messages[0]["role"] == "system"
    assert "КРАТКОЕ СОДЕРЖАНИЕ ПРЕДЫДУЩИХ РАЗГОВОРОВ" in messages[0]["content"]
    assert messages[1:1 + len(STYLE_EXAMPLES)] == STYLE_EXAMPLES
    assert messages[-1] == {
        "role": "user",
        "content": "[Участник: Саша]\nА теперь объясни короче.",
    }


def test_build_messages_keeps_real_photo_payload_and_order():
    client = make_client()
    history = [
        {
            "role": "user",
            "username": "Саша",
            "content": "Посмотри на фото.",
            "images": [{"mime_type": "image/jpeg", "data": b"image-bytes"}],
        },
        {"role": "assistant", "content": "На фото вижу предмет."},
        {
            "role": "user",
            "username": "Саша",
            "content": "Какого он цвета?",
            "images": [],
        },
    ]

    messages = client._build_messages(history)
    actual_history = messages[1 + len(STYLE_EXAMPLES):]

    assert [item["role"] for item in actual_history] == [
        "user", "assistant", "user"
    ]
    assert actual_history[0]["images"] == ["aW1hZ2UtYnl0ZXM="]
    assert actual_history[-1]["content"].endswith("Какого он цвета?")


def test_build_messages_rejects_empty_real_history():
    with pytest.raises(OllamaError, match="История диалога пуста"):
        make_client()._build_messages([])
