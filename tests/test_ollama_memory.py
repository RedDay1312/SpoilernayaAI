from core.ollama_client import OllamaClient


def test_memory_message_includes_chat_summary_and_participant_facts():
    text = OllamaClient._memory_message({
        "summary": "Ранее обсуждали создание игры.",
        "participants": [{
            "user_id": 42,
            "username": "Алексей",
            "memory": "Пишет ботов на Python.",
        }],
    })

    assert "Ранее обсуждали создание игры." in text
    assert "Алексей" in text
    assert "Пишет ботов на Python." in text


def test_empty_memory_context_adds_no_memory_message():
    assert OllamaClient._memory_message({"summary": "", "participants": []}) == ""


def test_history_keeps_author_identity():
    formatted = OllamaClient._format_history([{
        "role": "user",
        "username": "Алексей",
        "content": "Продолжим про игру",
    }])

    assert formatted == [{
        "role": "user",
        "content": "[Участник: Алексей]\nПродолжим про игру",
    }]
