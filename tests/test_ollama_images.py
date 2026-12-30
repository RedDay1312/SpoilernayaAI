import base64

from core.ollama_client import OllamaClient


def test_history_formatter_attaches_image_bytes_as_base64():
    image_data = b"\\x89PNG\\r\\n\\x1a\\nexample"
    history = [{
        "role": "user",
        "username": "Аня",
        "content": "Что на фото?",
        "images": [{"mime_type": "image/png", "data": image_data}],
    }]

    formatted = OllamaClient._format_history(history)

    assert formatted[0]["role"] == "user"
    assert formatted[0]["content"] == "[Участник: Аня]\\nЧто на фото?"
    assert formatted[0]["images"] == [base64.b64encode(image_data).decode("ascii")]


def test_history_formatter_keeps_text_only_messages_unchanged():
    history = [{
        "role": "user",
        "username": "Аня",
        "content": "Привет",
    }]

    formatted = OllamaClient._format_history(history)

    assert formatted == [{
        "role": "user",
        "content": "[Участник: Аня]\\nПривет",
    }]
