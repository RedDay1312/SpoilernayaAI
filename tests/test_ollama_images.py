import base64

from core.ollama_client import OllamaClient


def test_history_formatter_attaches_image_bytes_as_base64():
    image_data = b"\x89PNG\r\n\x1a\nexample"
    history = [{
        "role": "user",
        "username": "Аня",
        "content": "Что на фото?",
        "images": [{"mime_type": "image/png", "data": image_data}],
    }]

    formatted = OllamaClient._format_history(history)

    assert formatted[0]["role"] == "user"
    assert formatted[0]["content"] == "[Участник: Аня]\nЧто на фото?"
    assert formatted[0]["images"] == [base64.b64encode(image_data).decode("ascii")]


def test_faun_model_does_not_receive_unsupported_image_payloads():
    image_data = b"image-bytes"
    client = OllamaClient(
        "http://127.0.0.1:11434",
        "hf.co/limloop/MN-12B-Faun-RP-RU-GGUF:Q4_K_M",
    )
    history = [{
        "role": "user",
        "username": "Аня",
        "content": "Что на фото?",
        "images": [{"mime_type": "image/jpeg", "data": image_data}],
    }]

    formatted = client._build_messages(history)
    user_message = formatted[1 + len(__import__("core.prompts", fromlist=["STYLE_EXAMPLES"]).STYLE_EXAMPLES)]

    assert client.supports_vision is False
    assert "images" not in user_message
    assert "не поддерживает анализ изображений" in user_message["content"]
    assert "Не описывай его содержимое" in user_message["content"]


def test_history_formatter_keeps_text_only_messages_unchanged():
    history = [{
        "role": "user",
        "username": "Аня",
        "content": "Привет",
    }]

    formatted = OllamaClient._format_history(history)

    assert formatted == [{
        "role": "user",
        "content": "[Участник: Аня]\nПривет",
    }]
