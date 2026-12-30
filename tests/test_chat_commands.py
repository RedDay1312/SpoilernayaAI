import pytest

from core.chat_commands import parse_chat_command


@pytest.mark.parametrize(
    ("text", "name", "count", "payload"),
    [
        ("!спам привет 4", "spam", 4, "привет"),
        ("!флуд 7", "flood", 7, ""),
        ("!болталка", "chat", 5, ""),
        ("!монолог 2", "monologue", 2, ""),
        ("!вопросы 3", "questions", 3, ""),
        ("!шутки 6", "jokes", 6, ""),
    ],
)
def test_parses_series_commands(text, name, count, payload):
    command = parse_chat_command(text)
    assert command is not None
    assert command.name == name
    assert command.count == count
    assert command.text == payload


def test_spam_defaults_to_five_messages():
    command = parse_chat_command("!спам проверка")
    assert command is not None
    assert command.name == "spam"
    assert command.count == 5
    assert command.text == "проверка"


@pytest.mark.parametrize("text", ["!спам", "!спам текст 0", "!спам текст 11", "!шутки 11"])
def test_rejects_invalid_series_counts(text):
    command = parse_chat_command(text)
    assert command is not None
    assert command.name in {"usage_spam", "invalid_count"}


def test_parses_initiative_toggle_and_stop():
    assert parse_chat_command("!инициатива вкл").enabled is True
    assert parse_chat_command("!инициатива выкл").enabled is False
    assert parse_chat_command("!стоп").name == "stop"


def test_regular_messages_are_not_commands():
    assert parse_chat_command("давайте поговорим") is None
