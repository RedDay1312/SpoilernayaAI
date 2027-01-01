from types import SimpleNamespace

import pytest

from core.reactions import ChatParticipation, is_directly_addressed


def test_private_reply_is_handled_by_caller():
    message = SimpleNamespace(text="hello", reply_message=None)
    assert is_directly_addressed(message, 123) is False


def test_reply_to_own_community_is_direct():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-123),
    )
    assert is_directly_addressed(message, 123) is True


def test_reply_to_other_community_is_not_direct_when_group_id_is_known():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-456),
    )
    assert is_directly_addressed(message, 123) is False


def test_reply_to_community_is_direct_when_group_id_is_not_configured():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-456),
    )
    assert is_directly_addressed(message, 0) is True


def test_community_mention_is_direct():
    message = SimpleNamespace(text="Привет [club123|бот]", reply_message=None)
    assert is_directly_addressed(message, 123) is True


def test_bot_name_is_direct_without_group_id():
    message = SimpleNamespace(text="Спойлерная, помоги", reply_message=None)
    assert is_directly_addressed(message, 0) is True


def test_unaddressed_group_message_is_not_direct():
    message = SimpleNamespace(text="обычный разговор", reply_message=None)
    assert is_directly_addressed(message, 0) is False


def test_chat_participation_waits_for_random_message_threshold(monkeypatch):
    monkeypatch.setattr("core.reactions.random.randint", lambda low, high: 23)
    participation = ChatParticipation()

    for _ in range(22):
        assert participation.should_join(100) is False
    assert participation.should_join(100) is True


def test_chat_participation_uses_independent_counters_per_chat(monkeypatch):
    monkeypatch.setattr("core.reactions.random.randint", lambda low, high: 2)
    participation = ChatParticipation()

    assert participation.should_join(100) is False
    assert participation.should_join(200) is False
    assert participation.should_join(100) is True
    assert participation.should_join(200) is True


def test_chat_participation_starts_new_interval_after_reply(monkeypatch):
    values = iter([2, 3])
    monkeypatch.setattr("core.reactions.random.randint", lambda low, high: next(values))
    participation = ChatParticipation()

    assert participation.should_join(100) is False
    assert participation.should_join(100) is True
    assert participation.should_join(100) is False
    assert participation.should_join(100) is False
    assert participation.should_join(100) is True


def test_direct_reply_can_reset_spontaneous_counter(monkeypatch):
    monkeypatch.setattr("core.reactions.random.randint", lambda low, high: 2)
    participation = ChatParticipation()

    assert participation.should_join(100) is False
    participation.reset(100)
    assert participation.should_join(100) is False


def test_chat_participation_rejects_invalid_interval():
    with pytest.raises(ValueError):
        ChatParticipation(0, 10)
    with pytest.raises(ValueError):
        ChatParticipation(30, 20)
