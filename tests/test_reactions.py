from types import SimpleNamespace

from core.reactions import is_directly_addressed


def test_private_reply_is_handled_by_caller():
    message = SimpleNamespace(text="hello", reply_message=None)
    assert is_directly_addressed(message, 123, 0.0) is False


def test_reply_to_own_community_is_direct():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-123),
    )
    assert is_directly_addressed(message, 123, 0.0) is True


def test_reply_to_other_community_is_not_direct_when_group_id_is_known():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-456),
    )
    assert is_directly_addressed(message, 123, 0.0) is False


def test_reply_to_community_is_direct_when_group_id_is_not_configured():
    message = SimpleNamespace(
        text="а почему?",
        reply_message=SimpleNamespace(from_id=-456),
    )
    assert is_directly_addressed(message, 0, 0.0) is True


def test_community_mention_is_direct():
    message = SimpleNamespace(text="Привет [club123|бот]", reply_message=None)
    assert is_directly_addressed(message, 123, 0.0) is True


def test_bot_name_is_direct_without_group_id():
    message = SimpleNamespace(text="Спойлерная, помоги", reply_message=None)
    assert is_directly_addressed(message, 0, 0.0) is True


def test_passive_reply_disabled_by_default():
    message = SimpleNamespace(text="обычный разговор", reply_message=None)
    assert is_directly_addressed(message, 0, 0.0) is False
