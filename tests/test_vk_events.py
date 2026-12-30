from types import SimpleNamespace

from core.vk_events import incoming_event_key


def test_conversation_message_id_is_preferred():
    message = SimpleNamespace(
        conversation_message_id=42,
        id=987,
        peer_id=2000000001,
        from_id=123,
        date=1700000000,
        text="Привет",
    )
    assert incoming_event_key(message) == "cmid:42"


def test_global_message_id_is_used_when_conversation_id_is_missing():
    message = SimpleNamespace(
        conversation_message_id=0,
        id=987,
        peer_id=2000000001,
        from_id=123,
        date=1700000000,
        text="Привет",
    )
    assert incoming_event_key(message) == "id:987"


def test_fallback_key_is_stable_for_repeated_event_payloads():
    first = SimpleNamespace(
        conversation_message_id=0,
        id=0,
        peer_id=2000000001,
        from_id=123,
        date=1700000000,
        text="Привет",
    )
    duplicate = SimpleNamespace(**vars(first))
    assert incoming_event_key(first) == incoming_event_key(duplicate)


def test_fallback_key_changes_when_message_content_changes():
    first = SimpleNamespace(
        conversation_message_id=0,
        id=0,
        peer_id=2000000001,
        from_id=123,
        date=1700000000,
        text="Привет",
    )
    second = SimpleNamespace(**{**vars(first), "text": "Пока"})
    assert incoming_event_key(first) != incoming_event_key(second)


def test_missing_identifiers_and_timestamp_return_no_key():
    message = SimpleNamespace(
        conversation_message_id=0,
        id=0,
        peer_id=2000000001,
        from_id=123,
        date=None,
        text="Привет",
    )
    assert incoming_event_key(message) is None
