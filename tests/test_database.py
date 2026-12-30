from core.database import ChatDatabase


def test_history_is_separated_by_peer(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    assert db.add_user_message(2000000001, 10, "Аня", "Привет", 1)
    assert db.add_user_message(2000000002, 10, "Аня", "Другой чат", 2)

    first = db.get_history(2000000001)
    second = db.get_history(2000000002)

    assert len(first) == 1
    assert first[0]["content"] == "Привет"
    assert second[0]["content"] == "Другой чат"


def test_duplicate_vk_message_is_ignored(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    assert db.add_user_message(2000000001, 10, "Аня", "Привет", 99)
    assert not db.add_user_message(2000000001, 10, "Аня", "Привет ещё раз", 99)
    assert len(db.get_history(2000000001)) == 1


def test_assistant_reply_is_in_chat_history(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    db.add_user_message(2000000001, 10, "Аня", "Привет", 1)
    db.add_assistant_message(2000000001, "Здравствуйте!")
    history = db.get_history(2000000001)
    assert [item["role"] for item in history] == ["user", "assistant"]


def test_clear_peer_does_not_clear_other_chats(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    db.add_user_message(100, 1, "Аня", "Первый", 1)
    db.add_user_message(200, 1, "Аня", "Второй", 2)
    db.clear_peer(100)
    assert db.get_history(100) == []
    assert len(db.get_history(200)) == 1
