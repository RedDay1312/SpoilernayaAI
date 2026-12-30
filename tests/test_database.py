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


def test_memory_batch_keeps_recent_messages_out_of_summary(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    for number in range(1, 31):
        assert db.add_user_message(
            500, number, f"Участник {number}", f"Сообщение {number}", number
        )

    batch, cutoff = db.get_memory_batch(500, after_id=0, keep_recent=10)

    assert len(batch) == 20
    assert batch[0]["content"] == "Сообщение 1"
    assert batch[-1]["content"] == "Сообщение 20"
    assert cutoff == batch[-1]["id"]


def test_long_term_memory_is_saved_and_scoped_to_chat(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    db.save_memory(
        peer_id=500,
        summary="Обсуждали разработку игры.",
        through_message_id=42,
        user_memories=[{
            "user_id": 123,
            "username": "Аня",
            "memory": "Разрабатывает игру на Unity.",
        }],
    )

    memory = db.get_memory_context(500)
    other_chat = db.get_memory_context(600)

    assert memory["summary"] == "Обсуждали разработку игры."
    assert memory["participants"][0]["user_id"] == 123
    assert "Unity" in memory["participants"][0]["memory"]
    assert other_chat == {"summary": "", "participants": []}


def test_clear_peer_also_clears_long_term_memory(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    db.add_user_message(500, 123, "Аня", "Привет", 1)
    db.save_memory(500, "Старый контекст", 10, [{
        "user_id": 123,
        "username": "Аня",
        "memory": "Любит Python.",
    }])

    db.clear_peer(500)

    assert db.get_memory_context(500) == {"summary": "", "participants": []}



def test_duplicate_event_is_ignored_without_global_vk_message_id(tmp_path):
    path = tmp_path / "shared.sqlite3"
    first_process = ChatDatabase(path)
    second_process = ChatDatabase(path)

    assert first_process.add_user_message(
        2000000001, 10, "Аня", "Привет", None, event_key="cmid:77"
    )
    assert not second_process.add_user_message(
        2000000001, 10, "Аня", "Привет", None, event_key="cmid:77"
    )
    assert len(first_process.get_history(2000000001)) == 1


def test_event_deduplication_survives_chat_clear(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    assert db.add_user_message(
        2000000001, 10, "Аня", "/clear", None, event_key="cmid:78"
    )

    db.clear_peer(2000000001)

    assert not db.add_user_message(
        2000000001, 10, "Аня", "/clear", None, event_key="cmid:78"
    )
    assert db.get_history(2000000001) == []
