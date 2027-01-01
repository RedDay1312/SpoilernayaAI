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
    assert memory["through_message_id"] == 42
    assert memory["participants"][0]["user_id"] == 123
    assert "Unity" in memory["participants"][0]["memory"]
    assert other_chat == {
        "summary": "",
        "through_message_id": 0,
        "participants": [],
    }


def test_clear_peer_also_clears_long_term_memory(tmp_path):
    db = ChatDatabase(tmp_path / "test.sqlite3")
    db.add_user_message(500, 123, "Аня", "Привет", 1)
    db.save_memory(500, "Старый контекст", 10, [{
        "user_id": 123,
        "username": "Аня",
        "memory": "Любит Python.",
    }])

    db.clear_peer(500)

    assert db.get_memory_context(500) == {
        "summary": "",
        "through_message_id": 0,
        "participants": [],
    }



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


def test_photo_bytes_are_persisted_and_returned_with_history(tmp_path):
    db = ChatDatabase(tmp_path / "photos.sqlite3")
    first = b"first-image-bytes"
    second = b"second-image-bytes"

    assert db.add_user_message(
        2000000001,
        10,
        "Аня",
        "Посмотри на эти фото",
        101,
        event_key="cmid:101",
        images=[
            {"mime_type": "image/jpeg", "data": first},
            {"mime_type": "image/png", "data": second},
        ],
    )
    db.add_user_message(2000000001, 10, "Аня", "Какой цвет?", 102)

    history = db.get_history(2000000001)
    photo_message = history[0]
    assert photo_message["content"] == "Посмотри на эти фото"
    assert [image["data"] for image in photo_message["images"]] == [first, second]
    assert [image["mime_type"] for image in photo_message["images"]] == [
        "image/jpeg",
        "image/png",
    ]
    assert history[1]["images"] == []


def test_photo_context_is_removed_when_chat_is_cleared(tmp_path):
    db = ChatDatabase(tmp_path / "photos.sqlite3")
    assert db.add_user_message(
        2000000001,
        10,
        "Аня",
        "Фото",
        101,
        images=[{"mime_type": "image/jpeg", "data": b"image-bytes"}],
    )

    db.clear_peer(2000000001)

    assert db.get_history(2000000001) == []
    with db._session() as connection:
        count = connection.execute("SELECT COUNT(*) FROM message_images").fetchone()[0]
    assert count == 0


def test_history_limits_number_of_images_but_keeps_latest_context(tmp_path):
    db = ChatDatabase(tmp_path / "photos.sqlite3")
    for number in range(1, 7):
        assert db.add_user_message(
            2000000001,
            10,
            "Аня",
            f"Фото {number}",
            number,
            images=[{"mime_type": "image/jpeg", "data": f"image-{number}".encode()}],
        )

    history = db.get_history(2000000001, limit=24, image_limit=3)
    images = [
        item["images"][0]["data"]
        for item in history
        if item["images"]
    ]
    assert images == [b"image-4", b"image-5", b"image-6"]




def test_memory_batch_is_bounded_and_can_continue(tmp_path):
    db = ChatDatabase(tmp_path / "memory-batch.sqlite3")
    for number in range(1, 101):
        assert db.add_user_message(
            700, number, f"Участник {number}", f"Сообщение {number}", number
        )

    first_batch, first_cutoff = db.get_memory_batch(
        700, after_id=0, keep_recent=10
    )
    second_batch, second_cutoff = db.get_memory_batch(
        700, after_id=first_cutoff, keep_recent=10
    )

    assert len(first_batch) == 80
    assert first_batch[0]["content"] == "Сообщение 1"
    assert first_batch[-1]["content"] == "Сообщение 80"
    assert first_cutoff == first_batch[-1]["id"]
    assert [item["content"] for item in second_batch] == [
        f"Сообщение {number}" for number in range(81, 91)
    ]
    assert second_cutoff == second_batch[-1]["id"]



def test_database_keeps_only_the_four_latest_images_per_chat(tmp_path):
    db = ChatDatabase(tmp_path / "image-retention.sqlite3")
    for number in range(1, 8):
        assert db.add_user_message(
            800,
            number,
            "Аня",
            f"Фото {number}",
            number,
            images=[{
                "mime_type": "image/jpeg",
                "data": f"image-{number}".encode(),
            }],
        )

    history = db.get_history(800, limit=24, image_limit=10)
    stored_images = [
        item["images"][0]["data"]
        for item in history
        if item["images"]
    ]

    assert stored_images == [
        b"image-4", b"image-5", b"image-6", b"image-7"
    ]
