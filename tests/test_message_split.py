from main import split_vk_message


def test_short_message_is_not_split():
    assert split_vk_message("короткий ответ", 20) == ["короткий ответ"]


def test_long_message_is_split_without_losing_words():
    source = "альфа бета гамма дельта эпсилон"
    chunks = split_vk_message(source, 12)
    assert all(len(chunk) <= 12 for chunk in chunks)
    assert " ".join(chunks) == source


def test_empty_message_returns_no_chunks():
    assert split_vk_message("  ", 20) == []
