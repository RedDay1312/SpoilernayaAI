from core.image_search import (
    ImageSearchResult,
    _image_mime,
    parse_image_search_request,
)


def test_parses_explicit_photo_search():
    request = parse_image_search_request("Покажи мне фото красной панды")
    assert request is not None
    assert request.query == "красной панды"
    assert request.offset == 0


def test_parses_image_search_without_action():
    request = parse_image_search_request("картинки с космосом")
    assert request is not None
    assert request.query == "космосом"


def test_does_not_intercept_normal_chat():
    assert parse_image_search_request("Покажи мне, как это работает") is None
    assert parse_image_search_request("Что на этой фотографии?") is None


def test_more_results_uses_previous_query_and_offset():
    request = parse_image_search_request("ещё", {"query": "котики", "offset": 3})
    assert request is not None
    assert request.query == "котики"
    assert request.offset == 3


def test_more_without_previous_search_is_ignored():
    assert parse_image_search_request("ещё") is None


def test_image_mime_is_detected_by_signature():
    assert _image_mime(b"\xff\xd8\xff" + b"x") == "image/jpeg"
    assert _image_mime(b"\x89PNG\r\n\x1a\n" + b"x") == "image/png"
    assert _image_mime(b"RIFFxxxxWEBP" + b"x") == "image/webp"
    assert _image_mime(b"not an image") is None


def test_attribution_contains_source_and_license():
    result = ImageSearchResult(
        title="File:Example.jpg",
        thumbnail_url="https://upload.wikimedia.org/example.jpg",
        description_url="https://commons.wikimedia.org/wiki/File:Example.jpg",
        artist="Author",
        license_name="CC BY-SA 4.0",
    )
    assert "Author" in result.attribution
    assert "CC BY-SA 4.0" in result.attribution
    assert result.description_url in result.attribution

def test_wikimedia_user_agent_identifies_project_and_contact_url():
    from core.image_search import WikimediaImageSearch

    user_agent = WikimediaImageSearch().headers["User-Agent"]
    assert "SpoilernayaAI/1.1" in user_agent
    assert "https://github.com/RedDay1312/SpoilernayaAI" in user_agent

