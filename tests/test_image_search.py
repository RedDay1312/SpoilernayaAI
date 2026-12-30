import httpx
import pytest

from core.image_search import (
    API_URL,
    ImageSearchError,
    ImageSearchResult,
    OpenverseImageSearch,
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
    request = parse_image_search_request("ещё", {"query": "котики", "offset": 12})
    assert request is not None
    assert request.query == "котики"
    assert request.offset == 12


def test_more_without_previous_search_is_ignored():
    assert parse_image_search_request("ещё") is None


def test_image_mime_is_detected_by_signature():
    assert _image_mime(b"\\xff\\xd8\\xff" + b"x") == "image/jpeg"
    assert _image_mime(b"\\x89PNG\\r\\n\\x1a\\n" + b"x") == "image/png"
    assert _image_mime(b"RIFFxxxxWEBP" + b"x") == "image/webp"
    assert _image_mime(b"not an image") is None


def test_attribution_contains_source_and_license():
    result = ImageSearchResult(
        title="Mini Fluttershy",
        thumbnail_url="https://images.example.org/example.jpg",
        description_url="https://www.flickr.com/photos/example/123",
        artist="Author",
        license_name="CC0",
    )
    assert "Author" in result.attribution
    assert "CC0" in result.attribution
    assert result.description_url in result.attribution


@pytest.mark.asyncio
async def test_openverse_search_parses_results(monkeypatch):
    payload = {
        "results": [
            {
                "title": "Mini Fluttershy",
                "url": "https://images.example.org/fluttershy.jpg",
                "foreign_landing_url": "https://www.flickr.com/photos/example/123",
                "creator": "pasukaru76",
                "license": "cc0",
                "filetype": "image/jpeg",
                "mature": False,
            },
            {
                "title": "Mature image",
                "url": "https://images.example.org/mature.jpg",
                "foreign_landing_url": "https://example.org/mature",
                "filetype": "image/jpeg",
                "mature": True,
            },
        ]
    }

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, url, params):
            assert url == API_URL
            assert params["q"] == "Fluttershy"
            assert params["page"] == 2
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    results = await OpenverseImageSearch().search("Fluttershy", offset=12)
    assert len(results) == 1
    assert results[0].artist == "pasukaru76"
    assert results[0].license_name == "cc0"


def test_rejects_non_https_and_local_urls():
    from core.image_search import _validate_https_url

    with pytest.raises(ImageSearchError):
        _validate_https_url("http://example.org/image.jpg")
    with pytest.raises(ImageSearchError):
        _validate_https_url("https://127.0.0.1/image.jpg")
