from types import SimpleNamespace

from core.vk_images import _image_mime, extract_photo_urls


def photo_attachment(sizes):
    return SimpleNamespace(
        photo=SimpleNamespace(
            sizes=[
                SimpleNamespace(url=url, width=width, height=height)
                for url, width, height in sizes
            ]
        )
    )


def test_extracts_largest_photo_size():
    message = SimpleNamespace(attachments=[
        photo_attachment([
            ("https://sun1.userapi.com/small.jpg", 100, 100),
            ("https://sun1.userapi.com/large.jpg", 1200, 900),
            ("https://sun1.userapi.com/medium.jpg", 600, 400),
        ])
    ])
    assert extract_photo_urls(message) == ["https://sun1.userapi.com/large.jpg"]


def test_rejects_non_https_and_untrusted_hosts():
    message = SimpleNamespace(attachments=[
        photo_attachment([
            ("http://sun1.userapi.com/photo.jpg", 100, 100),
            ("https://example.com/photo.jpg", 200, 200),
        ])
    ])
    assert extract_photo_urls(message) == []


def test_extracts_unique_photos_and_limits_count():
    url = "https://sun1.userapi.com/photo.jpg"
    message = SimpleNamespace(attachments=[
        photo_attachment([(url, 100, 100)]),
        photo_attachment([(url, 100, 100)]),
        photo_attachment([("https://sun2.userapi.com/two.jpg", 200, 200)]),
        photo_attachment([("https://sun3.userapi.com/three.jpg", 300, 300)]),
        photo_attachment([("https://sun4.userapi.com/four.jpg", 400, 400)]),
    ])
    assert extract_photo_urls(message) == [
        url,
        "https://sun2.userapi.com/two.jpg",
        "https://sun3.userapi.com/three.jpg",
    ]


def test_image_mime_is_detected_from_file_signature():
    assert _image_mime(b"\\xff\\xd8\\xff" + b"jpeg") == "image/jpeg"
    assert _image_mime(b"\\x89PNG\\r\\n\\x1a\\n" + b"png") == "image/png"
    assert _image_mime(b"RIFF" + b"xxxx" + b"WEBP" + b"webp") == "image/webp"
    assert _image_mime(b"not an image") is None
