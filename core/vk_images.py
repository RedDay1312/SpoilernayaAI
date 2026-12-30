from __future__ import annotations

import logging
from urllib.parse import urlparse

import httpx

MAX_PHOTOS_PER_MESSAGE = 3
MAX_IMAGE_BYTES = 5 * 1024 * 1024
_ALLOWED_CDN_SUFFIXES = (".userapi.com", ".vk.com", ".vkuserphoto.ru")
_ALLOWED_EXACT_HOSTS = {"vk.com", "pp.vk.me"}


def _get(value, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _photo_url(attachment) -> str | None:
    photo = _get(attachment, "photo")
    if photo is None:
        return None

    sizes = _get(photo, "sizes", []) or []
    candidates = []
    for size in sizes:
        url = str(_get(size, "url", "") or "").strip()
        if not url:
            continue
        try:
            area = int(_get(size, "width", 0) or 0) * int(_get(size, "height", 0) or 0)
        except (TypeError, ValueError):
            area = 0
        candidates.append((area, url))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def extract_photo_urls(message) -> list[str]:
    """Return up to three unique, largest-size VK photo URLs from a message."""
    attachments = _get(message, "attachments", []) or []
    urls: list[str] = []
    seen: set[str] = set()

    for attachment in attachments:
        url = _photo_url(attachment)
        if not url or url in seen:
            continue
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        trusted_host = (
            host in _ALLOWED_EXACT_HOSTS
            or any(host.endswith(suffix) for suffix in _ALLOWED_CDN_SUFFIXES)
        )
        if parsed.scheme != "https" or not trusted_host:
            continue
        seen.add(url)
        urls.append(url)
        if len(urls) >= MAX_PHOTOS_PER_MESSAGE:
            break

    return urls


def _image_mime(data: bytes) -> str | None:
    if data.startswith(b"\\xff\\xd8\\xff"):
        return "image/jpeg"
    if data.startswith(b"\\x89PNG\\r\\n\\x1a\\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


async def download_message_photos(
    message,
    logger: logging.Logger | None = None,
) -> list[dict[str, bytes | str]]:
    """Download and validate attached VK photos, without trusting arbitrary URLs."""
    urls = extract_photo_urls(message)
    if not urls:
        return []

    downloaded: list[dict[str, bytes | str]] = []
    timeout = httpx.Timeout(30.0, connect=10.0)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "SpoilernayaAI/1.0"},
    ) as client:
        for url in urls:
            try:
                async with client.stream("GET", url) as response:
                    response.raise_for_status()
                    final_host = (response.url.host or "").lower()
                    if not (
                        final_host in _ALLOWED_EXACT_HOSTS
                        or any(final_host.endswith(suffix) for suffix in _ALLOWED_CDN_SUFFIXES)
                    ):
                        raise ValueError("VK photo redirected to an untrusted host")

                    length = response.headers.get("content-length")
                    if length and int(length) > MAX_IMAGE_BYTES:
                        raise ValueError("photo exceeds the 5 MB limit")

                    chunks = bytearray()
                    async for chunk in response.aiter_bytes():
                        chunks.extend(chunk)
                        if len(chunks) > MAX_IMAGE_BYTES:
                            raise ValueError("photo exceeds the 5 MB limit")

                data = bytes(chunks)
                mime_type = _image_mime(data)
                if mime_type is None:
                    raise ValueError("unsupported or invalid image format")

                downloaded.append({"data": data, "mime_type": mime_type})
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                if logger:
                    logger.warning("Could not download VK photo: %s", exc)

    return downloaded
