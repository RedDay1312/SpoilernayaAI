from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

API_URL = "https://commons.wikimedia.org/w/api.php"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
SEARCH_PAGE_SIZE = 12
ALLOWED_IMAGE_HOSTS = {"upload.wikimedia.org"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
CONTINUATION_WORDS = {
    "ещё", "еще", "ещё фото", "еще фото", "ещё картинки", "еще картинки",
    "покажи ещё", "покажи еще", "давай ещё", "давай еще", "другие",
    "покажи другие", "скинь ещё", "скинь еще",
}
ACTION_RE = re.compile(
    r"^(?:пожалуйста\s+)?(?:найди|покажи|скинь|пришли|отправь|подбери|ищи|загугли)"
    r"(?:\s+мне)?\s+(?:(?:в интернете|онлайн)\s+)?"
    r"(?:фото(?:графии)?|фотки?|картинки?|изображени[ея])"
    r"\s*(?:(?:с|про|на тему)\s*)?(.+?)\s*[.!?]*$",
    re.IGNORECASE,
)
NOUN_FIRST_RE = re.compile(
    r"^(?:фото(?:графии)?|фотки?|картинки?|изображени[ея])"
    r"\s+(?:(?:с|про|на тему)\s+)?(.+?)\s*[.!?]*$",
    re.IGNORECASE,
)


class ImageSearchError(RuntimeError):
    """Raised when Wikimedia image search or image download fails."""


@dataclass(frozen=True, slots=True)
class ImageSearchRequest:
    query: str
    offset: int = 0


@dataclass(frozen=True, slots=True)
class ImageSearchResult:
    title: str
    thumbnail_url: str
    description_url: str
    artist: str = ""
    license_name: str = ""

    @property
    def attribution(self) -> str:
        details = []
        if self.artist:
            details.append(f"автор: {self.artist}")
        if self.license_name:
            details.append(f"лицензия: {self.license_name}")
        suffix = f" ({'; '.join(details)})" if details else ""
        return f"{self.title}{suffix}\nИсточник: {self.description_url}"


def parse_image_search_request(
    text: str,
    previous_search: dict[str, int | str] | None = None,
) -> ImageSearchRequest | None:
    """Recognize explicit image-search requests without hijacking normal chat."""
    normalized = " ".join((text or "").strip().split())
    if not normalized:
        return None

    if normalized.casefold() in CONTINUATION_WORDS:
        if not previous_search:
            return None
        query = str(previous_search.get("query") or "").strip()
        if query:
            try:
                offset = max(0, int(previous_search.get("offset", 0)))
            except (TypeError, ValueError):
                offset = 0
            return ImageSearchRequest(query=query, offset=offset)

    match = ACTION_RE.match(normalized) or NOUN_FIRST_RE.match(normalized)
    if not match:
        return None
    query = re.sub(r"\s+", " ", match.group(1)).strip(" \t.,!?;:")
    if len(query) < 2:
        return None
    return ImageSearchRequest(query=query[:160], offset=0)


def _plain_text(value: object) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _image_mime(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


class WikimediaImageSearch:
    """Search freely licensed/public-domain media on Wikimedia Commons."""

    def __init__(self, timeout: float = 25.0) -> None:
        self.timeout = timeout
        # Wikimedia requires an identifiable User-Agent with a contact URL.
        # The repository URL is the project's public contact point.
        self.headers = {
            "User-Agent": (
                "SpoilernayaAI/1.1 "
                "(https://github.com/RedDay1312/SpoilernayaAI; "
                "VK bot image search)"
            ),
            "Accept": "application/json",
        }

    async def search(
        self,
        query: str,
        limit: int = 3,
        offset: int = 0,
    ) -> list[ImageSearchResult]:
        query = " ".join((query or "").split()).strip()
        if len(query) < 2:
            raise ImageSearchError("Слишком короткий поисковый запрос.")
        limit = min(max(int(limit), 1), 3)
        offset = max(int(offset), 0)
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(SEARCH_PAGE_SIZE),
            "gsroffset": str(offset),
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata",
            "iiurlwidth": "1280",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
                headers=self.headers,
            ) as client:
                response = await client.get(API_URL, params=params)
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ImageSearchError(f"Ошибка обращения к Wikimedia Commons: {exc}") from exc

        pages = payload.get("query", {}).get("pages", []) if isinstance(payload, dict) else []
        if not isinstance(pages, list):
            return []

        results: list[ImageSearchResult] = []
        seen: set[str] = set()
        for page in pages:
            if not isinstance(page, dict):
                continue
            image_info = page.get("imageinfo") or []
            if not image_info or not isinstance(image_info[0], dict):
                continue
            info = image_info[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in ALLOWED_MIME_TYPES:
                continue
            thumbnail_url = str(info.get("thumburl") or info.get("url") or "").strip()
            description_url = str(
                info.get("descriptionurl") or "https://commons.wikimedia.org/"
            ).strip()
            parsed = urlparse(thumbnail_url)
            if (
                parsed.scheme != "https"
                or (parsed.hostname or "").lower() not in ALLOWED_IMAGE_HOSTS
                or thumbnail_url in seen
            ):
                continue
            metadata = info.get("extmetadata") or {}
            artist = _plain_text((metadata.get("Artist") or {}).get("value", ""))
            license_name = _plain_text(
                (metadata.get("LicenseShortName") or {}).get("value", "")
            )
            results.append(
                ImageSearchResult(
                    title=_plain_text(page.get("title") or "Изображение"),
                    thumbnail_url=thumbnail_url,
                    description_url=description_url,
                    artist=artist[:160],
                    license_name=license_name[:80],
                )
            )
            seen.add(thumbnail_url)
            if len(results) >= limit:
                break
        return results

    async def download(self, result: ImageSearchResult) -> bytes:
        parsed = urlparse(result.thumbnail_url)
        if (
            parsed.scheme != "https"
            or (parsed.hostname or "").lower() not in ALLOWED_IMAGE_HOSTS
        ):
            raise ImageSearchError("Источник изображения не прошёл проверку безопасности.")

        timeout = httpx.Timeout(self.timeout, connect=10.0)
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers=self.headers,
            ) as client:
                async with client.stream("GET", result.thumbnail_url) as response:
                    response.raise_for_status()
                    final_host = (response.url.host or "").lower()
                    if final_host not in ALLOWED_IMAGE_HOSTS:
                        raise ImageSearchError("Изображение перенаправлено на неизвестный домен.")
                    content_length = response.headers.get("content-length")
                    if content_length and int(content_length) > MAX_IMAGE_BYTES:
                        raise ImageSearchError("Изображение превышает лимит 5 МБ.")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > MAX_IMAGE_BYTES:
                            raise ImageSearchError("Изображение превышает лимит 5 МБ.")
        except ImageSearchError:
            raise
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise ImageSearchError(f"Не удалось скачать изображение: {exc}") from exc

        raw = bytes(data)
        if _image_mime(raw) is None:
            raise ImageSearchError("Сервер вернул неподдерживаемый формат изображения.")
        return raw
