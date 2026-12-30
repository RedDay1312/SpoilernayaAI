from __future__ import annotations

import html
import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

API_URL = "https://api.openverse.org/v1/images/"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
SEARCH_PAGE_SIZE = 12
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
CONTINUATION_WORDS = {
    "ещё", "еще", "ещё фото", "еще фото", "ещё картинки", "еще картинки",
    "покажи ещё", "покажи еще", "давай ещё", "давай еще", "другие",
    "покажи другие", "скинь ещё", "скинь еще",
}
ACTION_RE = re.compile(
    r"^(?:пожалуйста\\s+)?(?:найди|покажи|скинь|пришли|отправь|подбери|ищи|загугли)"
    r"(?:\\s+мне)?\\s+(?:(?:в интернете|онлайн)\\s+)?"
    r"(?:фото(?:графии)?|фотки?|картинки?|изображени[ея])"
    r"\\s*(?:(?:с|про|на тему)\\s*)?(.+?)\\s*[.!?]*$",
    re.IGNORECASE,
)
NOUN_FIRST_RE = re.compile(
    r"^(?:фото(?:графии)?|фотки?|картинки?|изображени[ея])"
    r"\\s+(?:(?:с|про|на тему)\\s+)?(.+?)\\s*[.!?]*$",
    re.IGNORECASE,
)


class ImageSearchError(RuntimeError):
    """Raised when Openverse image search or image download fails."""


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
        return f"{self.title}{suffix}\\nИсточник: {self.description_url}"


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
    query = re.sub(r"\\s+", " ", match.group(1)).strip(" \\t.,!?;:")
    if len(query) < 2:
        return None
    return ImageSearchRequest(query=query[:160], offset=0)


def _plain_text(value: object) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def _image_mime(data: bytes) -> str | None:
    if data.startswith(b"\\xff\\xd8\\xff"):
        return "image/jpeg"
    if data.startswith(b"\\x89PNG\\r\\n\\x1a\\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _validate_https_url(value: str) -> str:
    """Reject non-HTTPS, credential-bearing and local/IP-literal URLs."""
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or not host or parsed.username or parsed.password:
        raise ImageSearchError("Ссылка на изображение не прошла проверку безопасности.")
    if host in {"localhost"} or host.endswith((".localhost", ".local", ".internal")):
        raise ImageSearchError("Ссылка ведёт на локальный адрес и отклонена.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ImageSearchError("Ссылка ведёт на непубличный IP-адрес и отклонена.")
    return value


class OpenverseImageSearch:
    """Search openly licensed images through the official Openverse API."""

    def __init__(self, timeout: float = 25.0) -> None:
        self.timeout = timeout
        self.headers = {
            "User-Agent": (
                "SpoilernayaAI/1.2 "
                "(https://github.com/RedDay1312/SpoilernayaAI; VK bot image search)"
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
        page = offset // SEARCH_PAGE_SIZE + 1
        params = {
            "q": query,
            "page": page,
            "page_size": SEARCH_PAGE_SIZE,
            "mature": "false",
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
            raise ImageSearchError(f"Ошибка обращения к Openverse: {exc}") from exc

        items = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(items, list):
            return []

        results: list[ImageSearchResult] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict) or item.get("mature") is True:
                continue
            mime = str(item.get("filetype") or "").lower()
            if mime and mime not in ALLOWED_MIME_TYPES:
                continue
            image_url = str(item.get("url") or "").strip()
            landing_url = str(item.get("foreign_landing_url") or "").strip()
            try:
                _validate_https_url(image_url)
                _validate_https_url(landing_url)
            except ImageSearchError:
                continue
            if image_url in seen:
                continue
            title = _plain_text(item.get("title")) or "Изображение"
            artist = _plain_text(item.get("creator"))
            license_name = _plain_text(item.get("license"))
            results.append(
                ImageSearchResult(
                    title=title[:200],
                    thumbnail_url=image_url,
                    description_url=landing_url,
                    artist=artist[:160],
                    license_name=license_name[:80],
                )
            )
            seen.add(image_url)
            if len(results) >= limit:
                break
        return results

    async def download(self, result: ImageSearchResult) -> bytes:
        _validate_https_url(result.thumbnail_url)
        timeout = httpx.Timeout(self.timeout, connect=10.0)
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": self.headers["User-Agent"]},
            ) as client:
                async with client.stream("GET", result.thumbnail_url) as response:
                    response.raise_for_status()
                    _validate_https_url(str(response.url))
                    content_type = response.headers.get("content-type", "").split(";")[0].lower()
                    if content_type and content_type not in ALLOWED_MIME_TYPES:
                        raise ImageSearchError("Сервер вернул неподдерживаемый MIME-тип.")
                    content_length = response.headers.get("content-length")
                    if content_length:
                        try:
                            if int(content_length) > MAX_IMAGE_BYTES:
                                raise ImageSearchError("Изображение превышает лимит 5 МБ.")
                        except ValueError:
                            pass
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


# Backwards-compatible import name for older integrations.
WikimediaImageSearch = OpenverseImageSearch
