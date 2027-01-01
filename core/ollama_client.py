from __future__ import annotations

import base64

import httpx




class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        timeout: float = 240.0,
        temperature: float = 0.7,
        num_predict: int = 700,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.num_predict = num_predict
        self.supports_vision = "mn-12b-faun-rp-ru" not in model.lower()

    async def healthcheck(self) -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(f"{self.host}/api/tags")
                response.raise_for_status()
                payload = response.json()
            if not isinstance(payload, dict):
                return False, "Ollama вернула некорректный список моделей."
            model_items = payload.get("models", [])
            if not isinstance(model_items, list):
                return False, "Ollama вернула некорректный список моделей."
            models = {
                str(item.get("name", "")).strip()
                for item in model_items
                if isinstance(item, dict) and item.get("name")
            }

            def normalize_tag(name: str) -> str:
                name = name.strip()
                return name if ":" in name else f"{name}:latest"

            if normalize_tag(self.model) not in {
                normalize_tag(name) for name in models
            }:
                return False, (
                    f"Ollama доступна, но модель {self.model!r} не найдена. "
                    f"Установи её командой: ollama pull {self.model}"
                )
            return True, f"Ollama подключена, модель {self.model} найдена."
        except (httpx.HTTPError, ValueError) as exc:
            return False, f"Не удалось подключиться к Ollama ({self.host}): {exc}"

    @staticmethod
    def _format_history(history: list[dict], include_images: bool = True) -> list[dict]:
        """Convert stored history to Ollama messages, retaining recent photo bytes."""
        messages: list[dict] = []
        for item in history:
            role = item.get("role")
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                messages.append({"role": "assistant", "content": content})
            elif role == "user":
                username = str(item.get("username") or "Участник")
                message = {
                    "role": "user",
                    "content": f"[Участник: {username}]\n{content}",
                }
                stored_images = item.get("images") or []
                if stored_images and not include_images:
                    message["content"] += (
                        "\n[К сообщению прикреплено фото, но текущая модель не поддерживает "
                        "анализ изображений. Не описывай его содержимое и честно скажи, "
                        "что не можешь рассмотреть фотографию.]"
                    )
                elif include_images:
                    images = []
                    for image in stored_images:
                        data = image.get("data") if isinstance(image, dict) else None
                        if isinstance(data, bytes) and data:
                            images.append(base64.b64encode(data).decode("ascii"))
                    if images:
                        message["images"] = images
                messages.append(message)
        return messages

    def _build_messages(self, history: list[dict]) -> list[dict]:
        """Build Ollama messages from the recent conversation only."""
        messages = self._format_history(history, include_images=self.supports_vision)
        if not messages:
            raise OllamaError("История диалога пуста.")
        return messages

    async def generate(self, history: list[dict]) -> str:
        messages = self._build_messages(history)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # Return a user-facing answer instead of consuming num_predict on
            # the model's separate thinking channel.
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.host}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
                    raise ValueError("Ollama вернула ответ неожиданной структуры.")
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Модель не успела ответить за {self.timeout:g} секунд. "
                "Увеличь OLLAMA_TIMEOUT или используй более лёгкую модель."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise OllamaError(f"Ollama вернула HTTP {exc.response.status_code}: {detail}") from exc
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise OllamaError(f"Ошибка запроса к Ollama: {exc}") from exc

        message = data.get("message") or {}
        content = str(message.get("content") or "").strip()
        if not content:
            raise OllamaError("Ollama вернула пустой ответ.")
        return content
