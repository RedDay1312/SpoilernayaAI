from __future__ import annotations

import httpx

from core.prompts import SYSTEM_PROMPT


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

    async def healthcheck(self) -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(f"{self.host}/api/tags")
                response.raise_for_status()
                payload = response.json()
            models = {
                item.get("name", "")
                for item in payload.get("models", [])
                if isinstance(item, dict)
            }
            if self.model not in models and not any(
                name.split(":")[0] == self.model.split(":")[0] for name in models
            ):
                return False, f"Ollama доступна, но модель {self.model!r} не найдена. Установи её командой: ollama pull {self.model}"
            return True, f"Ollama подключена, модель {self.model} найдена."
        except (httpx.HTTPError, ValueError) as exc:
            return False, f"Не удалось подключиться к Ollama ({self.host}): {exc}"

    @staticmethod
    def _format_history(history: list[dict]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for item in history:
            role = item.get("role")
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                messages.append({"role": "assistant", "content": content})
            elif role == "user":
                username = str(item.get("username") or "Участник")
                messages.append({
                    "role": "user",
                    "content": f"[Участник: {username}]\n{content}",
                })
        return messages

    async def generate(self, history: list[dict]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self._format_history(history))
        if len(messages) == 1:
            raise OllamaError("История диалога пуста.")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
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
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Модель не успела ответить за {self.timeout:g} секунд. "
                "Увеличь OLLAMA_TIMEOUT или используй более лёгкую модель."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise OllamaError(f"Ollama вернула HTTP {exc.response.status_code}: {detail}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise OllamaError(f"Ошибка запроса к Ollama: {exc}") from exc

        message = data.get("message") or {}
        content = str(message.get("content") or "").strip()
        if not content:
            raise OllamaError("Ollama вернула пустой ответ.")
        return content
