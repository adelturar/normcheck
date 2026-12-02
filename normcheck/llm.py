"""Обёртка над LLM. Возвращает JSON по схеме (structured output)."""
from __future__ import annotations

import json
import time
from typing import Any, Protocol

RETRYABLE = ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
             "DEADLINE_EXCEEDED", "timed out", "Connection")


class LLM(Protocol):
    def generate_json(self, system: str, prompt: str, schema: dict) -> Any: ...


def _is_retryable(err: Exception) -> bool:
    text = str(err)
    return isinstance(err, json.JSONDecodeError) or any(code in text for code in RETRYABLE)


class GeminiLLM:
    """Gemini со structured output, повторами и запасными моделями.

    Перегрузка API (503) и лимиты (429) — обычное дело на бесплатном тарифе:
    повторяем с экспоненциальной паузой, а если модель так и не ответила —
    переключаемся на следующую из списка `models`.
    """

    def __init__(self, api_key: str, models: list[str], temperature: float = 0.0,
                 retries: int = 4, base_delay: float = 2.0, sleep=time.sleep):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.models = [m for m in models if m]
        self.temperature = temperature  # 0 — максимально воспроизводимые вердикты
        self.retries = retries
        self.base_delay = base_delay
        self._sleep = sleep
        self.used_models: set[str] = set()

    def _call(self, model: str, system: str, prompt: str, schema: dict) -> Any:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
        return json.loads(resp.text)

    def generate_json(self, system: str, prompt: str, schema: dict) -> Any:
        errors = []
        for model in self.models:
            for attempt in range(self.retries):
                try:
                    out = self._call(model, system, prompt, schema)
                    self.used_models.add(model)
                    return out
                except Exception as err:  # noqa: BLE001
                    if not _is_retryable(err):
                        errors.append(f"{model}: {err}")
                        break  # неверный ключ/модель — повтор не поможет, пробуем следующую
                    errors.append(f"{model}: {str(err)[:120]}")
                    if attempt < self.retries - 1:
                        self._sleep(self.base_delay * 2 ** attempt)
        raise RuntimeError("Gemini недоступен (все модели и попытки исчерпаны):\n  "
                           + "\n  ".join(errors[-3:]))


def make_llm() -> LLM | None:
    from .config import settings

    if not settings.has_gemini:
        return None
    return GeminiLLM(settings.gemini_api_key, [settings.llm_model, *settings.llm_fallbacks])
