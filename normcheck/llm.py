"""Обёртка над LLM. Возвращает JSON по схеме (structured output)."""
from __future__ import annotations

import json
import time
from typing import Any, Protocol


class LLM(Protocol):
    def generate_json(self, system: str, prompt: str, schema: dict) -> Any: ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str, temperature: float = 0.0, retries: int = 3):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature  # 0 — максимально воспроизводимые вердикты
        self.retries = retries

    def generate_json(self, system: str, prompt: str, schema: dict) -> Any:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config)
                return json.loads(resp.text)
            except Exception as err:  # сеть, лимиты, битый JSON
                last_err = err
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini не ответил после {self.retries} попыток: {last_err}")


def make_llm() -> LLM | None:
    from .config import settings

    if not settings.has_gemini:
        return None
    return GeminiLLM(settings.gemini_api_key, settings.llm_model)
