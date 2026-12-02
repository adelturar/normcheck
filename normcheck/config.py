"""Настройки проекта. Всё читается из переменных окружения / файла .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

try:  # python-dotenv необязателен
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    llm_model: str = os.getenv("NORMCHECK_LLM_MODEL", "gemini-3.5-flash")
    # запасные модели через запятую — на случай перегрузки основной (HTTP 503)
    llm_fallbacks: tuple[str, ...] = tuple(
        m.strip() for m in os.getenv("NORMCHECK_LLM_FALLBACKS",
                                     "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
        if m.strip())
    embedding_model: str = os.getenv("NORMCHECK_EMBEDDING_MODEL", "gemini-embedding-001")
    top_k: int = int(os.getenv("NORMCHECK_TOP_K", "4"))

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)


settings = Settings()
