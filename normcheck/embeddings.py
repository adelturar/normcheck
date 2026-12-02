"""Эмбеддеры: Gemini (основной) и TF-IDF (офлайн-режим и тесты).

Оба возвращают L2-нормированные векторы, поэтому косинусное сходство
сводится к скалярному произведению: cos(a, b) = a·b / (|a||b|) = a·b.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
import time
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


CACHE_DIR = Path.home() / ".cache" / "normcheck"


class GeminiEmbedder:
    """Эмбеддинги через Gemini API.

    task_type различается для документов и запросов: модель кодирует их
    чуть по-разному, это улучшает качество поиска (асимметричный поиск).

    Бесплатный тариф ограничивает число текстов в минуту, поэтому:
    - векторы кэшируются на диске (ключ — хэш модели, task_type и текста):
      нормы эмбеддятся один раз, повторные запуски мгновенные;
    - при 429 ждём ровно столько, сколько просит API («retry in 30s»).
    """

    def __init__(self, api_key: str, model: str, batch_size: int = 50,
                 max_wait_retries: int = 20, sleep=time.sleep, cache_dir: Path | None = CACHE_DIR):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.name = f"gemini:{model}"
        self.batch_size = batch_size
        self.max_wait_retries = max_wait_retries
        self._sleep = sleep
        self.cache_path = cache_dir / f"emb_{re.sub(r'[^\w.-]', '_', model)}.json" if cache_dir else None
        self._cache: dict[str, list[float]] = self._load_cache()

    def fit(self, texts: list[str]) -> None:  # обучать нечего
        pass

    # --- кэш ------------------------------------------------------------------
    def _load_cache(self) -> dict:
        if self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    @staticmethod
    def _key(task_type: str, text: str) -> str:
        return hashlib.sha256(f"{task_type}\n{text}".encode()).hexdigest()

    # --- API --------------------------------------------------------------------
    def _request(self, batch: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        for _ in range(self.max_wait_retries):
            try:
                resp = self.client.models.embed_content(
                    model=self.model, contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type))
                return [e.values for e in resp.embeddings]
            except Exception as err:  # noqa: BLE001
                text = str(err)
                if not any(c in text for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                    raise
                m = re.search(r"retry in ([\d.]+)s|retryDelay'?: '?(\d+)s", text)
                delay = float(next(g for g in m.groups() if g)) + 1 if m else 30.0
                print(f"  лимит Gemini API, жду {delay:.0f} с…", flush=True)
                self._sleep(delay)
        raise RuntimeError("Gemini embeddings: лимит запросов не сбросился")

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        keys = [self._key(task_type, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        for start in range(0, len(missing), self.batch_size):
            idx = missing[start : start + self.batch_size]
            for i, vec in zip(idx, self._request([texts[i] for i in idx], task_type)):
                self._cache[keys[i]] = vec
            self._save_cache()  # сохраняем после каждого батча — прогресс не теряется
            if len(missing) > self.batch_size:
                print(f"  эмбеддинги: {min(start + self.batch_size, len(missing))}/{len(missing)}",
                      flush=True)
        return l2_normalize(np.asarray([self._cache[k] for k in keys], dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class TfidfEmbedder:
    """Офлайн-альтернатива: TF-IDF по символьным n-граммам.

    Символьные n-граммы (3–5) устойчивы к русской морфологии:
    «кабеля», «кабелей», «кабельной» имеют общие n-граммы «кабе», «абел».
    """

    name = "tfidf-char"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                          lowercase=True, sublinear_tf=True)

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(self.vectorizer.transform(texts).toarray().astype(np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def dumps(self) -> bytes:
        return pickle.dumps(self.vectorizer)

    @classmethod
    def loads(cls, blob: bytes) -> "TfidfEmbedder":
        obj = cls()
        obj.vectorizer = pickle.loads(blob)  # noqa: S301 — только собственный файл индекса
        return obj


def make_embedder(offline: bool = False) -> Embedder:
    from .config import settings

    if offline or not settings.has_gemini:
        return TfidfEmbedder()
    return GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)
