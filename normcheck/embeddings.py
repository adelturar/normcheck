"""Эмбеддеры: Gemini (основной) и TF-IDF (офлайн-режим и тесты).

Оба возвращают L2-нормированные векторы, поэтому косинусное сходство
сводится к скалярному произведению: cos(a, b) = a·b / (|a||b|) = a·b.
"""
from __future__ import annotations

import pickle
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


class GeminiEmbedder:
    """Эмбеддинги через Gemini API.

    task_type различается для документов и запросов: модель кодирует их
    чуть по-разному, это улучшает качество поиска (асимметричный поиск).
    """

    def __init__(self, api_key: str, model: str, batch_size: int = 64):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.name = f"gemini:{model}"
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> None:  # обучать нечего
        pass

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self.batch_size],
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(e.values for e in resp.embeddings)
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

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
