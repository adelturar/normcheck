"""Векторный индекс пунктов норм.

Сознательно без внешней векторной БД: для сотен–тысяч пунктов
матрица numpy и скалярное произведение работают за миллисекунды,
а логика поиска видна целиком (точный KNN по косинусному сходству).
Для миллионов векторов здесь можно подключить pgvector/FAISS (ANN-поиск).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import Embedder, GeminiEmbedder, TfidfEmbedder
from .norms import Clause


@dataclass
class Hit:
    clause: Clause
    score: float  # косинусное сходство, [-1, 1]


class NormIndex:
    def __init__(self, clauses: list[Clause], vectors: np.ndarray, embedder: Embedder):
        if len(clauses) != len(vectors):
            raise ValueError("Число пунктов и векторов не совпадает")
        self.clauses = clauses
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(cls, clauses: list[Clause], embedder: Embedder) -> "NormIndex":
        if not clauses:
            raise ValueError("Не найдено ни одного пункта норм — проверьте входной файл")
        texts = [c.embedding_text() for c in clauses]
        embedder.fit(texts)
        return cls(clauses, embedder.embed_documents(texts), embedder)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self.embedder.embed_query(query)
        scores = self.vectors @ q                      # косинус для нормированных векторов
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]      # O(n) вместо полной сортировки
        top = top[np.argsort(-scores[top])]
        return [Hit(self.clauses[i], float(scores[i])) for i in top]

    # --- сохранение -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        meta = {"embedder": self.embedder.name,
                "clauses": [c.to_dict() for c in self.clauses]}
        (d / "clauses.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        if isinstance(self.embedder, TfidfEmbedder):
            (d / "tfidf.pkl").write_bytes(self.embedder.dumps())

    @classmethod
    def load(cls, directory: str | Path) -> "NormIndex":
        from .config import settings

        d = Path(directory)
        meta = json.loads((d / "clauses.json").read_text(encoding="utf-8"))
        clauses = [Clause(**c) for c in meta["clauses"]]
        name = meta["embedder"]
        if name == TfidfEmbedder.name:
            embedder: Embedder = TfidfEmbedder.loads((d / "tfidf.pkl").read_bytes())
        elif name.startswith("gemini:"):
            if not settings.has_gemini:
                raise RuntimeError("Индекс построен на Gemini-эмбеддингах — нужен GEMINI_API_KEY")
            embedder = GeminiEmbedder(settings.gemini_api_key, name.split(":", 1)[1])
        else:
            raise ValueError(f"Неизвестный эмбеддер в индексе: {name}")
        return cls(clauses, np.load(d / "vectors.npy"), embedder)
