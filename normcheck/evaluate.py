"""Оценка качества на размеченном наборе.

labels.json — список эталонных замечаний:
  {"quote": "фрагмент текста проекта", "verdict": "violation", "clause": "4.2"}

Считаем две вещи:
1. Retrieval Recall@k — попал ли нужный пункт норм в top-k поиска.
   Работает и офлайн; показывает качество эмбеддингов и чанкинга.
2. Detection — precision / recall / F1 по нарушениям (нужен LLM).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .checker import Finding
from .index import NormIndex


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


@dataclass
class Label:
    quote: str
    verdict: str
    clause: str


def load_labels(path: str | Path) -> list[Label]:
    return [Label(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def retrieval_recall(index: NormIndex, labels: list[Label], k: int) -> dict:
    hits = []
    for lab in labels:
        found = [h.clause.id for h in index.search(lab.quote, k=k)]
        hits.append({"quote": lab.quote, "expected": lab.clause, "top_k": found,
                     "hit": lab.clause in found})
    recall = sum(h["hit"] for h in hits) / len(hits) if hits else 0.0
    return {"k": k, "recall_at_k": round(recall, 3), "details": hits}


def _match(finding: Finding, label: Label) -> bool:
    q, lq = _norm(finding.claim.quote), _norm(label.quote)
    return lq in q or q in lq


def detection_metrics(findings: list[Finding], labels: list[Label]) -> dict:
    gold = [l for l in labels if l.verdict == "violation"]
    predicted = [f for f in findings if f.verdict == "violation"]

    tp_labels = [l for l in gold if any(_match(f, l) for f in predicted)]
    fp = [f for f in predicted if not any(_match(f, l) for l in gold)]
    correct_clause = sum(
        any(_match(f, l) and f.clause_ref.endswith(f"п. {l.clause}") for f in predicted)
        for l in tp_labels)

    precision = (len(predicted) - len(fp)) / len(predicted) if predicted else 0.0
    recall = len(tp_labels) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "violations_gold": len(gold), "violations_predicted": len(predicted),
        "true_positives": len(tp_labels), "false_positives": len(fp),
        "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
        "clause_accuracy": round(correct_clause / len(tp_labels), 3) if tp_labels else 0.0,
        "missed": [l.quote for l in gold if l not in tp_labels],
        "false_alarms": [f.claim.quote for f in fp],
    }
