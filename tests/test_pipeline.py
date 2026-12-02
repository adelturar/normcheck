import re

import numpy as np

from normcheck.checker import check_claim, check_document
from normcheck.evaluate import detection_metrics, load_labels, retrieval_recall
from normcheck.extract import Claim, extract_claims, extract_claims_heuristic
from normcheck.index import NormIndex
from normcheck.loaders import load_text

from .conftest import FakeLLM


def test_vectors_are_normalized(demo_index):
    assert np.allclose(np.linalg.norm(demo_index.vectors, axis=1), 1.0, atol=1e-5)


def test_search_finds_relevant_clause(demo_index):
    hits = demo_index.search("щиток установлен в санузле", k=3)
    assert "6.1" in [h.clause.id for h in hits]
    assert hits[0].score >= hits[-1].score


def test_index_roundtrip(tmp_path, demo_index):
    demo_index.save(tmp_path)
    loaded = NormIndex.load(tmp_path)
    q = "алюминиевые жилы"
    assert [h.clause.id for h in loaded.search(q)] == [h.clause.id for h in demo_index.search(q)]


def test_retrieval_recall_on_demo(demo_index, demo_dir):
    res = retrieval_recall(demo_index, load_labels(demo_dir / "labels.json"), k=4)
    assert res["recall_at_k"] >= 0.9


def test_heuristic_does_not_split_on_abbreviation():
    claims = extract_claims_heuristic("Объект: дом, г. Астана, этажей 9. Кабель 3х1,5 мм² медный.")
    assert claims[0].text.startswith("Объект: дом, г. Астана")


def test_llm_claims_with_fake_quotes_are_dropped():
    doc = "Щиток установлен в санузле на высоте 1,6 м."
    llm = FakeLLM(lambda *a: [
        {"text": "Щиток в санузле", "quote": "Щиток установлен в санузле", "topic": "щиток"},
        {"text": "Выдумка", "quote": "Кабель проложен по потолку", "topic": "кабель"},
    ])
    claims = extract_claims(doc, llm)
    assert [c.text for c in claims] == ["Щиток в санузле"]
    assert claims[0].id == "C01"


def test_verdict_with_clause_outside_context_is_downgraded(demo_index):
    claim = Claim("C01", "Щиток в санузле", "Щиток установлен в санузле", "размещение щитка")
    llm = FakeLLM(lambda *a: {"verdict": "violation", "clause_id": "99.9",
                              "explanation": "x", "confidence": 0.9})
    f = check_claim(claim, demo_index, llm)
    assert f.verdict == "insufficient_data"


def _oracle(labels):
    """Фейковая LLM, которая «знает» разметку — проверяет связку пайплайна и метрик."""
    def respond(system, prompt, schema):
        if schema["type"] == "array":
            return []
        quote = re.search(r"«(.+?)»", prompt).group(1)
        for lab in labels:
            if lab.quote in quote or quote in lab.quote:
                return {"verdict": lab.verdict, "clause_id": lab.clause,
                        "explanation": "ok", "confidence": 1.0}
        return {"verdict": "not_applicable", "clause_id": "", "explanation": "", "confidence": 0.5}
    return respond


def test_end_to_end_metrics(demo_index, demo_dir):
    labels = load_labels(demo_dir / "labels.json")
    claims = extract_claims_heuristic(load_text(demo_dir / "project_demo.md"))
    findings = check_document(claims, demo_index, FakeLLM(_oracle(labels)), k=4)
    m = detection_metrics(findings, labels)
    assert m["violations_gold"] == 5
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["clause_accuracy"] == 1.0
    assert findings[0].verdict == "violation"  # нарушения идут первыми в отчёте
