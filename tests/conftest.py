from pathlib import Path

import pytest

from normcheck.embeddings import TfidfEmbedder
from normcheck.index import NormIndex
from normcheck.loaders import load_text
from normcheck.norms import split_clauses

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


class FakeLLM:
    """Подменяет Gemini в тестах: отвечает заранее заданными JSON."""

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def generate_json(self, system, prompt, schema):
        self.calls.append(prompt)
        return self.responder(system, prompt, schema)


@pytest.fixture
def demo_dir():
    return DEMO


@pytest.fixture
def demo_index():
    clauses = split_clauses(load_text(DEMO / "norms_demo.md"), source="Demo")
    return NormIndex.build(clauses, TfidfEmbedder())
