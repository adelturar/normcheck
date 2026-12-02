import pytest

from normcheck.llm import GeminiLLM


def make(responses):
    """GeminiLLM, у которого сетевой вызов заменён очередью ответов/ошибок."""
    llm = GeminiLLM("fake-key", ["main", "backup"], sleep=lambda s: None)
    calls = []

    def fake_call(model, system, prompt, schema):
        calls.append(model)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    llm._call = fake_call
    return llm, calls


def test_retries_on_overload_then_succeeds():
    llm, calls = make([RuntimeError("503 UNAVAILABLE"), {"ok": 1}])
    assert llm.generate_json("s", "p", {}) == {"ok": 1}
    assert calls == ["main", "main"]


def test_falls_back_to_next_model():
    llm, calls = make([RuntimeError("503 UNAVAILABLE")] * 4 + [{"ok": 2}])
    assert llm.generate_json("s", "p", {}) == {"ok": 2}
    assert calls == ["main"] * 4 + ["backup"]
    assert llm.used_models == {"backup"}


def test_non_retryable_error_skips_to_next_model_immediately():
    llm, calls = make([RuntimeError("404 model not found"), {"ok": 3}])
    assert llm.generate_json("s", "p", {}) == {"ok": 3}
    assert calls == ["main", "backup"]


def test_gives_up_with_clear_error():
    llm, _ = make([RuntimeError("503 UNAVAILABLE")] * 8)
    with pytest.raises(RuntimeError, match="Gemini недоступен"):
        llm.generate_json("s", "p", {})
