"""Repeated questions are served from the in-memory chat cache.

Same config + same conversation history (normalized) -> previous verified
answer, no second LLM call. Errors are never cached, file exports are
never cached, TTL expiry and per-config clearing (data reload) work.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig


def _final(content):
    msg = SimpleNamespace(
        tool_calls=None, content=content,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _setup(monkeypatch, config, answers):
    tools = MagicMock()
    tools.export_table.return_value = app.ToolResult(
        success=True,
        data={"format": "csv", "content": "YSxj", "filename": "export_test.csv"},
    )
    monkeypatch.setattr(app, "data_tools", {config.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[_final(a) for a in answers]
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    return tools, client


JOKE = [{"role": "user", "content": "tell me a joke"}]


@pytest.mark.asyncio
async def test_repeated_question_served_from_cache(monkeypatch):
    config = CompanyConfig(id="cache_test_a", name="Cache A")
    _, client = _setup(monkeypatch, config, ["Joke one", "Joke two"])

    r1 = await app.run_chat_completion(config, list(JOKE), "s1")
    r2 = await app.run_chat_completion(config, list(JOKE), "s1")

    assert r1["answer"] == "Joke one"
    assert r2["answer"] == "Joke one"  # cached; mock's second answer unused
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_repeat_after_intervening_turns_still_hits(monkeypatch):
    """Same standalone question later in the same chat -> cache hit.

    (Regression: keying on full history made every repeat in an ongoing
    conversation miss, so responses stayed slow despite the cache.)
    """
    config = CompanyConfig(id="cache_test_repeat", name="Cache R")
    _, client = _setup(monkeypatch, config, ["Joke one", "Joke two"])

    await app.run_chat_completion(config, list(JOKE), "s1")
    later = JOKE + [
        {"role": "assistant", "content": "Joke one"},
        {"role": "user", "content": "what is the capital of Nepal?"},
        {"role": "assistant", "content": "Kathmandu"},
        {"role": "user", "content": "tell me a joke"},
    ]
    r2 = await app.run_chat_completion(config, later, "s1")

    assert r2["answer"] == "Joke one"
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_repeat_normalizes_case_and_punctuation(monkeypatch):
    config = CompanyConfig(id="cache_test_b", name="Cache B")
    _, client = _setup(monkeypatch, config, ["Joke one", "Joke two"])

    await app.run_chat_completion(config, list(JOKE), "s1")
    r = await app.run_chat_completion(
        config, [{"role": "user", "content": "Tell me a joke?"}], "s2"
    )

    assert r["answer"] == "Joke one"
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_different_followup_history_misses_cache(monkeypatch):
    config = CompanyConfig(id="cache_test_c", name="Cache C")
    _, client = _setup(monkeypatch, config, ["Joke one", "Joke two"])

    await app.run_chat_completion(config, list(JOKE), "s1")
    followup = JOKE + [
        {"role": "assistant", "content": "Joke one"},
        {"role": "user", "content": "another one please"},
    ]
    r = await app.run_chat_completion(config, followup, "s1")

    assert r["answer"] == "Joke two"
    assert client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_errors_are_not_cached(monkeypatch):
    config = CompanyConfig(id="cache_test_d", name="Cache D")
    tools = MagicMock()
    monkeypatch.setattr(app, "data_tools", {config.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[Exception("Error code: 500 - boom"), _final("Recovered")]
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    r1 = await app.run_chat_completion(config, list(JOKE), "s1")
    r2 = await app.run_chat_completion(config, list(JOKE), "s1")

    assert "error" in r1
    assert r2["answer"] == "Recovered"
    assert client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_clear_by_config_only_drops_that_config(monkeypatch):
    cfg_a = CompanyConfig(id="cache_test_e1", name="A")
    cfg_b = CompanyConfig(id="cache_test_e2", name="B")
    tools = MagicMock()
    monkeypatch.setattr(app, "data_tools", {cfg_a.id: tools, cfg_b.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        _final("Answer A"), _final("Answer B"), _final("Answer A fresh"),
    ])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    await app.run_chat_completion(cfg_a, list(JOKE), "s")
    await app.run_chat_completion(cfg_b, list(JOKE), "s")
    assert client.chat.completions.create.await_count == 2

    # Simulate A's data reload: only A's cached answers go stale.
    app._chat_cache_clear(cfg_a.id)

    rb = await app.run_chat_completion(cfg_b, list(JOKE), "s")
    assert rb["answer"] == "Answer B"
    assert client.chat.completions.create.await_count == 2  # B still cached

    ra = await app.run_chat_completion(cfg_a, list(JOKE), "s")
    assert ra["answer"] == "Answer A fresh"
    assert client.chat.completions.create.await_count == 3


@pytest.mark.asyncio
async def test_ttl_expiry_forces_fresh_call(monkeypatch):
    monkeypatch.setattr(app, "_CHAT_CACHE_TTL", -1)  # entries expire instantly
    config = CompanyConfig(id="cache_test_f", name="Cache F")
    _, client = _setup(monkeypatch, config, ["Joke one", "Joke two"])

    r1 = await app.run_chat_completion(config, list(JOKE), "s")
    r2 = await app.run_chat_completion(config, list(JOKE), "s")

    assert r1["answer"] == "Joke one"
    assert r2["answer"] == "Joke two"
    assert client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_large_answers_not_cached(monkeypatch):
    """Huge deterministic answers (all-accounts ledger) skip the cache."""
    config = CompanyConfig(id="cache_test_h", name="Cache H")
    big = {"answer": "x" * 200_001, "messages": [], "charts": [], "kpis": []}
    inner = AsyncMock(return_value=dict(big))
    monkeypatch.setattr(app, "_run_chat_completion_llm", inner)

    r1 = await app.run_chat_completion(config, list(JOKE), "s")
    r2 = await app.run_chat_completion(config, list(JOKE), "s")

    assert r1["answer"] == r2["answer"]
    assert inner.await_count == 2  # regenerated, not served from cache


@pytest.mark.asyncio
async def test_export_responses_are_not_cached(monkeypatch):
    config = CompanyConfig(id="cache_test_g", name="Cache G")
    tools, _ = _setup(monkeypatch, config, [])
    table = "| Month | Total |\n|---|---|\n| Ashadh | 1.00 |"
    msgs = [
        {"role": "assistant", "content": table},
        {"role": "user", "content": "Export"},
    ]

    r1 = await app.run_chat_completion(config, list(msgs), "s")
    r2 = await app.run_chat_completion(config, list(msgs), "s")

    assert r1.get("export") and r2.get("export")
    assert tools.export_table.call_count == 2  # regenerated each time
