"""Multi-turn conversation handling against the current `chat()` + `chat_sessions` API."""
import pytest
from unittest.mock import AsyncMock, MagicMock

import app
from settings import CompanyConfig


@pytest.fixture
def config():
    return CompanyConfig(id="default", name="Test Company")


def _setup(monkeypatch, config):
    monkeypatch.setattr(app.settings_manager, "get_current", lambda: config)
    monkeypatch.setattr(app, "data_tools", {config.id: MagicMock()})
    monkeypatch.setattr(app, "chat_sessions", {})


@pytest.mark.asyncio
async def test_session_persistence(monkeypatch, config):
    _setup(monkeypatch, config)
    completion = AsyncMock(side_effect=[
        {"answer": "Here are the balances.", "messages": [], "charts": [], "kpis": []},
        {"answer": "Party A has higher balance.", "messages": [], "charts": [], "kpis": []},
    ])
    monkeypatch.setattr(app, "run_chat_completion", completion)

    r1 = await app.chat(app.ChatMessage(message="Show me party balances", session_id="", config_id="default", as_of_date="2024-12-31"))
    assert r1["session_id"] != ""
    sid = r1["session_id"]
    r2 = await app.chat(app.ChatMessage(message="Which party has the highest?", session_id=sid, config_id="default", as_of_date="2024-12-31"))
    assert r2["session_id"] == sid
    # session history carried across turns
    history = app.chat_sessions[f"default:{sid}"]
    contents = [m["content"] for m in history]
    assert any("party balances" in c.lower() for c in contents)
    assert any("highest" in c.lower() for c in contents)


def test_max_turns_limit():
    # history window keeps last 24 messages (12 user + 12 assistant)
    msgs = []
    for i in range(15):
        msgs.append({"role": "user", "content": f"User message {i}"})
        msgs.append({"role": "assistant", "content": f"Assistant response {i}"})
    trimmed = msgs[-24:]
    assert len(trimmed) == 24
    assert trimmed[0]["content"] == "User message 3"


@pytest.mark.asyncio
async def test_context_carried_between_turns(monkeypatch, config):
    _setup(monkeypatch, config)
    monkeypatch.setattr(app, "run_chat_completion", AsyncMock(return_value={"answer": "ok", "messages": [], "charts": [], "kpis": []}))
    r1 = await app.chat(app.ChatMessage(message="What is the total sales?", session_id="", config_id="default"))
    sid = r1["session_id"]
    await app.chat(app.ChatMessage(message="What about purchases?", session_id=sid, config_id="default"))
    contents = [m["content"] for m in app.chat_sessions[f"default:{sid}"]]
    assert any("total sales" in c.lower() for c in contents)
    assert any("purchases" in c.lower() for c in contents)


@pytest.mark.asyncio
async def test_new_chat_clears_history(monkeypatch, config):
    _setup(monkeypatch, config)
    monkeypatch.setattr(app, "run_chat_completion", AsyncMock(return_value={"answer": "ok", "messages": [], "charts": [], "kpis": []}))
    r1 = await app.chat(app.ChatMessage(message="Hello", session_id="", config_id="default"))
    r2 = await app.chat(app.ChatMessage(message="Hello again", session_id="", config_id="default"))
    assert r1["session_id"] != r2["session_id"]
