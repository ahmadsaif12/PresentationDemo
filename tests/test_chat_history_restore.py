"""Restoring a saved sidebar chat rebuilds server-side session history.

Sessions are keyed per API (config id) + session id.
"""

import pytest

import app


@pytest.mark.asyncio
async def test_restore_chat_rebuilds_session(monkeypatch):
    sessions = {}
    monkeypatch.setattr(app, "chat_sessions", sessions)

    request = app.ChatRestoreRequest(
        session_id="sess-1",
        config_id="cfg-1",
        messages=[
            {"role": "user", "content": "Monthly sales of SANJAY"},
            {"role": "assistant", "content": "Total 113.0 for August 2025", "charts": [{"type": "bar"}]},
            {"role": "tool", "content": "{\"success\": true}"},          # ignored
            {"role": "assistant", "content": ""},                        # ignored
            {"role": "user", "content": "aur September?"},
        ],
    )

    result = await app.restore_chat(request)

    assert result["success"] is True
    assert result["session_id"] == "sess-1"
    # only plain user/assistant text, charts/tool noise dropped
    assert sessions["cfg-1:sess-1"] == [
        {"role": "user", "content": "Monthly sales of SANJAY"},
        {"role": "assistant", "content": "Total 113.0 for August 2025"},
        {"role": "user", "content": "aur September?"},
    ]
    assert result["message_count"] == 3


@pytest.mark.asyncio
async def test_restore_chat_trims_to_24_and_generates_id(monkeypatch):
    sessions = {}
    monkeypatch.setattr(app, "chat_sessions", sessions)

    messages = [{"role": "user", "content": f"q{i}"} for i in range(30)]
    result = await app.restore_chat(
        app.ChatRestoreRequest(session_id="", config_id="cfg-1", messages=messages))

    assert result["session_id"]  # generated
    sid = result["session_id"]
    assert len(sessions[f"cfg-1:{sid}"]) == 24
    assert sessions[f"cfg-1:{sid}"][0]["content"] == "q6"  # last 24 kept


@pytest.mark.asyncio
async def test_session_key_scopes_by_config():
    assert app._session_key("cfg-a", "s1") == "cfg-a:s1"
    # Same session id under a different API is a different session.
    assert app._session_key("cfg-b", "s1") != app._session_key("cfg-a", "s1")
