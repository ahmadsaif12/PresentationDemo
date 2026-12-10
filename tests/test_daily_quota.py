"""Daily question quota + administration approval.

Signed-in users may ask up to the daily limit (default 15, env
DAILY_QUESTION_LIMIT) questions per day. Once exhausted, /api/chat
refuses further questions until administration approves extra questions
(user asks via /api/quota/request; admin approves/rejects/sets limits via
/api/quota/*). Admins (local login user + ADMIN_USERS) are exempt and
are the only ones who can decide.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import app
from settings import CompanyConfig


def _req(username=""):
    headers = []
    if username:
        headers.append((b"authorization", f"Bearer {app.issue_session(username)}".encode()))
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers})


@pytest.fixture(autouse=True)
def _fresh_quota(monkeypatch):
    monkeypatch.setenv("DAILY_QUESTION_LIMIT", "15")
    monkeypatch.setattr(app, "LOCAL_LOGIN_USERNAME", "admin")
    monkeypatch.delenv("ADMIN_USERS", raising=False)
    app._quota_reset()
    yield
    app._quota_reset()


def test_status_defaults_and_admin_exempt():
    s = app._quota_status("ram")
    assert s["limit"] == 15 and s["used"] == 0 and s["remaining"] == 15
    assert s["effective_limit"] == 15 and s["exhausted"] is False and s["is_admin"] is False

    a = app._quota_status("admin")
    assert a["is_admin"] is True and a["effective_limit"] is None and a["exhausted"] is False

    # ADMIN_USERS env also confers administration.
    import os
    os.environ["ADMIN_USERS"] = "BossUser"
    try:
        assert app._is_admin_username("bossuser") is True
        assert app._is_admin_username("ram") is False
    finally:
        del os.environ["ADMIN_USERS"]


def test_consume_until_exhausted_then_noop():
    for _ in range(15):
        app._quota_consume("ram")
    s = app._quota_status("ram")
    assert s["used"] == 15 and s["remaining"] == 0 and s["exhausted"] is True
    app._quota_consume("ram")  # refused questions are not recorded
    assert app._quota_status("ram")["used"] == 15


def test_per_user_limit_and_grant_extend_effective_limit():
    app._quota_user_limits["ram"] = 2
    app._quota_consume("ram")
    app._quota_consume("ram")
    assert app._quota_status("ram")["exhausted"] is True
    req = app._quota_create_request("ram")
    assert app._quota_create_request("ram")["id"] == req["id"]  # idempotent while pending
    approved, status = app._quota_approve("ram", "admin", extra_questions=5, request_id=req["id"])
    assert approved["status"] == "approved" and approved["extra_questions"] == 5
    assert status["effective_limit"] == 7 and status["remaining"] == 5 and status["exhausted"] is False
    # Default grant (no explicit extra) = one full daily allowance.
    _, status2 = app._quota_approve("ram", "admin")
    assert status2["granted_extra"] == 7


def _chat_setup(monkeypatch, answer="ok"):
    config = CompanyConfig(id="default", name="Test Company")
    monkeypatch.setattr(app.settings_manager, "get_current", lambda: config)
    monkeypatch.setattr(app, "data_tools", {config.id: MagicMock()})
    monkeypatch.setattr(app, "chat_sessions", {})
    completion = AsyncMock(return_value={"answer": answer, "messages": [], "charts": [], "kpis": []})
    monkeypatch.setattr(app, "run_chat_completion", completion)
    return config, completion


@pytest.mark.asyncio
async def test_chat_blocked_after_limit_until_admin_approves(monkeypatch):
    monkeypatch.setenv("DAILY_QUESTION_LIMIT", "2")
    app._quota_reset()
    config, completion = _chat_setup(monkeypatch)
    ram = _req("ram")

    r1 = await app.chat(app.ChatMessage(message="q1", config_id="default"), http_request=ram)
    assert r1["answer"] == "ok" and r1["quota"]["used"] == 1 and r1["quota"]["remaining"] == 1
    r2 = await app.chat(app.ChatMessage(message="q2", config_id="default"), http_request=ram)
    assert r2["quota"]["used"] == 2 and r2["quota"]["exhausted"] is True

    # Third question: refused before the model runs and before it joins the session.
    r3 = await app.chat(app.ChatMessage(message="q3-blocked", config_id="default"), http_request=ram)
    assert r3["quota_exhausted"] is True and "Daily question limit reached" in r3["error"]
    assert completion.await_count == 2
    all_contents = [m["content"] for msgs in app.chat_sessions.values() for m in msgs]
    assert "q3-blocked" not in all_contents

    # User asks administration; non-admin cannot approve; admin can.
    asked = await app.quota_request(http_request=ram)
    assert asked["success"] is True and asked["request"]["status"] == "pending"
    with pytest.raises(HTTPException) as ei:
        await app.quota_approve(app.QuotaDecisionRequest(username="ram"), http_request=ram)
    assert ei.value.status_code == 403

    granted = await app.quota_approve(
        app.QuotaDecisionRequest(username="ram", extra_questions=3), http_request=_req("admin"))
    assert granted["success"] is True and granted["quota"]["effective_limit"] == 5

    r4 = await app.chat(app.ChatMessage(message="q4-after-approval", config_id="default"), http_request=ram)
    assert r4["answer"] == "ok" and r4["quota"]["used"] == 3


@pytest.mark.asyncio
async def test_failed_answers_do_not_consume_quota(monkeypatch):
    config, completion = _chat_setup(monkeypatch)
    completion.return_value = {"error": "provider boom"}
    ram = _req("ram")
    r = await app.chat(app.ChatMessage(message="q", config_id="default"), http_request=ram)
    assert "error" in r and r["quota"]["used"] == 0


@pytest.mark.asyncio
async def test_admin_endpoints_reject_and_set_limits(monkeypatch):
    ram, admin = _req("ram"), _req("admin")

    with pytest.raises(HTTPException) as ei:
        await app.quota_requests(http_request=ram)
    assert ei.value.status_code == 403

    await app.quota_request(http_request=ram)
    rejected = await app.quota_reject(app.QuotaDecisionRequest(username="ram"), http_request=admin)
    assert rejected["request"]["status"] == "rejected"

    limited = await app.quota_set_limit(
        app.QuotaLimitRequest(username="ram", limit=10), http_request=admin)
    assert limited["quota"]["limit"] == 10 and limited["user_limits"]["ram"] == 10
    glob = await app.quota_set_limit(app.QuotaLimitRequest(limit=20), http_request=admin)
    assert glob["global_limit"] == 20 and app._quota_status("other")["limit"] == 20

    with pytest.raises(HTTPException) as ei:
        await app.quota_set_limit(app.QuotaLimitRequest(limit=-1), http_request=admin)
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_me_returns_quota_and_admin_flag():
    me = await app.api_me(_req("ram"))
    assert me["username"] == "ram" and me["plan"] == "Free" and me["is_admin"] is False
    assert me["quota"]["remaining"] == 15
    adm = await app.api_me(_req("admin"))
    assert adm["is_admin"] is True and adm["quota"]["effective_limit"] is None
    with pytest.raises(HTTPException) as ei:
        await app.api_me(_req())
    assert ei.value.status_code == 401


@pytest.mark.asyncio
async def test_anonymous_direct_calls_are_not_counted(monkeypatch):
    """Internal/direct chat() calls (no session username) keep working
    beyond any limit — enforcement applies to signed-in browser users."""
    monkeypatch.setenv("DAILY_QUESTION_LIMIT", "1")
    app._quota_reset()
    config, completion = _chat_setup(monkeypatch)
    for i in range(3):
        r = await app.chat(app.ChatMessage(message=f"q{i}", config_id="default"))
        assert r["answer"] == "ok" and r["quota"] is None
    assert completion.await_count == 3
