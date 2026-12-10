"""myoms login wiring tests.

Verify OUR server-side proxy + mapping + fail-closed success check with a
MOCKED myoms. NOTE: real myoms success shape is UNVERIFIED; these tests
prove our wiring, not that myoms accepts anything.
"""
import pytest
from unittest.mock import patch
from fastapi import HTTPException
import httpx

from app import (
    myoms_login,
    LoginRequest,
    _myoms_login_target,
    _myoms_login_form,
    _myoms_login_success,
    MYOMS_LOGIN_API,
)


# ---------- pure helpers ----------

def test_myoms_login_target_remaps_page_to_checkuser():
    assert _myoms_login_target("https://myoms.globaltechsolution.com.np/user/login") \
        == "https://myoms.globaltechsolution.com.np/User/CheckUser"
    assert _myoms_login_target("https://myoms.globaltechsolution.com.np/user/login/") \
        == "https://myoms.globaltechsolution.com.np/User/CheckUser"
    # already the real handler / any other URL left untouched
    assert _myoms_login_target("https://myoms.globaltechsolution.com.np/User/CheckUser") \
        == "https://myoms.globaltechsolution.com.np/User/CheckUser"
    assert _myoms_login_target("https://example.com/api/login") == "https://example.com/api/login"


def test_default_myoms_login_api_is_user_specified_url():
    assert MYOMS_LOGIN_API == "https://myoms.globaltechsolution.com.np/user/login"


def test_myoms_login_form_uses_myoms_field_names_nothing_hardcoded():
    form = _myoms_login_form("alice", "s3cret", None, "https://myoms.globaltechsolution.com.np/user/login")
    assert form["txtUserName"] == "alice"           # myoms name, NOT local 'UserName'
    assert form["txtUserPassword"] == "s3cret"      # myoms name, NOT local 'UserPws'
    assert form["UserType"] == "Administrator"      # myoms default
    assert form["txtLoginurl"] == "https://myoms.globaltechsolution.com.np/user/login"
    assert form["hidOmsClientInfo"] == "0"
    # no hardcoded credentials anywhere
    assert "alice" not in MYOMS_LOGIN_API and "s3cret" not in MYOMS_LOGIN_API


def test_myoms_login_form_custom_user_type():
    form = _myoms_login_form("bob", "pw", "Customer", "x")
    assert form["UserType"] == "Customer"


# ---------- _myoms_login_success: fail closed ----------

class _Resp:
    def __init__(self, status_code=200, json_data=None, text="", headers=None):
        self.status_code = status_code
        self._json = json_data
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


def test_success_json_flag_true():
    assert _myoms_login_success(_Resp(200, {"success": True}, headers={"content-type": "application/json"})) is True
    assert _myoms_login_success(_Resp(200, {"isSuccess": "true"}, headers={"content-type": "application/json"})) is True


def test_success_json_token():
    assert _myoms_login_success(_Resp(200, {"token": "abc"}, headers={"content-type": "application/json"})) is True


def test_fail_closed_cases():
    j = {"content-type": "application/json"}
    assert _myoms_login_success(_Resp(200, {"success": False}, headers=j)) is False
    assert _myoms_login_success(_Resp(200, {"success": True, "error": "x"}, headers=j)) is False
    assert _myoms_login_success(_Resp(200, {"message": "ok"}, headers=j)) is False          # unknown shape
    assert _myoms_login_success(_Resp(200, text="<html>...</html>", headers={"content-type": "text/html"})) is False  # myoms HTML
    assert _myoms_login_success(_Resp(500, text="Object reference...", headers={"content-type": "text/html"})) is False
    assert _myoms_login_success(_Resp(200, json_data=None, text="not json", headers=j)) is False
    assert _myoms_login_success(_Resp(302, text="", headers={})) is False  # myoms redirect not treated as verified


# ---------- /api/login endpoint (mocked myoms) ----------

def _mock_client(resp=None, exc=None, capture=None):
    class C:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, data=None, headers=None):
            if capture is not None:
                capture["url"] = url
                capture["data"] = data
                capture["headers"] = headers
            if exc is not None:
                raise exc
            return resp

    return C


@pytest.mark.asyncio
async def test_api_login_success_proxies_myoms_and_hides_secrets(monkeypatch):
    monkeypatch.setattr("app.MYOMS_LOGIN_REQUIRED", True)  # myoms verification enabled
    capture = {}
    resp = _Resp(200, {"success": True}, headers={"content-type": "application/json"})
    with patch("httpx.AsyncClient", _mock_client(resp=resp, capture=capture)):
        result = await myoms_login(LoginRequest(UserName="alice", UserPws="s3cret"))
    assert result["success"] is True and result["verified"] is True
    # posted to myoms real handler, form-encoded, myoms field names, nothing hardcoded
    assert capture["url"] == "https://myoms.globaltechsolution.com.np/User/CheckUser"
    assert capture["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert capture["data"]["txtUserName"] == "alice"
    assert capture["data"]["txtUserPassword"] == "s3cret"
    # password not echoed back
    assert "s3cret" not in str(result) and "UserPws" not in str(result)


@pytest.mark.asyncio
async def test_api_login_myoms_invalid_html_fails_closed():
    resp = _Resp(200, text="<html>login form again</html>", headers={"content-type": "text/html"})
    with patch("httpx.AsyncClient", _mock_client(resp=resp)):
        with pytest.raises(HTTPException) as ei:
            await myoms_login(LoginRequest(UserName="alice", UserPws="wrong"))
    assert ei.value.status_code == 401


@pytest.mark.asyncio
async def test_api_login_myoms_500_fails_closed():
    resp = _Resp(500, text="Object reference not set to an instance of an object.", headers={"content-type": "text/html"})
    with patch("httpx.AsyncClient", _mock_client(resp=resp)):
        with pytest.raises(HTTPException) as ei:
            await myoms_login(LoginRequest(UserName="alice", UserPws="wrong"))
    assert ei.value.status_code == 401


@pytest.mark.asyncio
async def test_api_login_myoms_unreachable_502(monkeypatch):
    monkeypatch.setattr("app.MYOMS_LOGIN_REQUIRED", True)  # myoms verification enabled
    with patch("httpx.AsyncClient", _mock_client(exc=httpx.ConnectError("nope"))):
        with pytest.raises(HTTPException) as ei:
            await myoms_login(LoginRequest(UserName="alice", UserPws="x"))
    assert ei.value.status_code == 502


@pytest.mark.asyncio
async def test_api_login_myoms_timeout_502(monkeypatch):
    monkeypatch.setattr("app.MYOMS_LOGIN_REQUIRED", True)  # myoms verification enabled
    with patch("httpx.AsyncClient", _mock_client(exc=httpx.TimeoutException("slow"))):
        with pytest.raises(HTTPException) as ei:
            await myoms_login(LoginRequest(UserName="alice", UserPws="x"))
    assert ei.value.status_code == 502


@pytest.mark.asyncio
async def test_api_login_empty_credentials_400():
    with pytest.raises(HTTPException) as ei:
        await myoms_login(LoginRequest(UserName="  ", UserPws="x"))
    assert ei.value.status_code == 400
    with pytest.raises(HTTPException) as ei:
        await myoms_login(LoginRequest(UserName="alice", UserPws=""))
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_api_login_local_hardcoded_when_myoms_not_required(monkeypatch):
    """Local hardcoded/env login works WITHOUT calling myoms when MYOMS_LOGIN_REQUIRED=false."""
    monkeypatch.setattr("app.MYOMS_LOGIN_REQUIRED", False)
    monkeypatch.setattr("app.LOCAL_LOGIN_USERNAME", "admin")
    monkeypatch.setattr("app.LOCAL_LOGIN_PASSWORD", "admin123")
    called = {"n": 0}

    class _Boom:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **k):
            called["n"] += 1
            raise AssertionError("myoms must not be called in local mode")

    with patch("httpx.AsyncClient", _Boom):
        ok = await myoms_login(LoginRequest(UserName="admin", UserPws="admin123"))
    assert ok["success"] is True and ok["verified"] is True
    assert called["n"] == 0                      # myoms never called
    assert "admin123" not in str(ok)             # password not echoed

    with pytest.raises(HTTPException) as ei:
        await myoms_login(LoginRequest(UserName="admin", UserPws="wrong"))
    assert ei.value.status_code == 401
