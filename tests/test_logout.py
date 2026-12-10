"""Logout: POST /api/logout clears the httpOnly session cookie."""

from fastapi import Response
import pytest

import app


@pytest.mark.asyncio
async def test_logout_clears_session_cookie():
    resp = Response()
    out = await app.logout(resp)
    assert out["success"] is True
    set_cookie = resp.headers.get("set-cookie", "")
    assert "session=" in set_cookie
    assert "Max-Age=0" in set_cookie or "1970" in set_cookie
