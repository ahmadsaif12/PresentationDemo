"""Shared test fixtures.

Chat answers are cached in-process (app._CHAT_CACHE); clear it around
every test so mocked-LLM tests stay isolated and deterministic. Tests
that specifically exercise the cache clear it themselves mid-test and
re-populate it as needed.
"""

import pytest

import app


@pytest.fixture(autouse=True)
def _clear_chat_cache():
    app._chat_cache_clear()
    yield
    app._chat_cache_clear()
