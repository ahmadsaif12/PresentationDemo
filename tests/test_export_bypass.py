"""A bare typed "Export" must never go through the LLM.

Regression: typing just "Export" in chat sent the full system prompt +
tool definitions + max_tokens=4000 to the provider, which pre-checks
the maximum cost against available credits and rejected it with
``402 - maximum cost exceeds your available credits`` before any export
could happen. Exporting the last shown table needs no model at all:
the server (and the UI) short-circuit it via the export tool directly.

Also covers the 402 retry ladder in _create_chat_completion.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig


def _config():
    return CompanyConfig(id="test", name="Test Company")


def _patch(monkeypatch, config):
    """Tools mock + an LLM client that fails the test if it is ever called."""
    tools = MagicMock()
    tools.export_table.return_value = app.ToolResult(
        success=True,
        data={"format": "csv", "content": "YSxj", "filename": "export_test.csv"},
    )
    monkeypatch.setattr(app, "data_tools", {config.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for a bare export")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    return tools


_TABLE = "| Month | Total |\n|---|---|\n| August 2025 | 113.00 |"


def test_export_only_format_phrases():
    assert app._export_only_format("Export") == ""
    assert app._export_only_format("export please") == ""
    assert app._export_only_format("export this table") == ""
    assert app._export_only_format("export as xlsx") == "xlsx"
    assert app._export_only_format("Export this report as excel") == "xlsx"
    assert app._export_only_format("download csv") == "csv"
    assert app._export_only_format("upar wali report export karo") == ""
    # A new data question that merely names a format is NOT a bare export.
    assert app._export_only_format("export sales data as xlsx") is None
    assert app._export_only_format("show monthly sales in excel") is None
    assert app._export_only_format("what is my total sales?") is None
    assert app._export_only_format("") is None


@pytest.mark.asyncio
async def test_bare_export_bypasses_llm_and_exports_last_table(monkeypatch):
    config = _config()
    tools = _patch(monkeypatch, config)

    result = await app.run_chat_completion(config, [
        {"role": "user", "content": "show monthly sales in tabular form"},
        {"role": "assistant", "content": _TABLE},
        {"role": "user", "content": "Export"},
    ], "session")

    assert "error" not in result
    assert result["export"]["filename"] == "export_test.csv"
    # Last assistant table parsed into rows and exported as csv (default).
    tools.export_table.assert_called_once_with(
        [{"Month": "August 2025", "Total": "113.00"}], "csv"
    )


@pytest.mark.asyncio
async def test_export_as_excel_uses_xlsx_format(monkeypatch):
    config = _config()
    tools = _patch(monkeypatch, config)

    result = await app.run_chat_completion(config, [
        {"role": "assistant", "content": _TABLE},
        {"role": "user", "content": "Export as excel"},
    ], "session")

    assert result["export"]["filename"] == "export_test.csv"
    assert tools.export_table.call_args.args[1] == "xlsx"


@pytest.mark.asyncio
async def test_bare_export_without_table_does_not_call_llm(monkeypatch):
    config = _config()
    tools = _patch(monkeypatch, config)

    result = await app.run_chat_completion(config, [
        {"role": "user", "content": "Export"},
    ], "session")

    assert "error" not in result
    assert "No table to export yet" in result["answer"]
    tools.export_table.assert_not_called()


class _FakeCompletions:
    """Records max_tokens per call; fails with 402 above a token ceiling."""

    def __init__(self, ceiling):
        self.ceiling = ceiling
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs.get("max_tokens"))
        if kwargs.get("max_tokens", 0) > self.ceiling:
            raise Exception("Error code: 402 - maximum cost exceeds your available credits")
        return {"ok": True, "max_tokens": kwargs.get("max_tokens")}


@pytest.mark.asyncio
async def test_completion_402_ladder_walks_down_below_1000():
    """402 at 4000 and at 1000 (prompt-heavy request): retry lands at 256."""
    completions = _FakeCompletions(ceiling=256)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    result = await app._create_chat_completion(
        client, model="m", messages=[], max_tokens=4000
    )

    assert result == {"ok": True, "max_tokens": 256}
    assert completions.calls == [4000, 1000, 256]


def test_provider_error_explains_402_credits():
    text = app._provider_error(
        Exception("Error code: 402 - maximum cost exceeds your available credits")
    )
    assert "402" in text
    assert "credits" in text
    assert "Export" in text
