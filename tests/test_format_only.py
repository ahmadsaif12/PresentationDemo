"""Output format follows the request EXACTLY.

- "show only in tabular form"           -> only tables, no charts/graphs
- "show in charts" / "show in graph"    -> only a chart, no table
- negated mentions ("not in graph or charts", "no chart", "not in tabular")
  are NOT requests for that output type
- explicit "chart and table"/"both"     -> both
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig


def msg(text):
    return [{"role": "user", "content": text}]


# ---------------- table-only ----------------

def test_table_only_phrases():
    for text in (
        "show only in tabular form",
        "monthly sales of X only in tabular form",
        "sirf table",
        "show in a table",
        "only table please",
        "tables me dikhao",
    ):
        assert app.table_only(msg(text)) is True, text
        assert app.chart_allowed(msg(text)) is False, text
        assert app.chart_only(msg(text)) is False, text


def test_table_only_with_negated_chart_mentions():
    # regression: chart words inside a NEGATED phrase must not count as a chart request
    for text in (
        "monthly sales only in tabular form not in graph or charts",
        "show monthly sales in tabular form not in chart",
        "show monthly sales in tabular form, no chart",
        "show monthly sales in tabular form without any chart",
        "show monthly sales in tabular form bina chart",
    ):
        assert app.table_only(msg(text)) is True, text
        assert app.chart_allowed(msg(text)) is False, text
        assert app.chart_only(msg(text)) is False, text


def test_table_only_blocks_make_chart_tool():
    names = {t["function"]["name"] for t in app.chat_tools_for(msg("show monthly sales in tabular form"))}
    assert "make_chart" not in names


def test_table_only_suppresses_charts_even_with_verified_data():
    messages = msg("show monthly sales in tabular form not in graph or charts") + [
        {"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}]}'},
    ]
    assert app._charts_with_fallback([], messages) == []


# ---------------- chart-only ----------------

def test_chart_only_phrases():
    for text in (
        "show in charts",
        "show monthly sales in charts",
        "show in graph",
        "show monthly sales in graph",
        "monthly sales in a bar diagram",
        "sirf chart",
        "only chart please",
    ):
        assert app.chart_only(msg(text)) is True, text
        assert app.chart_allowed(msg(text)) is True, text
        assert app.table_only(msg(text)) is False, text


def test_negated_chart_mention_is_not_chart_request():
    for text in ("not in chart", "not in charts", "not in graph or charts", "no chart", "without charts"):
        assert app.chart_allowed(msg(text)) is False, text
        assert app.chart_only(msg(text)) is False, text


def test_chart_only_scrubs_markdown_tables():
    text = "Monthly\n\n| Month | Total |\n|---|---|\n| August 2025 | 113.0 |\n\nchart follows"
    out = app.scrub_markdown_tables(text)
    assert "August 2025" not in out
    assert "chart follows" in out


def test_chart_only_sets_show_table_false():
    messages = msg("show monthly sales in graph") + [
        {"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}]}'},
    ]
    charts = app._charts_with_fallback([], messages)
    assert charts and charts[0].get("show_table") is False


# ---------------- explicit both ----------------

def test_explicit_both_keeps_chart_and_table():
    for text in ("show chart and table", "table and chart both", "chart + table", "show both chart and table"):
        assert app.table_only(msg(text)) is False, text
        assert app.chart_only(msg(text)) is False, text
        assert app.chart_allowed(msg(text)) is True, text


# ---------------- default (no format request) ----------------

def test_default_still_chart_plus_table():
    m = msg("monthly sales of Smart Digital And Electronics - Kanchanrup")
    assert app.table_only(m) is False
    assert app.chart_only(m) is False
    assert app.chart_allowed(m) is True


# ---------------- end-to-end ----------------

def _mock_client_with_data(answer_text, rows):
    """Model first calls run_sql (verified data), then answers `answer_text`."""
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="run_sql", arguments='{"query":"SELECT 1"}'),
    )
    tool_message = SimpleNamespace(
        tool_calls=[tool_call],
        content=None,
        model_dump=lambda: {"role": "assistant", "content": None},
    )
    final_message = SimpleNamespace(
        tool_calls=None,
        content=answer_text,
        model_dump=lambda: {"role": "assistant", "content": answer_text},
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=tool_message)]),
        SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
    ])
    return client, rows


def _patch_data_tools(monkeypatch, config, rows):
    tools = MagicMock()
    tools.run_sql.return_value = app.ToolResult(success=True, data=rows)
    monkeypatch.setattr(app, "data_tools", {config.id: tools})


@pytest.mark.asyncio
async def test_e2e_table_only_request_returns_no_charts(monkeypatch):
    config = CompanyConfig(id="test", name="Test Company")
    rows = [{"month": "2025-08", "total": 113.0}]
    answer = "| Month | Total Sales |\n|---|---|\n| August 2025 | 113.00 |"
    client, _ = _mock_client_with_data(answer, rows)
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    _patch_data_tools(monkeypatch, config, rows)

    result = await app.run_chat_completion(
        config, msg("show monthly sales only in tabular form not in graph or charts"), "session"
    )
    assert result["charts"] == []
    assert "August 2025" in result["answer"]


@pytest.mark.asyncio
async def test_e2e_chart_request_returns_chart_without_table(monkeypatch):
    config = CompanyConfig(id="test", name="Test Company")
    rows = [{"month": "2025-08", "total": 113.0}]
    answer = "Here:\n\n| Month | Total |\n|---|---|\n| August 2025 | 113.0 |\n\nsee chart"
    client, _ = _mock_client_with_data(answer, rows)
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    _patch_data_tools(monkeypatch, config, rows)

    result = await app.run_chat_completion(config, msg("show in graph"), "session")
    assert len(result["charts"]) == 1
    assert result["charts"][0]["show_table"] is False
    # markdown table must be scrubbed from the answer in chart-only mode
    assert "August 2025" not in result["answer"]


# ---------------- table-only output enforcement (not just no-charts) ----------------

def test_enforce_table_only_keeps_only_tables_and_scrubs_prose():
    answer = ("Monthly sales summary:\n\n| Month | Total Sales |\n|---|---|\n| August 2025 | 113.00 |\n"
              "\nThis indicates activity in August.\n\nWould you like a chart?")
    out = app.enforce_table_only(answer, msg("show in tabular form"))
    assert out == "| Month | Total Sales |\n|---|---|\n| August 2025 | 113.00 |"
    assert "summary" not in out and "Would you like" not in out


def test_enforce_table_only_synthesizes_verified_table_when_model_answers_prose():
    # regression: model answers prose/bullets; user asked ONLY tabular form
    answer = ("The time series for the ledger shows:\n\nJuly 2025: No transactions\n\n"
              "August 2025: 25,599.02\n\nThis indicates activity.")
    messages = msg("show monthly sales in tabular form") + [
        {"role": "tool", "content": '{"success": true, "data": [{"month": "August 2025", "total": 25599.02}]}'},
    ]
    out = app.enforce_table_only(answer, messages)
    assert out.startswith("| month | total |")
    assert "| August 2025 | 25,599.02 |" in out
    assert "This indicates" not in out


def test_enforce_table_only_does_not_fabricate_without_verified_data():
    answer = "No matching records were found."
    out = app.enforce_table_only(answer, msg("show in tabular form"))
    assert out == answer  # nothing verifiable -> no invented table


def test_synthesize_fallback_table_uses_verified_numbers_and_skips_totals():
    messages = [
        {"role": "tool", "content": '{"success": true, "data": ['
         '{"name": "A", "total": 10}, {"name": "B", "total": 4}, {"name": "TOTAL", "total": 14}]}'},
    ]
    table = app.synthesize_fallback_table(messages)
    assert table == "| name | total |\n| --- | --- |\n| A | 10.00 |\n| B | 4.00 |"


@pytest.mark.asyncio
async def test_e2e_tabular_form_model_prose_becomes_table_only(monkeypatch):
    config = CompanyConfig(id="test", name="Test Company")
    rows = [{"month": "August 2025", "total": 25599.02}]
    answer = "The time series shows:\n\nAugust 2025: 25,599.02\n\nNo other activity."
    client, _ = _mock_client_with_data(answer, rows)
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    _patch_data_tools(monkeypatch, config, rows)

    result = await app.run_chat_completion(
        config, msg("show monthly sales in tabular form"), "session"
    )
    assert result["answer"].startswith("|")  # table only
    assert "The time series" not in result["answer"]
    assert result["charts"] == []
