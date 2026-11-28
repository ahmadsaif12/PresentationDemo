"""Every data answer must render a chart (bar diagram preferred) plus a table.

make_chart is always available, the system prompt requires chart + table, and
when the model answers from verified tool output without calling make_chart a
server-side fallback bar chart is synthesized from the tool's own numbers.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from settings import CompanyConfig


def test_make_chart_available_for_any_question_unless_table_only():
    plain = [{"role": "user", "content": "hi"}]
    amount = [{"role": "user", "content": "Sirf amount batao"}]
    chart = [{"role": "user", "content": "Show monthly sales of SANJAY in charts"}]
    other_data = [{"role": "user", "content": "trial balance as of today"}]

    for messages in (plain, amount, chart, other_data):
        names = {tool["function"]["name"] for tool in app.chat_tools_for(messages)}
        assert "make_chart" in names

    # explicit table-only request -> no chart tool, table only
    table_only = [{"role": "user", "content": "show monthly records in tabular form"}]
    names = {tool["function"]["name"] for tool in app.chat_tools_for(table_only)}
    assert "make_chart" not in names
    assert app.chart_allowed(table_only) is False
    # but explicit chart request wins
    table_and_chart = [{"role": "user", "content": "table and chart both"}]
    assert app.chart_allowed(table_and_chart) is True


@pytest.mark.asyncio
async def test_fallback_bar_chart_from_verified_tool_output(monkeypatch):
    """Model answers without make_chart -> chart + numbers still come from tool output."""
    config = CompanyConfig(id="test", name="Test Company")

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
        content="Monthly sales table ...",
        model_dump=lambda: {"role": "assistant", "content": "Monthly sales table ..."},
    )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=tool_message)]),
        SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
    ])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    rows = [
        {"month": "2025-08", "total": 113.0},
        {"month": "2025-09", "total": 0.0},
        {"month": "2025-10", "total": 45.5},
    ]
    tools = MagicMock()
    tools.run_sql.return_value = app.ToolResult(success=True, data=rows)
    monkeypatch.setattr(app, "data_tools", {config.id: tools})

    result = await app.run_chat_completion(
        config, [{"role": "user", "content": "monthly sales of SANJAY in charts"}], "session"
    )

    charts = result["charts"]
    assert len(charts) == 1
    chart = charts[0]
    assert chart["type"] == "bar"
    assert chart["labels"] == ["2025-08", "2025-09", "2025-10"]
    assert chart["series"][0]["data"] == [113.0, 0.0, 45.5]  # copied from tool output, not invented


@pytest.mark.asyncio
async def test_model_made_chart_is_kept_and_no_fallback_added(monkeypatch):
    config = CompanyConfig(id="test", name="Test Company")

    chart_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="make_chart",
            arguments=(
                '{"chart_type":"bar","title":"Monthly Sales","labels":["August 2025"],'
                '"series":[{"name":"Total Sales","data":[113.0]}]}'
            ),
        ),
    )
    chart_tool_message = SimpleNamespace(
        tool_calls=[chart_call],
        content=None,
        model_dump=lambda: {"role": "assistant", "content": None},
    )
    final_message = SimpleNamespace(
        tool_calls=None,
        content="Table ...",
        model_dump=lambda: {"role": "assistant", "content": "Table ..."},
    )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=chart_tool_message)]),
        SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
    ])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    tools = MagicMock()
    monkeypatch.setattr(app, "data_tools", {config.id: tools})
    real_tools = app.DataTools.__new__(app.DataTools)
    tools.make_chart.side_effect = lambda *a: app.DataTools.make_chart(real_tools, *a)

    result = await app.run_chat_completion(
        config, [{"role": "user", "content": "monthly sales chart"}], "session"
    )

    assert len(result["charts"]) == 1
    assert result["charts"][0]["title"] == "Monthly Sales"
    assert result["charts"][0]["series"][0]["data"] == [113.0]


def test_no_fallback_chart_without_chartable_data():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": '{"success": true, "data": {"answer": "no numbers"}}'},
        {"role": "tool", "content": '{"success": false, "data": [{"name": "x", "total": 5}]}'},
    ]
    assert app.synthesize_fallback_chart(messages) is None


def test_fallback_uses_only_successful_tool_results_and_verified_numbers():
    messages = [
        {"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}, {"name": "B", "total": 4}]}'},
    ]
    chart = app.synthesize_fallback_chart(messages)
    assert chart == {
        "type": "bar",
        "title": "Total by Name",
        "labels": ["A", "B"],
        "series": [{"name": "Total", "data": [10.0, 4.0]}],
    }


def test_fallback_skips_total_rows():
    messages = [
        {"role": "tool", "content": '{"success": true, "data": ['
         '{"name": "A", "total": 10}, {"name": "B", "total": 4}, {"name": "TOTAL", "total": 14}]}'},
    ]
    chart = app.synthesize_fallback_chart(messages)
    assert chart["labels"] == ["A", "B"]
    assert chart["series"][0]["data"] == [10.0, 4.0]


def test_fallback_emits_one_chart_per_verified_result_multi_question():
    messages = [
        {"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}]}'},
        {"role": "tool", "content": '{"success": true, "data": [{"name": "B", "total": 4}]}'},
    ]
    charts = app.synthesize_fallback_charts(messages)
    assert len(charts) == 2
    assert charts[0]["labels"] == ["A"] and charts[1]["labels"] == ["B"]
    # ordering preserved; duplicates removed
    messages.append({"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}]}'})
    assert len(app.synthesize_fallback_charts(messages)) == 2


def test_scrub_chart_json_from_answer_removes_raw_chart_blocks():
    text = (
        "Monthly table:\n\n| Month | Total |\n|---|---|\n| August 2025 | 113.0 |\n\n"
        "To visualize this data, we can create a line chart. Here's the configuration for the chart:\n\n"
        '{\n  "chart_type": "line",\n  "title": "Net Sales for SANJAY",\n'
        '  "labels": ["2025-01","2025-08"],\n'
        '  "series": [{"color": "#1f77b4","data": [0.0,113.0],"name":"Net Sales"}]\n}\n'
        "This chart will show the net sales trend."
    )
    out = app.scrub_chart_json_from_answer(text)
    assert "chart_type" not in out
    assert '"series"' not in out
    assert "August 2025" in out and "113.0" in out          # table preserved
    assert "This chart will show the net sales trend." in out  # prose preserved
    # fenced ```json chart block also removed
    fenced = "answer\n```json\n{\"chart_type\":\"bar\",\"labels\":[\"a\"],\"series\":[{\"name\":\"x\",\"data\":[1]}]}\n```\ndone"
    out2 = app.scrub_chart_json_from_answer(fenced)
    assert "chart_type" not in out2 and "answer" in out2 and "done" in out2


def test_chart_only_request_suppresses_table():
    msg = [{"role": "user", "content": "show monthly charts of SANJAY sirf chart, no table"}]
    assert app.chart_only(msg) is True
    assert app.chart_allowed(msg) is True
    # markdown table stripped from answer when chart-only
    text = "Monthly\n\n| Month | Total |\n|---|---|\n| August 2025 | 113.0 |\n\nchart follows"
    assert "August 2025" not in app.scrub_markdown_tables(text)
    assert "chart follows" in app.scrub_markdown_tables(text)
    # synthesized chart marked show_table=false when chart-only
    msg2 = [{"role": "user", "content": "only chart please, no table"}]
    msgs = msg2 + [{"role": "tool", "content": '{"success": true, "data": [{"name": "A", "total": 10}]}'}]
    charts = app._charts_with_fallback([], msgs)
    assert charts and charts[0].get("show_table") is False
