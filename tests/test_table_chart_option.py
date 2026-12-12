"""Every chartable table gets a Chart button (Bar/Line/Pie) in its toolbar.

Frontend-only: the graph is built from the numbers already displayed in
the table (through the existing renderChart), so tabulated data can be
viewed as a chart without a new LLM/backend call. Balance Sheet tables
keep their message-level toggle and are excluded here.
"""

from pathlib import Path

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"


def _html():
    return INDEX_HTML.read_text(encoding="utf-8")


def test_table_chart_button_and_types_exist():
    html = _html()
    assert "initTableChartView" in html
    assert "tableChartData" in html
    assert "View this table as a chart (Bar / Line / Pie)" in html
    for chart_type in ("'bar'", "'line'", "'pie'"):
        assert chart_type in html


def test_chart_view_uses_displayed_numbers_only():
    html = _html()
    # Built from the rendered table cells, reusing the existing SVG chart
    # renderer without duplicating its data table underneath.
    assert "renderChart({" in html
    assert "show_table: false" in html
    # The button is added only when the table has a numeric column.
    assert "if (!tableChartData(table)) return;" in html


def test_chart_button_skips_special_tables():
    html = _html()
    # Balance Sheet already has a message-level Table/Chart toggle; chart
    # cards contain their own data tables; the detailed ledger report is
    # transaction rows, not chart series.
    assert "wrap.classList.contains('bs-report')" in html
    assert "table.closest('.chart')" in html
    assert "wrap.classList.contains('ledger-report')" in html
    # Monthly Ledger month rows chart naturally (e.g. Closing trend), so
    # they are NOT excluded; only the number-less banner row is left out.
    assert "wrap.classList.contains('monthly-ledger')) return" not in html
    assert "ledger-name-row" in html
    # Fewer than 2 chartable rows (e.g. single-account Trial Balance)
    # gets no pointless one-bar chart button.
    assert "if (rows.length < 2) return null;" in html
    assert "if (rowCells.length < 2) return null;" in html


def test_make_table_sortable_initializes_chart_view():
    html = _html()
    assert "initTableChartView(table);" in html
