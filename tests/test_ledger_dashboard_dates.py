"""Ledger dashboard correctness for AccountTransaction-style data.

Regressions covered (Kumar Chaulagain ledger, 2026-12-06):
1. Dates arrive as ISO datetimes ("2025-07-16T00:00:00"): parse_date used to
   reject them all, so VDate_iso was NULL for every row -- trends/charts
   empty, period-filtered KPI cards all zero, fallback chart labels "None".
2. Undated rows were added to totals TWICE in ledger_dashboard (totals and
   transaction/voucher counts doubled).
3. Profile date_range was polluted by the Nepali Miti (BS) column, showing
   years 2082-2083 instead of the AD voucher period.
"""

import pytest

import app
from profiler import (
    create_sqlite_table, detect_column_type, insert_records,
    normalize_records, parse_date, profile_records,
)
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _acct_row(date, dr, cr, vno="V1", ledger="Test Ledger",
              miti="32/03/2082", month="Ashadh"):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": miti,
        "Nepali Month": month, "Source": "Cash Bank", "Catagory": "Other",
        "Account Group": "CURRENT LIABILITIES", "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


def _tools_for(rows):
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="acct_test", name="Test")
    return DataTools(ex, cfg.app.model_dump(), {}), ex


def test_parse_date_accepts_iso_datetimes():
    assert parse_date("2025-07-16T00:00:00") == "2025-07-16"
    assert parse_date("2025-07-16 12:30:00") == "2025-07-16"
    assert parse_date("2024-13-01T00:00:00") is None
    # Existing formats still work.
    assert parse_date("16/07/2025") == "2025-07-16"
    assert parse_date("2025-07-16") == "2025-07-16"


def test_detect_column_type_and_profile_range_prefer_voucher_date():
    rows = [_acct_row("2025-07-16T00:00:00", 100.0, 0.0),
            _acct_row("2026-07-16T00:00:00", 0.0, 40.0, vno="V2")]
    assert detect_column_type([r["Date"] for r in rows]) == "date"

    profile = profile_records(normalize_records(rows))
    # AD voucher period, NOT the BS Nepali Miti years (2082/2083).
    assert profile["date_range"] == {"min": "2025-07-16", "max": "2026-07-16"}


def test_ledger_dashboard_iso_dates_trend_and_charts():
    tools, ex = _tools_for([
        _acct_row("2025-07-16T00:00:00", 100.0, 0.0, vno="V1"),
        _acct_row("2025-07-20T00:00:00", 0.0, 30.0, vno="V2"),
        _acct_row("2025-08-15T00:00:00", 0.0, 40.0, vno="V3"),
    ])
    try:
        res = tools.ledger_dashboard("Test Ledger")
        assert res.success, res.error
        d = res.data
        assert d["undated_rows"] == 0
        assert d["total_debit"] == 100.0
        assert d["total_credit"] == 70.0
        assert d["closing_balance"] == 30.0
        assert [m["period"] for m in d["monthly_trend"]] == ["2025-07", "2025-08"]
        # KPI cards carry the same verified totals (never all-zero here).
        kpis = {c["label"]: c["value"] for c in d["kpi_cards"]}
        assert kpis["Total Debit"] == 100.0
        assert kpis["Total Credit"] == 70.0
        assert kpis["Total Transactions"] == 3
        # Charts have real month labels, never None.
        assert d["charts"], "monthly charts expected"
        assert d["charts"][0]["labels"] == ["2025-07", "2025-08"]
        assert all(d["checks"].values())
    finally:
        ex.close()


def test_ledger_dashboard_undated_rows_counted_once_not_doubled():
    tools, ex = _tools_for([
        _acct_row("2025-07-16T00:00:00", 100.0, 0.0, vno="V1"),
        _acct_row("2025-08-01T00:00:00", 0.0, 40.0, vno="V2"),
        _acct_row("not-a-date", 10.0, 5.0, vno="V3"),
    ])
    try:
        res = tools.ledger_dashboard("Test Ledger")
        assert res.success, res.error
        d = res.data
        assert d["undated_rows"] == 1
        # Counted exactly once in totals / counts.
        assert d["total_debit"] == 110.0
        assert d["total_credit"] == 45.0
        assert d["total_transactions"] == 3
        assert d["total_vouchers"] == 3
        assert d["closing_balance"] == 65.0
    finally:
        ex.close()


def test_specific_voucher_ledger_date_lookup_finds_debit():
    """'Debit amount of <ledger> on <ISO datetime> voucher number = 5'.

    VNo '5' alone matches many ledgers on that date (opening vouchers), so
    the lookup must combine ledger + VDate_iso + VNo. With ISO-datetime
    dates unparsed (old bug) this returned 0 instead of the real debit.
    """
    rows = [
        _acct_row("2025-07-16T00:00:00", 12345.67, 0.0, vno="5",
                  ledger="Test Traders And Suppliers - Itahari"),
        _acct_row("2025-07-16T00:00:00", 999.0, 0.0, vno="5",
                  ledger="Some Other Party"),
        _acct_row("2025-07-17T00:00:00", 50.0, 0.0, vno="5",
                  ledger="Test Traders And Suppliers - Itahari"),
    ]
    tools, ex = _tools_for(rows)
    try:
        r = tools.run_sql(
            "SELECT COALESCE(SUM(LocalDrAmt), 0) AS dr FROM data "
            "WHERE GlDesc = 'Test Traders And Suppliers - Itahari' "
            "AND VNo = '5' AND VDate_iso = '2025-07-16'"
        )
        assert r.success, r.error
        assert r.data[0]["dr"] == 12345.67

        m = tools.match_voucher(
            "5", "2025-07-16", ledger="Test Traders And Suppliers - Itahari"
        )
        assert m.success, m.error
        voucher = m.data["vouchers"][0]
        assert voucher["entries"][0]["debit"] == 12345.67
        assert voucher["total_debit"] == 12345.67
    finally:
        ex.close()


def test_fallback_chart_labels_never_none():
    chart = app._chart_from_rows([
        {"month": None, "Cramt": 10.0, "VNo": "A"},
        {"month": None, "Cramt": 20.0, "VNo": "B"},
    ])
    assert chart is not None
    assert "None" not in chart["labels"]
    assert chart["labels"] == ["A", "B"]


@pytest.mark.asyncio
async def test_named_nepali_month_filters_the_ledger(monkeypatch):
    """'ledger of X only in Baisakh month' must filter, not return the full ledger."""
    from unittest.mock import AsyncMock, MagicMock

    rows = [
        _acct_row("2025-08-28", 100, 0, vno="V1", miti="12/05/2082", month="Bhadra"),
        _acct_row("2026-04-16", 50, 0, vno="V2", miti="03/01/2083", month="Baishakh"),
        _acct_row("2026-04-20", 0, 20, vno="V3", miti="07/01/2083", month="Baishakh"),
        _acct_row("2026-05-08", 5, 0, vno="V4", miti="25/01/2083", month="Baishakh"),
        _acct_row("2026-05-20", 10, 0, vno="V5", miti="06/02/2083", month="Jestha"),
        # A second ledger keeps the profile detectable as party-wise data.
        _acct_row("2026-04-16", 1, 0, vno="V6", miti="03/01/2083", month="Baishakh",
                  ledger="Other Ledger"),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="bs_month_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("deterministic month filter must not call the LLM"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg, [{"role": "user",
                   "content": "show me the ledger of Test Ledger only in Baisakh month"}], "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Month: Baishakh 2083" in ans
        assert "**Date From:** 2026-04-16" in ans
        assert "**Date To:** 2026-05-08" in ans
        # Opening comes from the entries before Baisakh; only Baisakh rows shown.
        assert "**Opening Balance:** 100.00 Dr" in ans
        assert "2026-04-16" in ans and "2026-04-20" in ans and "2026-05-08" in ans
        assert "2025-08-28" not in ans
        assert "2026-05-20" not in ans
        assert "Other Ledger" not in ans
        assert "**Closing Balance:** 135.00 Dr" in ans
    finally:
        ex.close()


def test_extract_bs_month_accepts_common_misspellings():
    assert app._extract_bs_month("make me a ledger of X of Asadh month only") == ("Ashadh", 3, None)
    assert app._extract_bs_month("in Ashadh month") == ("Ashadh", 3, None)
    assert app._extract_bs_month("ledger of X in Baisakh 2083") == ("Baishakh", 1, 2083)
    assert app._extract_bs_month("Shrawan 2082") == ("Shrawan", 4, 2082)
    # A Gregorian year (2026) must never be read as a Bikram Sambat year.
    assert app._extract_bs_month("Shrawan 2026") == ("Shrawan", 4, None)
    assert app._extract_bs_month("trial balance as of 2026-07-16") is None


def test_ledgers_mentioned_resolves_partial_name():
    tools, ex = _tools_for([
        _acct_row("2025-07-16T00:00:00", 100.0, 0.0, vno="V1",
                  ledger="Test Traders And Suppliers - Itahari"),
    ])
    try:
        msg = "make me a ledger of Test Traders And Suppliers of Ashadh month only"
        names = app._ledgers_mentioned(tools, msg)
        assert names == ["Test Traders And Suppliers - Itahari"]
    finally:
        ex.close()


def test_resolve_this_month_uses_last_mentioned_month():
    msgs = [{"role": "user", "content": "make me a ledger of X of Asadh month only"}]
    assert app._resolve_this_month("only this month.", msgs) == ("Ashadh", 3, None)
    assert app._resolve_this_month("only this month.", []) is None
    assert app._resolve_this_month("show the ledger", msgs) is None
