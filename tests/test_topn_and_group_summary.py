"""Accountant-style asks on any basis: top-10 rankings + group totals.

Users may ask anything (any field -- ledger, group, source, date -- in
table or graph form, top-N rankings...). Ranking/group-total asks are
computed deterministically in SQL and rendered server-side (table and/or
chart per the user's format words), never guessed by the LLM.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _row(ledger, grp, vno, date, dr, cr, source="SB"):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": "32/03/2082",
        "Nepali Month": "Ashadh", "Source": source, "Catagory": "Customer",
        "Account Group": grp, "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


ROWS = [
    _row("Alpha Traders", "SUNDRY DEBTORS", "V1", "2025-07-16T00:00:00", 100.0, 30.0),
    _row("Beta Traders", "SUNDRY DEBTORS", "V2", "2025-07-16T00:00:00", 500.0, 0.0),
    _row("Gamma Suppliers", "CURRENT LIABILITIES", "V3", "2025-07-16T00:00:00", 0.0, 80.0, source="PB"),
    _row("Exp One", "EXPENDITURE", "V4", "not-a-date", 1000.0, 0.0, source="JV"),
]


def _setup():
    recs = normalize_records(ROWS)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="topn_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def _no_llm(monkeypatch):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for deterministic ranking")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    return client


def test_top_accounts_tool_ranking_and_group_filter():
    _, tools, ex = _setup()
    try:
        res = tools.top_accounts(2, "debit")
        assert res.success, res.error
        assert [r["gldesc"] for r in res.data["rows"]] == ["Exp One", "Beta Traders"]
        assert res.data["rows"][0]["total_debit"] == 1000.0  # undated row included

        res2 = tools.top_accounts(10, "closing", grpdesc="SUNDRY DEBTORS")
        assert [r["gldesc"] for r in res2.data["rows"]] == ["Beta Traders", "Alpha Traders"]
        assert res2.data["rows"][1]["closing_balance"] == 70.0
    finally:
        ex.close()


def test_topn_and_group_summary_intent_parsing():
    _, tools, ex = _setup()
    try:
        t = app._topn_intent(tools, "show me top 10 ledgers by debit amount in tabular form")
        assert t == {"n": 10, "metric": "debit", "grpdesc": None}

        t2 = app._topn_intent(tools, "SUNDRY DEBTORS ke top 5 parties by outstanding balance")
        assert t2 == {"n": 5, "metric": "closing", "grpdesc": "SUNDRY DEBTORS"}

        # Row-level / single-account asks are not rankings.
        assert app._topn_intent(tools, "top 10 transactions by amount") is None
        assert app._topn_intent(tools, "Alpha Traders ke top 10 vouchers dikhao") is None

        assert app._group_summary_intent(tools, "EXPENDITURE group ka total debit aur credit batao") == "EXPENDITURE"
        # Ledger-word asks belong to the group-ledger route, not summary.
        assert app._group_summary_intent(tools, "EXPENDITURE group ka ledger dikhao") is None
        assert app._group_summary_intent(tools, "Alpha Traders ka total balance batao") is None
    finally:
        ex.close()


def test_topn_closing_side_metrics_do_not_collapse():
    """'closing credit balance' must rank credit balances first, not debit."""
    _, tools, ex = _setup()
    try:
        assert app._topn_intent(tools, "show top 10 accounts by closing debit balance")["metric"] == "closing_debit"
        assert app._topn_intent(tools, "show top 10 accounts by closing credit balance")["metric"] == "closing_credit"
        assert app._topn_intent(tools, "show top 10 accounts by outstanding balance")["metric"] == "closing"

        res_cr = tools.top_accounts(10, "closing_credit")
        assert res_cr.success, res_cr.error
        assert res_cr.data["rows"][0]["gldesc"] == "Gamma Suppliers"
        assert res_cr.data["rows"][0]["metric_value"] == 80.0

        res_dr = tools.top_accounts(10, "closing_debit")
        assert res_dr.success, res_dr.error
        assert res_dr.data["rows"][0]["gldesc"] == "Exp One"
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_top10_tabular_form(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "show me top 10 ledgers by debit amount in tabular form"}],
            "s",
        )
        assert "error" not in result
        assert result["charts"] == []  # tabular only -> no chart
        assert "| Exp One | 1,000.00 | 0.00 | 1,000.00 Dr |" in result["answer"]
        assert "| Beta Traders | 500.00 | 0.00 | 500.00 Dr |" in result["answer"]
        assert result["answer"].index("Exp One") < result["answer"].index("Beta Traders")
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_top5_graph_form(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "top 5 accounts by credit amount graph mein dikhao"}],
            "s",
        )
        assert "error" not in result
        assert len(result["charts"]) == 1
        chart = result["charts"][0]
        assert chart["type"] == "bar"
        assert chart["show_table"] is False  # graph only -> no table in answer
        assert chart["labels"][0] == "Gamma Suppliers"  # highest credit 80
        assert "| Rank |" not in result["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_group_total_question(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "EXPENDITURE group ka total debit aur credit batao"}],
            "s",
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# EXPENDITURE — Group Summary (1 accounts, 1 transactions)")
        assert "| Exp One | 1,000.00 | 0.00 | 1,000.00 Dr |" in ans
        assert "**Total Debit (group):** 1,000.00" in ans
        assert "**Closing Balance:** 1,000.00 Dr" in ans
        assert "Alpha Traders" not in ans
    finally:
        ex.close()
