"""Trial balance, balance sheet/P&L and outstanding -- deterministic routes.

Accountant questions must tally from the books, not from LLM prose:
- trial_balance(None) defaults to the latest dated entry (was empty),
  Opening/OB sources count as opening balances,
- balance sheet classification trusts keyword nature (BANK LOANS ->
  liability, CAPITAL A/C -> equity) over a wrong inferred mapping,
- FIFO outstanding includes undated opening bills (slab 'Undated')
  without crashing, and reconciles with the ledger closing,
- the chat routes answer TB/BS/outstanding server-side with no LLM call,
  with undated entries footnoted (dated totals still tally).
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _row(ledger, grp, cat, vno, date, dr, cr, source):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": "32/03/2082",
        "Nepali Month": "Ashadh", "Source": source, "Catagory": cat,
        "Account Group": grp, "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


# Balanced dated book (net zero overall) + one undated Alpha opening bill.
ROWS = [
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "OB1", "2025-07-15T00:00:00", 10.0, 0.0, "OB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V1", "2025-07-16T00:00:00", 100.0, 0.0, "SB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V2", "2025-07-20T00:00:00", 0.0, 30.0, "CB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "", None, 70.0, 0.0, "Opening"),
    _row("Bank", "CASH & BANK", "Bank Book", "OB1", "2025-07-15T00:00:00", 0.0, 10.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V1", "2025-07-16T00:00:00", 0.0, 100.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V2", "2025-07-20T00:00:00", 30.0, 0.0, "JV"),
    _row("Exp One", "EXPENDITURE", "Other", "V3", "2025-07-16T00:00:00", 45.0, 0.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V3", "2025-07-16T00:00:00", 0.0, 45.0, "JV"),
    _row("Sales Co", "INCOME", "Other", "V4", "2025-07-16T00:00:00", 0.0, 60.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V4", "2025-07-16T00:00:00", 60.0, 0.0, "JV"),
    _row("Bank Loan", "BANK LOANS", "Other", "V5", "2025-07-16T00:00:00", 0.0, 25.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V5", "2025-07-16T00:00:00", 25.0, 0.0, "JV"),
    _row("Capital A/C", "CAPITAL A/C", "Other", "V6", "2025-07-16T00:00:00", 0.0, 20.0, "JV"),
    _row("Bank", "CASH & BANK", "Bank Book", "V6", "2025-07-16T00:00:00", 20.0, 0.0, "JV"),
]


def _setup():
    recs = normalize_records(ROWS)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="tb_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def _no_llm(monkeypatch):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for TB/BS/outstanding")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))


def test_trial_balance_defaults_as_of_and_opening_sources():
    _, tools, ex = _setup()
    try:
        res = tools.trial_balance(None)
        assert res.success, res.error
        d = res.data
        assert d["as_of"] == "2025-07-20"  # latest dated entry, not empty/None
        alpha = next(r for r in d["rows"] if r["name"] == "Alpha Traders")
        assert alpha["opening"] == 10.0
        assert alpha["debit"] == 100.0 and alpha["credit"] == 30.0
        assert alpha["closing"] == 80.0  # undated 70 excluded from dated TB
        assert d["balanced"] is True
    finally:
        ex.close()


def test_single_account_tb_never_lists_another_ledgers_undated_rows():
    rows = [
        _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V1",
             "2025-07-16T00:00:00", 100.0, 0.0, "SB"),
        _row("Stock Co", "EXPENDITURE", "Other", "", None, 500.0, 0.0, "Opening"),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="tb_single_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        tb = tools.trial_balance("2025-07-20", ledger="Alpha Traders").data
        md = app._render_trial_balance(tb, tools, cfg)
        assert "Stock Co" not in md
        assert "_Undated total:" not in md
        # The full book still discloses it, so nothing is silently hidden.
        full = app._render_trial_balance(tools.trial_balance("2025-07-20").data, tools, cfg)
        assert "Stock Co" in full
        assert "_Undated total excluded:" in full
    finally:
        ex.close()


def test_balance_sheet_classification_and_tally():
    _, tools, ex = _setup()
    try:
        res = tools.balance_sheet_pnl("2025-07-20", group_mapping={})
        assert res.success, res.error
        d = res.data
        assert d["balanced"] is True
        bs, pl = d["balance_sheet"], d["profit_loss"]
        assert {e["group"] for e in bs["liabilities"]} >= {"BANK LOANS"}
        assert {e["group"] for e in bs["equity"]} >= {"CAPITAL A/C"}
        assert bs["total_assets"] == 60.0
        assert pl["net_profit"] == 15.0
    finally:
        ex.close()


def test_fifo_outstanding_includes_undated_opening_bill():
    _, tools, ex = _setup()
    try:
        res = tools.fifo_outstanding("Alpha Traders", "2025-07-20")
        assert res.success, res.error
        d = res.data
        # Dated closing 80 + undated opening bill 70 = 150 outstanding.
        assert d["total_outstanding"] == 150.0
        assert d["closing_balance"] == 150.0
        assert d["reconciles"] is True
        undated = [b for b in d["outstanding"] if b["aging_slab"] == "Undated"]
        assert undated and undated[0]["outstanding"] == 40.0  # 70 - 30 CB applied FIFO
        assert undated[0]["days_outstanding"] is None
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_trial_balance_route_no_llm_with_undated_footnote(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "trial balance dikhao"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Trial Balance — as of 2025-07-20")
        assert "Balanced ✓" in ans
        assert "**TOTAL**" in ans
        assert "Undated entries excluded" in ans
        assert "| Alpha Traders | Opening | 70.00 | 0.00 |" in ans
        # Professional header + account-code column.
        assert "**Company:** Test" in ans
        assert "**Financial Year:** 2025" in ans
        assert "**Printed:**" in ans
        assert "| Code | Account Name | Opening Dr | Opening Cr | Period Dr | Period Cr | Closing Dr | Closing Cr |" in ans
        assert "| S.N. |" not in ans
        assert result["charts"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_named_trial_balance_only_includes_requested_ledger(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "trial balance of Alpha Traders"}], "s"
        )

        assert "error" not in result
        answer = result["answer"]
        assert answer.startswith("# Trial Balance — Alpha Traders — as of 2025-07-20")
        assert "| Alpha Traders |" in answer
        assert "| Bank |" not in answer
        assert "| Exp One |" not in answer
        assert "Balanced ✓" not in answer
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_trial_balance_chart_requires_explicit_request(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "trial balance ka chart dikhao"}], "s"
        )
        assert "error" not in result
        assert result["charts"]
        assert result["charts"][0]["title"] == "Trial Balance — Top 10 Accounts by Closing Balance"
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_balance_sheet_of_named_account_shows_only_that_account(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "make me a balance sheet of Alpha Traders"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Balance Sheet — Alpha Traders — as of 2025-07-20")
        assert "Single account: Alpha Traders" in ans
        assert "**Balance Sheet Classification:** Asset — Sundry Debtors (Group: SUNDRY DEBTORS)" in ans
        assert "**Closing Balance:** Dr 80.00" in ans
        # The whole company book is NOT listed for a named-account ask.
        assert "BANK LOANS" not in ans
        assert "| Exp One |" not in ans
        # Company totals stay available as one-line context.
        assert "Company-wide totals (for context)" in ans
        assert result["charts"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_balance_sheet_route_no_llm(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "balance sheet dikhao"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert "**Total Assets:** 60.00" in ans
        assert "BANK LOANS" in ans
        assert "CAPITAL A/C" in ans
        assert "**Net Profit/(Loss):** 15.00" in ans
        assert "tally ✓" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_outstanding_all_route_no_llm(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "sabai parties ko outstanding balance dikhao"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Outstanding Summary")
        assert "Total Outstanding:** 150.00" in ans  # Alpha incl. undated bill
        assert "Alpha Traders" in ans
    finally:
        ex.close()
