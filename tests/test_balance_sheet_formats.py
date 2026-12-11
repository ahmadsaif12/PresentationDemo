"""Balance Sheet presentation formats: Normal and Periodic.

- Normal: Liabilities (incl. Capital & Reserves) first, then Assets, then a
  Balance Sheet Summary (Difference + Balanced/Not Balanced status) and a
  Validation section (totals, negative balances, duplicate/overlap flags).
  Figures always come from balance_sheet_pnl; nothing is forced to balance.
- Periodic: opening / period debit / period credit / period movement /
  closing per account group, built from the same tool (cumulative opening,
  in-period movement, cumulative closing), routed deterministically with
  no LLM call.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"


def _row(ledger, grp, cat, vno, date, dr, cr, source):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": "32/03/2082",
        "Nepali Month": "Ashadh", "Source": source, "Catagory": cat,
        "Account Group": grp, "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


# Balanced dated book (same shape as test_trial_balance_bs_outstanding).
ROWS = [
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "OB1", "2025-07-15T00:00:00", 10.0, 0.0, "OB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V1", "2025-07-16T00:00:00", 100.0, 0.0, "SB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V2", "2025-07-20T00:00:00", 0.0, 30.0, "CB"),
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
    cfg = CompanyConfig(id="bs_format_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def _no_llm(monkeypatch):
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for BS formats")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))


class _StubTools:
    """Minimal tools stub: undated disclosure + nothing else."""

    def run_sql(self, sql, params=(), max_rows=None):
        return SimpleNamespace(success=True, data=[])


@pytest.mark.parametrize("message,expected", [
    ("periodic balance sheet from 2025-07-16 to 2025-07-20", True),
    ("balance sheet from 2025-07-16 to 2025-07-20", True),
    ("period-wise balance sheet dikhao", True),
    ("balance sheet dikhao", False),
    ("balance sheet as of 2025-07-20", False),
    ("periodic trial balance from 2025-07-16 to 2025-07-20", False),
])
def test_periodic_intent_detection(message, expected):
    assert app._is_periodic_balance_sheet_intent(message) is expected


def test_periodic_builder_reconciles_from_existing_tool():
    _, tools, ex = _setup()
    try:
        data = app._build_periodic_balance_sheet_data(
            tools, "2025-07-16", "2025-07-20", {})
        assert data is not None
        debtors = next(e for e in data["assets"] if e["group"] == "SUNDRY DEBTORS")
        assert debtors["opening_balance"] == 10.0       # 2025-07-15 OB entry
        assert debtors["period_debit"] == 100.0
        assert debtors["period_credit"] == 30.0
        assert debtors["period_movement"] == 70.0
        assert debtors["closing_balance"] == 80.0
        cash = next(e for e in data["assets"] if e["group"] == "CASH & BANK")
        assert cash["opening_balance"] == -10.0
        assert cash["period_movement"] == -10.0
        assert cash["closing_balance"] == -20.0
        assert data["opening_total_assets"] == 0.0
        assert data["closing_total_assets"] == 60.0
        assert data["closing_total_liabilities"] == 25.0
        assert data["closing_total_equity"] == 35.0     # 20 capital + 15 profit
        assert data["period_net_profit"] == 15.0
        assert data["balanced"] is True and data["opening_balanced"] is True
        for section in ("assets", "liabilities", "equity"):
            for e in data[section]:
                assert e["opening_balance"] + e["period_movement"] == e["closing_balance"]
    finally:
        ex.close()


def test_periodic_builder_returns_none_when_tool_fails():
    class _BadTools:
        def balance_sheet_pnl(self, **kwargs):
            raise RuntimeError("boom")

    assert app._build_periodic_balance_sheet_data(
        _BadTools(), "2025-07-16", "2025-07-20", {}) is None


@pytest.mark.asyncio
async def test_periodic_balance_sheet_route_no_llm(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg,
            [{"role": "user",
              "content": "periodic balance sheet from 2025-07-16 to 2025-07-20"}],
            "s",
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Balance Sheet – Periodic — 2025-07-16 to 2025-07-20")
        assert "**Company:** Test" in ans
        assert "**Date From:** 2025-07-16" in ans
        assert "**Date To:** 2025-07-20" in ans
        assert "**Financial Year:** 2025" in ans
        assert "**Printed:**" in ans
        assert "## LIABILITIES" in ans and "## ASSETS" in ans
        assert ans.index("## LIABILITIES") < ans.index("## ASSETS")
        assert "| Particulars | Opening Balance | Period Debit | Period Credit | Period Movement | Closing Balance |" in ans
        assert "| – SUNDRY DEBTORS | 10.00 | 100.00 | 30.00 | 70.00 | 80.00 |" in ans
        assert "| – CASH & BANK | -10.00 | 135.00 | 145.00 | -10.00 | -20.00 |" in ans
        assert "| – BANK LOANS | 0.00 | 0.00 | 25.00 | 25.00 | 25.00 |" in ans
        assert "**Balance Sheet Status:** Balanced ✓" in ans
        assert "**Period Net Profit/(Loss):** Rs. 15.00" in ans
        # Negative closing balance (credit balance in a cash group) flagged.
        assert "Negative balance for review — Assets: CASH & BANK (-20.00)" in ans
        titles = [c["title"] for c in result["charts"]]
        assert "Opening vs Closing — Assets vs Liabilities" in titles
        assert "Period Movement Comparison — Assets vs Liabilities" in titles
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_normal_balance_sheet_route_format_and_charts(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "balance sheet dikhao"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Balance Sheet – Normal — as of 2025-07-20")
        assert "**Report Title:** Balance Sheet – Normal | **As On Date:** 2025-07-20" in ans
        assert "## LIABILITIES" in ans and "## ASSETS" in ans
        assert ans.index("## LIABILITIES") < ans.index("## ASSETS")
        assert "**Total Assets:** Rs. 60.00" in ans
        assert "**Total Liabilities:** Rs. 25.00" in ans
        assert "**Difference (Assets - Liabilities):** Rs. 35.00" in ans
        assert "**Difference (Assets - Liabilities & Equity):** Rs. 0.00" in ans
        assert "**Balance Sheet Status:** Balanced ✓" in ans
        assert "Amounts are shown in Rs. (NPR) with two decimal places" in ans
        assert "Negative balance for review — Assets: CASH & BANK (-20.00)" in ans
        # P&L statement preserved after the Balance Sheet.
        assert "## Profit & Loss" in ans
        titles = [c["title"] for c in result["charts"]]
        assert "Assets vs Liabilities vs Equity" in titles
        assert "Asset Composition by Category" in titles
        assert "Liability Composition by Category" in titles
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_balance_sheet_chart_only_and_table_only_views(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        charted = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "balance sheet ka chart dikhao"}], "s"
        )
        assert charted["answer"] == "**Balance Sheet – Normal**"
        assert charted["charts"]

        tabulated = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "balance sheet in tabular form"}], "s"
        )
        assert tabulated["charts"] == []
        assert "## LIABILITIES" in tabulated["answer"]
    finally:
        ex.close()


def test_normal_renderer_flags_unbalanced_negative_and_overlap():
    data = {
        "as_of": "2026-12-09", "balanced": False, "mismatch": 78.0,
        "balance_sheet": {
            "assets": [
                {"group": "CASH N BANK", "debit": 100.0, "credit": 250.0, "balance": -150.0},
                {"group": "SUNDRY DEBTORS", "debit": 500.0, "credit": 100.0, "balance": 400.0},
            ],
            "liabilities": [
                {"group": "LOAN", "debit": 0.0, "credit": 120.0, "balance": 120.0},
                {"group": "SUNDRY CREDITORS", "debit": 10.0, "credit": 90.0, "balance": 80.0},
            ],
            "equity": [
                {"group": "CAPITAL", "debit": 0.0, "credit": 100.0, "balance": 100.0},
                {"group": "CAPITAL A/C", "debit": 0.0, "credit": 50.0, "balance": 50.0},
            ],
            "total_assets": 250.0, "total_liabilities": 200.0, "total_equity": 172.0,
        },
        "profit_loss": {
            "income": [{"group": "Income", "debit": 0.0, "credit": 300.0, "balance": 300.0}],
            "expenses": [{"group": "Expenditure", "debit": 278.0, "credit": 0.0, "balance": 278.0}],
            "direct_expenses": [],
            "indirect_expenses": [
                {"group": "Expenditure", "debit": 278.0, "credit": 0.0, "balance": 278.0}],
            "total_income": 300.0, "total_expenses": 278.0,
            "total_direct_expenses": 0.0, "total_indirect_expenses": 278.0,
            "gross_profit": 300.0, "net_profit": 22.0,
        },
        "warnings": [],
    }
    md = app._render_balance_sheet(data, _StubTools(), None)
    assert md.index("## LIABILITIES") < md.index("## ASSETS")
    assert "**Balance Sheet Status:** Not Balanced ⚠" in md
    assert "**Difference (Assets - Liabilities):** Rs. 50.00" in md
    assert "**Balance Sheet Difference:** 78.00" in md
    assert "Negative balance for review — Assets: CASH N BANK (-150.00)" in md
    assert "Possibly overlapping account groups" in md
    assert "'CAPITAL' and 'CAPITAL A/C'" in md
    # Figures are reported as-is: no artificial adjustment to force a tally.
    assert "Balance Sheet mismatch ⚠" in md


def test_periodic_renderer_flags_unreconciled_row():
    data = {
        "from_date": "2026-01-01", "to_date": "2026-12-31",
        "assets": [{"group": "CASH", "opening_balance": 100.0,
                    "period_debit": 50.0, "period_credit": 0.0,
                    "period_movement": 50.0, "closing_balance": 999.0}],
        "liabilities": [], "equity": [],
        "opening_net_profit": 0.0, "closing_net_profit": 0.0, "period_net_profit": 0.0,
        "profit_loss_period": {"total_income": 0.0, "total_expenses": 0.0, "net_profit": 0.0},
        "balanced": False, "mismatch": 999.0, "warnings": [],
    }
    md = app._render_periodic_balance_sheet(data, _StubTools(), None)
    assert "| Particulars | Opening Balance | Period Debit | Period Credit | Period Movement | Closing Balance |" in md
    assert "| – CASH | 100.00 | 50.00 | 0.00 | 50.00 | 999.00 |" in md
    assert "Opening + Period Movement does not equal Closing for CASH" in md
    assert "**Balance Sheet Status:** Not Balanced ⚠" in md


def test_bs_fy_end_dates_from_paired_source_dates():
    class _Stub:
        def run_sql(self, sql):
            assert "Nepali Miti" in sql
            return SimpleNamespace(success=True, data=[
                {"bsy": "2083", "end_d": "2026-07-16"},
                {"bsy": "2082", "end_d": "2025-07-16"},
            ])

    # Ashadh 2083 ends FY2082 (2082/83), Ashadh 2082 ends FY2081 (2081/82).
    assert app._bs_fy_end_dates(_Stub(), 2) == [(2082, "2026-07-16"), (2081, "2025-07-16")]


def test_bs_and_tb_compare_renderers():
    def _payload(total):
        return {
            "as_of": "2026-07-16", "balanced": True, "mismatch": 0.0, "difference": 0.0,
            "balance_sheet": {
                "assets": [{"group": "SUNDRY DEBTORS", "debit": total, "credit": 0.0, "balance": total}],
                "liabilities": [], "equity": [],
                "total_assets": total, "total_liabilities": 0.0, "total_equity": total,
            },
            "profit_loss": {"net_profit": 0.0},
        }

    md = app._render_bs_compare([(2081, _payload(80.0)), (2082, _payload(100.0))], _StubTools(), None)
    assert md.startswith("# Balance Sheet – Comparative (2081/82 vs 2082/83)")
    assert "| SUNDRY DEBTORS | 80.00 | 100.00 | 20.00 |" in md

    def _tb(total):
        return {
            "as_of": "2026-07-16", "balanced": True, "difference": 0.0,
            "closing_debit_balance": total, "closing_credit_balance": 0.0,
            "rows": [{"name": "Alpha Traders", "code": "AA001", "closing": total,
                      "dr_balance": total, "cr_balance": 0.0},
                     {"name": "TOTAL", "code": "", "closing": total,
                      "dr_balance": total, "cr_balance": 0.0}],
        }

    md2 = app._render_tb_compare([(2081, _tb(80.0)), (2082, _tb(100.0))], None)
    assert md2.startswith("# Trial Balance – Comparative (2081/82 vs 2082/83)")
    assert "| AA001 | Alpha Traders | 80.00 | 0.00 | 100.00 | 0.00 | 20.00 |" in md2


@pytest.mark.asyncio
async def test_combined_dashboard_and_bank_rec_routes(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)

        combined = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "compare sales purchases and profit in one dashboard"}],
            "s",
        )
        assert "error" not in combined
        assert "Combined Dashboard" in combined["answer"]
        assert "| Sales Revenue | 60.00 |" in combined["answer"]
        assert [k["label"] for k in combined["kpis"]] == [
            "Sales Revenue", "Purchase Expenses", "Net Profit/(Loss)"]

        bank = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "show bank reconciliation report"}],
            "s",
        )
        assert "error" not in bank
        assert "# Bank Reconciliation" in bank["answer"]
        assert "Bank statement data is not available" in bank["answer"]
        assert "| Bank |" in bank["answer"]
    finally:
        ex.close()


def test_frontend_balance_sheet_toggle_and_export_contracts():
    html = INDEX_HTML.read_text(encoding="utf-8")
    # Table View / Chart View switch (Balance Sheet messages only).
    assert "Table View" in html and "Chart View" in html
    assert "bsViewToggle" in html and "setBsView" in html
    assert "bs-view-toggle" in html
    # Balance Sheet report cards scroll wide periodic tables on mobile.
    assert "bs-report" in html
    # Excel/PDF export actions remain on report cards.
    assert "exportTableDirect(this, 'xlsx')" in html
    assert "exportTableDirect(this, 'pdf')" in html
