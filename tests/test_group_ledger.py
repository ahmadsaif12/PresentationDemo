"""'Show me the ledger of SUNDRY DEBTORS' -- group-filtered all-accounts ledger.

Regression: this used to go to the LLM, which returned a meta-summary of
per-party aggregates ("the tool returned 1155 rows...") plus a useless
1155-category chart -- no dates, no vouchers, no running balances, and a
wrong account count. Now it is routed server-side like the all-accounts
request, filtered to the named group, rendered deterministically.
"""

from types import SimpleNamespace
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
    _row("Alpha Traders", "SUNDRY DEBTORS", "V1", "2025-07-16T00:00:00", 100.0, 0.0),
    _row("Alpha Traders", "SUNDRY DEBTORS", "V2", "2025-07-20T00:00:00", 0.0, 30.0),
    _row("Beta Traders", "SUNDRY DEBTORS", "V3", "2025-07-16T00:00:00", 50.0, 0.0),
    _row("Gamma Suppliers", "CURRENT LIABILITIES", "V9", "2025-07-16T00:00:00", 0.0, 80.0, source="PB"),
]


def _setup():
    recs = normalize_records(ROWS)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="grp_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def test_distinct_groups_and_group_filtered_tool():
    _, tools, ex = _setup()
    try:
        assert set(tools.distinct_groups()) == {"SUNDRY DEBTORS", "CURRENT LIABILITIES"}

        res = tools.all_accounts_ledgers(grpdesc="SUNDRY DEBTORS")
        assert res.success, res.error
        assert res.data["account_count"] == 2
        assert res.data["grpdesc"] == "SUNDRY DEBTORS"
        assert {a["gldesc"] for a in res.data["accounts"]} == {"Alpha Traders", "Beta Traders"}

        # Case-insensitive group filter; unfiltered call unchanged.
        res_lower = tools.all_accounts_ledgers(grpdesc="sundry debtors")
        assert res_lower.data["account_count"] == 2
        assert tools.all_accounts_ledgers().data["account_count"] == 3
    finally:
        ex.close()


def test_group_ledger_intent_detection():
    _, tools, ex = _setup()
    try:
        assert app._group_ledger_intent(tools, "show me the ledger of SUNDRY DEBTORS") == "SUNDRY DEBTORS"
        assert app._group_ledger_intent(tools, "ledger of sundry debtors dikhao") == "SUNDRY DEBTORS"
        # Single named ledger wins over its group (dashboard path).
        assert app._group_ledger_intent(tools, "show me the ledger of Alpha Traders") is None
        assert app._group_ledger_intent(tools, "SUNDRY DEBTORS group ke Alpha Traders ka ledger dikhao") is None
        # No ledger intent / other reports untouched.
        assert app._group_ledger_intent(tools, "SUNDRY DEBTORS group ka total balance") is None
        assert app._group_ledger_intent(tools, "trial balance dikhao") is None
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_group_ledger_question_bypasses_llm(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for a group ledger")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "show me the ledger of SUNDRY DEBTORS"}], "s"
        )
        assert "error" not in result
        ans = result["answer"]
        assert ans.startswith("# Ledger — SUNDRY DEBTORS (2 accounts)")
        assert "## Alpha Traders (SUNDRY DEBTORS)" in ans
        assert "## Beta Traders (SUNDRY DEBTORS)" in ans
        assert "| Date | Miti | Voucher No. | Particulars | Debit | Credit | Running Balance |" in ans
        assert "## Summary — SUNDRY DEBTORS" in ans
        assert "| Alpha Traders | 100.00 | 30.00 | 70.00 Dr |" in ans
        # Other-group accounts are excluded entirely.
        assert "Gamma Suppliers" not in ans
    finally:
        ex.close()


def test_group_intent_yields_to_gl_desc_context_and_history():
    _, tools, ex = _setup()
    try:
        # UI GlDesc selector context: specific account wins over the group.
        ctx_msgs = [
            {"role": "system", "content": '[User ka sawaal is ledger/party ke baare mein hai: GlDesc="Alpha Traders". GlDesc ko case-insensitive match karo.]'},
            {"role": "user", "content": "show me the ledger of SUNDRY DEBTORS only"},
        ]
        assert app._group_ledger_intent(
            tools, "show me the ledger of SUNDRY DEBTORS only", ctx_msgs
        ) is None

        # A ledger named earlier in this conversation also wins.
        hist_msgs = [
            {"role": "user", "content": "Alpha Traders ka balance batao"},
            {"role": "assistant", "content": "Alpha Traders ka balance 70.00 Dr hai."},
            {"role": "user", "content": "ab SUNDRY DEBTORS ka ledger dikhao"},
        ]
        assert app._group_ledger_intent(
            tools, "ab SUNDRY DEBTORS ka ledger dikhao", hist_msgs
        ) is None
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_simple_single_ledger_request_returns_only_ledger_table(monkeypatch):
    """A plain ledger request should not append dashboard charts and trends."""
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="Alpha Traders ledger explanation."
            ))]
        ))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "show me the ledger of SUNDRY DEBTORS of GlDesc Alpha Traders only"}],
            "s",
        )
        assert "error" not in result
        assert result["kpis"] == []
        assert result["charts"] == []
        # ONLY Alpha: other group/other accounts must not appear.
        assert "Beta Traders" not in result["answer"]
        assert "Gamma Suppliers" not in result["answer"]
        # Deterministic rendering: no LLM explain call at all.
        assert client.chat.completions.create.await_count == 0
        assert "## Alpha Traders — Ledger" in result["answer"]
        assert result["answer"].index("**Opening Balance:**") < result["answer"].index("| Date | Miti | Voucher No. |")
        assert "| 2025-07-16 | 32/03/2082 | V1 |" in result["answer"]
        assert "**Total Debit:** 100.00" in result["answer"]
        assert "Monthly Trend" not in result["answer"]
        assert "Source Breakup" not in result["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_monthly_ledger_request_returns_bs_month_summary(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("monthly ledger rendering should be deterministic")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg,
            [{"role": "user", "content": "show me monthly ledger of SUNDRY DEBTORS of GlDesc Alpha Traders"}],
            "s",
        )

        assert "error" not in result
        assert "## Alpha Traders — Monthly Ledger" in result["answer"]
        assert "| BS Month | Opening Dr | Opening Cr | Debit | Credit | Period Balance |" in result["answer"]
        assert "Ashadh 2082" in result["answer"]
        assert "| 2025-07-16 | V1 |" not in result["answer"]
        assert result["charts"] == []
        assert result["kpis"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_explicit_single_ledger_dashboard_keeps_trends_and_charts(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("dashboard rendering should be deterministic")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "show the full dashboard for Alpha Traders"}], "s"
        )

        assert "error" not in result
        assert "### Monthly Trend" in result["answer"]
        assert "### Source Breakup" in result["answer"]
        assert result["charts"]
        assert result["kpis"]
        assert client.chat.completions.create.await_count == 0
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_gl_desc_context_routes_to_single_ledger(monkeypatch):
    """Group wording + GlDesc selector context -> that account only."""
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="Context ledger explanation."
            ))]
        ))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg,
            [
                {"role": "system", "content": '[User ka sawaal is ledger/party ke baare mein hai: GlDesc="Alpha Traders".]'},
                {"role": "user", "content": "show me the ledger of SUNDRY DEBTORS only"},
            ],
            "s",
        )
        assert "error" not in result
        assert result["kpis"] == []
        assert result["charts"] == []
        assert "Beta Traders" not in result["answer"]
        assert "Gamma Suppliers" not in result["answer"]
    finally:
        ex.close()


def test_fallback_chart_skips_hundreds_of_categories():
    many = [{"label": f"Account {i}", "value": float(i)} for i in range(150)]
    assert app._chart_from_rows(many) is None
    few = [{"label": "A", "value": 1.0}, {"label": "B", "value": 2.0}]
    chart = app._chart_from_rows(few)
    assert chart is not None
    assert chart["labels"] == ["A", "B"]


def test_monthly_ledger_uses_bs_months_and_carries_closing_balance():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "grpdesc": "SUNDRY DEBTORS",
        "catagory": "Customer",
        "account_type": "customer",
        "opening_balance": 0.0,
        "total_debit": 100.0,
        "total_credit": 30.0,
        "records": [
            {"Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan",
             "LocalDrAmt": 100.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/05/2082", "Nepali Month": "Bhadra",
             "LocalDrAmt": 0.0, "LocalCrAmt": 30.0},
        ],
    })

    assert error is None
    assert answer is not None
    assert "| Shrawan 2082 | 0.00 | 0.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |" in answer
    assert "| Bhadra 2082 | 100.00 | 0.00 | 0.00 | 30.00 | -30.00 | 70.00 | 0.00 |" in answer
    assert "**100.00** | **30.00** | **70.00** | **70.00** | **0.00**" in answer


def test_monthly_ledger_rejects_non_reconciling_source_rows():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "total_debit": 101.0,
        "total_credit": 30.0,
        "records": [
            {"Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan",
             "LocalDrAmt": 100.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/05/2082", "Nepali Month": "Bhadra",
             "LocalDrAmt": 0.0, "LocalCrAmt": 30.0},
        ],
    })

    assert answer is None
    assert "do not reconcile" in error


def test_monthly_ledger_carries_opening_source_as_balance_not_period_debit():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "opening_balance": 0.0,
        "total_debit": 5100.0,
        "total_credit": 30.0,
        "closing_balance": 5070.0,
        "records": [
            {"Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan",
             "Source": "Opening", "LocalDrAmt": 5000.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "02/04/2082", "Nepali Month": "Shrawan",
             "Source": "Sales Bill", "LocalDrAmt": 100.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/05/2082", "Nepali Month": "Bhadra",
             "Source": "Cash Bank", "LocalDrAmt": 0.0, "LocalCrAmt": 30.0},
        ],
    })

    assert error is None
    assert answer is not None
    # The Opening-source amount is carried into the opening balance (not the
    # period debit column), so the row still satisfies Opening + Debit -
    # Credit = Closing: 5,000.00 + 100.00 - 0.00 = 5,100.00.
    assert "| Shrawan 2082 | 5,000.00 | 0.00 | 100.00 | 0.00 | 100.00 | 5,100.00 | 0.00 |" in answer
    assert "| Bhadra 2082 | 5,100.00 | 0.00 | 0.00 | 30.00 | -30.00 | 5,070.00 | 0.00 |" in answer


def test_monthly_ledger_requires_bs_fields_instead_of_guessing():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "records": [{"VDate": "2025-07-16", "LocalDrAmt": 100.0, "LocalCrAmt": 0.0}],
    })

    assert answer is None
    assert "Nepali Month or Nepali Miti" in error
