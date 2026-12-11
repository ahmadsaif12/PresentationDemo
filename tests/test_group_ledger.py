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
        assert "| Month | Debit Amt | Credit Amt | Debit Amt | Credit Amt | Balance | Debit Amt | Credit Amt |" in result["answer"]
        assert "Ashadh 2082" in result["answer"]
        assert "| 2025-07-16 | V1 |" not in result["answer"]
        assert result["charts"] == []
        assert result["kpis"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_monthly_ledger_english_date_request_returns_gregorian_months(monkeypatch):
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
            [{"role": "user", "content": "show me monthly ledger of Alpha Traders in English date"}],
            "s",
        )

        assert "error" not in result
        assert "English (Gregorian) months" in result["answer"]
        assert "| July 2025 | 0.00 | 0.00 | 100.00 | 30.00 | 70.00 | 70.00 | 0.00 |" in result["answer"]
        assert "| **Total** |" in result["answer"]
        assert result["charts"] == []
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


def test_monthly_ledger_mid_period_opening_source_is_period_movement():
    """ARPITA BHABHI (BS): opening-type vouchers after the first month are
    period movement, not opening jumps — Period must not be zeroed."""
    answer, error = app._render_monthly_ledger({
        "gldesc": "ARPITA BHABHI",
        "opening_balance": 0.0,
        "total_debit": 33442.50,
        "total_credit": 0.0,
        "closing_balance": 33442.50,
        "records": [
            {"Nepali Miti": "32/03/2082", "Nepali Month": "Ashadh",
             "Source": "Opening", "LocalDrAmt": 22940.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/06/2082", "Nepali Month": "Ashwin",
             "Source": "Opening", "LocalDrAmt": 4180.0, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/07/2082", "Nepali Month": "Kartik",
             "Source": "Opening", "LocalDrAmt": 6322.50, "LocalCrAmt": 0.0},
        ],
    })

    assert error is None
    assert answer is not None
    assert "| **ARPITA BHABHI** |" in answer
    # Ashadh opening voucher is carried into Shrawan (FY start) opening.
    assert "| Shrawan 2082 | 22,940.00 | 0.00 | 0.00 | 0.00 | 0.00 | 22,940.00 | 0.00 |" in answer
    assert "| Ashwin 2082 | 22,940.00 | 0.00 | 4,180.00 | 0.00 | 4,180.00 | 27,120.00 | 0.00 |" in answer
    assert "| Kartik 2082 | 27,120.00 | 0.00 | 6,322.50 | 0.00 | 6,322.50 | 33,442.50 | 0.00 |" in answer
    assert "| **Total** | **22,940.00** | **0.00** | **10,502.50** | **0.00** | **10,502.50** | **33,442.50** | **0.00** |" in answer
    # No padded fiscal year before the first record / after the last one.
    assert "Shrawan 2081" not in answer
    assert "Mangsir 2082" not in answer


def test_monthly_ledger_english_months_match_source_fy_report():
    """ARPITA BHABHI (English): explicit AD range -> Gregorian months like
    the source AI report (Oct 6,100 / Nov 4,402.50, Total 10,502.50)."""
    answer, error = app._render_monthly_ledger({
        "gldesc": "ARPITA BHABHI",
        "monthly_calendar": "english",
        "opening_balance": 22940.0,
        "total_debit": 10502.50,
        "total_credit": 0.0,
        "closing_balance": 33442.50,
        "period": {"period_specified": True, "from": "2025-07-17", "to": "2026-07-16",
                   "actual_available": {"from": "2025-07-16", "to": "2025-11-05"}},
        "records": [
            {"VDate_iso": "2025-07-16", "Source": "Opening",
             "LocalDrAmt": 22940.0, "LocalCrAmt": 0.0},
            {"VDate_iso": "2025-10-05", "Source": "Opening",
             "LocalDrAmt": 6100.0, "LocalCrAmt": 0.0},
            {"VDate_iso": "2025-11-05", "Source": "Opening",
             "LocalDrAmt": 4402.50, "LocalCrAmt": 0.0},
        ],
    })

    assert error is None
    assert answer is not None
    assert "13 English (Gregorian) months" in answer
    assert "| July 2025 | 22,940.00 | 0.00 | 0.00 | 0.00 | 0.00 | 22,940.00 | 0.00 |" in answer
    assert "| October 2025 | 22,940.00 | 0.00 | 6,100.00 | 0.00 | 6,100.00 | 29,040.00 | 0.00 |" in answer
    assert "| November 2025 | 29,040.00 | 0.00 | 4,402.50 | 0.00 | 4,402.50 | 33,442.50 | 0.00 |" in answer
    assert "| July 2026 | 33,442.50 | 0.00 | 0.00 | 0.00 | 0.00 | 33,442.50 | 0.00 |" in answer
    assert "| **Total** | **22,940.00** | **0.00** | **10,502.50** | **0.00** | **10,502.50** | **33,442.50** | **0.00** |" in answer


def test_monthly_ledger_does_not_pad_before_first_or_after_last_record():
    """ABCD case (BS): no zero fiscal year before, no future months after
    the last transaction; Total opening+period reconciles to closing."""
    answer, error = app._render_monthly_ledger({
        "gldesc": "A.B.C.D.OVERSEAS TRADERS , HETAUDA",
        "opening_balance": 0.0,
        "total_debit": 534882.30,
        "total_credit": 356082.30,
        "closing_balance": 178800.0,
        "records": [
            {"Nepali Miti": "24/03/2083", "Nepali Month": "Ashadh",
             "Source": "Opening", "LocalDrAmt": 47932.50, "LocalCrAmt": 0.0},
            {"Nepali Miti": "01/06/2083", "Nepali Month": "Ashwin",
             "Source": "Sales Bill", "LocalDrAmt": 308149.80, "LocalCrAmt": 0.0},
            {"Nepali Miti": "02/06/2083", "Nepali Month": "Ashwin",
             "Source": "Cash Bank", "LocalDrAmt": 0.0, "LocalCrAmt": 356081.50},
            {"Nepali Miti": "01/07/2083", "Nepali Month": "Kartik",
             "Source": "Cash Bank", "LocalDrAmt": 0.0, "LocalCrAmt": 0.80},
            {"Nepali Miti": "01/08/2083", "Nepali Month": "Mangsir",
             "Source": "Sales Bill", "LocalDrAmt": 178800.0, "LocalCrAmt": 0.0},
        ],
    })

    assert error is None
    assert answer is not None
    # Ashadh opening voucher is carried into Shrawan 2083 (FY start) opening.
    assert "| Shrawan 2083 | 47,932.50 | 0.00 | 0.00 | 0.00 | 0.00 | 47,932.50 | 0.00 |" in answer
    assert "| Ashwin 2083 | 47,932.50 | 0.00 | 308,149.80 | 356,081.50 | -47,931.70 | 0.80 | 0.00 |" in answer
    assert "| Mangsir 2083 | 0.00 | 0.00 | 178,800.00 | 0.00 | 178,800.00 | 178,800.00 | 0.00 |" in answer
    assert "| **Total** | **47,932.50** | **0.00** | **486,949.80** | **356,082.30** | **130,867.50** | **178,800.00** | **0.00** |" in answer
    assert "Shrawan 2082" not in answer
    assert "Poush 2083" not in answer
    assert "Ashadh 2084" not in answer


def test_monthly_ledger_english_requires_gregorian_dates():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "monthly_calendar": "english",
        "records": [{"Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan",
                     "LocalDrAmt": 100.0, "LocalCrAmt": 0.0}],
    })

    assert answer is None
    assert "Gregorian date" in error


def test_detect_monthly_calendar():
    assert app._detect_monthly_calendar("monthly ledger in English date") == "english"
    assert app._detect_monthly_calendar("nepali date ma monthly ledger dekha") == "nepali"
    assert app._detect_monthly_calendar("monthly ledger October ma") == "english"
    assert app._detect_monthly_calendar("monthly ledger Ashwin ma") == "nepali"
    assert app._detect_monthly_calendar("monthly ledger 17/07/2025 dekhi 16/07/2026") == "english"
    assert app._detect_monthly_calendar("monthly ledger 01/04/2082 dekhi") == "nepali"
    assert app._detect_monthly_calendar("monthly ledger ARPITA BHABHI") is None
    # Follow-up: latest explicit signal wins, default is Nepali (BS).
    msgs = [{"role": "user", "content": "monthly ledger in English date"},
            {"role": "user", "content": "monthly ledger ARPITA BHABHI"}]
    assert app._monthly_calendar_preference(msgs) == "english"
    assert app._monthly_calendar_preference(
        [{"role": "user", "content": "monthly ledger ARPITA BHABHI"}]) == "nepali"


@pytest.mark.asyncio
async def test_monthly_ledger_chart_and_dashboard_asks_stay_table_only(monkeypatch):
    """Chart/dashboard phrasings of a Monthly Ledger never append voucher,
    category/source summary sections, charts or KPI cards (either calendar)."""
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("monthly ledger rendering should be deterministic")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        for question in (
            "show me monthly ledger of Alpha Traders in English date with chart",
            "monthly ledger dashboard of Alpha Traders in English date",
            "show me monthly ledger of Alpha Traders in Nepali date with chart",
        ):
            result = await app.run_chat_completion(
                cfg, [{"role": "user", "content": question}], "s")
            assert "error" not in result, question
            assert result["charts"] == [], question
            assert result["kpis"] == [], question
            ans = result["answer"]
            assert "| Month | Debit Amt | Credit Amt | Debit Amt | Credit Amt | Balance | Debit Amt | Credit Amt |" in ans
            for unwanted in ("Voucher Detail", "Cnt by", "Net by Source",
                             "Source Breakup", "Daily Trend", "Monthly Debit vs Credit"):
                assert unwanted not in ans, (question, unwanted)
    finally:
        ex.close()


def test_monthly_ledger_named_month_range_extractors():
    assert app._extract_en_month_range(
        "show monthly ledger from July 2025 to July 2026") == ("2025-07-01", "2026-07-31")
    assert app._extract_bs_month_range(
        "show monthly ledger for Shrawan 2082 to Ashadh 2083") == (
            "Shrawan", 4, 2082, "Ashadh", 3, 2083)
    assert app._extract_bs_month_range(
        "show monthly ledger Ashadh 2083 to Shrawan 2082") is None


def test_monthly_ledger_english_and_nepali_same_period_same_totals():
    """Same account + same FY boundaries in both calendars: identical
    grouped headers and Total amounts; only month labels/splits differ
    (Oct 6,100 English = Ashwin 2,600 + Kartik 3,500 on the BS side)."""
    import base64
    import json

    records = [
        {"VDate_iso": "2025-07-16", "Nepali Miti": "32/03/2082", "Nepali Month": "Ashadh",
         "Source": "Opening", "LocalDrAmt": 22940.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-10-15", "Nepali Miti": "29/06/2082", "Nepali Month": "Ashwin",
         "Source": "Opening", "LocalDrAmt": 2600.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-10-18", "Nepali Miti": "01/07/2082", "Nepali Month": "Kartik",
         "Source": "Opening", "LocalDrAmt": 3500.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-11-10", "Nepali Miti": "24/07/2082", "Nepali Month": "Kartik",
         "Source": "Opening", "LocalDrAmt": 4402.50, "LocalCrAmt": 0.0},
    ]
    base = {"gldesc": "ARPITA BHABHI", "opening_balance": 22940.0,
            "total_debit": 10502.50, "total_credit": 0.0, "closing_balance": 33442.50,
            "period": {"period_specified": True, "from": "2025-07-17", "to": "2026-07-16",
                       "actual_available": {"from": "2025-07-16", "to": "2025-11-10"}},
            "records": records}
    en, en_err = app._render_monthly_ledger(
        {**base, "monthly_calendar": "english"})
    bs, bs_err = app._render_monthly_ledger(
        {**base, "monthly_bs_range": ((2082, 4), (2083, 3))})
    assert en_err is None and bs_err is None

    total_row = ("| **Total** | **22,940.00** | **0.00** | **10,502.50** | **0.00** | "
                 "**10,502.50** | **33,442.50** | **0.00** |")
    assert total_row in en and total_row in bs
    assert "| October 2025 | 22,940.00 | 0.00 | 6,100.00 |" in en
    assert "| Ashwin 2082 | 22,940.00 | 0.00 | 2,600.00 |" in bs
    assert "| Kartik 2082 | 25,540.00 | 0.00 | 7,902.50 |" in bs

    def _grouped(answer):
        token = next(ln for ln in answer.splitlines()
                     if ln.startswith("@@REPORT_META@@"))
        meta = json.loads(base64.b64decode(token.removeprefix("@@REPORT_META@@")))
        return meta["grouped_headers"]

    assert _grouped(en) == _grouped(bs) == [
        {"label": "Description", "span": 1}, {"label": "Opening", "span": 2},
        {"label": "Period", "span": 3}, {"label": "Closing", "span": 2}]
    header = "| Month | Debit Amt | Credit Amt | Debit Amt | Credit Amt | Balance | Debit Amt | Credit Amt |"
    assert header in en and header in bs


def test_monthly_ledger_frontend_matches_accounting_grid():
    from pathlib import Path

    html = (Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")
    # Same component/class for both calendars, identified by meta title.
    assert "titleLC === 'monthly ledger'" in html
    assert "monthly-ledger" in html
    # Accounting-grid styling scoped to Monthly Ledger only.
    assert ".monthly-ledger tr.ledger-name-row" in html
    assert ".monthly-ledger td.month-drill-cell" in html
    assert ".monthly-ledger tr.row-total td:first-child::after" in html
    # Month drill-down wiring + Total-collapse suppression for this report.
    assert "function monthlyDrillDown" in html
    # Date header lines are meta items, never KPI cards (Rs. 16.00 garble).
    assert "'accounting period (fy)': 'Financial Year'" in html
    assert "'print date/time': 'Printed'" in html
    assert "classList.contains('monthly-ledger')) return" in html
    # Excel/PDF actions remain on report cards.
    assert "exportTableDirect(this, 'xlsx')" in html
    assert "exportTableDirect(this, 'pdf')" in html


@pytest.mark.asyncio
async def test_monthly_ledger_bs_named_range_route(monkeypatch):
    """'monthly ledger for Shrawan 2082 to Ashadh 2083' stays a BS monthly
    ledger over that range (not the single-month detailed ledger)."""
    rows = [
        {"Voucher Number": "V1", "Date": "2025-07-17T00:00:00",
         "Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan", "Source": "SB",
         "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
         "Ledger": "Alpha Traders", "Debit Amount": 100.0, "Credit Amount": 0.0},
        {"Voucher Number": "V2", "Date": "2026-07-16T00:00:00",
         "Nepali Miti": "32/03/2083", "Nepali Month": "Ashadh", "Source": "CB",
         "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
         "Ledger": "Alpha Traders", "Debit Amount": 0.0, "Credit Amount": 30.0},
        # Second ledger so the dataset passes the party-column guard
        # (distinct GlDesc > 1); the dashboard filters to Alpha Traders.
        {"Voucher Number": "V9", "Date": "2025-07-17T00:00:00",
         "Nepali Miti": "01/04/2082", "Nepali Month": "Shrawan", "Source": "SB",
         "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
         "Ledger": "Beta Traders", "Debit Amount": 999.0, "Credit Amount": 0.0},
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    try:
        cfg = CompanyConfig(id="ml_bs_range", name="Test", data_profile=profile)
        tools = DataTools(ex, cfg.app.model_dump(), {})
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("monthly ledger rendering should be deterministic")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg,
            [{"role": "user",
              "content": "show me monthly ledger of Alpha Traders for Shrawan 2082 to Ashadh 2083"}],
            "s",
        )
        assert "error" not in result
        ans = result["answer"]
        assert "| Shrawan 2082 | 0.00 | 0.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |" in ans
        assert "| Ashadh 2083 | 100.00 | 0.00 | 0.00 | 30.00 | -30.00 | 70.00 | 0.00 |" in ans
        assert "| Date | Miti |" not in ans
        assert result["charts"] == [] and result["kpis"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_monthly_ledger_english_named_range_route(monkeypatch):
    """'from July 2025 to July 2026' -> 13 Gregorian monthly rows."""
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
            [{"role": "user",
              "content": "show me monthly ledger of Alpha Traders from July 2025 to July 2026"}],
            "s",
        )
        assert "error" not in result
        ans = result["answer"]
        assert "| July 2025 | 0.00 | 0.00 | 100.00 | 30.00 | 70.00 | 70.00 | 0.00 |" in ans
        assert "| July 2026 | 70.00 | 0.00 | 0.00 | 0.00 | 0.00 | 70.00 | 0.00 |" in ans
        assert result["charts"] == [] and result["kpis"] == []
    finally:
        ex.close()


def test_monthly_ledger_default_shows_full_financial_year_all_months():
    """No explicit range: every month of the financial year(s) of the
    period transactions is shown (ARPITA: Jul 2025..Jul 2026 English,
    Shrawan 2082..Ashadh 2083 Nepali), including zero months after the
    last voucher — not trimmed to transaction months."""
    records = [
        {"VDate_iso": "2025-07-16", "Nepali Miti": "32/03/2082", "Nepali Month": "Ashadh",
         "Source": "Opening", "LocalDrAmt": 22940.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-10-15", "Nepali Miti": "29/06/2082", "Nepali Month": "Ashwin",
         "Source": "Opening", "LocalDrAmt": 2600.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-10-18", "Nepali Miti": "01/07/2082", "Nepali Month": "Kartik",
         "Source": "Opening", "LocalDrAmt": 3500.0, "LocalCrAmt": 0.0},
        {"VDate_iso": "2025-11-10", "Nepali Miti": "24/07/2082", "Nepali Month": "Kartik",
         "Source": "Opening", "LocalDrAmt": 4402.50, "LocalCrAmt": 0.0},
    ]
    base = {"gldesc": "ARPITA BHABHI", "opening_balance": 0.0,
            "total_debit": 33442.50, "total_credit": 0.0,
            "closing_balance": 33442.50, "records": records}

    en, en_err = app._render_monthly_ledger({**base, "monthly_calendar": "english"})
    assert en_err is None
    for month in ("July 2025", "August 2025", "September 2025", "October 2025",
                  "November 2025", "December 2025", "January 2026", "February 2026",
                  "March 2026", "April 2026", "May 2026", "June 2026", "July 2026"):
        assert f"| {month} |" in en, month
    assert "| December 2025 | 33,442.50 | 0.00 | 0.00 | 0.00 | 0.00 | 33,442.50 | 0.00 |" in en
    assert "| July 2026 | 33,442.50 | 0.00 | 0.00 | 0.00 | 0.00 | 33,442.50 | 0.00 |" in en

    bs, bs_err = app._render_monthly_ledger({**base, "current_bs_period": [2083, 8]})
    assert bs_err is None
    for month in ("Shrawan 2082", "Bhadra 2082", "Ashwin 2082", "Kartik 2082",
                  "Mangsir 2082", "Poush 2082", "Magh 2082", "Falgun 2082",
                  "Chaitra 2082", "Baishakh 2083", "Jestha 2083", "Ashadh 2083"):
        assert f"| {month} |" in bs, month
    assert "| Mangsir 2082 | 33,442.50 | 0.00 | 0.00 | 0.00 | 0.00 | 33,442.50 | 0.00 |" in bs


def test_monthly_ledger_requires_bs_fields_instead_of_guessing():
    answer, error = app._render_monthly_ledger({
        "gldesc": "Alpha Traders",
        "records": [{"VDate": "2025-07-16", "LocalDrAmt": 100.0, "LocalCrAmt": 0.0}],
    })

    assert answer is None
    assert "Nepali Month or Nepali Miti" in error
