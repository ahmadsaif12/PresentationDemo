"""'Sabai accounts ko ledger dikhao' -- every account, its own ledger table.

Per account: Date, Voucher No, Debit, Credit, Running Balance (Dr/Cr),
undated rows included; then Opening/Total Debit/Total Credit/Closing;
finally a summary table (Account, Total Debit, Total Credit, Closing).
Rendered deterministically server-side -- no LLM call, nothing truncated.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _row(ledger, vno, date, dr, cr, source="SB", grp="Sundry Debtors"):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": "32/03/2082",
        "Nepali Month": "Ashadh", "Source": source, "Catagory": "Customer",
        "Account Group": grp, "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


ROWS = [
    _row("Alpha Traders", "V1", "2025-07-16T00:00:00", 100.0, 0.0),
    _row("Alpha Traders", "V2", "2025-07-20T00:00:00", 0.0, 30.0),
    _row("Alpha Traders", "V3", "not-a-date", 10.0, 5.0),  # undated: included
    _row("Beta Suppliers", "V9", "2025-07-16T00:00:00", 50.0, 0.0, source="PB"),
    _row("Beta Suppliers", "V10", "2025-08-01T00:00:00", 0.0, 80.0, source="PB"),
]


def _setup(rows=ROWS):
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="all_acct_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def test_all_accounts_ledgers_tool_totals_and_running_balance():
    _, tools, ex = _setup()
    try:
        res = tools.all_accounts_ledgers()
        assert res.success, res.error
        d = res.data
        assert d["account_count"] == 2
        assert d["total_transactions"] == 5
        assert d["undated_rows"] == 1

        alpha, beta = d["accounts"]
        assert alpha["gldesc"] == "Alpha Traders"
        assert alpha["opening_balance"] == 0.0
        assert alpha["total_debit"] == 110.0
        assert alpha["total_credit"] == 35.0
        assert alpha["closing_balance"] == 75.0
        assert [r["running_balance"] for r in alpha["rows"]] == [100.0, 70.0, 75.0]
        assert alpha["rows"][2]["date"] is None  # undated included, not dropped

        assert beta["total_debit"] == 50.0
        assert beta["total_credit"] == 80.0
        assert beta["closing_balance"] == -30.0

        assert d["summary"][0]["gldesc"] == "Alpha Traders"
        assert d["summary"][0]["total_debit"] == 110.0
        assert d["summary"][0]["total_credit"] == 35.0
        assert d["summary"][0]["closing_balance"] == 75.0
        # Ledger metadata (code/group/category) is added for report columns.
        assert d["summary"][0]["grpdesc"] == "Sundry Debtors"
        assert d["summary"][0]["catagory"] == "Customer"
    finally:
        ex.close()


def test_render_all_accounts_ledger_format():
    _, tools, ex = _setup()
    try:
        data = tools.all_accounts_ledgers().data
    finally:
        ex.close()
    md = app._render_all_accounts_ledger(data)

    assert "## Alpha Traders (Sundry Debtors)" in md
    assert "| Date | Miti | Voucher No. | Particulars | Debit | Credit | Running Balance |" in md
    assert "| 2025-07-16 | 32/03/2082 | V1 | — | 100.00 | 0.00 | 100.00 Dr |" in md
    # Undated row present with a visible placeholder date.
    assert "| — | 32/03/2082 | V3 | — | 10.00 | 5.00 | 75.00 Dr |" in md
    # Per-account totals block.
    assert "**Opening Balance:** 0.00 Dr" in md
    assert "**Total Debit:** 110.00" in md
    assert "**Total Credit:** 35.00" in md
    assert "**Closing Balance:** 75.00 Dr" in md
    # Final summary tables with the requested columns.
    assert "| Account Name | Total Debit | Total Credit | Closing Balance (Dr/Cr) |" in md
    assert "| Alpha Traders | 110.00 | 35.00 | 75.00 Dr |" in md
    assert "| Beta Suppliers | 50.00 | 80.00 | 30.00 Cr |" in md
    assert "| S.N. | Code | Description | Opening Dr. | Opening Cr. | Period Dr. | Period Cr. | Balance | Closing Dr. | Closing Cr. |" in md
    assert "**Financial Year:**" in md and "**Printed:**" in md


def test_all_accounts_intent_detection():
    assert app._all_accounts_ledger_intent("Sabai accounts ko ledger dikhao") is True
    assert app._all_accounts_ledger_intent("show ledger of all accounts") is True
    assert app._all_accounts_ledger_intent("all accounts ko ledger banao") is True
    assert app._all_accounts_ledger_intent("Harek account ko ledger chahiyo") is True
    # Single-account / other reports must not trigger it.
    assert app._all_accounts_ledger_intent("show me the ledger of Kumar Chaulagain") is False
    assert app._all_accounts_ledger_intent("trial balance dikhao") is False
    assert app._all_accounts_ledger_intent("balance sheet banao") is False
    assert app._all_accounts_ledger_intent("what is the debit amount of X on date voucher 5") is False


@pytest.mark.asyncio
async def test_all_accounts_question_bypasses_llm(monkeypatch):
    cfg, tools, ex = _setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for all-accounts ledger")
        )
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Sabai accounts ko ledger dikhao"}], "s"
        )
        assert "error" not in result
        assert "## Alpha Traders" in result["answer"]
        assert "## Beta Suppliers" in result["answer"]
        assert "| Alpha Traders | 110.00 | 35.00 | 75.00 Dr |" in result["answer"]
    finally:
        ex.close()
