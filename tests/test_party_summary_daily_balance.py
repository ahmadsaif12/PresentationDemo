"""Customer-wise sales / supplier purchase summary, date-wise balances, exact TB.

These cover the extended accounting intelligence:
- party_activity_summary: only Customer rows, sales vs returns separated,
  VAT/collections/opening balances excluded, net = sales - returns,
- daily_balance_statement: opening before the period, day-by-day continuity,
  closing reconciliation, undated entries reported separately,
- trial balance: a real 0.14 difference is never reported as balanced,
- the chat routes answer deterministically (no LLM call),
- Excel/PDF exports keep numbers numeric and produce real files.
"""

import base64
import io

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


ROWS = [
    # ---- Customer Alpha: opening + sale + return + collection + undated ----
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "OB1", "2025-07-10T00:00:00", 500.0, 0.0, "OB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V1", "2025-07-16T00:00:00", 1130.0, 0.0, "SB"),
    _row("Sales A/C", "INCOME", "Other", "V1", "2025-07-16T00:00:00", 0.0, 1000.0, "SB"),
    _row("VALUE ADDED TAX", "CURRENT LIABILITIES", "Other", "V1", "2025-07-16T00:00:00", 0.0, 130.0, "SB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V2", "2025-07-20T00:00:00", 0.0, 113.0, "SR"),
    _row("Sales Return", "INCOME", "Other", "V2", "2025-07-20T00:00:00", 100.0, 0.0, "SR"),
    _row("VALUE ADDED TAX", "CURRENT LIABILITIES", "Other", "V2", "2025-07-20T00:00:00", 13.0, 0.0, "SR"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V3", "2025-07-21T00:00:00", 0.0, 200.0, "CB"),
    _row("Bank", "CASH & BANK", "Bank Book", "V3", "2025-07-21T00:00:00", 200.0, 0.0, "CB"),
    _row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "", None, 70.0, 0.0, "Opening"),
    # ---- Customer Beta: sale only ----
    _row("Beta Store", "SUNDRY DEBTORS", "Customer", "V4", "2025-07-17T00:00:00", 565.0, 0.0, "SB"),
    _row("Sales A/C", "INCOME", "Other", "V4", "2025-07-17T00:00:00", 0.0, 500.0, "SB"),
    _row("VALUE ADDED TAX", "CURRENT LIABILITIES", "Other", "V4", "2025-07-17T00:00:00", 0.0, 65.0, "SB"),
    # ---- Supplier Gamma: purchase + purchase return ----
    _row("Gamma Suppliers", "SUNDRY CREDITORS", "Vendor", "P1", "2025-07-18T00:00:00", 0.0, 452.0, "PB"),
    _row("Purchase A/C", "EXPENDITURE", "Other", "P1", "2025-07-18T00:00:00", 400.0, 0.0, "PB"),
    _row("VALUE ADDED TAX", "CURRENT LIABILITIES", "Other", "P1", "2025-07-18T00:00:00", 52.0, 0.0, "PB"),
    _row("Gamma Suppliers", "SUNDRY CREDITORS", "Vendor", "P2", "2025-07-19T00:00:00", 56.5, 0.0, "PR"),
    _row("Purchase Return", "EXPENDITURE", "Other", "P2", "2025-07-19T00:00:00", 0.0, 50.0, "PR"),
    _row("VALUE ADDED TAX", "CURRENT LIABILITIES", "Other", "P2", "2025-07-19T00:00:00", 0.0, 6.5, "PR"),
]


def _setup(rows=ROWS, config_id="party_test"):
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id=config_id, name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def _no_llm(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for deterministic reports")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))


# ---------------------------------------------------------------- party summary

def test_customer_wise_sales_returns_separated_and_vat_excluded():
    _, tools, ex = _setup()
    try:
        res = tools.party_activity_summary("customer")
        assert res.success, res.error
        d = res.data
        by_name = {r["party"]: r for r in d["rows"]}
        assert set(by_name) == {"Alpha Traders", "Beta Store"}  # no supplier rows
        assert by_name["Alpha Traders"]["total"] == 1000.0   # Sales Cr, not 1130 incl. VAT
        assert by_name["Alpha Traders"]["returns"] == 100.0  # Sales Return Dr, not 113 incl. VAT
        assert by_name["Alpha Traders"]["net"] == 900.0
        assert by_name["Beta Store"]["total"] == 500.0
        assert by_name["Beta Store"]["returns"] == 0.0
        assert d["grand"] == {"total": 1500.0, "returns": 100.0, "net": 1400.0,
                              "vouchers": 2, "return_vouchers": 1}
    finally:
        ex.close()


def test_supplier_wise_purchase_summary():
    _, tools, ex = _setup()
    try:
        d = tools.party_activity_summary("supplier").data
        assert [r["party"] for r in d["rows"]] == ["Gamma Suppliers"]
        row = d["rows"][0]
        assert row["total"] == 400.0    # Purchase Dr, VAT excluded
        assert row["returns"] == 50.0   # Purchase Return Cr
        assert row["net"] == 350.0
    finally:
        ex.close()


def test_party_summary_top_n_keeps_grand_totals():
    _, tools, ex = _setup()
    try:
        d = tools.party_activity_summary("customer", top_n=1).data
        assert d["parties_shown"] == 1 and d["parties_total"] == 2
        assert d["rows"][0]["party"] == "Alpha Traders"  # highest net
        assert d["grand"]["net"] == 1400.0  # grand total is over ALL parties
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_top_customers_route_uses_party_summary(monkeypatch):
    cfg, tools, ex = _setup(config_id="top_customers")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "top 1 customers by sales"}], "s"
        )
        ans = result["answer"]
        assert "| Alpha Traders | 1,000.00 | 100.00 | 900.00 |" in ans
        assert "| Beta Store |" not in ans
        assert "| **Grand Total** | **1,500.00** | **100.00** | **1,400.00** |" in ans
    finally:
        ex.close()


# ---------------------------------------------------------------- daily balance

def test_daily_balance_opening_continuity_and_closing():
    _, tools, ex = _setup()
    try:
        res = tools.daily_balance_statement("Alpha Traders", "2025-07-16", "2025-07-21")
        assert res.success, res.error
        d = res.data
        assert d["opening_balance"] == 500.0  # everything before from_date, incl. OB
        assert [r["date"] for r in d["rows"]] == ["2025-07-16", "2025-07-20", "2025-07-21"]
        first, second, third = d["rows"]
        assert (first["opening"], first["debit"], first["credit"], first["closing"]) == (500.0, 1130.0, 0.0, 1630.0)
        assert (second["opening"], second["closing"]) == (1630.0, 1517.0)
        assert (third["opening"], third["closing"]) == (1517.0, 1317.0)
        assert d["total_debit"] == 1130.0 and d["total_credit"] == 313.0
        assert d["closing_balance"] == 1317.0
        assert d["continuity_ok"] is True and d["reconciles"] is True
        assert d["undated"]["entries"] == 1
        assert d["closing_including_undated"] == 1387.0
    finally:
        ex.close()


# ---------------------------------------------------------------- trial balance

def test_trial_balance_reports_exact_difference():
    rows = [
        _row("Ledger A", "CURRENT ASSETS", "Other", "J1", "2025-07-16T00:00:00", 100.14, 0.0, "JV"),
        _row("Ledger B", "CURRENT LIABILITIES", "Other", "J1", "2025-07-16T00:00:00", 0.0, 100.0, "JV"),
    ]
    _, tools, ex = _setup(rows)
    try:
        d = tools.trial_balance("2025-07-16").data
        assert d["balanced"] is False
        assert d["difference"] == 0.14
        assert d["total_debit_balance"] == 100.14
        assert d["total_credit_balance"] == 100.0
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_trial_balance_route_shows_difference_never_balanced(monkeypatch):
    rows = [
        _row("Ledger A", "CURRENT ASSETS", "Other", "J1", "2025-07-16T00:00:00", 100.14, 0.0, "JV"),
        _row("Ledger B", "CURRENT LIABILITIES", "Other", "J1", "2025-07-16T00:00:00", 0.0, 100.0, "JV"),
        # a second Source keeps this a voucher-accounting schema for routing
        _row("Bank", "CASH & BANK", "Bank Book", "C1", "2025-07-16T00:00:00", 20.0, 0.0, "CB"),
        _row("Ledger A", "CURRENT ASSETS", "Other", "C1", "2025-07-16T00:00:00", 0.0, 20.0, "CB"),
    ]
    cfg, tools, ex = _setup(rows, config_id="tb_diff")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(cfg, [{"role": "user", "content": "trial balance"}], "s")
        ans = result["answer"]
        assert "Difference (Dr − Cr):** Rs. 0.14" in ans
        assert "Not balanced" in ans
        assert "Balanced ✓" not in ans
    finally:
        ex.close()


# ---------------------------------------------------------------- chat routes

@pytest.mark.asyncio
async def test_customer_wise_sales_route_no_llm(monkeypatch):
    cfg, tools, ex = _setup(config_id="cust_route")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "customer wise sales analysis dikhao"}], "s"
        )
        ans = result["answer"]
        assert "| Customer Name | Total Sales | Sales Return | Net Sales |" in ans
        assert "| Alpha Traders | 1,000.00 | 100.00 | 900.00 |" in ans
        assert "| **Grand Total** | **1,500.00** | **100.00** | **1,400.00** |" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_date_wise_opening_closing_route_no_llm(monkeypatch):
    cfg, tools, ex = _setup(config_id="daily_route")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        result = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "date wise opening and closing balance of Alpha Traders"}], "s"
        )
        ans = result["answer"]
        assert "Date-wise Opening & Closing Balance" in ans
        assert "| Date | Opening Balance | Debit | Credit | Closing Balance |" in ans
        assert "| 2025-07-21 | 1,517.00 Dr | 0.00 | 200.00 | 1,317.00 Dr |" in ans
    finally:
        ex.close()


# ---------------------------------------------------------------- follow-ups

@pytest.mark.asyncio
async def test_followup_top_n_on_last_table_no_llm(monkeypatch):
    cfg, tools, ex = _setup(config_id="followup_topn")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        history = [
            {"role": "user", "content": "some report"},
            {"role": "assistant", "content":
                "| Customer | Net Sales |\n| --- | ---: |\n| A | 100.00 |\n| B | 300.00 |\n| C | 200.00 |"},
            {"role": "user", "content": "show only top 2"},
        ]
        result = await app.run_chat_completion(cfg, history, "s")
        ans = result["answer"]
        assert "| B | 300.00 |" in ans and "| C | 200.00 |" in ans
        assert "| A | 100.00 |" not in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_followup_chart_conversion_no_llm(monkeypatch):
    cfg, tools, ex = _setup(config_id="followup_chart")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        history = [
            {"role": "user", "content": "some report"},
            {"role": "assistant", "content":
                "| Customer | Net Sales |\n| --- | ---: |\n| A | 100.00 |\n| B | 300.00 |"},
            {"role": "user", "content": "convert this into a bar chart"},
        ]
        result = await app.run_chat_completion(cfg, history, "s")
        assert result["charts"], "a chart must be produced"
        chart = result["charts"][0]
        assert chart["type"] == "bar"
        assert chart["labels"] == ["B", "A"]  # sorted highest first
        assert chart["series"][0]["data"] == [300.0, 100.0]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_followup_keeps_date_range_from_conversation(monkeypatch):
    cfg, tools, ex = _setup(config_id="context_dates")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        _no_llm(monkeypatch)
        history = [
            {"role": "user", "content": "customer wise sales from 2025-07-16 to 2025-07-16"},
            {"role": "assistant", "content": "| Customer Name | Total Sales | Sales Return | Net Sales |\n| --- | ---: | ---: | ---: |\n| Alpha Traders | 1,000.00 | 0.00 | 1,000.00 |"},
            {"role": "user", "content": "now supplier wise purchase"},
        ]
        result = await app.run_chat_completion(cfg, history, "s")
        # The 2025-07-16 range is carried over, so Gamma's 18/07 purchase is excluded.
        assert "Gamma Suppliers" not in result["answer"]
    finally:
        ex.close()


# ---------------------------------------------------------------- exports

def test_xlsx_export_keeps_numbers_numeric():
    from openpyxl import load_workbook
    _, tools, ex = _setup()
    try:
        res = tools.export_table([{"Party": "Alpha", "Amount": "1,234.56", "Code": "0001"}], "xlsx")
        assert res.success, res.error
        wb = load_workbook(io.BytesIO(base64.b64decode(res.data["content"])))
        ws = wb.active
        # Report exports carry company/title/date headings; locate the header
        # row instead of assuming row 1.
        header_row = next(
            row for row in range(1, ws.max_row + 1)
            if ws.cell(row=row, column=1).value == "Party"
        )
        assert ws.cell(row=header_row + 1, column=2).value == 1234.56
        assert ws.cell(row=header_row + 1, column=3).value == "0001"  # zero-padded code stays text
        assert ws.cell(row=header_row + 1, column=2).number_format == '#,##0.00'
    finally:
        ex.close()


def test_xlsx_export_includes_report_heading_and_grouped_headers():
    from openpyxl import load_workbook
    _, tools, ex = _setup()
    try:
        rows = [{
            "S.N.": "1", "Account Code": "0001", "Account Name": "Alpha",
            "Opening Dr.": "1,000.00", "Opening Cr.": "0.00",
            "Period Dr.": "500.00", "Period Cr.": "200.00",
            "Closing Dr.": "1,300.00", "Closing Cr.": "0.00",
        }]
        report = {
            "company": "A.B.N. Enterprises", "branch": "Biratnagar",
            "title": "Trial Balance", "financial_year": "2082/83",
            "from_date": "2025-07-17", "to_date": "2026-07-16",
            "as_of_date": "2026-07-16", "print_datetime": "2026-12-10 09:00:00",
            "grouped_headers": [
                {"label": "Description", "span": 3},
                {"label": "Opening", "span": 2},
                {"label": "Period", "span": 2},
                {"label": "Closing", "span": 2},
            ],
        }
        res = tools.export_table(rows, "xlsx", report)
        assert res.success, res.error
        ws = load_workbook(io.BytesIO(base64.b64decode(res.data["content"]))).active
        values = [str(c.value or "") for c in ws["A"]]
        assert "A.B.N. Enterprises" in values
        assert any(v == "Branch: Biratnagar" for v in values)
        assert "Trial Balance" in values
        group_row = next(r for r in range(1, ws.max_row + 1)
                         if ws.cell(row=r, column=1).value == "Description")
        assert ws.cell(row=group_row, column=4).value == "Opening"
        header_row = group_row + 1
        assert ws.cell(row=header_row, column=2).value == "Account Code"
        data_row = header_row + 1
        assert ws.cell(row=data_row, column=2).value == "0001"  # code stays text
        assert ws.cell(row=data_row, column=4).value == 1000.0
        assert ws.cell(row=data_row, column=4).number_format == '#,##0.00'
    finally:
        ex.close()


def test_pdf_export_produces_a_pdf():
    _, tools, ex = _setup()
    try:
        rows = [{"Party": f"Party {i}", "Amount": i * 10.5} for i in range(1, 40)]
        res = tools.export_table(rows, "pdf")
        assert res.success, res.error
        raw = base64.b64decode(res.data["content"])
        assert raw.startswith(b"%PDF")
        assert res.data["filename"].endswith(".pdf")
    finally:
        ex.close()
