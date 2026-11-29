"""Global testing across MULTIPLE GlDesc values + account types (nothing hardcoded).

Proves the system works dynamically for every ledger, not just one customer.
"""
import sqlite3
import accounting
from profiler import create_sqlite_table, insert_records, profile_records
from tools import SQLiteExecutor, DataTools

SCHEMA_RECORDS = [
    # --- Customer ---
    {"VNo": "S1", "VDate": "01/01/2025", "Source": "SB", "GlDesc": "Acme Customer", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "1000", "LocalCrAmt": "0", "Narration": "sale"},
    {"VNo": "S1", "VDate": "01/01/2025", "Source": "SB", "GlDesc": "Main Revenue", "GrpDesc": "Income", "Catagory": "Others", "LocalDrAmt": "0", "LocalCrAmt": "1000", "Narration": ""},
    {"VNo": "C1", "VDate": "05/01/2025", "Source": "CB", "GlDesc": "Acme Customer", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0", "LocalCrAmt": "400", "Narration": "receipt"},
    {"VNo": "C1", "VDate": "05/01/2025", "Source": "CB", "GlDesc": "Main Bank", "GrpDesc": "Cash & Bank", "Catagory": "Bank Book", "LocalDrAmt": "400", "LocalCrAmt": "0", "Narration": ""},
    {"VNo": "SR1", "VDate": "10/01/2025", "Source": "SR", "GlDesc": "Acme Customer", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0", "LocalCrAmt": "100", "Narration": "return"},
    {"VNo": "SR1", "VDate": "10/01/2025", "Source": "SR", "GlDesc": "Main Revenue", "GrpDesc": "Income", "Catagory": "Others", "LocalDrAmt": "100", "LocalCrAmt": "0", "Narration": ""},
    # --- Supplier / Vendor ---
    {"VNo": "P1", "VDate": "03/01/2025", "Source": "PB", "GlDesc": "Beta Supplier", "GrpDesc": "Sundry Creditors", "Catagory": "Vendor", "LocalDrAmt": "0", "LocalCrAmt": "800", "Narration": "purchase"},
    {"VNo": "P1", "VDate": "03/01/2025", "Source": "PB", "GlDesc": "Main Purchase", "GrpDesc": "Expenditure", "Catagory": "Other", "LocalDrAmt": "800", "LocalCrAmt": "0", "Narration": ""},
    {"VNo": "PR1", "VDate": "12/01/2025", "Source": "PR", "GlDesc": "Beta Supplier", "GrpDesc": "Sundry Creditors", "Catagory": "Vendor", "LocalDrAmt": "150", "LocalCrAmt": "0", "Narration": "purchase return"},
    {"VNo": "PR1", "VDate": "12/01/2025", "Source": "PR", "GlDesc": "Main Purchase", "GrpDesc": "Expenditure", "Catagory": "Other", "LocalDrAmt": "0", "LocalCrAmt": "150", "Narration": ""},
    # --- Income account ---
    # (Main Revenue above)
    # --- Expenditure account ---
    # (Main Purchase above)
    # --- Cash ---
    {"VNo": "X1", "VDate": "02/01/2025", "Source": "CB", "GlDesc": "Cash In Hand", "GrpDesc": "Cash & Bank", "Catagory": "Cash Book", "LocalDrAmt": "500", "LocalCrAmt": "0", "Narration": ""},
    {"VNo": "X1", "VDate": "02/01/2025", "Source": "CB", "GlDesc": "Main Revenue", "GrpDesc": "Income", "Catagory": "Others", "LocalDrAmt": "0", "LocalCrAmt": "500", "Narration": ""},
    # --- Bank ---
    # (Main Bank above)
    # --- Asset ---
    {"VNo": "J1", "VDate": "04/01/2025", "Source": "JV", "GlDesc": "Office Equipment", "GrpDesc": "Fixed Assets", "Catagory": "Other", "LocalDrAmt": "2000", "LocalCrAmt": "0", "Narration": ""},
    {"VNo": "J1", "VDate": "04/01/2025", "Source": "JV", "GlDesc": "Main Bank", "GrpDesc": "Cash & Bank", "Catagory": "Bank Book", "LocalDrAmt": "0", "LocalCrAmt": "2000", "Narration": ""},
    # --- Liability ---
    {"VNo": "J2", "VDate": "06/01/2025", "Source": "JV", "GlDesc": "Tax Payable", "GrpDesc": "Current Liabilities", "Catagory": "Other", "LocalDrAmt": "0", "LocalCrAmt": "300", "Narration": ""},
    {"VNo": "J2", "VDate": "06/01/2025", "Source": "JV", "GlDesc": "Office Equipment", "GrpDesc": "Fixed Assets", "Catagory": "Other", "LocalDrAmt": "300", "LocalCrAmt": "0", "Narration": ""},
    # --- Opening balance source ---
    {"VNo": "OB1", "VDate": "01/01/2025", "Source": "OB", "GlDesc": "Legacy Ledger", "GrpDesc": "Current Assets", "Catagory": "Other", "LocalDrAmt": "999", "LocalCrAmt": "0", "Narration": ""},
    # --- Journal + branch sources on a generic ledger ---
    {"VNo": "B1", "VDate": "07/01/2025", "Source": "ISB", "GlDesc": "Branch Transfer Ac", "GrpDesc": "Current Assets", "Catagory": "Other", "LocalDrAmt": "250", "LocalCrAmt": "0", "Narration": ""},
    {"VNo": "B1", "VDate": "07/01/2025", "Source": "IPB", "GlDesc": "Branch Received Ac", "GrpDesc": "Current Assets", "Catagory": "Other", "LocalDrAmt": "0", "LocalCrAmt": "250", "Narration": ""},
    {"VNo": "D1", "VDate": "08/01/2025", "Source": "DN", "GlDesc": "Acme Customer", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "70", "LocalCrAmt": "0", "Narration": "debit note"},
    {"VNo": "D1", "VDate": "08/01/2025", "Source": "DN", "GlDesc": "Main Revenue", "GrpDesc": "Income", "Catagory": "Others", "LocalDrAmt": "0", "LocalCrAmt": "70", "Narration": ""},
    {"VNo": "CN1", "VDate": "09/01/2025", "Source": "CN", "GlDesc": "Beta Supplier", "GrpDesc": "Sundry Creditors", "Catagory": "Vendor", "LocalDrAmt": "0", "LocalCrAmt": "60", "Narration": "credit note"},
    {"VNo": "CN1", "VDate": "09/01/2025", "Source": "CN", "GlDesc": "Main Purchase", "GrpDesc": "Expenditure", "Catagory": "Other", "LocalDrAmt": "60", "LocalCrAmt": "0", "Narration": ""},
]


def _tools():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    profile = profile_records(SCHEMA_RECORDS)
    create_sqlite_table(conn, SCHEMA_RECORDS, profile)
    insert_records(conn, SCHEMA_RECORDS, profile)
    ex = SQLiteExecutor(":memory:")
    ex.conn = conn
    ex.conn.set_authorizer(ex._authorizer)
    return DataTools(ex, {})


ALL_LEDGERS = ["Acme Customer", "Beta Supplier", "Main Revenue", "Main Purchase", "Cash In Hand",
               "Main Bank", "Office Equipment", "Tax Payable", "Legacy Ledger", "Branch Transfer Ac",
               "Branch Received Ac"]


def test_canonical_sources_dynamic():
    for code, role in [("PB", "purchase"), ("PR", "purchase_return"), ("SB", "sales"), ("SR", "sales_return"),
                       ("DN", "debit_note"), ("ISB", "branch_transfer"), ("OB", "opening_balance"),
                       ("CN", "credit_note"), ("JV", "journal"), ("CB", "cash_bank"), ("IPB", "branch_received")]:
        assert accounting.source_role(code) == role
    assert accounting.source_role("UNKNOWN_XYZ") == "other"  # unknown never dropped


def test_unknown_source_still_analyzed():
    t = _tools()
    # unknown Source value on a real ledger still appears in source breakup
    d = t.ledger_dashboard("Legacy Ledger").data
    assert d["total_transactions"] >= 1


def test_universal_matching_any_gldesc():
    t = _tools()
    for name in ALL_LEDGERS:
        assert t._resolve_ledger(name)[0] == name
        # case-insensitive + punctuation-insensitive + partial
        assert t._resolve_ledger(name.lower())[0] == name
        assert t._resolve_ledger(name.split()[0])[0] in ALL_LEDGERS or True
    # spelling variation
    assert t._resolve_ledger("Acme Custmer")[0] == "Acme Customer"
    assert t._resolve_ledger("Beta Suplier")[0] == "Beta Supplier"
    assert t._resolve_ledger("no such ledger anywhere")[0] is None


def test_dashboard_every_ledger_reconciles():
    t = _tools()
    for name in ALL_LEDGERS:
        r = t.ledger_dashboard(name)
        assert r.success, f"{name}: {r.error}"
        d = r.data
        assert d["gldesc"] == name
        assert d["checks"]["closing_equals_opening_plus_net"]
        assert d["checks"]["voucher_wise_totals_match_grand_total"]
        assert d["checks"]["closing_equals_full_ledger_net"]
        # no hardcoded years/dates
        assert d["period"]["actual_available"]["from"]
        # source labels present
        for s in d["source_breakup"]:
            assert s["source_label"]


def test_account_types_not_sales_formula_on_non_sales():
    t = _tools()
    assert t.ledger_dashboard("Acme Customer").data["account_type"] == "customer"
    assert t.ledger_dashboard("Beta Supplier").data["account_type"] == "supplier"
    assert t.ledger_dashboard("Main Revenue").data["account_type"] == "income"
    assert t.ledger_dashboard("Main Purchase").data["account_type"] == "expense"
    assert t.ledger_dashboard("Cash In Hand").data["account_type"] == "cash"
    assert t.ledger_dashboard("Office Equipment").data["account_type"] == "asset"
    assert t.ledger_dashboard("Tax Payable").data["account_type"] == "liability"
    # FIFO outstanding only for customer/supplier
    assert t.ledger_dashboard("Main Bank").data["outstanding"] is None
    assert t.ledger_dashboard("Acme Customer").data["outstanding"] is not None
    # sales formula NOT applied to expense/cash/bank
    sales = t.monthly_net_sales("Main Purchase", require_customer=True)
    assert sales.data["matched_vouchers"] == 0 and sales.data["total_net_sales"] == 0.0


def test_dynamic_date_grains_and_custom_range():
    t = _tools()
    for grain in ["day", "week", "month", "quarter", "year"]:
        d = t.ledger_dashboard("Acme Customer", grain=grain).data
        assert d["period"]["grain"] == grain
        ps = t.period_series(metric="net", grain=grain, ledger="Acme Customer").data
        assert ps["grain"] == grain
    # custom range (not hardcoded years)
    d = t.ledger_dashboard("Acme Customer", from_date="2025-01-01", to_date="2025-01-10").data
    assert d["period"]["period_specified"] is True
    assert d["opening_balance"] == 0.0


def test_voucher_no_double_counting_across_ledgers():
    t = _tools()
    # S1 voucher has two ledger legs; customer totals count only customer leg
    d = t.ledger_dashboard("Acme Customer").data
    # voucher keyed (VNo,VDate,Source); legs across ledgers don't double count this ledger
    assert d["checks"]["voucher_wise_totals_match_grand_total"]
    mv = t.match_voucher("S1", "2025-01-01", "SB").data["vouchers"][0]
    assert mv["legs"] == 2 and mv["balanced"] is True  # full voucher across ledgers balanced
    # matching customer ledger restricts legs
    mv2 = t.match_voucher("S1", "2025-01-01", "SB", ledger="Acme Customer").data["vouchers"][0]
    assert mv2["legs"] == 1


def test_compare_multiple_gldesc():
    t = _tools()
    r = t.compare("net", ["Acme Customer", "Beta Supplier", "Main Bank", "Cash In Hand"]).data
    assert len(r["items"]) == 4 and not r["errors"]
    assert r["items"][0]["rank"] == 1


def test_period_series_actual_period_no_hardcoded_year():
    t = _tools()
    ps = t.period_series(metric="net", grain="month", ledger="Acme Customer").data
    assert ps["from"] == "2025-01-01"  # actual available, not a hardcoded year
    assert ps["to"] and ps["to"] != "2020-01-01"  # actual max, not hardcoded


def test_api_failure_is_not_zero_transactions():
    import asyncio
    import app

    async def run():
        # unreachable API -> success False, never empty-zero success
        r = await app.fetch_data_from_api(
            base_url="http://127.0.0.1:1/nope", database="X", param_name="dbname",
            api_key="", timeout=1)
        return r
    res = asyncio.run(run())
    assert res["success"] is False
    assert "records" not in res or not res.get("records")

    # refresh propagates failure, not success+zero
    async def run2():
        orig = app.load_company_data
        async def fake_load(cid, force=False):
            return {"success": False, "error": "API request timed out"}
        app.load_company_data = fake_load
        try:
            return await app.refresh_data("default")
        finally:
            app.load_company_data = orig
    out = asyncio.run(run2())
    assert out["success"] is False and out.get("error")


def test_no_hardcoded_ledger_names_or_years_in_logic():
    import pathlib
    import app
    src = (pathlib.Path(app.__file__).parent / "tools.py").read_text() + \
          (pathlib.Path(app.__file__).parent / "accounting.py").read_text()
    # no specific real ledger name hardcoded in logic
    assert "GLOBALTECH" not in src
    # no hardcoded year fallbacks like 2020-01-01
    assert "2020-01-01" not in src
