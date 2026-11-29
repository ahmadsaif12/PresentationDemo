"""GlDesc-based voucher matching + net sales + dynamic ledger dashboard.

Supplied-scenario test data (synthetic, NOT hardcoded in app): four customer
SB sales vouchers for GLOBALTECH NEPAL PVT. LTD July->October 2026, each with
Sales Revenue A/C + Discount + Value Added Tax, plus CB collections and another
customer. Asserts Rs900 / Rs1350 / Rs1800 / Rs2700 -> total Rs6750.
"""

import sqlite3

from profiler import create_sqlite_table, insert_records, profile_records
from tools import SQLiteExecutor, DataTools

CUSTOMER = "GLOBALTECH NEPAL PVT. LTD"


def _sales_voucher(records, vno, date, revenue, discount, vat, customer_dr,
                   customer=CUSTOMER, source="SB", category="Customer"):
    records.append({"VNo": vno, "VDate": date, "Source": source, "GlDesc": customer,
                    "GrpDesc": "Sundry Debtors", "Catagory": category,
                    "LocalDrAmt": str(customer_dr), "LocalCrAmt": "0", "Narration": "sale"})
    records.append({"VNo": vno, "VDate": date, "Source": source, "GlDesc": "Sales Revenue A/C",
                    "GrpDesc": "Sales", "Catagory": "Income", "LocalDrAmt": "0",
                    "LocalCrAmt": str(revenue), "Narration": "sale"})
    if discount:
        records.append({"VNo": vno, "VDate": date, "Source": source, "GlDesc": "Discount",
                        "GrpDesc": "Discount", "Catagory": "Expense", "LocalDrAmt": str(discount),
                        "LocalCrAmt": "0", "Narration": ""})
    if vat:
        records.append({"VNo": vno, "VDate": date, "Source": source, "GlDesc": "Value Added Tax",
                        "GrpDesc": "Duties and Taxes", "Catagory": "Liability", "LocalDrAmt": "0",
                        "LocalCrAmt": str(vat), "Narration": ""})


def _tools(records):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    profile = profile_records(records)
    create_sqlite_table(conn, records, profile)
    insert_records(conn, records, profile)
    ex = SQLiteExecutor(":memory:")
    ex.conn = conn
    ex.conn.set_authorizer(ex._authorizer)
    return DataTools(ex, {})


def _scenario():
    records = []
    _sales_voucher(records, "V1", "17/07/2026", 1000, 100, 13, 913)      # net 900
    _sales_voucher(records, "V2", "18/08/2026", 1500, 150, 19.5, 1519.5)  # net 1350
    _sales_voucher(records, "V3", "19/09/2026", 2000, 200, 26, 1826)      # net 1800
    _sales_voucher(records, "V4", "20/10/2026", 3000, 300, 39, 2739)      # net 2700
    # CB collections on the customer (excluded; not sales)
    records.append({"VNo": "CB1", "VDate": "25/07/2026", "Source": "CB", "GlDesc": CUSTOMER,
                    "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0",
                    "LocalCrAmt": "913", "Narration": "receipt"})
    records.append({"VNo": "CB1", "VDate": "25/07/2026", "Source": "CB", "GlDesc": "Cash In Hand",
                    "GrpDesc": "Cash", "Catagory": "Asset", "LocalDrAmt": "913", "LocalCrAmt": "0", "Narration": ""})
    # another customer's sales voucher (must NOT be included)
    _sales_voucher(records, "O1", "17/07/2026", 9999, 0, 0, 9999, customer="OTHER CUSTOMER")
    return _tools(records)


def test_monthly_net_sales_four_vouchers_monthly_discount_vat_cb_other_customer():
    t = _scenario()
    r = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31", grain="month", source="SB").data

    # all four vouchers processed; CB + other customer excluded
    assert r["matched_vouchers"] == 4
    nonzero = [(p["period"], p["net_sales"]) for p in r["series"] if p["net_sales"] != 0]
    assert nonzero == [("2026-07", 900.0), ("2026-08", 1350.0), ("2026-09", 1800.0), ("2026-10", 2700.0)]

    # discount subtraction + VAT exclusion + gross from Sales Revenue A/C
    assert r["total_gross_sales"] == 7500.0
    assert r["total_discount"] == 750.0
    assert r["total_net_sales"] == 6750.0
    assert r["monthly_total_equals_grand_total"] is True

    # CB collection not counted; other customer not counted
    assert sum(p["cb_excluded"] for p in r["series"]) == 0.0
    july = next(p for p in r["series"] if p["period"] == "2026-07")
    assert july["net_sales"] == 900.0  # not 913 customer debit, not +VAT
    assert july["vat_excluded"] == 13.0


def test_monthly_net_sales_not_raw_customer_debit():
    t = _scenario()
    r = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-07-31", grain="month").data
    july = next(p for p in r["series"] if p["period"] == "2026-07")
    assert july["net_sales"] == 900.0          # revenue 1000 - discount 100
    assert july["gross_sales"] == 1000.0       # NOT customer LocalDrAmt 913/1013


def test_monthly_net_sales_matches_fuzzy_ledger_and_no_match():
    t = _scenario()
    r = t.monthly_net_sales("globaltech nepal", from_date="2026-07-01", to_date="2026-12-31").data
    assert r["ledger"] == CUSTOMER and r["total_net_sales"] == 6750.0
    nf = t.monthly_net_sales("No Such Ledger", from_date="2026-07-01", to_date="2026-12-31")
    assert nf.success is False


def test_monthly_net_sales_no_matching_vouchers():
    t = _tools([{"VNo": "X", "VDate": "01/01/2026", "Source": "SB", "GlDesc": "Sales Revenue A/C",
                 "GrpDesc": "Sales", "Catagory": "Income", "LocalDrAmt": "0", "LocalCrAmt": "100", "Narration": ""}])
    # no customer SB voucher for this ledger
    r = t.monthly_net_sales("Sales Revenue A/C", from_date="2026-01-01", to_date="2026-12-31")
    assert r.success is True
    assert r.data["matched_vouchers"] == 0 and r.data["total_net_sales"] == 0.0


def test_ledger_dashboard_dynamic_per_gldesc():
    t = _scenario()
    d = t.ledger_dashboard(CUSTOMER).data
    assert d["gldesc"] == CUSTOMER and d["grpdesc"] == "Sundry Debtors" and d["catagory"] == "Customer"
    assert d["accounting_mode"] == "receivable"
    for k in ("total_debit", "total_credit", "opening_balance", "closing_balance", "total_transactions"):
        assert k in d
    assert d["kpi_cards"] and any(c["label"] == "Total Debit" for c in d["kpi_cards"])
    assert d["monthly_trend"] and d["daily_trend"] and d["voucher_wise"]
    assert d["highest_transaction"] and d["lowest_transaction"]
    assert d["source_breakup"] and d["suggested_charts"] and d["outstanding"]
    # voucher-wise keyed on (VNo,VDate,Source); each sales voucher has 2+ legs
    assert any(v["vno"] == "V1" for v in d["voucher_wise"])


# ---- pagination + record limits (requirement: process ALL records, not first page) ----

import asyncio
import app


def test_fetch_data_from_api_follows_pagination_and_no_record_limit(monkeypatch):
    """Follow `next`/`links.next` + `has_more`, accumulate all pages, no truncation."""
    calls = []

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload
            self.status_code = 200
        def raise_for_status(self):
            return None
        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, headers=None):
            calls.append(url)
            # page 1 -> next URL; page 2 -> links.next; page 3 -> last
            if url.endswith("?dbname=DB"):
                return FakeResp({"data": [{"VNo": "1", "LocalDrAmt": "10", "LocalCrAmt": "0"}],
                                 "has_more": True, "page": 1,
                                 "next": "http://api.example/report?dbname=DB&page=2"})
            if "page=2" in url:
                return FakeResp({"data": [{"VNo": "2", "LocalDrAmt": "20", "LocalCrAmt": "0"}],
                                 "links": {"next": "http://api.example/report?dbname=DB&page=3"}})
            if "page=3" in url:
                return FakeResp({"data": [{"VNo": "3", "LocalDrAmt": "30", "LocalCrAmt": "0"}], "has_more": False})
            return FakeResp({"data": []})

    monkeypatch.setattr(app.httpx, "AsyncClient", FakeClient)
    result = asyncio.run(app.fetch_data_from_api(
        base_url="http://api.example/report", database="DB", param_name="dbname", timeout=5))
    assert result["success"] is True
    assert result["record_count"] == 3                      # not just first page / preview
    assert [r["VNo"] for r in result["records"]] == ["1", "2", "3"]
    assert result["pages_fetched"] == 3
    assert len(calls) == 3
