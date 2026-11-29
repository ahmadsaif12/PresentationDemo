"""Independent accounting audit checks (no LLM; real Python/SQL calculations).

Verifies proper decimal handling, null/invalid safety, date validation,
duplicate prevention, voucher matching/balancing, trial-balance reconciliation,
and monthly/daily totals == grand total. (No changes; test-only.)
"""

import sqlite3

from profiler import (
    create_sqlite_table, insert_records, profile_records, parse_amount, parse_date,
)
from tools import SQLiteExecutor, DataTools, _r2, _iso


# ---- numeric handling ----

def test_parse_amount_rejects_nan_inf_bool_and_invalid():
    assert parse_amount(None) == 0.0
    assert parse_amount("") == 0.0
    assert parse_amount("abc") == 0.0
    assert parse_amount("nan") == 0.0 and parse_amount("NaN") == 0.0
    assert parse_amount("inf") == 0.0 and parse_amount("-inf") == 0.0 and parse_amount("Infinity") == 0.0
    assert parse_amount(True) == 0.0 and parse_amount(False) == 0.0
    assert parse_amount("1,000.50") == 1000.50
    assert parse_amount("1,00,000") == 100000.0      # Indian grouping
    assert parse_amount(" 1,234.56 ") == 1234.56
    assert parse_amount("913.00000000") == 913.0
    assert parse_amount(0) == 0.0 and parse_amount("-5.25") == -5.25


def test_r2_decimal_half_up_and_safe():
    assert _r2(0.125) == 0.13          # half-up, not banker's rounding
    assert _r2(2.675) == 2.68
    assert _r2(1.005) == 1.01
    assert _r2(0.1 + 0.2) == 0.30
    assert _r2(None) == 0.0
    assert _r2("nan") == 0.0 and _r2(float("inf")) == 0.0 and _r2("x") == 0.0


# ---- date handling ----

def test_parse_date_rejects_invalid_calendar_dates():
    assert parse_date("31/02/2024") is None
    assert parse_date("2024-13-01") is None
    assert parse_date("2024-02-30") is None
    assert parse_date("31/04/2024") is None
    assert parse_date("") is None and parse_date(None) is None
    assert parse_date("17/07/2026") == "2026-07-17"
    assert parse_date("2026-07-17") == "2026-07-17"
    assert parse_date("17-07-2026") == "2026-07-17"


def test_iso_rejects_invalid_dates():
    assert _iso("31/02/2024") is None
    assert _iso("2024-13-01") is None
    assert _iso("foo") is None and _iso(None) is None and _iso("") is None
    assert _iso("17/07/2026") == "2026-07-17"
    assert _iso("2026-07-17") == "2026-07-17"


# ---- build a small synthetic ledger DB ----

def _db(records):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    profile = profile_records(records)
    create_sqlite_table(conn, records, profile)
    insert_records(conn, records, profile)
    ex = SQLiteExecutor(":memory:")
    ex.conn = conn
    ex.conn.set_authorizer(ex._authorizer)
    return DataTools(ex, {}), conn


BALANCED_BOOK = [
    {"VNo": "V1", "VDate": "17/07/2026", "Source": "SB", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "1,000.00", "LocalCrAmt": "0", "Narration": "sale"},
    {"VNo": "V1", "VDate": "17/07/2026", "Source": "SB", "GlDesc": "Sales A/C", "GrpDesc": "Sales", "Catagory": "Income", "LocalDrAmt": "0", "LocalCrAmt": "1000.00000000", "Narration": "sale"},
    {"VNo": "V2", "VDate": "18/07/2026", "Source": "PB", "GlDesc": "Supplier X", "GrpDesc": "Sundry Creditors", "Catagory": "Vendor", "LocalDrAmt": "0", "LocalCrAmt": "500.00", "Narration": "purchase"},
    {"VNo": "V2", "VDate": "18/07/2026", "Source": "PB", "GlDesc": "Purchase A/C", "GrpDesc": "Purchases", "Catagory": "Expense", "LocalDrAmt": "500.00", "LocalCrAmt": "0", "Narration": "purchase"},
    {"VNo": "V3", "VDate": "19/07/2026", "Source": "SR", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0", "LocalCrAmt": "200.00", "Narration": "return"},
    {"VNo": "V3", "VDate": "19/07/2026", "Source": "SR", "GlDesc": "Sales A/C", "GrpDesc": "Sales", "Catagory": "Income", "LocalDrAmt": "200.00", "LocalCrAmt": "0", "Narration": "return"},
]


def test_invalid_and_null_values_inserted_safely_and_excluded():
    junk = [
        {"VNo": "X", "VDate": "31/02/2026", "Source": "SB", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "nan", "LocalCrAmt": "inf", "Narration": None},
    ]
    _, conn = _db(BALANCED_BOOK + junk)
    row = conn.execute("SELECT VDate_iso, LocalDrAmt, LocalCrAmt FROM data WHERE VNo='X'").fetchone()
    assert row["VDate_iso"] is None          # invalid date not stored
    assert row["LocalDrAmt"] == 0.0 and row["LocalCrAmt"] == 0.0   # nan/inf -> 0
    # excluded from date-filtered accounting queries
    assert conn.execute("SELECT COUNT(*) c FROM data WHERE VDate_iso <= '2026-12-31'").fetchone()["c"] == len(BALANCED_BOOK)


def test_exact_duplicate_rows_kept_but_shared_vno_distinguished():
    # Every API record is inserted; exact-duplicate rows can be real separate
    # transactions. Voucher-level matching (not row deletion) prevents double counting.
    dup = list(BALANCED_BOOK) + [dict(BALANCED_BOOK[0])]
    _, conn = _db(dup)
    assert conn.execute("SELECT COUNT(*) c FROM data").fetchone()["c"] == len(BALANCED_BOOK) + 1
    # same VNo across different Source/date is NOT a duplicate
    extra = BALANCED_BOOK + [{"VNo": "V1", "VDate": "21/07/2026", "Source": "CB", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0", "LocalCrAmt": "1000.00", "Narration": "collection"}]
    _, conn2 = _db(extra)
    assert conn2.execute("SELECT COUNT(*) c FROM data WHERE VNo='V1'").fetchone()["c"] == 3


def test_trial_balance_reconciles_on_balanced_book():
    t, _ = _db(BALANCED_BOOK)
    tb = t.trial_balance("2026-12-31").data
    assert tb["balanced"] is True
    assert abs(tb["difference"]) < 1.0
    totals = tb["rows"][-1]
    assert abs(totals["dr_balance"] - totals["cr_balance"]) < 1.0


def test_monthly_totals_equal_grand_total_and_no_zero_when_data_exists():
    t, _ = _db(BALANCED_BOOK)
    ps = t.period_series(metric="debit", grain="month", source="SB", ledger="Customer A",
                         from_date="2026-07-01", to_date="2026-07-31").data
    monthly_sum = round(sum(p["value"] for p in ps["series"]), 2)
    assert monthly_sum == 1000.0
    # July (only month with data) has real value, not zero
    july = next(p for p in ps["series"] if p["period"] == "2026-07")
    assert july["value"] == 1000.0
    # daily grain also reconciles
    pd = t.period_series(metric="debit", grain="day", source="SB", ledger="Customer A",
                         from_date="2026-07-01", to_date="2026-07-31").data
    assert round(sum(p["value"] for p in pd["series"]), 2) == 1000.0


def test_match_voucher_balanced_unbalanced_and_duplicate_vno():
    t, _ = _db(BALANCED_BOOK + [{"VNo": "V1", "VDate": "21/07/2026", "Source": "CB", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "0", "LocalCrAmt": "1000.00", "Narration": "collection"}])
    # ambiguous VNo across two vouchers -> don't merge
    amb = t.match_voucher("V1")
    assert amb.success is False and amb.data["options"]
    # disambiguated balanced sales voucher
    v = t.match_voucher("V1", "2026-07-17", "SB").data["vouchers"][0]
    assert v["legs"] == 2 and v["balanced"] is True and v["total_debit"] == v["total_credit"] == 1000.0
    # duplicate VNo on another date/source is a SEPARATE voucher
    v2 = t.match_voucher("V1", "2026-07-21", "CB").data["vouchers"][0]
    assert v2["vno"] == "V1" and v2["source"] == "CB" and v2["vdate"] == "2026-07-21"


def test_match_voucher_detects_incomplete_unbalanced():
    t, _ = _db(BALANCED_BOOK + [{"VNo": "V4", "VDate": "20/07/2026", "Source": "JV", "GlDesc": "Customer A", "GrpDesc": "Sundry Debtors", "Catagory": "Customer", "LocalDrAmt": "50.00", "LocalCrAmt": "0", "Narration": "orphan"}])
    m = t.match_voucher("V4").data["vouchers"][0]
    assert m["balanced"] is False and m["difference"] == 50.0
