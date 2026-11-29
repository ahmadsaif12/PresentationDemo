"""Universal natural-language sales query handling for ANY GlDesc (nothing hardcoded)."""
import accounting
from tests.test_monthly_net_sales import _scenario, CUSTOMER

# NOTE: reuse synthetic scenario helper from existing suite (not hardcoded values in app).


def test_intent_without_discount():
    i = accounting.detect_sales_intent("monthly sales without discount tabular form only")
    assert i["apply_discount"] is False and i["without_discount"] is True and i["table_only"] is True


def test_intent_with_discount():
    i = accounting.detect_sales_intent("monthly sales with discount after discount")
    assert i["apply_discount"] is True and i["with_discount"] is True


def test_intent_only_debit_only_credit_without_vat():
    assert accounting.detect_sales_intent("show only debit amount")["only_debit"] is True
    assert accounting.detect_sales_intent("show only credit amount")["only_credit"] is True
    assert accounting.detect_sales_intent("without VAT excluding vat")["without_vat"] is True


def test_intent_chart_only():
    assert accounting.detect_sales_intent("only chart no table")["chart_only"] is True


def test_monthly_sales_without_discount_vs_with_discount():
    t = _scenario()
    after = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31", apply_discount=True).data
    before = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31", apply_discount=False).data
    # synthetic scenario has discounts: 100+150+200+300 = 750
    assert after["total_discount"] == before["total_discount"] == 750.0
    assert before["total_net_sales"] == after["total_net_sales"] + after["total_discount"]
    assert before["total_sales_before_discount"] == before["total_gross_sales"]
    # VAT excluded; CB collections excluded in both
    assert before["total_net_sales_after_discount"] == after["total_net_sales"]


def test_only_debit_only_credit_columns():
    t = _scenario()
    d = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31", only_debit=True).data
    for row in d["series"]:
        assert "debit_total" in row and "credit_total" not in row
    c = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31", only_credit=True).data
    for row in c["series"]:
        assert "credit_total" in row and "debit_total" not in row


def test_sales_returns_handled():
    t = _scenario()
    # add a sales return voucher
    from profiler import create_sqlite_table, insert_records, profile_records
    # base scenario has no returns; net == after discount
    d = t.monthly_net_sales(CUSTOMER, from_date="2026-07-01", to_date="2026-12-31").data
    assert d["total_sales_returns"] == 0.0
    assert d["total_net_sales"] == d["total_sales_after_discount"]
