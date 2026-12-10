"""All-data Dashboard: KPIs + pie/bar charts + tables from the loaded API.

The Dashboard screen is meant to show the API's actual data — sales by
category (pie), monthly trend (bar), top products (bar) and the matching
detail tables for sales-register data; category volume (pie), monthly
debit-vs-credit and top ledgers for accounting data. Everything is
computed server-side from the loaded dataset (see `_build_dashboard`).
"""

from pathlib import Path

import pytest

import app
from profiler import (
    build_schema_description, create_sqlite_table, insert_records,
    normalize_records, profile_records,
)
from settings import ApiSettings, CompanyConfig
from tools import DataTools, SQLiteExecutor

PAGE = (Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")


def _setup(rows, config_id):
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id=config_id, name="Dash Test", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    cfg.record_count = len(recs)
    return cfg, DataTools(ex, cfg.app.model_dump(), {}), ex


def _sr_row(month, vmiti, pdesc, grp, qty, value, code):
    return {
        "Month_Name": month, "Date": "17/07/2025", "Vmiti": vmiti,
        "Pshortname": code, "Pdesc": pdesc, "Grpshortname": "G",
        "Grpdesc": grp, "Qty": qty, "Value": value,
    }


def _sales_dashboard():
    # Orient Fans 3,040 (Fan A 1,900 + Lamp C 400 + OldProd 40 + NewProd 700)
    # Anchor Switches 750; months Shrawan 1,640 / Bhadra 1,650 / Ashwin 500.
    rows = [
        _sr_row("Shrawan", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0, "F1"),
        _sr_row("Shrawan", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0, "S1"),
        _sr_row("Shrawan", "02/04/2082", "Lamp C", "Orient Fans", 1.0, 100.0, "L1"),
        _sr_row("Shrawan", "03/04/2082", "OldProd", "Orient Fans", 2.0, 40.0, "O1"),
        _sr_row("Bhadra", "01/05/2082", "Fan A", "Orient Fans", 4.0, 600.0, "F1"),
        _sr_row("Bhadra", "02/05/2082", "Switch B", "Anchor Switches", 1.0, 50.0, "S1"),
        _sr_row("Bhadra", "03/05/2082", "NewProd", "Orient Fans", 7.0, 700.0, "N1"),
        _sr_row("Bhadra", "03/05/2082", "Lamp C", "Orient Fans", 2.0, 300.0, "L1"),
        _sr_row("Ashwin", "01/06/2082", "Fan A", "Orient Fans", 3.0, 300.0, "F1"),
        _sr_row("Ashwin", "02/06/2082", "Switch B", "Anchor Switches", 2.0, 200.0, "S1"),
    ]
    return _setup(rows, "dash_sales")


def test_sales_dashboard_kpis_charts_tables():
    cfg, tools, ex = _sales_dashboard()
    try:
        d = app._build_dashboard(tools, cfg)
    finally:
        ex.close()
    assert d["schema"] == "sales_register"
    kpis = {k["label"]: k["value"] for k in d["kpis"]}
    assert kpis["Total Sales Value (Rs.)"] == "3,790.00"
    assert kpis["Records"] == "10"
    assert kpis["Products"] == "5"
    assert kpis["Categories"] == "2"
    assert kpis["Months in Data"] == "3"

    charts = {c["title"]: c for c in d["charts"]}
    pie = charts["Sales by Category"]
    assert pie["type"] == "pie"
    assert pie["labels"] == ["Orient Fans", "Anchor Switches"]
    assert pie["series"][0]["data"] == [3040.0, 750.0]

    monthly = charts["Monthly Sales Trend"]
    assert monthly["labels"] == ["Shrawan 2082", "Bhadra 2082", "Ashwin 2082"]
    assert monthly["series"][0]["data"] == [1640.0, 1650.0, 500.0]

    top = charts["Top 10 Products by Sales Amount"]
    assert top["labels"][0] == "Fan A" and top["series"][0]["data"][0] == 1900.0

    tables = {t["title"]: t for t in d["tables"]}
    assert tables["Category-wise Sales"]["rows"][0][0] == "Orient Fans"
    assert tables["Category-wise Sales"]["rows"][0][3] == "3,040.00"
    assert tables["Category-wise Sales"]["rows"][0][4] == "80.21%"
    assert tables["Month-wise Sales"]["rows"][1] == ["Bhadra 2082", "4", "14", "1,650.00", "1"]
    top_rows = tables["Top 10 Products by Sales Revenue"]["rows"]
    assert top_rows[0][:5] == ["1", "F1", "Fan A", "17", "1,900.00"]
    assert top_rows[0][5] == app._sr_pct_fmt(1900 / 3790 * 100)

    # Actual recorded API rows (newest first), not just aggregates.
    recs = tables["Latest Records"]["rows"]
    assert len(recs) == 10
    assert recs[0] == ["17/07/2025", "Ashwin", "S1", "Switch B", "Anchor Switches", "2", "200.00"]
    assert recs[-1] == ["17/07/2025", "Shrawan", "F1", "Fan A", "Orient Fans", "10", "1,000.00"]


def test_accounting_dashboard_kpis_charts_tables():
    def row(ledger, grp, cat, vno, date, dr, cr, source="SB"):
        return {
            "Voucher Number": vno, "Date": date, "Nepali Miti": "x",
            "Nepali Month": "Ashadh", "Source": source, "Catagory": cat,
            "Account Group": grp, "Ledger": ledger,
            "Debit Amount": dr, "Credit Amount": cr,
        }

    rows = [
        row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V1", "2025-07-16T00:00:00", 100.0, 30.0),
        row("Beta Traders", "SUNDRY DEBTORS", "Customer", "V2", "2025-07-16T00:00:00", 500.0, 0.0),
        row("Gamma Suppliers", "CURRENT LIABILITIES", "Supplier", "V3", "2025-07-16T00:00:00", 0.0, 80.0, source="PB"),
        row("Alpha Traders", "SUNDRY DEBTORS", "Customer", "V4", "2025-08-10T00:00:00", 50.0, 0.0),
    ]
    cfg, tools, ex = _setup(rows, "dash_acct")
    try:
        d = app._build_dashboard(tools, cfg)
    finally:
        ex.close()
    assert d["schema"] == "accounting"
    kpis = {k["label"]: k["value"] for k in d["kpis"]}
    assert kpis["Total Debit (Rs.)"] == "650.00"
    assert kpis["Total Credit (Rs.)"] == "110.00"
    assert kpis["Ledgers"] == "3"

    charts = {c["title"]: c for c in d["charts"]}
    pie = charts["Transaction Volume by Category"]
    assert pie["type"] == "pie" and pie["labels"] == ["Customer", "Supplier"]
    assert pie["series"][0]["data"] == [680.0, 80.0]

    monthly = charts["Monthly Debit vs Credit"]
    assert monthly["labels"] == ["2025-07", "2025-08"]
    assert monthly["series"][0]["data"] == [600.0, 50.0]
    assert monthly["series"][1]["data"] == [110.0, 0.0]

    top = charts["Top 10 Ledgers by Closing Balance"]
    assert top["labels"][0] == "Beta Traders" and top["series"][0]["data"][0] == 500.0

    tables = {t["title"]: t for t in d["tables"]}
    assert tables["Category-wise Totals"]["rows"][0] == \
        ["Customer", "3", "650.00", "30.00", "620.00"]
    assert tables["Top 10 Ledgers by Closing Balance"]["rows"][0] == \
        ["1", "Beta Traders", "500.00", "0.00", "500.00"]

    # Actual recorded API rows (newest first).
    recs = tables["Latest Records"]["rows"]
    assert len(recs) == 4
    assert recs[0] == ["2025-08-10", "Alpha Traders", "SUNDRY DEBTORS", "Customer", "SB", "50.00", "0.00"]
    assert recs[1][1] == "Gamma Suppliers"


def test_ledger_no_name_answer_without_llm():
    # Bare "ledger" and "ledger of <unknown>" used to fall through to the LLM
    # and die with provider 402s at near-zero balance; they now answer
    # deterministically from the data (top ledgers / closest matches).
    def row(ledger, voucher):
        return {
            "Voucher Number": voucher, "Date": "2025-07-16T00:00:00",
            "Nepali Miti": "x", "Nepali Month": "Ashadh", "Source": "SB",
            "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
            "Ledger": ledger, "Debit Amount": 100.0, "Credit Amount": 0.0,
        }

    rows = [row("Alpha Traders", "V1"), row("Beta Traders", "V2"), row("Alpha Traders", "V3")]
    cfg, tools, ex = _setup(rows, "dash_no_name")
    try:
        bare = app._ledger_no_name_answer(
            tools, [{"role": "user", "content": "ledger"}])
        assert bare and "Alpha Traders" in bare and "2 transactions" in bare

        unknown = app._ledger_no_name_answer(
            tools, [{"role": "user", "content": "make a ledger of Alpha Studio"}])
        assert unknown and "No ledger named" in unknown and "Alpha Traders" in unknown

        # Known ledger: existing deterministic routes handle it -> None.
        assert app._ledger_no_name_answer(
            tools, [{"role": "user", "content": "ledger of Alpha Traders"}]) is None
        # Non-ledger ask -> None (LLM path unchanged).
        assert app._ledger_no_name_answer(
            tools, [{"role": "user", "content": "what is total sales"}]) is None
    finally:
        ex.close()


def test_suggested_questions_are_api_specific():
    # Sales-register API -> sales suggestions only (no finance/ledger asks).
    cfg, _tools, ex = _sales_dashboard()
    try:
        qs = app.generate_suggested_questions(cfg, cfg.data_profile)
    finally:
        ex.close()
    assert qs and all("sales" in q.lower() for q in qs)
    assert not any("trial balance" in q.lower() or "outstanding" in q.lower()
                   or "ledger" in q.lower() or "balance sheet" in q.lower() for q in qs)

    # Finance (accounting) API -> finance suggestions, no sales-register asks.
    def row(ledger, voucher):
        return {
            "Voucher Number": voucher, "Date": "2025-07-16T00:00:00",
            "Nepali Miti": "x", "Nepali Month": "Ashadh", "Source": "SB",
            "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
            "Ledger": ledger, "Debit Amount": 100.0, "Credit Amount": 0.0,
        }

    cfg2, _t2, ex2 = _setup(
        [row("Alpha Traders", "V1"), row("Beta Traders", "V2")], "dash_sugg_acct")
    try:
        qs2 = app.generate_suggested_questions(cfg2, cfg2.data_profile)
    finally:
        ex2.close()
    assert any("trial balance" in q.lower() for q in qs2)
    assert any("outstanding" in q.lower() for q in qs2)
    assert not any("top 10 products" in q.lower() or "total sales of" in q.lower() for q in qs2)


@pytest.mark.asyncio
async def test_load_company_data_reuses_same_database_cache(monkeypatch):
    # Settings API change with an unchanged database must reuse the already
    # loaded dataset instead of fetching the upstream API again.
    def row(ledger, voucher):
        return {
            "Voucher Number": voucher, "Date": "2025-07-16T00:00:00",
            "Nepali Miti": "x", "Nepali Month": "Ashadh", "Source": "SB",
            "Catagory": "Customer", "Account Group": "SUNDRY DEBTORS",
            "Ledger": ledger, "Debit Amount": 100.0, "Credit Amount": 0.0,
        }

    cfg, tools, ex = _setup(
        [row("Alpha Traders", "V1"), row("Beta Traders", "V2")], "reuse_src")
    try:
        cfg.api.base_url = "https://example.test/api/AccountTransaction"
        cfg.api.database = "DB1"
        cfg.api.param_name = "dbname"
        cfg2 = CompanyConfig(
            id="reuse_dst", name="Reuse",
            api=ApiSettings(
                base_url="https://example.test/api/AccountTransaction",
                database="DB1", param_name="dbname"),
        )
        monkeypatch.setattr(
            app.settings_manager, "configs", {cfg.id: cfg, "reuse_dst": cfg2})
        monkeypatch.setattr(app.settings_manager, "save", lambda: None)
        monkeypatch.setattr(app, "data_cache", {cfg.id: [{"x": 1}, {"x": 2}]})
        monkeypatch.setattr(app, "executors", {cfg.id: ex})
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})

        async def _boom(*args, **kwargs):
            raise AssertionError("must not fetch upstream for the same database")

        monkeypatch.setattr(app, "fetch_data_from_api", _boom)
        result = await app.load_company_data("reuse_dst")
        assert result["success"] and result["cached"]
        assert result["reused_config_id"] == cfg.id
        assert result["record_count"] == 2
        assert app.data_cache["reuse_dst"] is app.data_cache[cfg.id]
        assert "reuse_dst" in app.data_tools
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_dashboard_endpoint_and_notloaded(monkeypatch):
    cfg, tools, ex = _sales_dashboard()
    try:
        monkeypatch.setattr(app.settings_manager, "configs", {cfg.id: cfg})
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        d = await app.get_data_dashboard(config_id=cfg.id)
        assert d["schema"] == "sales_register" and d["kpis"] and d["charts"] and d["tables"]

        monkeypatch.setattr(app, "data_tools", {})
        err = await app.get_data_dashboard(config_id=cfg.id)
        assert err == {"error": "Data not loaded"}
    finally:
        ex.close()


def test_generic_dashboard_kpis_charts_tables():
    # Unknown API schema: dashboard still shows KPIs + chart + table built
    # from whatever columns the API actually has (no empty dashboard).
    # Built without normalize_records (which injects GlDesc/LocalDrAmt/... into
    # every record), so neither hardcoded schema branch matches.
    rows = [
        {"Foo": "Alpha", "Bar": "x", "Amt": 10},
        {"Foo": "Beta", "Bar": "y", "Amt": 20},
        {"Foo": "Alpha", "Bar": "z", "Amt": 30},
    ]
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    conn.execute("CREATE TABLE data (Foo TEXT, Bar TEXT, Amt REAL)")
    conn.executemany(
        "INSERT INTO data (Foo, Bar, Amt) VALUES (?, ?, ?)",
        [(r["Foo"], r["Bar"], r["Amt"]) for r in rows],
    )
    conn.commit()
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id="dash_generic", name="Dash Test",
        data_profile={"columns": {"Foo": {}, "Bar": {}, "Amt": {}}},
    )
    cfg.record_count = len(rows)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        d = app._build_dashboard(tools, cfg)
    finally:
        ex.close()
    assert d["schema"] == "generic"
    kpis = {k["label"]: k["value"] for k in d["kpis"]}
    assert kpis["Records"] == "3" and kpis["Foo Values"] == "2"
    assert d["charts"][0]["type"] == "bar"
    assert d["charts"][0]["title"] == "Records by Foo"
    assert d["charts"][0]["labels"] == ["Alpha", "Beta"]
    assert d["charts"][0]["series"][0]["data"] == [2.0, 1.0]
    tables = {t["title"]: t for t in d["tables"]}
    assert tables["Latest Records"]["columns"] == ["Foo", "Bar", "Amt"]
    assert len(tables["Latest Records"]["rows"]) == 3
    assert tables["Latest Records"]["rows"][0][0] == "Alpha"


def test_dashboard_frontend_wired():
    for marker in (
        'id="dashboardCharts"', 'id="dashboardTables"', 'id="dashboardNote"',
        "loadDashboard", "/api/data/dashboard", "renderDashboardTables",
        "renderCharts(d.charts", "await loadDashboard();",
    ):
        assert marker in PAGE, marker
