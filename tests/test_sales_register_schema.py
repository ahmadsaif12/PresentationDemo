"""DatewiseMonthlySalesRegister (sales register) must work end to end.

That API returns {MESSAGE, STATUS_CODE, data:[{Month_Name, Date, Vmiti,
Pshortname, Pdesc, Grpshortname, Grpdesc, Qty, Value}]} -- no Source codes,
no voucher numbers, no Dr/Cr legs. Used to fail two ways:
1. normalize left GlDesc='' / duplicate GrpDesc keys (case-variant bug), and
2. the accounting system prompt told the model to filter Source='SB' etc.
   on columns that are blank for this data, so answers came back empty.

Also covers the greeting fast-path ("hi" must not burn an LLM call).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import (
    build_schema_description, create_sqlite_table, insert_records,
    normalize_records, profile_records,
)
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


DATEWISE_ROWS = [
    {"Month_Name": "Ashadh", "Date": "30/06/2026", "Vmiti": "16/03/2083",
     "Pshortname": "1", "Pdesc": "Pokhara inside", "Grpshortname": None,
     "Grpdesc": None, "Qty": 0.0, "Value": None},
    {"Month_Name": "Shrawan", "Date": "17/07/2026", "Vmiti": "01/04/2083",
     "Pshortname": "2", "Pdesc": "Pokhara inside", "Grpshortname": "1",
     "Grpdesc": "Group A", "Qty": 6.0, "Value": 1250.5},
]

ACCOUNTING_ROWS = [
    {"VNo": "0001", "VDate": "01/01/2026", "Source": "SB", "GlDesc": "Party A",
     "GrpDesc": "Sundry Debtors", "Catagory": "Customer",
     "LocalDrAmt": 100.0, "LocalCrAmt": 0.0, "Narration": ""},
    {"VNo": "0002", "VDate": "02/01/2026", "Source": "CB", "GlDesc": "Cash",
     "GrpDesc": "Cash & Bank", "Catagory": "Cash Book",
     "LocalDrAmt": 0.0, "LocalCrAmt": 100.0, "Narration": ""},
]


def _datewise_config():
    profile = profile_records(normalize_records(DATEWISE_ROWS))
    return CompanyConfig(
        id="dw_test", name="DW Test",
        data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )


def test_normalize_maps_sales_register_fields_without_duplicate_keys():
    rows = normalize_records(DATEWISE_ROWS)

    # No case-variant duplicates (Grpdesc from source must not spawn GrpDesc).
    for row in rows:
        assert len([k for k in row if k.lower() == "grpdesc"]) == 1
    # Main description column becomes the canonical ledger/name column.
    assert rows[0]["GlDesc"] == "Pokhara inside"
    # Source group value lands on the single Grpdesc key.
    assert rows[1]["Grpdesc"] == "Group A"
    # Sales amount mirrors onto the canonical amount columns.
    assert rows[1]["LocalDrAmt"] == 1250.5
    assert rows[1]["DrAmt"] == 1250.5


def test_schema_detection_distinguishes_sales_register_from_accounting():
    dw_profile = profile_records(normalize_records(DATEWISE_ROWS))
    acct_profile = profile_records(normalize_records(ACCOUNTING_ROWS))

    assert app._is_accounting_schema(dw_profile) is False
    assert app._is_accounting_schema(acct_profile) is True
    # Unknown/empty profile keeps legacy accounting behavior.
    assert app._is_accounting_schema({}) is True


def test_sales_register_gets_generic_prompt_not_accounting_instructions():
    config = _datewise_config()
    prompt = app.build_system_prompt(config)

    assert "SOURCE FIELD UNDERSTANDING" not in prompt
    assert "NOT a voucher accounting ledger" in prompt
    assert "Month_Name" in prompt
    assert "run_sql" in prompt


def test_accounting_config_still_gets_accounting_prompt():
    profile = profile_records(normalize_records(ACCOUNTING_ROWS))
    config = CompanyConfig(
        id="acct_test", name="Acct Test", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    prompt = app.build_system_prompt(config)
    assert "SOURCE FIELD UNDERSTANDING" in prompt


def test_greeting_only_detection():
    assert app._greeting_reply("hi").startswith("Namaste")
    assert app._greeting_reply("good morning") is not None
    assert app._greeting_reply("thanks") is not None
    # Greeting mixed with a data question must go through the normal path.
    assert app._greeting_reply("hi show me sales") is None
    assert app._greeting_reply("show me the monthly sales") is None


# ------------------------------------------------- deterministic SR routes

def _sr_row(month, date, vmiti, pdesc, grp, qty, value, code="X"):
    return {
        "Month_Name": month, "Date": date, "Vmiti": vmiti,
        "Pshortname": code, "Pdesc": pdesc, "Grpshortname": "G",
        "Grpdesc": grp, "Qty": qty, "Value": value,
    }


def _sr_setup(config_id="sr_route"):
    rows = [
        _sr_row("Shrawan", "17/07/2025", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0),
        _sr_row("Bhadra", "17/08/2025", "01/05/2082", "Fan A", "Orient Fans", 2.0, 200.0),
        _sr_row("Baishakh", "14/04/2026", "01/01/2083", "Switch B", "Anchor Switches", 3.0, 300.0),
        _sr_row("Baishakh", "15/04/2026", "02/01/2083", "Switch B", "Anchor Switches", 100.0, 99999.0),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id=config_id, name="SR Test", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return cfg, DataTools(ex, cfg.app.model_dump(), {}), ex


def _sr_no_llm(monkeypatch, cfg, tools):
    monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for sales-register routes"))
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))


@pytest.mark.asyncio
async def test_sr_monthly_sales_summary_no_llm(monkeypatch):
    cfg, tools, ex = _sr_setup("sr_monthly")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "monthly sales of Shrawan"}], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Shrawan 2082 Sales Summary" in ans
        assert "Rs. 1,500.00" in ans and "15" in ans
        assert "2 — Transaction rows" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_compare_two_months_no_llm(monkeypatch):
    cfg, tools, ex = _sr_setup("sr_compare")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Compare Shrawan and Bhadra sales."}], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Shrawan 2082" in ans and "1,500.00" in ans
        assert "Bhadra 2082" in ans and "200.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_monthly_vs_compare_same_shrawan_totals_with_diff_pct(monkeypatch):
    """Regression (critical): a successful Shrawan monthly query must
    produce the SAME Shrawan totals inside a Shrawan-vs-Bhadra comparison
    (same dataset, same aggregation), with Difference and Percentage
    Difference rows computed from those totals."""
    cfg, tools, ex = _sr_setup("sr_monthly_vs_compare")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        monthly = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "monthly sales of Shrawan"}], "s1")
        assert "error" not in monthly
        assert "Rs. 1,500.00" in monthly["answer"]
        assert "2 — Transaction rows" in monthly["answer"]

        compare = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Compare Shrawan and Bhadra sales."}], "s2")
        assert "error" not in compare
        ans = compare["answer"]
        # Same Shrawan totals inside the comparison as the monthly query.
        assert "| Shrawan 2082 | 2 | 15 | 1,500.00 | 2 |" in ans
        assert "| Bhadra 2082 | 1 | 2 | 200.00 | 1 |" in ans
        # Difference: 200 - 1500 = -1,300.00; pct = -1300/1500*100 = -86.67%.
        assert "Difference (Bhadra 2082" in ans and "-1,300.00" in ans
        assert "Percentage Difference" in ans and "-86.67%" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_group_sales_and_baisakh_year_resolution(monkeypatch):
    cfg, tools, ex = _sr_setup("sr_group")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "sales of Anchor Switches in Shrawan"},
            {"role": "assistant", "content": "summary"},
            {"role": "user", "content": "sales of Anchor Switches in Baisakh"},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        # Bare "Baisakh" resolves to the in-data year 2083 (never 2082).
        assert "Baishakh 2083" in ans
        assert "100,299.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top_months_and_highest_product_txn_no_llm(monkeypatch):
    cfg, tools, ex = _sr_setup("sr_top")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Show the top three sales months."}], "s")
        ans = r["answer"]
        assert ans.index("Baishakh 2083") < ans.index("Shrawan 2082") < ans.index("Bhadra 2082")

        r2 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Which product has the highest sales?"}], "s")
        # warm cache is per-history; different question -> fresh deterministic route
        assert "Switch B" in r2["answer"] and "100,799.00" in r2["answer"]

        r3 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Find the highest sales transaction."}], "s")
        assert "99,999.00" in r3["answer"] and "Switch B" in r3["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_greeting_bypasses_llm(monkeypatch):
    config = CompanyConfig(id="test", name="Test Company")
    monkeypatch.setattr(app, "data_tools", {config.id: MagicMock()})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for a greeting")
    )
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    result = await app.run_chat_completion(
        config, [{"role": "user", "content": "hi"}], "session"
    )

    assert "error" not in result
    assert result["answer"].startswith("Namaste")


@pytest.mark.asyncio
async def test_sales_register_chat_offers_only_generic_tools(monkeypatch):
    config = _datewise_config()
    tools = MagicMock()
    tools.run_sql.return_value = app.ToolResult(
        success=True, data=[{"Month_Name": "Shrawan", "total": 1250.5}]
    )
    monkeypatch.setattr(app, "data_tools", {config.id: tools})

    tool_call = SimpleNamespace(
        id="c1",
        function=SimpleNamespace(
            name="run_sql",
            arguments='{"query": "SELECT Month_Name, SUM(Value) AS total FROM data GROUP BY Month_Name"}',
        ),
    )
    tool_message = SimpleNamespace(
        tool_calls=[tool_call], content=None,
        model_dump=lambda: {"role": "assistant", "content": None},
    )
    final_message = SimpleNamespace(
        tool_calls=None, content="Monthly sales: Shrawan total 1,250.50.",
        model_dump=lambda: {"role": "assistant", "content": "Monthly sales: Shrawan total 1,250.50."},
    )
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=tool_message)]),
        SimpleNamespace(choices=[SimpleNamespace(message=final_message)]),
    ])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))

    result = await app.run_chat_completion(
        config, [{"role": "user", "content": "show me the monthly sales"}], "session"
    )

    assert "error" not in result
    assert "Shrawan" in result["answer"]
    tools.run_sql.assert_called_once()
    sent_names = {
        t["function"]["name"]
        for t in client.chat.completions.create.await_args_list[0].kwargs["tools"]
    }
    assert "run_sql" in sent_names
    assert sent_names <= app._GENERIC_TOOL_NAMES


@pytest.mark.asyncio
async def test_sr_same_month_consistent_across_phrasings(monkeypatch):
    """'monthly sales of Shrawan' and 'sales in Shrawan' must return the
    same filtered totals (no phrasing-dependent filtering)."""
    cfg, tools, ex = _sr_setup("sr_consistent")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r1 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "monthly sales of Shrawan"}], "s")
        r2 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "sales in Shrawan"}], "s2")
        assert "Rs. 1,500.00" in r1["answer"] and "Rs. 1,500.00" in r2["answer"]
        assert "2 — Transaction rows" in r1["answer"] and "2 — Transaction rows" in r2["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top_customers_explains_no_customer_field(monkeypatch):
    """Sales register has no customer field: never present products as
    customers; explain plainly instead."""
    cfg, tools, ex = _sr_setup("sr_customer_guard")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Who are the top 10 customers by sales?"}], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "no customer field" in ans
        assert "Fan A" not in ans and "Switch B" not in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_highest_transaction_is_single_row_with_limitation_note(monkeypatch):
    cfg, tools, ex = _sr_setup("sr_highest_txn")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Find the highest sales transaction."}], "s")
        ans = r["answer"]
        assert "99,999.00" in ans and "Switch B" in ans
        assert "no voucher-number field" in ans  # limitation stated, not fabricated
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_followup_retains_group_filter(monkeypatch):
    """'sales of Anchor Switches in Shrawan' then just 'in Baisakh' must
    keep the Anchor Switches group filter and switch only the month
    (resolved to Baishakh 2083, the in-data year)."""
    from types import SimpleNamespace as _NS

    cfg, tools, ex = _sr_setup("sr_followup")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        cfg.openai.api_key = "test-key"
        payload = '{"resolved_query": "sales of Anchor Switches in Baisakh", ' \
                  '"depends_on_context": true, "topic_changed": false, ' \
                  '"is_correction": false, "assumption": ""}'
        msg = _NS(content=payload, tool_calls=None,
                  model_dump=lambda: {"role": "assistant", "content": payload})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            return_value=_NS(choices=[_NS(message=msg)]))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "sales of Anchor Switches in Shrawan"},
            {"role": "assistant", "content": "Anchor Switches Shrawan summary shown."},
            {"role": "user", "content": "in Baisakh"},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Baishakh 2083" in ans
        assert "100,299.00" in ans  # Anchor Switches only, not all-group 100,799
    finally:
        ex.close()


# ------------------------------------------- planner scenarios (G1-G6, Q1-Q10)

def _sr_setup2(config_id="sr_planner"):
    rows = [
        _sr_row("Shrawan", "17/07/2025", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0, code="F1"),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0, code="S1"),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "Lamp C", "Orient Fans", 1.0, 100.0, code="L1"),
        _sr_row("Shrawan", "19/07/2025", "03/04/2082", "OldProd", "Orient Fans", 2.0, 40.0, code="O1"),
        _sr_row("Bhadra", "17/08/2025", "01/05/2082", "Fan A", "Orient Fans", 4.0, 600.0, code="F1"),
        _sr_row("Bhadra", "18/08/2025", "02/05/2082", "Switch B", "Anchor Switches", 1.0, 50.0, code="S1"),
        _sr_row("Bhadra", "19/08/2025", "03/05/2082", "NewProd", "Orient Fans", 7.0, 700.0, code="N1"),
        _sr_row("Bhadra", "19/08/2025", "03/05/2082", "Lamp C", "Orient Fans", 2.0, 300.0, code="L1"),
        _sr_row("Ashwin", "17/09/2025", "01/06/2082", "Fan A", "Orient Fans", 3.0, 300.0, code="F1"),
        _sr_row("Ashwin", "18/09/2025", "02/06/2082", "Switch B", "Anchor Switches", 2.0, 200.0, code="S1"),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id=config_id, name="SR Planner",
        data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return cfg, DataTools(ex, cfg.app.model_dump(), {}), ex


@pytest.mark.asyncio
async def test_sr_top5_products_in_month_and_followup(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_topprod")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082, including quantity and sales amount."},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Top 4 products — Shrawan 2082" in ans or "Top" in ans and "Shrawan 2082" in ans
        assert ans.index("Fan A") < ans.index("Switch B") < ans.index("Lamp C")
        assert "1,000.00" in ans and "| 10 |" in ans  # Fan A qty 10

        # Follow-up without repeating the report type: same ranking, Bhadra.
        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082, including quantity and sales amount."},
            {"role": "assistant", "content": "Shrawan ranking shown."},
            {"role": "user", "content": "What about Bhadra?"},
        ], "s2")
        ans2 = r2["answer"]
        assert "Bhadra 2082" in ans2
        assert ans2.index("NewProd") < ans2.index("Fan A")
        assert "700.00" in ans2
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top_products_not_hijacked_by_last_table_followup(monkeypatch):
    """Regression: 'top 5 products in Bhadra' right after a Shrawan ranking
    TABLE must be a fresh Bhadra ranking, never a re-sort of the old table."""
    cfg, tools, ex = _sr_setup2("sr_no_hijack")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        table = (
            "| Rank | Product | Quantity | Sales Value (Rs.) |\n"
            "| ---: | --- | ---: | ---: |\n"
            "| 1 | Fan A | 10 | 1,000.00 |\n"
            "| 2 | Switch B | 5 | 500.00 |"
        )
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": table},
            {"role": "user", "content": "Show the top 5 products in Bhadra 2082."},
        ], "s")
        ans = r["answer"]
        assert "Bhadra 2082" in ans
        assert ans.index("NewProd") < ans.index("Fan A")  # Bhadra ranking, not Shrawan re-sort
        assert "700.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_compare_one_product_both_months(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_prodcompare")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Compare Fan A in Shrawan and Bhadra"}], "s")
        ans = r["answer"]
        assert "| Shrawan 2082 | 1 | 10 | 1,000.00 |" in ans
        assert "| Bhadra 2082 | 1 | 4 | 600.00 |" in ans
        assert "-400.00" in ans and "-40.00%" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_daywise_sales_shrawan(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_daywise")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Show day-wise sales for Shrawan"}], "s")
        ans = r["answer"]
        assert "| 17/07/2025 | 1 | 10 | 1,000.00 |" in ans
        assert "| 18/07/2025 | 2 | 6 | 600.00 |" in ans
        assert "| 19/07/2025 | 1 | 2 | 40.00 |" in ans
        assert "| **Total** | **4** | **18** | **1,640.00** |" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_category_wise_compare_and_group_compare(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_catwise")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra"}], "s")
        ans = r["answer"]
        assert "Orient Fans" in ans and "1,140.00" in ans and "1,600.00" in ans and "+40.35%" in ans
        assert "Anchor Switches" in ans and "500.00" in ans and "50.00" in ans and "-90.00%" in ans

        r2 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Compare Orient Fans and Anchor Switches sales"}], "s2")
        ans2 = r2["answer"]
        assert "Orient Fans" in ans2 and "Anchor Switches" in ans2  # neither group omitted
        assert "3,040.00" in ans2 and "750.00" in ans2
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_newly_and_not_in_products(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_newgone")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Which products were newly sold in Bhadra?"}], "s")
        ans = r["answer"]
        assert "NewProd" in ans and "700.00" in ans
        assert "Fan A" not in ans

        r2 = await app.run_chat_completion(
            cfg, [{"role": "user", "content": "Which products were sold in Shrawan but not in Bhadra?"}], "s2")
        ans2 = r2["answer"]
        assert "OldProd" in ans2 and "40.00" in ans2
        assert "NewProd" not in ans2
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_product_set_compare_pct_movers_daily_avg_contribution(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_seq")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        hist = [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": "Shrawan top products shown."},
            {"role": "user", "content": "Show the top 5 products in Bhadra 2082."},
            {"role": "assistant", "content": "Bhadra top products shown."},
        ]
        # Q3: compare these products between both months
        r = await app.run_chat_completion(
            cfg, hist + [{"role": "user", "content": "Compare these products between both months."}], "s")
        ans = r["answer"]
        assert "Fan A" in ans and "1,000.00" in ans and "600.00" in ans and "-40.00%" in ans
        assert "Lamp C" in ans and "+200.00%" in ans

        # Q4/Q5: highest percentage increase / decrease (context months)
        r_inc = await app.run_chat_completion(
            cfg, hist + [{"role": "user", "content": "Which product had the highest percentage increase?"}], "s")
        assert "Lamp C" in r_inc["answer"] and "+200.00%" in r_inc["answer"]
        r_dec = await app.run_chat_completion(
            cfg, hist + [{"role": "user", "content": "Which product had the highest percentage decrease?"}], "s")
        assert "OldProd" in r_dec["answer"] and "-100.00%" in r_dec["answer"]

        # Q8: daily average comparison (both months from context)
        r_avg = await app.run_chat_completion(
            cfg, hist + [{"role": "user", "content": "Compare the daily average sales of both months."}], "s")
        assert "546.67" in r_avg["answer"] and "550.00" in r_avg["answer"] and "+0.61%" in r_avg["answer"]

        # Q9: category contribution (both months from context)
        r_con = await app.run_chat_completion(
            cfg, hist + [{"role": "user", "content": "Show the monthly sales contribution of each product category."}], "s")
        assert "69.51%" in r_con["answer"]  # Orient Fans share in Shrawan 2082
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_contribution_three_months_single_source(monkeypatch):
    """One dataset drives table + chart: every requested month appears in
    BOTH, category amounts sum to each monthly total, exactly one detailed
    table is rendered (no duplicate report/chart)."""
    cfg, tools, ex = _sr_setup2("sr_contrib3")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales contribution for Shrawan, Bhadra and Ashwin"},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert ans.count("| Category |") == 1  # single detailed table, not duplicated
        # Orient Fans: Shrawan 1,140 (69.51%), Bhadra 1,600, Ashwin 300 (60.00%)
        assert "1,140.00" in ans and "69.51%" in ans
        assert "1,600.00" in ans and "300.00" in ans and "60.00%" in ans
        # Anchor Switches: 500 / 50 / 200
        assert "500.00" in ans and "50.00" in ans and "200.00" in ans
        # Monthly totals row reconciles (category sums = monthly totals),
        # with consecutive + first-to-last change columns explicitly labelled.
        assert "Difference (Bhadra 2082 vs Shrawan 2082)" in ans
        assert "Change % (Ashwin 2082 vs Bhadra 2082)" in ans
        assert "Difference (Ashwin 2082 vs Shrawan 2082)" in ans
        assert "Change % (Ashwin 2082 vs Shrawan 2082)" in ans
        assert "| **Total** | **1,640.00** | **100.00%** | **1,650.00** | **100.00%** | **500.00** | **100.00%** | **10.00** | **+0.61%** | **-1,150.00** | **-69.70%** | **-1,140.00** | **-69.51%** |" in ans
        # Exactly one chart, one series per requested month, same categories
        assert len(r["charts"]) == 1
        chart = r["charts"][0]
        assert [s["name"] for s in chart["series"]] == ["Shrawan 2082", "Bhadra 2082", "Ashwin 2082"]
        assert set(chart["labels"]) == {"Orient Fans", "Anchor Switches"}
        _oi = chart["labels"].index("Orient Fans")
        assert chart["series"][0]["data"][_oi] == 1140.0
        assert chart["series"][2]["data"][_oi] == 300.0
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_contribution_single_month_reconciles(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_contrib1")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales contribution for Shrawan"},
        ], "s")
        ans = r["answer"]
        assert "69.51%" in ans and "30.49%" in ans  # shares from unrounded paise
        assert "| **Total** | **1,640.00** | **100.00%** |" in ans
        assert len(r["charts"]) == 1 and r["charts"][0]["series"][0]["name"] == "Shrawan 2082"
    finally:
        ex.close()


def _sr_setup3(config_id="sr_zero_new"):
    rows = [
        _sr_row("Shrawan", "17/07/2025", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0),
        _sr_row("Shrawan", "19/07/2025", "03/04/2082", "Lamp X", "Chinese Items", 2.0, 200.0),
        _sr_row("Bhadra", "17/08/2025", "01/05/2082", "Fan A", "Orient Fans", 4.0, 600.0),
        _sr_row("Bhadra", "18/08/2025", "02/05/2082", "Switch B", "Anchor Switches", 1.0, 50.0),
        _sr_row("Bhadra", "19/08/2025", "03/05/2082", "V Guard Stabilizer", "V Guard", 7.0, 400.0),
        _sr_row("Bhadra", "19/08/2025", "03/05/2082", "MCB Box", "Orient MCB, Lighting, Misc", 1.0, 380.0),
        _sr_row("Ashwin", "17/09/2025", "01/06/2082", "Fan A", "Orient Fans", 3.0, 300.0),
        _sr_row("Ashwin", "18/09/2025", "02/06/2082", "Switch B", "Anchor Switches", 2.0, 200.0),
        _sr_row("Ashwin", "18/09/2025", "02/06/2082", "V Guard Stabilizer", "V Guard", 1.0, 400.0),
        _sr_row("Ashwin", "19/09/2025", "03/06/2082", "Lamp X", "Chinese Items", 1.0, 100.0),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id=config_id, name="SR ZeroNew",
        data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return cfg, DataTools(ex, cfg.app.model_dump(), {}), ex


@pytest.mark.asyncio
async def test_sr_contribution_zero_new_and_intermediate_categories(monkeypatch):
    """Zero-baseline semantics + intermediate-only category visibility:
    - V Guard: absent Shrawan -> Bhadra change is 'New'
    - Orient MCB, Lighting, Misc: exists only in Bhadra — visible with
      explicit 0.00 in Shrawan/Ashwin, 'New' (Bhadra vs Shrawan),
      -100.00% (Ashwin vs Bhadra), 'N/A' (Ashwin vs Shrawan, both zero)
    - Chinese Items: Bhadra vs Shrawan -100.00%, Ashwin vs Bhadra 'New'"""
    cfg, tools, ex = _sr_setup3()
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales contribution for Shrawan, Bhadra and Ashwin"},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Difference (Ashwin 2082 vs Shrawan 2082)" in ans
        assert "Change % (Bhadra 2082 vs Shrawan 2082)" in ans

        def row_of(name):
            return next(ln for ln in ans.splitlines() if name in ln)

        mcb = row_of("Orient MCB, Lighting, Misc")
        assert "380.00" in mcb and "0.00" in mcb
        assert "New" in mcb and "-100.00%" in mcb and "N/A" in mcb

        vg = row_of("V Guard")
        assert "400.00" in vg and "New" in vg

        ci = row_of("Chinese Items")
        assert "-100.00%" in ci and "New" in ci

        # Totals still reconcile with the same filtered dataset.
        assert "| **Total** | **1,700.00** | **100.00%** | **1,430.00** | **100.00%** | **1,000.00** | **100.00%** |" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_contribution_separator_and_grouped_meta_wellformed(monkeypatch):
    """Regression: the wide comparison table separator must be a valid
    Markdown separator (no '||' empty cells — that silently broke frontend
    table rendering), and the report-meta grouped headers must span
    exactly the table's columns with explicit period-pair labels."""
    import base64
    import json as _json

    cfg, tools, ex = _sr_setup3("sr_contrib_meta")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales contribution for Shrawan, Bhadra and Ashwin"},
        ], "s")
        ans = r["answer"]
        assert "| --- ||" not in ans
        lines = ans.splitlines()
        header = next(ln for ln in lines if ln.startswith("| Category |"))
        sep = next(ln for ln in lines if ln.startswith("| ---"))
        hcells = [c for c in header.split("|") if c.strip()]
        scells = [c for c in sep.split("|") if c.strip()]
        assert len(hcells) == len(scells) == 13
        token = next(ln for ln in lines if ln.startswith("@@REPORT_META@@"))[len("@@REPORT_META@@"):]
        meta = _json.loads(base64.b64decode(token).decode("utf-8"))
        groups = meta["grouped_headers"]
        assert sum(g["span"] for g in groups) == 13
        labels = [g["label"] for g in groups]
        assert "Shrawan 2082" in labels and "Ashwin 2082" in labels
        assert "Bhadra 2082 vs Shrawan 2082" in labels
        assert "Ashwin 2082 vs Bhadra 2082" in labels
        assert "Ashwin 2082 vs Shrawan 2082" in labels
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_pareto_products_crossing_80pct(monkeypatch):
    """Spec scenario: products contributing 80% of Shrawan 2082 revenue,
    ranked by sales value with individual + cumulative contribution.
    Products: Alpha 500 (50%), Beta 300 (cum 80.00% -> crossing), Gamma
    150, Delta 50; total 1,000. A Bhadra row must not leak into Shrawan."""
    rows = [
        _sr_row("Shrawan", "17/07/2025", "01/04/2082", "Alpha", "Grp A", 5.0, 500.0, code="P1"),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "Beta", "Grp A", 3.0, 300.0, code="P2"),
        _sr_row("Shrawan", "19/07/2025", "03/04/2082", "Gamma", "Grp B", 2.0, 150.0, code="P3"),
        _sr_row("Shrawan", "19/07/2025", "03/04/2082", "Delta", "Grp B", 1.0, 50.0, code="P4"),
        _sr_row("Bhadra", "17/08/2025", "01/05/2082", "Alpha", "Grp A", 9.0, 9999.0, code="P1"),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id="sr_pareto", name="SR Pareto", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify products that contribute 80% of total sales revenue "
                                        "in Shrawan 2082. Rank them by sales value and show their individual "
                                        "contribution and cumulative contribution percentage. Identify the "
                                        "point at which cumulative sales first reach or exceed 80%."},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Pareto analysis" in ans
        assert "monthly sales contribution by product category" not in ans.lower()
        assert "| 1 | P1 | Alpha | 500.00 | 50.00% | 50.00% |" in ans
        assert "| 2 | P2 | Beta | 300.00 | 30.00% | 80.00% |" in ans
        assert "| 3 |" not in ans  # stops at the crossing product
        assert "9,999" not in ans  # Bhadra row excluded by the month filter
        assert "Total monthly sales: Rs. 1,000.00" in ans
        assert "Products needed to reach 80%: 2 of 4 (50.00% of all products)" in ans
        assert "Threshold crossed at Rank 2: Beta (cumulative 80.00%)" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_pareto_on_shared_fixture(monkeypatch):
    """Pareto on the shared Shrawan fixture: Fan A 60.98%, +Switch B
    crosses at 91.46% (Rank 2, 2 of 4 products)."""
    cfg, tools, ex = _sr_setup2("sr_pareto2")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Pareto analysis for Shrawan 2082: which products contribute 80% of revenue?"},
        ], "s")
        ans = r["answer"]
        assert "Threshold crossed at Rank 2: Switch B (cumulative 91.46%)" in ans
        assert "Products needed to reach 80%: 2 of 4 (50.00% of all products)" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_decline_ranking_shrawan_bhadra(monkeypatch):
    """Spec Q1: 'contributed most to the decline, rank by absolute
    decrease' must return the decline RANKING (not the generic
    contribution report). Fixture: net decline 270.00; Anchor 450
    (166.67% of net), Orient 400 (148.15%), Chinese 200 (74.07%)."""
    cfg, tools, ex = _sr_setup3("sr_decline1")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which categories contributed most to the total sales decline "
                                        "from Shrawan to Bhadra 2082? Rank them by absolute decrease in "
                                        "rupees and show each category's contribution to the overall decline."},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Absolute Decrease (Rs.)" in ans
        assert "Contribution to Overall Net Decline (%)" in ans
        # Ranked by absolute decrease desc: Anchor (450) > Orient (400) > Chinese (200)
        assert ans.index("| Anchor Switches |") < ans.index("| Orient Fans |") < ans.index("| Chinese Items |")
        assert "| 1 | Anchor Switches | 500.00 | 50.00 | 450.00 | 90.00% | 166.67% |" in ans
        assert "**Biggest contributor to the decline:** Anchor Switches" in ans
        # Net vs gross denominators distinguished, not mixed.
        assert "Overall net decline Rs. 270.00" in ans
        assert "gross category decreases total Rs. 1,050.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top5_decline_shrawan_ashwin(monkeypatch):
    """Spec Q2: top-5 declines Shrawan→Ashwin 2082. Fixture totals:
    Shrawan 1,640 -> Ashwin 500 (net decline 1,140); Orient 840 (73.68%)
    ranks #1, Anchor 300 (26.32%) #2; exactly the qualifying categories."""
    cfg, tools, ex = _sr_setup2("sr_decline2")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show me the top 5 categories with the highest sales decline "
                                        "from Shrawan to Ashwin 2082. Include the absolute decrease, "
                                        "percentage decrease, and contribution to the total sales decline."},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "| 1 | Orient Fans | 1,140.00 | 300.00 | 840.00 | 73.68% | 73.68% |" in ans
        assert "| 2 | Anchor Switches | 500.00 | 200.00 | 300.00 | 60.00% | 26.32% |" in ans
        assert "| 3 |" not in ans  # only two categories declined; no padding rows
        assert "**Biggest contributor to the decline:** Orient Fans" in ans
    finally:
        ex.close()


def test_sr_pct_label_zero_semantics():
    assert app._sr_pct_label(0, 0) == "N/A"
    assert app._sr_pct_label(0, 500) == "New"
    assert app._sr_pct_label(500, 0) == "-100.00%"
    assert app._sr_pct_label(1000, 1500) == "+50.00%"


@pytest.mark.asyncio
async def test_sr_category_wise_headers_summary_and_new_label(monkeypatch):
    """Explicit headers, business summary, and 'New in Bhadra (compared
    with Shrawan)' labelling on the setup3 fixture (totals: Shrawan
    1,700 -> Bhadra 1,430)."""
    cfg, tools, ex = _sr_setup3("sr_catwise2")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra"},
        ], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "| Category | Shrawan 2082 Sales (Rs.) | Bhadra 2082 Sales (Rs.) | Difference (Rs.) | Growth / Decline (%) |" in ans
        # New-in-period labelling (not "newly created"): zero baseline only.
        assert "New in Bhadra 2082 (compared with Shrawan 2082)" in ans
        assert "-100.00%" in ans  # Chinese Items dropped to zero in Bhadra
        # Business summary from the same figures.
        assert "Total sales decreased by Rs. 270.00 (-15.88%)" in ans
        assert "Categories with increasing sales (2): V Guard, Orient MCB, Lighting, Misc" in ans
        assert "Categories with declining sales (3): Orient Fans, Anchor Switches, Chinese Items" in ans
        assert "Largest positive increase (amount): V Guard +Rs. 400.00" in ans
        assert "Largest negative amount change: Anchor Switches Rs. -450.00" in ans \
            or "Largest negative amount change: Orient Fans Rs. -400.00" in ans
        assert "Highest percentage decline: Chinese Items -100.00%" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_category_wise_sorting_modes(monkeypatch):
    cfg, tools, ex = _sr_setup3("sr_catwise_sort")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        # Highest Bhadra sales first: Orient Fans (600) leads the table body.
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra sorted by highest Bhadra sales"},
        ], "s")
        ans = r["answer"]
        assert "sorted by Bhadra 2082 sales (highest first)" in ans
        assert ans.index("| Orient Fans |") < ans.index("| V Guard |")

        # Highest negative decline first: Chinese Items (-100%) leads.
        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra sorted by highest negative decline"},
        ], "s2")
        ans2 = r2["answer"]
        assert "sorted by percentage decline (highest first)" in ans2
        assert ans2.index("| Chinese Items |") < ans2.index("| Anchor Switches |")

        # Absolute difference: Anchor Switches (450) before Orient Fans (400).
        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra sorted by absolute difference"},
        ], "s3")
        ans3 = r3["answer"]
        assert "sorted by absolute difference (highest first)" in ans3
        assert ans3.index("| Anchor Switches |") < ans3.index("| Orient Fans |")
    finally:
        ex.close()


# ------------------------------------------- planner Q1-Q20 + follow-ups

@pytest.mark.asyncio
async def test_sr_top20_by_quantity(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q1")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which are the top 20 products by sales quantity in Shrawan 2082?"}], "s")
        ans = r["answer"]
        assert "Quantity" in ans.splitlines()[0] or "Quantity" in ans[:200]
        assert ans.index("Fan A") < ans.index("Switch B") < ans.index("Lamp C")  # qty 10 > 5 > 1
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_high_revenue_low_quantity(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q2")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which products generated the highest sales revenue but had low sales quantity in Shrawan 2082?"}], "s")
        ans = r["answer"]
        assert "Low-Quantity" in ans and "median" in ans
        assert "Lamp C" in ans and "Fan A" not in ans  # Fan qty 10 > median 3.5
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_revenue_above_threshold(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q3")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show products whose sales revenue is greater than Rs. 400 in Shrawan 2082."}], "s")
        ans = r["answer"]
        assert "Fan A" in ans and "Switch B" in ans
        assert "Lamp C" not in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_below_5pct_contribution(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q4")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which products contributed less than 5% to total sales in Shrawan 2082?"}], "s")
        ans = r["answer"]
        assert "OldProd" in ans and "Lamp C" not in ans  # 2.44% < 5% < 6.10%
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_avg_per_unit_top10(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q5")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 10 products with the highest average sales value per unit in Bhadra 2082."}], "s")
        ans = r["answer"]
        assert "Average Sales Value per Unit" in ans
        assert "150.00" in ans  # Lamp C: 300/2 and Fan A: 600/4 both 150/unit
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_rank_categories_and_above_10pct(monkeypatch):
    cfg, tools, ex = _sr_setup3("sr_q67")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Rank all product categories by sales revenue in Shrawan 2082."}], "s")
        ans = r["answer"]
        assert "Orient Fans" in ans and "Anchor Switches" in ans
        assert ans.index("| Orient Fans |") < ans.index("| Anchor Switches |")  # 1000 > 500

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which categories contributed more than 10% of total sales in Shrawan 2082?"}], "s2")
        ans2 = r2["answer"]
        assert "Orient Fans" in ans2 and "Anchor Switches" in ans2 and "Chinese Items" in ans2  # 58.82/29.41/11.76%
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top5_categories_compare_3months(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q8")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Compare the top five categories in Shrawan, Bhadra and Ashwin 2082."}], "s")
        ans = r["answer"]
        assert "1,140.00" in ans and "1,600.00" in ans and "300.00" in ans  # Orient Fans across 3 months
        assert "Difference (Ashwin 2082 vs Shrawan 2082)" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_category_highest_pct_decline(monkeypatch):
    cfg, tools, ex = _sr_setup3("sr_q9")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which categories experienced the highest percentage decline from Shrawan to Bhadra?"}], "s")
        ans = r["answer"]
        assert "Highest Percentage Decline" in ans
        # Sorted by % change ascending: Chinese -100%, Anchor -90%, Orient -40%
        assert ans.index("| Chinese Items |") < ans.index("| Anchor Switches |") < ans.index("| Orient Fans |")
        assert "-100.00%" in ans and "-90.00%" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_pie_chart_category_share(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q10")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show each category's share of total monthly sales using a pie chart for Shrawan 2082."}], "s")
        assert r["charts"] and r["charts"][0]["type"] == "pie"
        assert "Orient Fans" in r["charts"][0]["labels"]
        assert "69.51%" in r["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_trend_all_months_extremes_growth_divergence(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_trend")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales revenue and quantity for all available months in the dataset."}], "s")
        ans = r["answer"]
        assert "Shrawan 2082" in ans and "1,640.00" in ans
        assert "Bhadra 2082" in ans and "1,650.00" in ans
        assert "Ashwin 2082" in ans and "500.00" in ans

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which month recorded the highest and lowest sales revenue?"}], "s2")
        assert "Highest: Bhadra 2082" in r2["answer"] and "Lowest: Ashwin 2082" in r2["answer"]

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Calculate month-over-month sales growth percentages."}], "s3")
        assert "+0.61%" in r3["answer"] and "-69.70%" in r3["answer"]

        r4 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify months where sales quantity increased but sales revenue decreased."}], "s4")
        assert "No month shows quantity growth with revenue decline" in r4["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_pareto_bhadra_and_compare(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q1617")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify products responsible for 80% of total sales revenue in Bhadra 2082."}], "s")
        ans = r["answer"]
        assert "Threshold crossed at Rank 3: Lamp C (cumulative 96.97%)" in ans

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Compare product-wise Pareto analysis between Shrawan and Bhadra 2082."}], "s2")
        ans2 = r2["answer"]
        assert "Pareto — Shrawan 2082" in ans2 and "Pareto — Bhadra 2082" in ans2
        assert "91.46%" in ans2 and "96.97%" in ans2
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_consistently_top10_dropped50_avg_per_product(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_q181920")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which products consistently appear in the top 10 across all available months?"}], "s")
        ans = r["answer"]
        # Consistent across Shrawan/Bhadra/Ashwin top-10s: Fan A + Switch B
        # (Lamp C has no Ashwin sales in this fixture; OldProd/NewProd are
        # single-month products).
        assert "Fan A" in ans and "Switch B" in ans
        assert "Lamp C" not in ans and "OldProd" not in ans and "NewProd" not in ans

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify products whose sales revenue dropped by more than 50% between Shrawan and Bhadra."}], "s2")
        ans2 = r2["answer"]
        assert "Switch B" in ans2 and "OldProd" in ans2
        assert "Fan A" not in ans2

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Calculate the average sales revenue per product and identify products "
                                        "performing above and below that average in Shrawan 2082."}], "s3")
        ans3 = r3["answer"]
        assert "410.00" in ans3  # 1640 / 4 products
        assert "Above average" in ans3 and "Fan A" in ans3
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_followups_group_filter_sort_drilldown_gone_why_export(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_followups")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        # Show only Orient Fans from that report (category comparison + group filter)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra"},
            {"role": "assistant", "content": "Category comparison shown."},
            {"role": "user", "content": "Show only Orient Fans from that report."},
        ], "s")
        assert "Orient Fans" in r["answer"] and "Anchor Switches" not in r["answer"]

        # Filter change: same analysis for Bhadra
        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": "Shrawan top 5 shown."},
            {"role": "user", "content": "Now show the same analysis for Bhadra 2082."},
        ], "s2")
        assert "Bhadra 2082" in r2["answer"] and "NewProd" in r2["answer"]

        # Drill-down: individual products under Orient Fans (Shrawan context)
        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show category-wise sales for Shrawan and Bhadra"},
            {"role": "assistant", "content": "Category comparison shown."},
            {"role": "user", "content": "Show individual products under Orient Fans."},
        ], "s3")
        assert "Fan A" in r3["answer"] and "Switch B" not in r3["answer"]

        # Disappeared from top 10 in Bhadra
        r4 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 10 products in Shrawan 2082."},
            {"role": "assistant", "content": "Shrawan top 10 shown."},
            {"role": "user", "content": "Show the top 10 products in Bhadra 2082."},
            {"role": "assistant", "content": "Bhadra top 10 shown."},
            {"role": "user", "content": "Which products disappeared from the top 10 in Bhadra?"},
        ], "s4")
        assert "OldProd" in r4["answer"] and "NewProd" not in r4["answer"]

        # Export complete product-wise report to Excel
        table = ("| Rank | Product Code | Product Name | Quantity Sold | Sales Amount (Rs.) | Contribution (%) |\n"
                 "| ---: | --- | --- | ---: | ---: | ---: |\n"
                 "| 1 | X | Fan A | 10 | 1,000.00 | 60.98% |")
        r5 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": table},
            {"role": "user", "content": "Export the complete product-wise report to Excel."},
        ], "s5")
        assert r5.get("export") and r5["export"]["format"] == "xlsx" and r5["export"]["content"]
        assert "Exported" in r5["answer"]

        # Same report as bar chart (table-followup conversion)
        r6 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": table},
            {"role": "user", "content": "Show the same report as a bar chart."},
        ], "s6")
        assert r6["charts"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_why_decrease_explanation(monkeypatch):
    cfg, tools, ex = _sr_setup3("sr_why")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show monthly sales of Shrawan 2082."},
            {"role": "assistant", "content": "Shrawan summary shown."},
            {"role": "user", "content": "Why did total sales decrease from Shrawan to Bhadra?"},
        ], "s")
        ans = r["answer"]
        assert "Total sales decreased by Rs. 270.00" in ans
        assert "Anchor Switches" in ans and "Orient Fans" in ans
    finally:
        ex.close()


# ------------------------------------------- bottom-10 spec + 100-list coverage

def test_sr_pct_fmt_six_decimals():
    assert app._sr_pct_fmt(0) == "0.000000%"
    assert app._sr_pct_fmt(0.005) == "0.005000%"
    assert app._sr_pct_fmt(2.43902439) == "2.439024%"
    assert app._sr_pct_fmt(60.9756) == "60.975600%"


@pytest.mark.asyncio
async def test_sr_bottom10_products_shrawan_spec(monkeypatch):
    """Bottom-10 by revenue: ascending, exactly the positive-sales pool,
    Rs.-prefixed amounts, 6-decimal contributions vs the SAME monthly
    total, no duplicate chart when none was requested."""
    cfg, tools, ex = _sr_setup2("sr_bottom10")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the bottom 10 products by sales revenue in Shrawan 2082, "
                                        "including product name, quantity sold, sales amount and "
                                        "percentage contribution to total sales."}], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Bottom 10 Products by Sales Revenue" in ans
        assert "Monthly Sales Contribution by Product Category" not in ans
        assert "| Rank | Product Code | Product Name | Quantity Sold | Sales Amount (NPR) | Contribution (%) |" in ans
        assert "| 1 | O1 | OldProd | 2 | Rs. 40.00 | 2.439024% |" in ans
        assert ans.index("OldProd") < ans.index("Lamp C") < ans.index("Switch B") < ans.index("Fan A")
        assert "total monthly sales Rs. 1,640.00" in ans
        assert r["charts"] == []  # no duplicate chart when none requested
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_top_vs_bottom_combined_summary(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_topbot")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Compare the top 10 and bottom 10 products by sales revenue in "
                                        "Shrawan 2082. Show product code, product name, quantity sold, "
                                        "sales amount, and contribution percentage for both groups."}], "s")
        ans = r["answer"]
        assert "- Top 10 total sales amount: Rs. 1,640.00 (100.000000% of monthly total)" in ans
        assert "- Bottom 10 total sales amount: Rs. 1,640.00 (100.000000% of monthly total)" in ans
        assert "- Top 10 total quantity: 18" in ans and "- Bottom 10 total quantity: 18" in ans
        assert "- Month/FY: Shrawan 2082 (FY 2082-2083)" in ans
        assert "| Contribution Percentage | Ranking Type |" in ans
        assert "| Top 10 |" in ans and "| Bottom 10 |" in ans
        assert "not the full product list" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_bottom10_groups_by_product_code(monkeypatch):
    """Same product name under two codes = two distinct products ranked
    separately (aggregation by unique product code before sorting)."""
    rows = [
        _sr_row("Shrawan", "17/07/2025", "01/04/2082", "ProdX", "Grp A", 1.0, 10.0, code="A1"),
        _sr_row("Shrawan", "18/07/2025", "02/04/2082", "ProdX", "Grp A", 2.0, 20.0, code="A2"),
        _sr_row("Shrawan", "19/07/2025", "03/04/2082", "ProdY", "Grp A", 5.0, 100.0, code="B1"),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="sr_code_group", name="SR", data_profile=profile,
                        schema_info=build_schema_description(profile, {}, {}))
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the bottom 10 products by sales revenue in Shrawan 2082."}], "s")
        ans = r["answer"]
        assert ans.index("| A1 |") < ans.index("| A2 |") < ans.index("| B1 |")
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_overall_summary_and_fy(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_overall")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "What are the total sales in the dataset?"}], "s")
        ans = r["answer"]
        assert "Rs. 3,790.00" in ans and "37" in ans and "Sales records" in ans
        assert "Rs. 379.00" in ans  # average per record 3790/10

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show total sales for the current financial year."}], "s2")
        assert "financial year 2082" in r2["answer"] and "3,790.00" in r2["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_product_summary_and_code_match(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_prodsum")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales of Fan A in Shrawan 2082."}], "s")
        assert "Rs. 1,000.00" in r["answer"]
        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales for product code F1 in Shrawan 2082."}], "s2")
        assert "Fan A" in r2["answer"] and "1,000.00" in r2["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_category_pareto_top_pct_and_top5_categories(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_catpareto")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify categories contributing 80% of sales in Shrawan 2082."}], "s")
        ans = r["answer"]
        assert "Category Pareto" in ans
        assert "Threshold crossed at Rank 2: Anchor Switches (cumulative 100.00%)" in ans

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 20% of products by revenue in Shrawan 2082."}], "s2")
        assert "Top 20%" in r2["answer"] and "Fan A" in r2["answer"] and "Switch B" not in r2["answer"]

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the contribution of top five categories to total sales in Shrawan 2082."}], "s3")
        assert "Top 5 categories by contribution" in r3["answer"] and "69.51%" in r3["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_date_extremes_specific_range_last7_zero(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_dates")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which date had the highest sales?"}], "s")
        assert "17/07/2025" in r["answer"] and "Highest sales date" in r["answer"]

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales for a specific date 18/07/2025."}], "s2")
        assert "18/07/2025" in r2["answer"] and "Switch B" in r2["answer"] and "Fan A" not in r2["answer"]

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales for a selected date range from 17/07/2025 to 19/07/2025."}], "s3")
        assert "1,640.00" in r3["answer"]

        r4 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales trends for the last seven days in the dataset."}], "s4")
        assert "18/09/2025" in r4["answer"] and "17/07/2025" not in r4["answer"]

        r5 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify dates with zero sales in Shrawan 2082."}], "s5")
        assert "Dates with zero sales (17/07/2025 to 19/07/2025): 0" in r5["answer"]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_recovered_unstable_top_per_category_highqty(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_adv")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which products recovered after a sales decline?"}], "s")
        assert "Switch B" in r["answer"] and "Fan A" not in r["answer"]

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which categories have unstable sales trends?"}], "s2")
        assert "Anchor Switches" in r2["answer"]
        assert r2["answer"].index("Anchor Switches") < r2["answer"].index("Orient Fans")

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Identify the highest-revenue product in each category in Shrawan 2082."}], "s3")
        assert "Fan A" in r3["answer"] and "Switch B" in r3["answer"]

        r4 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Which products have high quantity but low revenue in Shrawan 2082?"}], "s4")
        assert r4.get("answer")  # deterministic branch (empty pool is explicit)
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_this_vs_prev_month_and_standalone_export(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_thisprev")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Compare this month with the previous month."}], "s")
        ans = r["answer"]
        assert "Ashwin 2082 vs Bhadra 2082" in ans and "500.00" in ans and "1,650.00" in ans

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Export the complete sales report to Excel."}], "s2")
        assert r2.get("export") and r2["export"]["format"] == "xlsx"

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Export the complete sales report to PDF."}], "s3")
        assert r3.get("export") and r3["export"]["format"] == "pdf"
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_sort_followup_lowest_to_highest(monkeypatch):
    cfg, tools, ex = _sr_setup2("sr_sortfu")
    try:
        _sr_no_llm(monkeypatch, cfg, tools)
        table = ("| Rank | Product Code | Product Name | Quantity Sold | Sales Amount (Rs.) | Contribution (%) |\n"
                 "| ---: | --- | --- | ---: | ---: | ---: |\n"
                 "| 1 | F1 | Fan A | 10 | Rs. 1,000.00 | 60.975610% |\n"
                 "| 2 | S1 | Switch B | 5 | Rs. 500.00 | 30.487805% |\n"
                 "| 3 | L1 | Lamp C | 1 | Rs. 100.00 | 6.097561% |\n"
                 "| 4 | O1 | OldProd | 2 | Rs. 40.00 | 2.439024% |")
        r = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show the top 5 products in Shrawan 2082."},
            {"role": "assistant", "content": table},
            {"role": "user", "content": "Sort the results from lowest to highest."},
        ], "s")
        ans = r["answer"]
        assert ans.index("OldProd") < ans.index("Fan A") or ans.index("Lamp C") < ans.index("Fan A")
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_sr_null_value_dataset_reports_unavailable_not_zero(monkeypatch):
    """Sales API rows with Value=NULL for every record: amounts are
    unavailable (never Rs. 0.00), quantities/records still shown, and a
    named group/product absent from the dataset is reported as not found
    instead of answering with whole-dataset totals."""
    rows = [
        _sr_row("Shrawan", "17/07/2026", "01/04/2083", "Fan A", "Orient Fans", 6.0, None),
        _sr_row("Shrawan", "18/07/2026", "02/04/2083", "Switch B", "Anchor Switches", 1.0, None),
    ]
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id="sr_null_value", name="SR Null", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        _sr_no_llm(monkeypatch, cfg, tools)

        r = await app.run_chat_completion(cfg, [
            {"role": "user",
             "content": "Show the total sales quantity and sales value for the complete dataset."}], "s")
        assert "error" not in r
        assert "Sales value unavailable" in r["answer"]
        assert "7 — Total sales quantity" in r["answer"]
        assert "Rs. 0.00 — Total sales value" not in r["answer"]

        r2 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Find total sales for DASANA FABRICS."}], "s")
        assert "error" not in r2
        assert "No sales records found for **DASANA FABRICS**" in r2["answer"]

        r3 = await app.run_chat_completion(cfg, [
            {"role": "user", "content": "Show sales for 17/07/2026."}], "s")
        assert "error" not in r3
        assert "Sales value unavailable" in r3["answer"]
        assert "6 qty" in r3["answer"]
    finally:
        ex.close()
