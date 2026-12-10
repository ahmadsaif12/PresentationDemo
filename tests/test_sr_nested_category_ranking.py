"""Nested category-wise product ranking (top N *within each* category).

Regression: "Show the top 10 products by sales revenue for each category
in Shrawan 2082" used to return the OVERALL top 10 across all categories.
The nested ask must: filter by month/year first, group by category, then
by unique product code within the category, rank independently per
category (restarting at 1), and report both category and overall shares.
The plain overall Top/Bottom N reports must keep working unchanged.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import (
    build_schema_description, create_sqlite_table, insert_records,
    normalize_records, profile_records,
)
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _row(month, vmiti, pdesc, grp, qty, value, code, catagory=None):
    r = {
        "Month_Name": month, "Date": "17/07/2025", "Vmiti": vmiti,
        "Pshortname": code, "Pdesc": pdesc, "Grpshortname": "G",
        "Grpdesc": grp, "Qty": qty, "Value": value,
    }
    if catagory is not None:
        r["Catagory"] = catagory
    return r


def _setup(rows, config_id):
    recs = normalize_records(rows)
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(
        id=config_id, name="SR Nested", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return cfg, DataTools(ex, cfg.app.model_dump(), {}), ex


def _no_llm(monkeypatch, cfg, tools):
    monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called for deterministic ranking"))
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))


def _two_category_setup(config_id="sr_nested_main"):
    # Orient Fans: Fan A 1,000 + Lamp C 100 + OldProd 40 = 1,140 (3 products)
    # Anchor Switches: Switch B 500 = 500 (1 product); Shrawan total 1,640.
    # The Bhadra row (99,999) must never leak into a Shrawan report.
    rows = [
        _row("Shrawan", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0, "F1"),
        _row("Shrawan", "02/04/2082", "Lamp C", "Orient Fans", 1.0, 100.0, "L1"),
        _row("Shrawan", "03/04/2082", "OldProd", "Orient Fans", 2.0, 40.0, "O1"),
        _row("Shrawan", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0, "S1"),
        _row("Bhadra", "01/05/2082", "Fan A", "Orient Fans", 99.0, 99999.0, "F1"),
    ]
    return _setup(rows, config_id)


@pytest.mark.asyncio
async def test_top10_per_category_shrawan_2082(monkeypatch):
    """Spec question: rank restarts per category; category + overall
    contributions use the right denominators; totals reconcile."""
    cfg, tools, ex = _two_category_setup("sr_nested_spec")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the top 10 products by sales revenue for each category in Shrawan 2082.",
        }], "s")
        assert "error" not in r
        ans = r["answer"]
        assert "Top 10 Products by Sales Revenue for Each Category — Shrawan 2082" in ans
        assert "Contribution to Category Sales (%)" in ans
        assert "Contribution to Overall Monthly Sales (%)" in ans
        # Orient Fans ranked independently: Fan A #1 (87.719298% of its
        # category, 60.975610% overall), then Lamp C, then OldProd.
        assert "| Orient Fans | 1 | F1 | Fan A | 10 | Rs. 1,000.00 | 87.719298% | 60.975610% |" in ans
        assert "| Orient Fans | 2 | L1 | Lamp C | 1 | Rs. 100.00 | 8.771930% | 6.097561% |" in ans
        assert "| Orient Fans | 3 | O1 | OldProd | 2 | Rs. 40.00 | 3.508772% | 2.439024% |" in ans
        # Anchor Switches rank RESTARTS at 1 (not the overall rank 2).
        assert "| Anchor Switches | 1 | S1 | Switch B | 5 | Rs. 500.00 | 100.000000% | 30.487805% |" in ans
        # Category totals + product counts, and monthly reconciliation.
        assert "- Orient Fans: Rs. 1,140.00 total sales · 3 products" in ans
        assert "- Anchor Switches: Rs. 500.00 total sales · 1 products" in ans
        assert "monthly total sales Rs. 1,640.00; category totals sum to Rs. 1,640.00 (reconciled)" in ans
        # Month filter: the Bhadra 99,999 row is excluded.
        assert "99,999" not in ans and "99,000" not in ans
        assert r["charts"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_top5_in_each_category_slices_per_category(monkeypatch):
    """Up to N per category: a 12-product category shows exactly 5 ranked
    rows (its #11/#12 are absent from the table) while its category total
    and product count still cover all 12 products."""
    rows = [
        _row("Shrawan", "01/04/2082", "ProdA1", "Cat A", 6.0, 60.0, "A1"),
        _row("Shrawan", "02/04/2082", "ProdA1", "Cat A", 6.0, 60.0, "A1"),  # same code -> 120, qty 12
    ]
    for i in range(2, 13):
        rows.append(_row("Shrawan", "03/04/2082", f"ProdA{i}", "Cat A", 1.0, float((13 - i) * 10), f"A{i}"))
    rows.append(_row("Shrawan", "03/04/2082", "ProdB1", "Cat B", 2.0, 500.0, "B1"))
    rows.append(_row("Bhadra", "01/05/2082", "ProdB1", "Cat B", 9.0, 88888.0, "B1"))
    cfg, tools, ex = _setup(rows, "sr_nested_top5")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user", "content": "Top 5 products in each category in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "Top 5 Products by Sales Revenue for Each Category — Shrawan 2082" in ans
        # Code aggregation: two A1 rows summed into one ranked product.
        assert "| Cat A | 1 | A1 | ProdA1 | 12 | Rs. 120.00 |" in ans
        assert ans.count("| Cat A |") == 5  # exactly 5 rows for Cat A
        assert "| Cat A | 5 | A5 |" in ans and "ProdA11" not in ans and "ProdA12" not in ans
        assert "| Cat B | 1 | B1 | ProdB1 | 2 | Rs. 500.00 | 100.000000% |" in ans
        # Category totals/counts cover ALL products (incl. sliced-off ones)
        # and reconcile: 780 + 500 = 1,280.
        assert "- Cat A: Rs. 780.00 total sales · 12 products" in ans
        assert "- Cat B: Rs. 500.00 total sales · 1 products" in ans
        assert "monthly total sales Rs. 1,280.00; category totals sum to Rs. 1,280.00 (reconciled)" in ans
        assert "88,888" not in ans  # Bhadra leak check
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_bottom10_for_every_category(monkeypatch):
    cfg, tools, ex = _two_category_setup("sr_nested_bottom")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the bottom 10 products by sales revenue for every category in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "Bottom 10 Products by Sales Revenue for Each Category — Shrawan 2082" in ans
        # Ascending within each category, rank restarting per category.
        assert ans.index("| Orient Fans | 1 | O1 | OldProd |") \
            < ans.index("| Orient Fans | 2 | L1 | Lamp C |") \
            < ans.index("| Orient Fans | 3 | F1 | Fan A |") \
            < ans.index("| Anchor Switches | 1 | S1 | Switch B |")
        assert "| Orient Fans | 1 | O1 | OldProd | 2 | Rs. 40.00 | 3.508772% | 2.439024% |" in ans
        assert "| Anchor Switches | 1 | S1 | Switch B | 5 | Rs. 500.00 | 100.000000% | 30.487805% |" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_highest_revenue_product_in_each_category(monkeypatch):
    cfg, tools, ex = _two_category_setup("sr_nested_highest")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Identify the highest-revenue product in each category in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "Highest-Revenue Product in Each Category" in ans
        # Exactly one winner per category, each at rank 1.
        assert "| Orient Fans | 1 | F1 | Fan A |" in ans
        assert "| Anchor Switches | 1 | S1 | Switch B |" in ans
        assert "Lamp C" not in ans and "OldProd" not in ans.split("Category totals:")[0]
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_top_products_category_wise_phrasing(monkeypatch):
    cfg, tools, ex = _two_category_setup("sr_nested_wise")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user", "content": "Show the top products category-wise in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "for Each Category — Shrawan 2082" in ans
        assert "| Anchor Switches | 1 | S1 | Switch B |" in ans
        assert "| Orient Fans | 1 | F1 | Fan A |" in ans
        assert r["charts"] == []
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_overall_top10_and_bottom10_preserved(monkeypatch):
    """No per-category wording -> the existing overall reports are unchanged."""
    cfg, tools, ex = _two_category_setup("sr_nested_overall")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the top 10 products by sales revenue in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "**Top 10 Products by Sales Revenue — Shrawan 2082:**" in ans
        assert "| Rank | Product Code | Product Name | Quantity Sold | Sales Amount (NPR) | Contribution (%) |" in ans
        assert "| 1 | F1 | Fan A | 10 | Rs. 1,000.00 | 60.975610% |" in ans
        assert "| 2 | S1 | Switch B | 5 | Rs. 500.00 | 30.487805% |" in ans
        assert "Contribution to Category Sales" not in ans

        r2 = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the bottom 10 products by sales revenue in Shrawan 2082.",
        }], "s2")
        ans2 = r2["answer"]
        assert "Bottom 10 Products by Sales Revenue — Shrawan 2082" in ans2
        assert ans2.index("OldProd") < ans2.index("Lamp C") < ans2.index("Switch B") < ans2.index("Fan A")
        assert "for Each Category" not in ans2
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_populated_catagory_column_is_the_category(monkeypatch):
    """When the source provides a populated Catagory column (distinct
    values in scope) it is the grouping category, even if Grpdesc is blank."""
    rows = [
        _row("Shrawan", "01/04/2082", "Fan A", None, 10.0, 1000.0, "F1", catagory="FansCat"),
        _row("Shrawan", "02/04/2082", "Lamp C", None, 1.0, 100.0, "L1", catagory="FansCat"),
        _row("Shrawan", "02/04/2082", "Switch B", None, 5.0, 500.0, "S1", catagory="SwitchCat"),
    ]
    cfg, tools, ex = _setup(rows, "sr_nested_catagory")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the top 10 products by sales revenue for each category in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "| FansCat | 1 | F1 | Fan A | 10 | Rs. 1,000.00 | 90.909091% | 62.500000% |" in ans
        assert "| SwitchCat | 1 | S1 | Switch B | 5 | Rs. 500.00 | 100.000000% | 31.250000% |" in ans
        assert "- FansCat: Rs. 1,100.00 total sales · 2 products" in ans
        assert "monthly total sales Rs. 1,600.00; category totals sum to Rs. 1,600.00 (reconciled)" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_month_filter_uses_requested_month_only(monkeypatch):
    """Same month name in a different BS year must not leak in, and a
    bare month resolves to the in-data year (2082 here, not 2083)."""
    rows = [
        _row("Shrawan", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0, "F1"),
        _row("Shrawan", "01/04/2083", "Fan A", "Orient Fans", 10.0, 77777.0, "F1"),
        _row("Shrawan", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0, "S1"),
    ]
    cfg, tools, ex = _setup(rows, "sr_nested_year")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [{
            "role": "user",
            "content": "Show the top 10 products by sales revenue for each category in Shrawan 2082.",
        }], "s")
        ans = r["answer"]
        assert "Shrawan 2082" in ans
        assert "77,777" not in ans
        assert "| Orient Fans | 1 | F1 | Fan A | 10 | Rs. 1,000.00 | 100.000000% | 66.666667% |" in ans
        assert "monthly total sales Rs. 1,500.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_elliptical_followup_keeps_nested_ranking(monkeypatch):
    """'Top 10 for each category in Bhadra?' (no 'products' word) right
    after a nested Shrawan ranking stays a nested Bhadra ranking."""
    rows = [
        _row("Shrawan", "01/04/2082", "Fan A", "Orient Fans", 10.0, 1000.0, "F1"),
        _row("Shrawan", "02/04/2082", "Switch B", "Anchor Switches", 5.0, 500.0, "S1"),
        _row("Bhadra", "01/05/2082", "NewProd", "Orient Fans", 7.0, 700.0, "N1"),
        _row("Bhadra", "02/05/2082", "Switch B", "Anchor Switches", 1.0, 50.0, "S1"),
    ]
    cfg, tools, ex = _setup(rows, "sr_nested_followup")
    try:
        _no_llm(monkeypatch, cfg, tools)
        r = await app.run_chat_completion(cfg, [
            {"role": "user",
             "content": "Show the top 10 products by sales revenue for each category in Shrawan 2082."},
            {"role": "assistant", "content": "Shrawan per-category ranking shown."},
            {"role": "user", "content": "Show the top 10 for each category in Bhadra 2082."},
        ], "s")
        ans = r["answer"]
        assert "for Each Category — Bhadra 2082" in ans
        assert "| Orient Fans | 1 | N1 | NewProd |" in ans
        assert "| Anchor Switches | 1 | S1 | Switch B |" in ans
        assert "1,000.00" not in ans.split("Category totals:")[0]  # Shrawan rows excluded
    finally:
        ex.close()
