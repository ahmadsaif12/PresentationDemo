"""ChatGPT-style conversational understanding (LLM context resolution).

Elliptical follow-ups ("Only this month.", "Do the same.", "previous one"),
corrections ("No — wrong month, I meant Baisakh") and references must be
understood from the whole conversation, not the latest message alone. The
configured model rewrites such a follow-up into a standalone request (one
small provider-independent chat call); deterministic routes then run on the
resolved request. Standalone questions and messages a deterministic route
already handles must NOT spend that call.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor


def _acct_row(date, dr, cr, vno="V1", ledger="Test Ledger",
              miti="32/03/2082", month="Ashadh"):
    return {
        "Voucher Number": vno, "Date": date, "Nepali Miti": miti,
        "Nepali Month": month, "Source": "Cash Bank", "Catagory": "Other",
        "Account Group": "CURRENT LIABILITIES", "Ledger": ledger,
        "Debit Amount": dr, "Credit Amount": cr,
    }


def _ledger_rows():
    return [
        _acct_row("2025-08-28", 100, 0, vno="V1", miti="12/05/2082", month="Bhadra"),
        _acct_row("2026-04-16", 50, 0, vno="V2", miti="03/01/2083", month="Baishakh"),
        _acct_row("2026-04-20", 0, 20, vno="V3", miti="07/01/2083", month="Baishakh"),
        _acct_row("2026-05-08", 5, 0, vno="V4", miti="25/01/2083", month="Baishakh"),
        _acct_row("2026-05-20", 10, 0, vno="V5", miti="06/02/2083", month="Jestha"),
        _acct_row("2026-04-16", 1, 0, vno="V6", miti="03/01/2083", month="Baishakh",
                  ledger="Other Ledger"),
        _acct_row("2025-11-17", 7, 0, vno="V7", miti="01/08/2082", month="Mangsir"),
    ]


def _setup(config_id="conv_test", rows=None):
    recs = normalize_records(rows if rows is not None else _ledger_rows())
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id=config_id, name="Test", data_profile=profile)
    cfg.openai.api_key = "test-key"  # resolver gate: a configured provider exists
    tools = DataTools(ex, cfg.app.model_dump(), {})
    return cfg, tools, ex


def _llm_response(content):
    msg = SimpleNamespace(
        content=content, tool_calls=None,
        model_dump=lambda: {"role": "assistant", "content": content},
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _resolver_client(monkeypatch, resolved):
    """Mock provider whose FIRST reply is the resolver JSON; any further
    call fails the test (the resolved request must be answered by the
    deterministic routes with no main-loop LLM call)."""
    payload = json.dumps({
        "resolved_query": resolved,
        "depends_on_context": True,
        "topic_changed": False,
        "is_correction": False,
        "assumption": "",
    })
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=[_llm_response(payload)])
    monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
    return client


def _hist(*turns):
    return [{"role": role, "content": text} for role, text in turns]


# ------------------------------------------------------------- unit: triggers

@pytest.mark.parametrize("latest", [
    "Only this month.",
    "Show me details.",
    "What about the previous one?",
    "Compare both.",
    "Do the same.",
    "Why is this different?",
    "tyo pani dekhauna",
    "No, wrong month - I meant Jestha",
])
def test_needs_context_resolution_for_dependent_messages(latest):
    msgs = _hist(
        ("user", "show me the ledger of Test Ledger in Baisakh month"),
        ("assistant", "Here is the Baisakh ledger."),
        ("user", latest),
    )
    assert app._needs_context_resolution(latest, msgs) is True


def test_no_resolution_for_first_message_or_standalone_question():
    single = _hist(("user", "Only this month."))
    assert app._needs_context_resolution("Only this month.", single) is False

    msgs = _hist(
        ("user", "show me the ledger of Test Ledger"),
        ("assistant", "Here is the ledger."),
        ("user", "Show the trial balance as of 2026-05-20 for all accounts"),
    )
    assert app._needs_context_resolution(msgs[-1]["content"], msgs) is False


def test_reference_questions_key_cache_on_full_history():
    """Same words in different conversations must never share a cache entry."""
    cfg = CompanyConfig(id="conv_cache", name="C")
    a = _hist(
        ("user", "ledger of Alpha in Ashadh"),
        ("assistant", "Ashadh report"),
        ("user", "Why is this different?"),
    )
    b = _hist(
        ("user", "ledger of Beta in Baisakh"),
        ("assistant", "Baisakh report"),
        ("user", "Why is this different?"),
    )
    assert app._is_followup_dependent("Why is this different?") is True
    assert app._chat_cache_key(cfg, a) != app._chat_cache_key(cfg, b)


# ------------------------------------------------------------- unit: resolver

@pytest.mark.asyncio
async def test_resolve_followup_query_parses_model_json():
    client = MagicMock()
    payload = json.dumps({
        "resolved_query": "Show monthly sales of Alpha Traders in tabular form",
        "depends_on_context": True, "topic_changed": False,
        "is_correction": False, "assumption": "same ledger as before",
    })
    client.chat.completions.create = AsyncMock(
        return_value=_llm_response("```json\n" + payload + "\n```"))
    effective = SimpleNamespace(api_key="k", model="small", strong_model="big")
    msgs = _hist(
        ("user", "monthly sales of Alpha Traders"),
        ("assistant", "Here are monthly sales of Alpha Traders."),
        ("user", "same thing, in table form"),
    )
    info = await app._resolve_followup_query(client, effective, msgs)
    assert info["resolved_query"] == "Show monthly sales of Alpha Traders in tabular form"
    assert info["assumption"] == "same ledger as before"
    # Understanding quality: strong model first when configured.
    assert client.chat.completions.create.await_args.kwargs["model"] == "big"


@pytest.mark.asyncio
async def test_resolve_followup_query_falls_back_on_garbage():
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=_llm_response("not json at all"))
    effective = SimpleNamespace(api_key="k", model="small", strong_model="")
    msgs = _hist(
        ("user", "ledger of Alpha Traders"),
        ("assistant", "ledger shown"),
        ("user", "Only this month."),
    )
    info = await app._resolve_followup_query(client, effective, msgs)
    assert info["resolved_query"] == "Only this month."  # unchanged: never worse


@pytest.mark.asyncio
async def test_resolve_followup_query_skips_standalone_first_question():
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("must not resolve a first standalone question"))
    effective = SimpleNamespace(api_key="k", model="small", strong_model="big")
    msgs = _hist(("user", "Show the trial balance"))
    info = await app._resolve_followup_query(client, effective, msgs)
    assert info["resolved_query"] == "Show the trial balance"


def test_apply_resolved_query_topic_change_drops_old_context():
    msgs = _hist(
        ("user", "ledger of Test Ledger in Baisakh"),
        ("assistant", "Baisakh ledger"),
        ("user", "now show outstanding"),
    )
    msgs.insert(0, {"role": "system", "content": "sys prompt"})
    out = app._apply_resolved_query(msgs, {
        "resolved_query": "Show outstanding", "topic_changed": True,
        "is_correction": False, "assumption": "",
    })
    texts = [m["content"] for m in out if isinstance(m.get("content"), str)]
    assert any("Test Ledger" in t for t in texts) is False
    assert out[-1] == {"role": "user", "content": "Show outstanding"}


# ------------------------------------------------------------- integration

@pytest.mark.asyncio
async def test_only_this_month_followup_resolves_and_filters(monkeypatch):
    cfg, tools, ex = _setup("conv_this_month")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = _resolver_client(
            monkeypatch, "Show me the ledger of Test Ledger only in Baisakh month")
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger in Baisakh month"),
            ("assistant", "Here is the ledger for Baishakh 2083."),
            ("user", "Only this month."),
        ), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Month: Baishakh 2083" in ans
        assert "2025-08-28" not in ans and "2026-05-20" not in ans
        assert client.chat.completions.create.await_count == 1  # resolver only
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_correction_followup_supersedes_wrong_month(monkeypatch):
    cfg, tools, ex = _setup("conv_correction")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = _resolver_client(
            monkeypatch, "Show me the ledger of Test Ledger only in Baisakh month")
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger in Ashadh month"),
            ("assistant", "Here is the ledger for Ashadh."),
            ("user", "No, that is wrong - I meant Baisakh."),
        ), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Month: Baishakh 2083" in ans
        assert "2025-08-28" not in ans  # the wrongly-scoped period is gone
        # The corrected month + context ledger route deterministically by
        # Nepali Miti, so the resolver call is not even needed here.
        assert client.chat.completions.create.await_count == 0
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_bare_bs_month_followup_routes_deterministically_no_llm(monkeypatch):
    """'in mangsir' after a ledger ask must filter by Nepali Miti (month 08),
    carry the opening balance, and never reach the LLM (which previously
    guessed a Gregorian range including the last Kartik day and started the
    running balance from zero)."""
    cfg, tools, ex = _setup("conv_mangsir")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for a BS-month follow-up"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger"),
            ("assistant", "Detailed ledger shown."),
            ("user", "in mangsir"),
        ), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Month: Mangsir 2082" in ans
        assert "2025-11-17" in ans and "V7" in ans
        assert "2026-04-16" not in ans and "2025-08-28" not in ans
        # Opening = everything before Mangsir 2082 (only the Bhadra 100.00;
        # Baishakh 2083 rows are later) carried over, not zero.
        assert "**Opening Balance:** 100.00 Dr" in ans
        assert "**Closing Balance:** 107.00 Dr" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_new_topic_standalone_question_needs_no_resolution(monkeypatch):
    """Topic change with a self-contained ask: deterministic route answers,
    resolver (and any LLM) must not be consulted."""
    cfg, tools, ex = _setup("conv_topic")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for this topic change"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger in Baisakh month"),
            ("assistant", "Here is the ledger for Baishakh 2083."),
            ("user", "Show the trial balance as of 2026-05-20"),
        ), "s")
        assert "error" not in result
        assert "Trial Balance" in result["answer"]
    finally:
        ex.close()


# --------------------------------------------------- table-only follow-up

@pytest.mark.asyncio
async def test_only_table_followup_represents_last_table_exactly(monkeypatch):
    """'i want only table not all' must re-present the last table as-is
    (Debit before Credit, values untouched) with no LLM re-typing it."""
    cfg, tools, ex = _setup("conv_only_table")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not re-type a table-only follow-up"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        table = (
            "| Date | Voucher No. | Debit | Credit | Running Balance |\n"
            "| --- | --- | ---: | ---: | ---: |\n"
            "| 2025-11-17 | BRT/0035/82-83 | 0.00 | 99,666.00 | 3,823,422.71 Cr |\n"
            "| 2025-12-14 | BV/2420/82-83 | 5,000,000.00 | 0.00 | 456,638.72 Cr |"
        )
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger in Mangsir month"),
            ("assistant", table),
            ("user", "i want only table not all"),
        ), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "| Debit | Credit |" in ans
        assert "| 0.00 | 99,666.00 |" in ans  # Credit value stays in Credit column
        assert "| 5,000,000.00 | 0.00 |" in ans
        assert result["charts"] == []
    finally:
        ex.close()


# --------------------------------------------------- partial ledger names

_SHARDA = "Sharda Electricals Pvt. Ltd. - Budhiganga"
_ELECTRIC = "Electric And Electronic Center - Kathmandu"
_TANDHA = "Tandha Guthi Tandhanani Upavokta Samiti - Lalitpur"


def _named_setup(config_id="conv_names"):
    rows = [
        _acct_row("2025-08-04", 100, 0, vno="S1", ledger=_SHARDA,
                  miti="19/04/2082", month="Shrawan"),
        _acct_row("2025-08-11", 0, 30, vno="S2", ledger=_SHARDA,
                  miti="26/04/2082", month="Shrawan"),
        _acct_row("2025-08-04", 999, 0, vno="E1", ledger=_ELECTRIC,
                  miti="19/04/2082", month="Shrawan"),
        _acct_row("2025-08-04", 55, 0, vno="T1", ledger=_TANDHA,
                  miti="19/04/2082", month="Shrawan"),
        _acct_row("2025-08-05", 500, 0, vno="R1", ledger="Sharda Electricals - Rent",
                  miti="20/04/2082", month="Shrawan"),
    ]
    return _setup(config_id, rows=rows)


def test_ledgers_mentioned_partial_name_picks_sharda_not_electric():
    """'Sharda Electricals' (partial) must select Sharda Electricals Pvt.
    Ltd. - Budhiganga, never Electric And Electronic Center via the
    accidental 4-char prefix 'elec' inside 'electricals'."""
    cfg, tools, ex = _named_setup()
    try:
        names = app._ledgers_mentioned(tools, "weekly slab of Sharda Electricals")
        # Both Sharda Electricals ledgers share the typed prefix; the
        # longer/more-specific Pvt. Ltd. account must come first.
        assert names[0] == _SHARDA
        assert _ELECTRIC not in names
    finally:
        ex.close()


def test_ledgers_mentioned_no_accidental_prefix_match():
    """'Alpha Traders' does not exist here: no ledger may match via a short
    accidental prefix ('tand' inside 'outstanding' != Tandha Guthi...)."""
    cfg, tools, ex = _named_setup()
    try:
        msg = "outstanding weekly slab of Alpha Traders"
        assert app._ledgers_mentioned(tools, msg) == []
        assert app._weekly_ledger_name(tools, msg, _hist(("user", msg))) is None
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_weekly_slab_partial_sharda_ledger_no_llm(monkeypatch):
    cfg, tools, ex = _named_setup("conv_sharda_weekly")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for weekly slab"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "weekly slab of Sharda Electricals")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert f"Weekly Summary — {_SHARDA}" in ans
        assert "Electric And Electronic" not in ans
        assert "**Total** | **2** | **100.00** | **30.00** |" in ans
    finally:
        ex.close()


# ------------------------------------------- recency + monthly-of-BS-month

def test_followup_sticks_to_most_recently_discussed_ledger():
    """A follow-up ('only in Ashadh') must use the ledger from the LATEST
    discussing message, never a longer-named ledger from earlier in the
    session (the ASHARFIYA-style misroute)."""
    cfg, tools, ex = _named_setup()
    try:
        msgs = _hist(
            ("user", f"show me the ledger of {_TANDHA}"),
            ("assistant", "Tandha ledger shown."),
            ("user", f"show me the ledger of {_SHARDA}"),
            ("assistant", "Sharda ledger shown."),
            ("user", "only in Ashadh"),
        )
        routed = app._route_dashboard_intent(tools, msgs)
        assert routed is not None
        assert routed["ledger"] == _SHARDA
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_monthly_of_named_bs_month_renders_detailed_ledger(monkeypatch):
    """'show monthly of Baisakh X' = detailed ledger OF THAT MONTH (opening
    carried), not the 12-month renderer fed with month-filtered rows
    (which repeats the opening on 11 empty months)."""
    cfg, tools, ex = _setup("conv_monthly_bs")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "show monthly of Baisakh Test Ledger")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Detailed Ledger" in ans
        assert "Month: Baishakh 2083" in ans
        assert "2025-08-28" not in ans and "2026-05-20" not in ans
        assert "**Opening Balance:** 107.00 Dr" in ans
        assert "**Closing Balance:** 142.00 Dr" in ans
    finally:
        ex.close()


# --------------------------------------------------- trial balance follow-up

@pytest.mark.asyncio
async def test_trial_balance_followup_uses_recent_ledger(monkeypatch):
    """'trial balance' right after a ledger was discussed = that ledger's
    single-account TB (not full-book, not a stale UI-selected account)."""
    cfg, tools, ex = _setup("conv_tb_followup")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for a TB follow-up"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(cfg, _hist(
            ("user", "show me the ledger of Test Ledger"),
            ("assistant", "Test Ledger ledger shown."),
            ("user", "trial balance"),
        ), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Single account: Test Ledger" in ans
        assert "152.00" in ans  # closing Dr for Test Ledger in this fixture
    finally:
        ex.close()


def test_daily_balance_intent_uses_recent_context_ledger():
    cfg, tools, ex = _setup("conv_daily_ctx")
    try:
        msgs = _hist(
            ("user", "show me the ledger of Test Ledger"),
            ("assistant", "shown"),
            ("user", "daily balance"),
        )
        assert app._daily_balance_intent(tools, "daily balance", msgs) == "Test Ledger"
    finally:
        ex.close()


# --------------------------------------------------- weekly outstanding slab

@pytest.mark.parametrize("days,label", [
    (0, "0-7 days"), (7, "0-7 days"), (8, "8-14 days"), (14, "8-14 days"),
    (15, "15-21 days"), (None, "Undated"), (-3, "Future dated"),
])
def test_weekly_slab_label(days, label):
    assert app._weekly_slab_label(days) == label


def _customer_setup(config_id="conv_weekly"):
    def crow(ledger, vno, date, dr, cr, source):
        return {
            "Voucher Number": vno, "Date": date, "Nepali Miti": "32/03/2082",
            "Nepali Month": "Ashadh", "Source": source, "Catagory": "Customer",
            "Account Group": "SUNDRY DEBTORS", "Ledger": ledger,
            "Debit Amount": dr, "Credit Amount": cr,
        }
    rows = [
        crow("Alpha Traders", "OB1", "2025-07-15T00:00:00", 10.0, 0.0, "OB"),
        crow("Alpha Traders", "V1", "2025-07-16T00:00:00", 100.0, 0.0, "SB"),
        crow("Alpha Traders", "V2", "2025-07-20T00:00:00", 0.0, 30.0, "CB"),
        crow("Alpha Traders", "", None, 70.0, 0.0, "Opening"),
        crow("Beta Traders", "V9", "2025-07-06T00:00:00", 50.0, 0.0, "SB"),
    ]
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


@pytest.mark.asyncio
async def test_weekly_slab_of_ledger_aggregates_by_week_no_llm(monkeypatch):
    """'weekly slab of <ledger>' must give ONE aggregated row per week with
    SQL totals (never a model-typed per-transaction listing with invented
    round-number totals)."""
    cfg, tools, ex = _setup("conv_weekly_ledger")
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for weekly slab of a ledger"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "weekly slab of Test Ledger")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Weekly Summary — Test Ledger" in ans
        # 6 dated Test Ledger entries, one row per distinct week (Other
        # Ledger's entry excluded): Dr 100+50+5+10+7=172, Cr 20.
        assert "| **Total** | **6** | **172.00** | **20.00** |" in ans
        assert "**Closing Balance:** 152.00 Dr" in ans
        week_lines = [ln for ln in ans.splitlines() if ln.startswith("| 20")]
        assert len(week_lines) == 6  # aggregated per week, not per transaction
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_weekly_slab_new_year_boundary_week(monkeypatch):
    """2025-12-31 and 2026-01-01 fall in the same Monday-start week
    (labelled 2025-52); there must be no phantom '2026-00' week row."""
    rows = [
        _acct_row("2025-12-31", 0, 10, vno="NY1", miti="16/09/2082", month="Poush"),
        _acct_row("2026-01-01", 0, 20, vno="NY2", miti="17/09/2082", month="Poush"),
        _acct_row("2026-01-05", 5, 0, vno="NY3", miti="21/09/2082", month="Poush"),
        # Second ledger keeps the profile detectable as party-wise data.
        _acct_row("2026-01-05", 1, 0, vno="OT1", ledger="Other Ledger",
                  miti="21/09/2082", month="Poush"),
    ]
    cfg, tools, ex = _setup("conv_week_boundary", rows=rows)
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for weekly slab"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "weekly slab of Test Ledger")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "| 2025-52 | 2 | 0.00 | 30.00 |" in ans
        assert "2026-00" not in ans
        assert "**Total** | **3** | **5.00** | **30.00** |" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_weekly_outstanding_slab_of_one_ledger_no_llm(monkeypatch):
    cfg, tools, ex = _customer_setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for weekly outstanding slab"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "outstanding weekly slab of Alpha Traders")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Alpha Traders" in ans
        assert "0-7 days" in ans and "110.00" in ans
        assert "Undated" in ans and "40.00" in ans
    finally:
        ex.close()


@pytest.mark.asyncio
async def test_outstanding_weekly_slab_route_no_llm(monkeypatch):
    """'outstanding weekly slab' -> 7-day buckets from the same FIFO bills:
    Alpha dated pending 110.00 at 4-5 days (0-7), Beta 50.00 at 14 days
    (8-14), Alpha undated opening remainder 40.00 in Undated."""
    cfg, tools, ex = _customer_setup()
    try:
        monkeypatch.setattr(app, "data_tools", {cfg.id: tools})
        client = MagicMock()
        client.chat.completions.create = AsyncMock(
            side_effect=AssertionError("LLM must not be called for weekly slab"))
        monkeypatch.setattr(app, "AsyncOpenAI", MagicMock(return_value=client))
        result = await app.run_chat_completion(
            cfg, _hist(("user", "outstanding weekly slab dikhao")), "s")
        assert "error" not in result
        ans = result["answer"]
        assert "Weekly Slab" in ans
        assert "0-7 days" in ans and "110.00" in ans
        assert "8-14 days" in ans and "50.00" in ans
        assert "Undated" in ans and "40.00" in ans
        assert "0-30" not in ans  # weekly buckets, not day slabs
    finally:
        ex.close()
