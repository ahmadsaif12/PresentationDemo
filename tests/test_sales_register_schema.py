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
from profiler import build_schema_description, normalize_records, profile_records
from settings import CompanyConfig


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
