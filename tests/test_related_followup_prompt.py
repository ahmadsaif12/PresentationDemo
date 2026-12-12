"""Answers should end with ONE relevant follow-up question when useful.

The chat model is told (both prompt variants) to intelligently offer a
closely related report available in the loaded dataset -- as one short
plain-text question at the very end of the normal response, never as
suggestion cards/buttons/chips/separate UI -- and to skip it when no
relevant related data exists. This replaces the old accounting-prompt
rule that banned suggestions outright.
"""

import app
from profiler import build_schema_description, normalize_records, profile_records
from settings import CompanyConfig

REQUIRED_PHRASES = [
    "RELATED FOLLOW-UP QUESTION",
    "ONE short follow-up question",
    "very end of the normal answer",
    "Would you also like to see the purchase report?",
    "Would you like to check the outstanding balance as well?",
    "Do you also want to see the trial balance?",
    "Would you like to compare this with the previous month?",
    "suggestion cards, buttons, chips",
    "Only ask when relevant data and related analysis are available",
    "Avoid unnecessary or repetitive questions",
]


def _accounting_prompt():
    rows = [
        {"VNo": "0001", "VDate": "01/01/2026", "Source": "SB", "GlDesc": "Party A",
         "GrpDesc": "Sundry Debtors", "Catagory": "Customer",
         "LocalDrAmt": 100.0, "LocalCrAmt": 0.0, "Narration": ""},
        {"VNo": "0002", "VDate": "02/01/2026", "Source": "CB", "GlDesc": "Cash",
         "GrpDesc": "Cash & Bank", "Catagory": "Cash Book",
         "LocalDrAmt": 0.0, "LocalCrAmt": 100.0, "Narration": ""},
    ]
    profile = profile_records(normalize_records(rows))
    config = CompanyConfig(
        id="acct_followup", name="Acct", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return app.build_system_prompt(config)


def _generic_prompt():
    rows = [
        {"Month_Name": "Shrawan", "Date": "17/07/2025", "Vmiti": "01/04/2082",
         "Pshortname": "1", "Pdesc": "Fan A", "Grpdesc": "Group A",
         "Qty": 1.0, "Value": 10.0},
    ]
    profile = profile_records(normalize_records(rows))
    config = CompanyConfig(
        id="gen_followup", name="Gen", data_profile=profile,
        schema_info=build_schema_description(profile, {}, {}),
    )
    return app.build_system_prompt(config)


def test_accounting_prompt_asks_for_one_relevant_followup():
    prompt = _accounting_prompt()
    for phrase in REQUIRED_PHRASES:
        assert phrase in prompt, phrase


def test_generic_prompt_asks_for_one_relevant_followup():
    prompt = _generic_prompt()
    for phrase in REQUIRED_PHRASES:
        assert phrase in prompt, phrase


def test_accounting_prompt_no_longer_bans_suggestions():
    prompt = _accounting_prompt()
    assert "no extra tables/charts/suggestions unless asked" not in prompt
    # Extra unrequested data stays banned; only the one follow-up is allowed.
    assert "no extra tables/charts/data unless asked" in prompt
