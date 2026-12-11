"""Report-card rendering, Detailed Ledger filters, and sidebar contracts.

Frontend behavior is exercised through the same node harness pattern as
test_markdown_table_rendering.py (stub DOM + eval of the page script);
the ledger matcher is a pure function over cell strings, so it is tested
directly without a DOM.
"""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import app
from profiler import create_sqlite_table, insert_records, normalize_records, profile_records
from settings import CompanyConfig
from tools import DataTools, SQLiteExecutor

INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"

_HARNESS = r"""
global.localStorage = { _d: {}, getItem(k){ return this._d[k] ?? null; }, setItem(k,v){ this._d[k]=String(v); }, removeItem(k){ delete this._d[k]; } };
global.sessionStorage = global.localStorage;
function el(){ return { style:{}, value:'', textContent:'', innerHTML:'', classList:{add(){},remove(){},toggle(){return false;},contains(){return false;}}, addEventListener(){}, setAttribute(){}, getAttribute(){return null;}, appendChild(){}, remove(){}, focus(){}, querySelectorAll(){return [];}, querySelector(){return null;} }; }
const els = {};
global.document = { addEventListener(){}, getElementById(id){ return els[id] ??= el(); }, querySelectorAll(){ return []; }, querySelector(){ return null; }, createElement(){ const o = el(); Object.defineProperty(o,'textContent',{ set(v){ this._t=v; this.innerHTML=String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }, get(){ return this._t; } }); return o; }, body: el() };
global.window = global;
global.addEventListener = function(){};
eval(require('fs').readFileSync(process.argv[2], 'utf8'));
const md = require('fs').readFileSync(process.argv[3], 'utf8');
const html = renderMarkdown(md);
console.log('CARD=' + html.includes('report-card'));
console.log('META=' + html.includes('report-meta'));
console.log('TOTALCLS=' + html.includes('row-total'));
console.log('KPI=' + html.includes('report-kpi'));
console.log('PAGINATION=' + html.includes('report-pagination'));
console.log('LEDGERBAR=' + html.includes('ledger-filters'));
console.log('MINMAXGONE=' + (!html.includes('Min amount') && !html.includes('Max amount') && !html.includes('ledger-amt-min') && !html.includes('ledger-amt-max')));
const idx = {date:0, vtype:3, dr:6, cr:7};
const row = ['2026-09-23','07/06/2083','SS1016-83/84','Sales Bill','ABCD','Goods sold','49,200.00','0.00','49,200.00 Dr'];
console.log('M_SEARCH=' + ledgerRowMatches(row, {q:'goods', idx}));
console.log('M_VTYPE_OK=' + ledgerRowMatches(row, {vtype:'Sales Bill', idx}));
console.log('M_VTYPE_NO=' + ledgerRowMatches(row, {vtype:'Cash Bank', idx}));
console.log('M_DATE_NO=' + ledgerRowMatches(row, {from:'2026-10-01', idx}));
console.log('M_SIDE_CR_NO=' + ledgerRowMatches(row, {side:'cr', idx}));
console.log('M_SIDE_DR_OK=' + ledgerRowMatches(row, {side:'dr', idx}));
console.log('M_AMT_NO=' + ledgerRowMatches(row, {minAmt:'50000', idx}));
console.log('M_AMT_OK=' + ledgerRowMatches(row, {minAmt:'40000', maxAmt:'50000', idx}));
console.log('M_AMTSTR=' + ledgerRowMatches(row, {q:'49,200', idx}));
console.log('DIFFKPI=' + html.includes('<div class="rk-label">Balance Sheet Difference</div>'));
console.log('EMOK=' + html.includes('<em>Complete book</em>'));
console.log('RAWUNDER=' + html.includes('_Complete book_'));
console.log('SNAKEOK=' + (html.includes('closing_stock_pl') && !html.includes('<em>stock</em>')));
try { renderChatSuggestions(['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8']); const el2 = document.getElementById('chatSuggestions'); console.log('SUGGCAP=' + (el2.innerHTML.includes('+3 more') && el2.innerHTML.includes('Q1') && !el2.innerHTML.includes('>Q8<'))); } catch(e){ console.log('SUGGCAP=ERR:' + e.message); }
"""


def _node_render(tmp_path, md_text):
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    blocks = re.findall(r"<script>(.*?)</script>", html_text, re.S)
    script_js = tmp_path / "page.js"
    script_js.write_text(max(blocks, key=len), encoding="utf-8")
    md_file = tmp_path / "answer.md"
    md_file.write_text(md_text, encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness), str(script_js), str(md_file)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _meta_token(meta):
    return "@@REPORT_META@@" + base64.b64encode(json.dumps(meta).encode()).decode()


def _tb_markdown(single=True, n_rows=1):
    subtitle = "Single account: ABCD Traders, HETAUDA" if single else "Complete book"
    meta = {
        "company": "globaltechsolution", "branch": "", "title": "Trial Balance",
        "heading": "Trial Balance — ABCD Traders — as of 2026-12-09" if single else "Trial Balance — as of 2026-12-09",
        "financial_year": "2026", "from_date": "", "to_date": "2026-12-09",
        "as_of_date": "2026-12-09", "print_datetime": "2026-12-11 05:18:59",
        "view": "Account-wise", "filters": "Undated entries excluded",
        "subtitle": subtitle,
        "grouped_headers": [{"label": "Description", "span": 3}, {"label": "Opening", "span": 2},
                            {"label": "Period", "span": 2}, {"label": "Closing", "span": 2}],
        "notes": [],
    }
    rows = "\n".join(
        f"| {i} | C{i} | Account {i} | 1,234,567.89 | 0.00 | 100,000.00 | 50,000.00 | 1,284,567.89 | 0.00 |"
        for i in range(1, n_rows + 1)
    )
    closing_line = (
        "**Closing Balance:** Dr 178,800.00 _(single-account trial balance; no book-wide Dr/Cr difference is defined)_"
        if single else "**Balanced ✓** — Total Dr. Balance = Total Cr. Balance"
    )
    return f"""# {meta['heading']}

**Company:** globaltechsolution

**Financial Year:** 2026
**As-of Date:** 2026-12-09
**View:** Account-wise
_{subtitle}_

**Opening Dr. Balance:** Rs. 47,932.50 | **Opening Cr. Balance:** Rs. 0.00
**Period Debit:** Rs. 486,949.80 | **Period Credit:** Rs. 356,082.30
**Closing Dr. Balance:** Rs. 178,800.00 | **Closing Cr. Balance:** Rs. 0.00

{closing_line}

{_meta_token(meta)}
| S.N. | Account Code | Account Name | Opening Dr. | Opening Cr. | Period Dr. | Period Cr. | Closing Dr. | Closing Cr. |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}
|  |  | **TOTAL** | 47,932.50 | 0.00 | 486,949.80 | 356,082.30 | 178,800.00 | 0.00 |
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_single_account_trial_balance_renders_as_card(tmp_path):
    out = _node_render(tmp_path, _tb_markdown(single=True))
    assert "CARD=true" in out
    assert "META=true" in out       # collapsible metadata present
    assert "KPI=true" in out        # KPI strip from summary lines
    assert "TOTALCLS=true" in out   # TOTAL row highlighted


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_company_trial_balance_pagination_and_ledger_matcher(tmp_path):
    out = _node_render(tmp_path, _tb_markdown(single=False, n_rows=30))
    assert "CARD=true" in out
    assert "PAGINATION=true" in out  # >25 rows -> pager rendered
    # Pure ledger matcher contract.
    assert "M_SEARCH=true" in out
    assert "M_VTYPE_OK=true" in out and "M_VTYPE_NO=false" in out
    assert "M_DATE_NO=false" in out
    assert "M_SIDE_DR_OK=true" in out and "M_SIDE_CR_NO=false" in out
    assert "M_AMT_OK=true" in out and "M_AMT_NO=false" in out
    assert "M_AMTSTR=true" in out
    # Backend subtitle line must not leak as raw "_Complete book_" text.
    assert "RAWUNDER=false" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_ledger_filter_bar_has_no_amount_inputs(tmp_path):
    meta = {
        "company": "Test Co", "branch": "", "title": "Detailed Ledger",
        "heading": "Detailed Ledger — Alpha Traders",
        "financial_year": "", "from_date": "", "to_date": "", "as_of_date": "",
        "print_datetime": "", "view": "Account-wise", "filters": "",
        "subtitle": "Account: Alpha Traders", "grouped_headers": [], "notes": [],
    }
    md = f"""# Detailed Ledger — Alpha Traders

{_meta_token(meta)}
| Date | Miti | Voucher No. | Voucher Type | Particulars | Narration | Debit | Credit | Running Balance |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 2025-07-16 | 32/03/2082 | V1 | Sales Bill | Alpha Traders | Goods sold | 70.00 | 0.00 | 170.00 Dr |
"""
    out = _node_render(tmp_path, md)
    assert "LEDGERBAR=true" in out
    assert "MINMAXGONE=true" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_balance_sheet_difference_renders_as_kpi_card(tmp_path):
    meta = {
        "company": "Test Co", "branch": "", "title": "Balance Sheet",
        "heading": "Balance Sheet — as of 2026-12-09",
        "financial_year": "2026", "from_date": "", "to_date": "2026-12-09",
        "as_of_date": "2026-12-09", "print_datetime": "", "view": "Balance Sheet & Profit/Loss",
        "filters": "", "subtitle": "", "grouped_headers": [], "notes": [],
    }
    md = f"""# Balance Sheet — as of 2026-12-09

**Company:** Test Co

**Total Assets:** 627,762,200.29 | **Total Liabilities:** 531,749,549.21
**Total Equity:** 95,934,572.88 | **Net Profit/(Loss):** -4,065,427.12
**Balance Sheet Difference:** 78,078.20
**Balance Sheet mismatch ⚠** — Difference (Assets − Liabilities − Equity): 78,078.20

### Cash and Bank

{_meta_token(meta)}
| Group | Debit | Credit | Balance |
| --- | ---: | ---: | ---: |
| – CASH N BANK | 100.00 | 250.00 | -150.00 |
| **Subtotal — Cash and Bank** | **100.00** | **250.00** | **-150.00** |
"""
    out = _node_render(tmp_path, md)
    assert "CARD=true" in out
    assert "DIFFKPI=true" in out
    assert "TOTALCLS=true" in out  # Subtotal row gets the total-row style


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_underscore_italics_and_suggestions_cap(tmp_path):
    out = _node_render(tmp_path, "_Complete book_\n\nclosing_stock_pl kept\n")
    assert "EMOK=true" in out        # _..._ becomes <em> in flow text
    assert "SNAKEOK=true" in out     # snake_case identifiers untouched
    assert "SUGGCAP=true" in out     # 8 suggestions -> 5 visible + "+3 more"


def test_sidebar_and_report_css_contracts():
    css = INDEX_HTML.read_text(encoding="utf-8")
    # Sidebar: independently scrollable history, fixed width (no resize /
    # collapse controls), no redundant Chat nav item, mobile drawer.
    assert ".chat-history { flex: 1 1 0%; min-height: 0; overflow-y: auto" in css
    assert "height: 100dvh" in css and "--sidebar-w" in css
    assert 'id="sidebarResizer"' not in css and "sidebar-resizer" not in css
    assert ".sidebar-icon-mode .chat-sidebar" not in css
    assert 'data-nav="chat"' not in css
    assert "sidebar-drawer-open" in css and "sidebar-overlay" in css
    assert 'class="sidebar-label">Dashboard' in css
    # Report card + ledger filters.
    assert ".report-card" in css and ".report-kpis" in css
    assert ".ledger-filters" in css and "row-total" in css
    # Suggestions: single-row, capped presentation.
    assert ".chat-suggestions::-webkit-scrollbar { display: none; }" in css
    assert "chip-more" in css


def test_balance_sheet_carries_report_meta_for_card_rendering():
    class _Tools:
        def __getattr__(self, name):
            return MagicMock()

    data = {
        "as_of": "2026-12-09", "balanced": True,
        "balance_sheet": {
            "assets": [{"group": "Current Assets", "debit": 100000.0, "credit": 0, "balance": 100000.0}],
            "liabilities": [{"group": "Creditors", "debit": 0, "credit": 40000.0, "balance": -40000.0}],
            "equity": [{"group": "Capital", "debit": 0, "credit": 50000.0, "balance": -50000.0}],
            "total_assets": 100000.0, "total_liabilities": 40000.0, "total_equity": 60000.0,
        },
        "profit_loss": {
            "income": [{"group": "Sales", "debit": 0, "credit": 80000.0, "balance": -80000.0}],
            "expenses": [{"group": "Rent", "debit": 30000.0, "credit": 0, "balance": 30000.0}],
            "total_income": 80000.0, "total_expenses": 30000.0,
            "total_direct_expenses": 20000.0, "total_indirect_expenses": 10000.0,
            "gross_profit": 60000.0, "net_profit": 50000.0,
        },
        "warnings": [],
    }
    md = app._render_balance_sheet(data, _Tools(), None)
    assert "# Balance Sheet — as of 2026-12-09" in md
    # One marker per category table (Current Assets / Sundry Creditors /
    # Capital / Revenue for this sample) so every section renders in the
    # same card/table style with meta exports.
    assert md.count("@@REPORT_META@@") >= 4
    assert "| Group | Debit | Credit | Balance |" in md
    assert "**Total Assets:** 100,000.00" in md
    assert "**Balance Sheet tally ✓**" in md


class _StubTools:
    """Minimal tools stub: undated disclosure + nothing else."""

    def __init__(self, undated_rows=None):
        self._undated = undated_rows or []

    def run_sql(self, sql, params=(), max_rows=None):
        return SimpleNamespace(success=True, data=list(self._undated))


def _bs_sample_data():
    return {
        "as_of": "2026-12-09", "balanced": False, "mismatch": 78.0,
        "balance_sheet": {
            "assets": [
                {"group": "CASH N BANK", "debit": 100.0, "credit": 250.0, "balance": -150.0},
                {"group": "SUNDRY DEBTORS", "debit": 500.0, "credit": 100.0, "balance": 400.0},
                {"group": "GENERAL", "debit": 60.0, "credit": 0.0, "balance": 60.0, "assumed": "asset"},
            ],
            "liabilities": [
                {"group": "LOAN", "debit": 0.0, "credit": 120.0, "balance": 120.0},
                {"group": "SUNDRY CREDITORS", "debit": 10.0, "credit": 90.0, "balance": 80.0},
            ],
            "equity": [
                {"group": "Capital & Reserves", "debit": 0.0, "credit": 150.0, "balance": 150.0},
            ],
            "total_assets": 310.0, "total_liabilities": 200.0, "total_equity": 172.0,
        },
        "profit_loss": {
            "income": [{"group": "Income", "debit": 0.0, "credit": 300.0, "balance": 300.0}],
            "expenses": [
                {"group": "Expenditure", "debit": 278.0, "credit": 0.0, "balance": 278.0},
            ],
            "direct_expenses": [
                {"group": "Expenditure", "debit": 200.0, "credit": 0.0, "balance": 200.0},
            ],
            "indirect_expenses": [
                {"group": "Expenditure", "debit": 78.0, "credit": 0.0, "balance": 78.0},
            ],
            "total_income": 300.0, "total_expenses": 278.0,
            "total_direct_expenses": 200.0, "total_indirect_expenses": 78.0,
            "gross_profit": 100.0, "net_profit": 22.0, "net_profit_check": 22.0,
        },
        "warnings": [],
    }


def test_balance_sheet_categories_kpis_and_flags():
    md = app._render_balance_sheet(_bs_sample_data(), _StubTools(), None)
    # KPI summary lines (frontend turns these into cards).
    assert "**Total Assets:** 310.00 | **Total Liabilities:** 200.00" in md
    assert "**Total Equity:** 172.00 | **Net Profit/(Loss):** 22.00" in md
    assert "**Balance Sheet Difference:** 78.00" in md
    assert "Balance Sheet mismatch ⚠" in md
    # Presentation categories with subtotal rows; only supported ones shown.
    assert "### Cash and Bank" in md and "**Subtotal — Cash and Bank**" in md
    assert "### Sundry Debtors" in md
    assert "### Other Assets" in md and "GENERAL" in md
    assert "### Loans" in md and "### Sundry Creditors" in md
    assert "### Capital" in md
    assert "Non-current Assets" not in md and "Inventory" not in md
    # Equity before profit = incl. total (172) - net profit (22); profit is
    # then added once in the reconciliation, never subtracted twice.
    assert "**Total Equity (before profit):** 150.00" in md
    assert "**Add: Net Profit/(Loss) (from P&L):** 22.00" in md
    assert "**Total Liabilities & Equity:** 372.00" in md
    # Unmapped (sign-assumed) groups are flagged, not silently presented.
    assert "Unmapped group(s)" in md and "GENERAL (asset by sign, 60.00)" in md
    # P&L structure with direct/indirect split from the tool.
    assert "### Revenue" in md and "**Total Revenue:** 300.00" in md
    assert "### Direct Expenses" in md and "**Gross Profit:** 100.00" in md
    assert "### Indirect Expenses" in md
    assert "**Net Profit/(Loss):** 22.00" in md
    # Analysis percentages are computed from the same totals.
    assert "Liabilities fund 64.5%" in md


def test_balance_sheet_undated_warning_discloses_stock_entries():
    tools = _StubTools(undated_rows=[
        {"GlDesc": "Inventories B/S", "Source": "Closing Stock Balance Sheet",
         "dr": 357148786.98, "cr": 0.0},
        {"GlDesc": "Opening Stock P/L", "Source": "Opening Stock",
         "dr": 304062354.71, "cr": 0.0},
    ])
    md = app._render_balance_sheet(_bs_sample_data(), tools, None)
    assert "Undated entries excluded" in md
    assert "Inventories B/S" in md
    assert "were not assigned dates" in md


def test_balance_sheet_tool_splits_direct_expenses_at_ledger_level():
    def row(ledger, grp, dr, cr, source="JV", vno="V1"):
        return {
            "Voucher Number": vno, "Date": "2025-07-16T00:00:00",
            "Nepali Miti": "32/03/2082", "Nepali Month": "Ashadh",
            "Source": source, "Catagory": "Other", "Account Group": grp,
            "Ledger": ledger, "Debit Amount": dr, "Credit Amount": cr,
        }

    recs = normalize_records([
        row("Purchase A/C", "EXPENDITURE", 70.0, 0.0, source="PB"),
        row("Rent A/C", "EXPENDITURE", 30.0, 0.0),
        row("Sales A/C", "INCOME", 0.0, 120.0, source="SB"),
        row("Bank", "CASH & BANK", 20.0, 0.0),
    ])
    profile = profile_records(recs)
    ex = SQLiteExecutor(":memory:")
    conn = ex.connect(read_only=False)
    create_sqlite_table(conn, recs, profile)
    insert_records(conn, recs, profile)
    ex.connect(read_only=True)
    cfg = CompanyConfig(id="bs_direct_test", name="Test", data_profile=profile)
    tools = DataTools(ex, cfg.app.model_dump(), {})
    try:
        res = tools.balance_sheet_pnl("2025-07-20", group_mapping={})
        assert res.success, res.error
        pl = res.data["profit_loss"]
        # Purchase A/C sits inside the generic Expenditure group but is a
        # direct expense by ledger name; rent stays indirect. Net unchanged.
        assert pl["total_direct_expenses"] == 70.0
        assert pl["total_indirect_expenses"] == 30.0
        assert pl["gross_profit"] == 50.0
        assert pl["net_profit"] == 20.0
        assert pl["total_expenses"] == 100.0
    finally:
        ex.close()


def test_single_account_balance_sheet_renderer():
    tb_data = {
        "as_of": "2026-12-09",
        "rows": [{
            "name": "Alpha Traders", "code": "AA001", "grpdesc": "GENERAL",
            "catagory": "Customer", "opening": 100.0,
            "opening_dr": 100.0, "opening_cr": 0.0,
            "period_debit": 50.0, "period_credit": 20.0,
            "closing": 130.0, "dr_balance": 130.0, "cr_balance": 0.0,
        }],
        "undated": {"rows": []},
        "reconciliation": {},
    }
    company_bs = {"balance_sheet": {
        "total_assets": 310.0, "total_liabilities": 200.0, "total_equity": 172.0}}
    md = app._render_account_balance_sheet(
        tb_data, _StubTools(), None, {}, company_bs)
    assert md.startswith("# Balance Sheet — Alpha Traders — as of 2026-12-09")
    assert "_Single account: Alpha Traders_" in md
    # GENERAL is unmapped: classification is flagged as sign-assumed.
    assert "unmapped group, placed by balance sign" in md
    assert "**Opening Balance:** 100.00 Dr" in md
    assert "**Closing Balance:** Dr 130.00" in md
    assert "| AA001 | Alpha Traders | GENERAL | 100.00 | 0.00 | 50.00 | 20.00 | 130.00 | 0.00 |" in md
    assert "Company-wide totals (for context)" in md
    assert "Total Assets 310.00" in md


def test_detailed_ledger_has_voucher_type_and_narration_columns():
    data = {
        "gldesc": "Alpha Traders", "period": {}, "grpdesc": "SUNDRY DEBTORS",
        "catagory": "Customer", "account_type": "customer",
        "opening_balance": 100.0, "closing_balance": 170.0,
        "records": [{
            "VDate_iso": "2025-07-16", "Nepali Miti": "32/03/2082", "VNo": "V1",
            "Source": "Sales Bill", "GlDesc": "Alpha Traders",
            "Narration": "Goods sold on credit",
            "LocalDrAmt": 70.0, "LocalCrAmt": 0.0,
        }],
    }
    md = app._render_ledger_dashboard(data)
    assert "| Date | Miti | Voucher No. | Voucher Type | Particulars | Narration | Debit | Credit | Running Balance |" in md
    assert "| 2025-07-16 | 32/03/2082 | V1 | Sales Bill | Alpha Traders | Goods sold on credit | 70.00 | 0.00 | 170.00 Dr |" in md
    # Grouped header spans still sum to the 9 columns.
    token = next(ln for ln in md.splitlines() if ln.startswith("@@REPORT_META@@"))
    meta = json.loads(base64.b64decode(token.removeprefix("@@REPORT_META@@")))
    assert sum(g["span"] for g in meta["grouped_headers"]) == 9
    # Accounting identity untouched: opening printed before the table.
    assert md.index("**Opening Balance:**") < md.index("| Date | Miti |")
    assert "**Closing Balance:** 170.00 Dr" in md
