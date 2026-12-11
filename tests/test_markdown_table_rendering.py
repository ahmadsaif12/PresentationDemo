"""Frontend Markdown wide-table rendering (node harness + CSS contracts).

The monthly contribution comparison table (13 columns) must render as a
real HTML table — never raw pipe text — with grouped month headers,
right-aligned numerics, positive/negative change highlighting and a
sticky Category column inside a horizontally scrolling wrapper.
"""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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
console.log('HASTABLE=' + html.includes('<table'));
console.log('RAWSEP=' + html.includes('| ---'));
console.log('GROUPHDR=' + (html.includes('group-header') && html.includes('Shrawan 2082')));
console.log('WIDEWRAP=' + html.includes('table-wrapper wide'));
console.log('CHGPOS=' + html.includes('chg-pos'));
console.log('CHGNEG=' + html.includes('chg-neg'));
"""


def _sample_markdown() -> str:
    meta = {
        "company": "Test", "branch": "", "title": "Monthly Sales Contribution",
        "heading": "Monthly Sales Contribution by Product Category",
        "financial_year": "", "from_date": "", "to_date": "", "as_of": "",
        "print_datetime": "", "view": "Monthly",
        "filters": "Shrawan 2082; Bhadra 2082; Ashwin 2082 · Group: all",
        "subtitle": "", "grouped_headers": [
            {"label": "Category", "span": 1},
            {"label": "Shrawan 2082", "span": 2},
            {"label": "Bhadra 2082", "span": 2},
            {"label": "Ashwin 2082", "span": 2},
            {"label": "Bhadra 2082 vs Shrawan 2082", "span": 2},
            {"label": "Ashwin 2082 vs Bhadra 2082", "span": 2},
            {"label": "Ashwin 2082 vs Shrawan 2082", "span": 2},
        ],
        "notes": [],
    }
    token = base64.b64encode(json.dumps(meta).encode("utf-8")).decode("ascii")
    header = ("| Category | Shrawan 2082 Value (Rs.) | Shrawan 2082 % | Bhadra 2082 Value (Rs.) "
              "| Bhadra 2082 % | Ashwin 2082 Value (Rs.) | Ashwin 2082 % | "
              "Difference (Bhadra 2082 vs Shrawan 2082) (Rs.) | Change % (Bhadra 2082 vs Shrawan 2082) | "
              "Difference (Ashwin 2082 vs Bhadra 2082) (Rs.) | Change % (Ashwin 2082 vs Bhadra 2082) | "
              "Difference (Ashwin 2082 vs Shrawan 2082) (Rs.) | Change % (Ashwin 2082 vs Shrawan 2082) |")
    sep = "| ---" + " | ---:" * 12 + " |"
    row = ("| Orient MCB, Lighting,Misc | 0.00 | 0.00% | 380,014.43 | 0.86% | 0.00 | 0.00% "
           "| 380,014.43 | New | -380,014.43 | -100.00% | 0.00 | N/A |")
    total = ("| **Total** | **72,237,877.34** | **100.00%** | **44,220,864.18** | **100.00%** "
             "| **32,888,586.20** | **100.00%** | **-28,017,013.16** | **-38.78%** "
             "| **-11,332,277.98** | **-25.63%** | **-39,349,291.14** | **-54.47%** |")
    return f"**Monthly sales contribution by product category:**\n\n@@REPORT_META@@{token}\n{header}\n{sep}\n{row}\n{total}\n"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_wide_markdown_table_renders_as_html(tmp_path):
    html_text = INDEX_HTML.read_text(encoding="utf-8")
    blocks = re.findall(r"<script>(.*?)</script>", html_text, re.S)
    script_js = tmp_path / "page.js"
    script_js.write_text(max(blocks, key=len), encoding="utf-8")
    md_file = tmp_path / "answer.md"
    md_file.write_text(_sample_markdown(), encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(_HARNESS, encoding="utf-8")

    proc = subprocess.run(
        [shutil.which("node"), str(harness), str(script_js), str(md_file)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "HASTABLE=true" in out
    assert "RAWSEP=false" in out  # no raw pipe separator text leaked
    assert "GROUPHDR=true" in out  # grouped month headers drawn
    assert "WIDEWRAP=true" in out  # wide-table wrapper class applied
    assert "CHGPOS=false" not in out and ("CHGPOS=true" in out or "CHGNEG=true" in out)


def test_wide_table_css_contracts():
    css = INDEX_HTML.read_text(encoding="utf-8")
    assert ".message .table-wrapper.wide > table { min-width: 960px; }" in css
    assert ".message .table-wrapper.wide th, .message .table-wrapper.wide td { white-space: nowrap; }" in css
    assert "position: sticky; left: 0" in css  # sticky Category column
    assert "min-width: 200px; text-align: left; }" in css
    assert "td.chg-pos" in css and "td.chg-neg" in css
    assert "overflow-x: auto" in css
    # Parser marks change columns from their headers.
    assert "difference|change" in css
