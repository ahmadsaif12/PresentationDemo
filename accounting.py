"""
Universal accounting primitives for ANY GlDesc (ledger) in ANY account group.

No ledger name is hardcoded. Everything is derived dynamically from the data:
`GlDesc`, `GrpDesc`, `Catagory`, `Source`, amounts and dates.

Pure functions only (no database access) so they are trivially testable and can
be reused by tools.py / app.py.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional

# ----------------------------------------------------------------------------
# Source (voucher type) canonical mapping. Any *other* Source value found in the
# data is still supported dynamically (role 'other'); nothing is dropped.
# ----------------------------------------------------------------------------

CANONICAL_SOURCES: dict[str, dict[str, str]] = {
    "PB": {"role": "purchase", "label": "Purchase", "direction": "expense_or_asset"},
    "PR": {"role": "purchase_return", "label": "Purchase Return", "direction": "reversal_of_purchase"},
    "SB": {"role": "sales", "label": "Sales", "direction": "income_or_receivable"},
    "SR": {"role": "sales_return", "label": "Sales Return", "direction": "reversal_of_sales"},
    "DN": {"role": "debit_note", "label": "Debit Note", "direction": "debit_to_party"},
    "ISB": {"role": "branch_transfer", "label": "Branch Transfer", "direction": "transfer"},
    "OB": {"role": "opening_balance", "label": "Opening Balance", "direction": "opening"},
    "CN": {"role": "credit_note", "label": "Credit Note", "direction": "credit_to_party"},
    "JV": {"role": "journal", "label": "Journal Voucher", "direction": "adjustment"},
    "CB": {"role": "cash_bank", "label": "Cash / Bank", "direction": "settlement"},
    "IPB": {"role": "branch_received", "label": "Branch Received", "direction": "transfer"},
}

# Semantic groupings of source roles (independent of which specific code a
# company uses; extra company-specific codes can be merged in via source_mapping).
SALES_SOURCES = {"SB", "SI", "INV", "SALES", "INVOICE"}
PURCHASE_SOURCES = {"PB", "PI", "PURCHASE"}
SALES_RETURN_SOURCES = {"SR", "SRN", "SRET", "SALESRETURN"}
PURCHASE_RETURN_SOURCES = {"PR", "PRN", "PRET", "PURCHASERETURN"}
CREDIT_NOTE_SOURCES = {"CN", "CRN"}
DEBIT_NOTE_SOURCES = {"DN", "DBN"}
OPENING_SOURCES = {"OB", "OPENING", "OBAL", "OPENINGBALANCE"}
CASH_BANK_SOURCES = {"CB", "CASH", "BANK", "RECEIPT", "PAYMENT", "COLLECTION", "PAY", "PMT", "PYMT", "RECV", "RCPT", "CR", "CONTRA"}
JOURNAL_SOURCES = {"JV", "JOURNAL", "JRNL", "JE"}
BRANCH_TRANSFER_SOURCES = {"ISB", "IPB", "IBT", "BT", "TRANSFER"}


def source_role(source: Any, source_mapping: Optional[dict] = None) -> str:
    """Accounting role for a Source code; unknown codes -> 'other' (never dropped)."""
    code = str(source or "").upper().strip()
    if not code:
        return "other"
    canonical = CANONICAL_SOURCES.get(code, {}).get("role")
    if canonical:
        return canonical
    mapping = source_mapping or {}
    entry = mapping.get(code) or mapping.get(str(source)) or {}
    if isinstance(entry, dict):
        role = entry.get("role")
        if role:
            return str(role)
    elif isinstance(entry, str) and entry:
        return entry
    return "other"


def source_label(source: Any, source_mapping: Optional[dict] = None) -> str:
    code = str(source or "").strip()
    upper = code.upper()
    if upper in CANONICAL_SOURCES:
        return CANONICAL_SOURCES[upper]["label"]
    mapping = source_mapping or {}
    entry = mapping.get(upper) or mapping.get(code) or {}
    if isinstance(entry, dict) and entry.get("transaction_type"):
        return str(entry["transaction_type"])
    return code or "Unknown"


def is_sales_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    return role in ("sales",) or str(source or "").upper().strip() in SALES_SOURCES


def is_purchase_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    return role in ("purchase",) or str(source or "").upper().strip() in PURCHASE_SOURCES


def is_sales_return_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    upper = str(source or "").upper().strip()
    return role in ("sales_return", "credit_note") or upper in SALES_RETURN_SOURCES or upper in CREDIT_NOTE_SOURCES


def is_purchase_return_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    upper = str(source or "").upper().strip()
    return role in ("purchase_return", "debit_note") or upper in PURCHASE_RETURN_SOURCES or upper in DEBIT_NOTE_SOURCES


def is_opening_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    return role == "opening_balance" or str(source or "").upper().strip() in OPENING_SOURCES


def is_cash_bank_source(source: Any, source_mapping: Optional[dict] = None) -> bool:
    role = source_role(source, source_mapping)
    return role in ("cash_bank", "collection", "payment") or str(source or "").upper().strip() in CASH_BANK_SOURCES


# ----------------------------------------------------------------------------
# Name normalization + spelling-tolerant matching
# ----------------------------------------------------------------------------

def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_name(s: Any) -> str:
    """Lowercase, accent-stripped, whitespace-collapsed form for display matching."""
    return re.sub(r"\s+", " ", _strip_accents(str(s or "")).strip().lower())


def name_key(s: Any) -> str:
    """Punctuation/space-insensitive key: 'A.B.N. Enterprises - X' == 'abn enterprises x'."""
    return re.sub(r"[^a-z0-9]", "", normalize_name(s))


def name_tokens(s: Any) -> list[str]:
    """Alphanumeric tokens; punctuation inside tokens split ('Pvt.' -> 'pvt')."""
    return re.findall(r"[a-z0-9]+", normalize_name(s))


def _edit_distance(a: str, b: str, max_dist: int) -> int:
    """Levenshtein distance with early exit once > max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        row_min = cur[0]
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            row_min = min(row_min, cur[j])
        if row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[lb]


def fuzzy_token_match(query_token: str, target_tokens: set[str]) -> bool:
    """A query token matches a target token exactly, by prefix, or with a small typo."""
    q = query_token
    if len(q) <= 2:
        return q in target_tokens
    for t in target_tokens:
        if q == t:
            return True
        if len(q) >= 3 and (t.startswith(q) or q.startswith(t) and len(t) >= 3):
            return True
        if len(q) >= 4 and len(t) >= 4:
            # allow ~1 typo for medium words, ~2 for long words
            allowed = 1 if min(len(q), len(t)) < 8 else 2
            if _edit_distance(q, t, allowed) <= allowed:
                return True
    return False


def name_similarity(query: Any, target: Any) -> float:
    """0..1 similarity blending token overlap and edit distance on keys."""
    q_key, t_key = name_key(query), name_key(target)
    if not q_key or not t_key:
        return 0.0
    if q_key == t_key:
        return 1.0
    q_tokens = set(name_tokens(query))
    t_tokens = set(name_tokens(target))
    if q_tokens and q_tokens <= t_tokens:
        return 0.92
    overlap = len(q_tokens & t_tokens) / max(len(q_tokens), 1)
    if q_key in t_key or t_key in q_key:
        return max(0.85, overlap)
    # token-level fuzzy
    fuzzy_hits = sum(1 for qt in q_tokens if fuzzy_token_match(qt, t_tokens))
    token_score = fuzzy_hits / max(len(q_tokens), 1)
    dist = _edit_distance(q_key, t_key, max(len(q_key), len(t_key)))
    dist_score = 1.0 - dist / max(len(q_key), len(t_key), 1)
    return max(token_score * 0.9, dist_score * 0.8, overlap * 0.85)


# ----------------------------------------------------------------------------
# Account group classification (asset / liability / equity / income / expense)
# ----------------------------------------------------------------------------

ASSET_KEYWORDS = ("asset", "current asset", "fixed asset", "cash", "bank", "debtor", "receivable",
                  "inventory", "stock", "sundry debtor", "advance", "deposit", "prepaid", "loan given",
                  "letter of credit", "l/c", "stock in hand")
LIABILITY_KEYWORDS = ("liability", "liabilities", "current liabilit", "creditor", "payable", "sundry creditor",
                      "loan", "borrowing", "duties", "tax payable", "provision", "unsecured loan", "bank loan",
                      "advance from", "outstanding")
EQUITY_KEYWORDS = ("equity", "capital", "reserve", "retained", "owner's equity", "share", "drawings")
INCOME_KEYWORDS = ("income", "revenue", "sales", "turnover", "fee", "commission", "interest income", "other income",
                   "discount received", "receipts")
EXPENSE_KEYWORDS = ("expense", "expenditure", "cost", "purchase", "salary", "wage", "rent", "interest expense",
                    "depreciation", "administrative", "selling", "distribution", "discount allowed", "discount given",
                    "loss", "consumption")

ACCOUNT_TYPES = (
    "customer", "supplier", "bank", "cash", "income", "expense",
    "asset", "liability", "equity", "other",
)


def _kw_in(keyword: str, text: str) -> bool:
    """Keyword match on word boundaries (so 'rent' does NOT match 'current')."""
    k = keyword.strip().lower()
    if not k:
        return False
    if k in ("l/c", "a/c"):
        return k in text
    # start boundary + optional plural 's' at end; 'rent' does NOT match 'current'
    return re.search(r"(?<![a-z0-9])" + re.escape(k) + r"s?(?![a-z0-9])", text) is not None


def classify_group_kind(grpdesc: Any) -> str:
    """asset | liability | equity | income | expense | other (dynamic; no hardcoded group names)."""
    g = normalize_name(grpdesc)
    if not g:
        return "other"
    # Order matters: check specific natures before generic substrings; word boundaries avoid 'rent'~'current'.
    if any(_kw_in(k, g) for k in EQUITY_KEYWORDS):
        return "equity"
    if any(_kw_in(k, g) for k in INCOME_KEYWORDS) and not any(_kw_in(k, g) for k in ("expense", "expenditure")):
        return "income"
    if any(_kw_in(k, g) for k in EXPENSE_KEYWORDS):
        return "expense"
    if any(_kw_in(k, g) for k in LIABILITY_KEYWORDS):
        return "liability"
    if any(_kw_in(k, g) for k in ASSET_KEYWORDS):
        return "asset"
    return "other"


def is_party_category(catagory: Any) -> bool:
    c = normalize_name(catagory)
    return "customer" in c or "vendor" in c or "supplier" in c or c == "party"


def is_customer_category(catagory: Any) -> bool:
    c = normalize_name(catagory)
    return "customer" in c


def is_vendor_category(catagory: Any) -> bool:
    c = normalize_name(catagory)
    return "vendor" in c or "supplier" in c


def classify_account_type(gldesc: Any, grpdesc: Any, catagory: Any,
                          rows: Optional[list[dict]] = None) -> str:
    """Universal account-type classification for ANY GlDesc. Never hardcodes a name.

    Returns one of ACCOUNT_TYPES. Order: explicit category -> group kind ->
    name hints -> observed source/amount patterns.
    """
    cat = normalize_name(catagory)
    grp_kind = classify_group_kind(grpdesc)
    name = normalize_name(gldesc)
    grp = normalize_name(grpdesc)

    # Cash / bank first (name beats group; explicit bank beats cash).
    name_has_bank = "bank" in name
    name_has_cash = "cash" in name
    if name_has_bank:
        return "bank"
    if name_has_cash and not is_party_category(cat):
        return "cash"
    if "cash book" in cat or "bank book" in cat:
        return "bank" if "bank" in (name + " " + grp + " " + cat) else "cash"
    if "bank" in cat and not is_party_category(cat):
        return "bank"
    if ("cash & bank" in grp or "cash and bank" in grp) and not is_party_category(cat):
        return "cash"
    if re.search(r"\bbank\b|\ba/c\b.*bank|bank.*\ba/c\b", name) or name.endswith("a/c") and "bank" in name:
        return "bank"

    # Party ledgers
    if is_customer_category(cat) and not is_vendor_category(cat):
        return "customer"
    if is_vendor_category(cat) and not is_customer_category(cat):
        return "supplier"
    if is_party_category(cat):
        # customer/vendor hybrid: infer from observed direction
        return _party_direction(rows) if rows else "customer"

    # Non-party: use group kind
    if grp_kind == "income":
        return "income"
    if grp_kind == "expense":
        return "expense"
    if grp_kind == "asset":
        return "asset"
    if grp_kind == "liability":
        return "liability"
    if grp_kind == "equity":
        return "equity"

    # Name hints for income/expense when group is ambiguous
    if re.search(r"sales|revenue|income", name) and "return" not in name:
        return "income"
    if re.search(r"purchase|expense|expenditure|cost|salary|rent", name) and "return" not in name:
        return "expense"

    # Observed pattern fallback
    if rows:
        kind = _party_direction(rows)
        if kind in ("customer", "supplier"):
            return kind
    return "other"


def _party_direction(rows: list[dict]) -> str:
    dr = sum(float(r.get("dr", 0) or 0) for r in rows)
    cr = sum(float(r.get("cr", 0) or 0) for r in rows)
    return "customer" if dr >= cr else "supplier"


def is_income_ledger(gldesc: Any, grpdesc: Any = None, catagory: Any = None) -> bool:
    if is_party_category(catagory or ""):
        return False
    if classify_group_kind(grpdesc) == "income":
        return True
    name = normalize_name(gldesc)
    return bool(re.search(r"sales|revenue|income", name)) and "return" not in name


def is_tax_ledger(gldesc: Any, grpdesc: Any = None) -> bool:
    name = normalize_name(gldesc)
    return bool(re.search(r"\bvat\b|value added tax|gst|sales tax|input tax|output tax|tax payable|duties|tds\b|t\.d\.s", name))


def is_discount_ledger(gldesc: Any) -> bool:
    return "discount" in normalize_name(gldesc)


def is_contra_revenue(gldesc: Any, grpdesc: Any = None) -> bool:
    name = normalize_name(gldesc)
    return "return" in name or "discount" in name or "rebate" in name or "allowance" in name


# ----------------------------------------------------------------------------
# Periodic-inventory stock ledgers
# ----------------------------------------------------------------------------

# Conventional periodic inventory:
#   Opening Stock (P/L)  Dr  (expense brought forward)
#   Purchases            Dr  (expense)
#   Closing Stock (P/L)  Cr  (contra-expense / reduces COGS)
#   Closing Stock (B/S)  Dr  (current asset)
#   Opening Stock (B/S)  Dr  (asset at the start of the period)
# A stock row stored with the opposite side is reported (and, when requested,
# normalised) rather than silently flipped.
STOCK_ROLE_SIDES = {
    "opening_stock_pl": "debit",
    "opening_stock_bs": "debit",
    "closing_stock_pl": "credit",
    "closing_stock_bs": "debit",
    "cogs": "debit",
    "stock": None,
}


def stock_ledger_role(gldesc: Any) -> Optional[str]:
    """Classify a periodic-inventory stock ledger by name; None if not stock."""
    n = normalize_name(gldesc)
    if not re.search(r"\bstock\b|\binventory\b|\bcogs\b", n):
        return None
    if "closing" in n and ("p/l" in n or "p&l" in n or "profit" in n):
        return "closing_stock_pl"
    if "closing" in n:
        return "closing_stock_bs"
    if "opening" in n and ("p/l" in n or "p&l" in n or "profit" in n):
        return "opening_stock_pl"
    if "opening" in n:
        return "opening_stock_bs"
    if "cogs" in n or "cost of goods" in n or "cost of sales" in n:
        return "cogs"
    return "stock"


def stock_expected_side(role: Optional[str]) -> Optional[str]:
    """Conventional Dr/Cr side for a stock role; None when not deterministic."""
    return STOCK_ROLE_SIDES.get(role or "", None)


# ----------------------------------------------------------------------------
# Time grains (day / week / month / quarter / year); never hardcoded years.
# ----------------------------------------------------------------------------

def period_key(d_iso: Optional[str], grain: str) -> Optional[str]:
    if not d_iso:
        return None
    d = str(d_iso)[:10]
    if len(d) < 10 or not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
        return None
    y, m, day = int(d[:4]), int(d[5:7]), int(d[8:10])
    if grain == "day":
        return d
    if grain == "week":
        # ISO-8601 week
        from datetime import date
        try:
            iso = date(y, m, day).isocalendar()
            return f"{iso[0]}-W{iso[1]:02d}"
        except ValueError:
            return None
    if grain == "quarter":
        return f"{y}-Q{(m - 1) // 3 + 1}"
    if grain == "year":
        return str(y)
    return f"{y}-{m:02d}"  # month


# ----------------------------------------------------------------------------
# Natural-language intent detection (reusable; no hardcoded ledger names/dates)
# ----------------------------------------------------------------------------

DASHBOARD_KEYWORDS = (
    "complete dashboard", "full dashboard", "dashboard", "power bi", "powerbi", "kpi", "kpi card",
    "complete report", "full report", "financial overview", "overview", "analyze", "analyse",
    "complete analysis", "full analysis", "everything about", "sab kuch", "poora report", "pura report",
    "business intelligence", "complete picture", "show me everything",
)
MONTHLY_SALES_KEYWORDS = ("monthly sales", "monthly report", "monthly performance", "month wise sales",
                          "month-wise sales", "sales per month", "monthly net sales", "monthly total sales")
WITHOUT_DISCOUNT_KEYWORDS = ("without discount", "before discount", "no discount", "excluding discount",
                             "exclude discount", "gross sales", "without discounts", "pre discount",
                             "before discounts", "not deduct discount", "discount not deducted")
WITH_DISCOUNT_KEYWORDS = ("with discount", "after discount", "including discount", "include discount",
                          "net of discount", "discount deducted", "apply discount", "after discounts",
                          "less discount", "minus discount")
ONLY_DEBIT_KEYWORDS = ("only debit", "only debit amount", "debit amount only", "only dr", "only debit total",
                       "show only debit", "debit only", "only debit column", "just debit")
ONLY_CREDIT_KEYWORDS = ("only credit", "only credit amount", "credit amount only", "only cr", "only credit total",
                        "show only credit", "credit only", "only credit column", "just credit")
WITHOUT_VAT_KEYWORDS = ("without vat", "excluding vat", "exclude vat", "no vat", "vat excluded", "less vat",
                        "not including vat", "without tax", "excluding tax", "exclude tax")
TABULAR_ONLY_KEYWORDS = ("tabular form", "table only", "in tabular", "only table", "sirf table", "tabular",
                         "tables me", "no chart", "without chart", "table format", "in table")
CHART_ONLY_KEYWORDS = ("only chart", "sirf chart", "chart only", "only graph", "no table", "without table",
                       "only in chart", "only in graph", "chart only no table")
COMPARE_KEYWORDS = ("compare", "comparison", "vs", "versus", "side by side", "side-by-side")
TOP_ACCOUNTS_KEYWORDS = ("top accounts", "top ledgers", "top parties", "highest", "top 10", "ranking", "top n")
ALL_TRANSACTIONS_KEYWORDS = ("all transactions", "show all transactions", "every transaction", "full transaction",
                             "transaction table", "all records", "list all")


def _has_any(text: str, keywords) -> bool:
    t = text.lower()
    return any(k in t for k in keywords)


def detect_sales_intent(message: str) -> dict:
    """Reusable intent detection for natural-language sales queries (any GlDesc)."""
    m = message or ""
    without_discount = _has_any(m, WITHOUT_DISCOUNT_KEYWORDS)
    with_discount = _has_any(m, WITH_DISCOUNT_KEYWORDS)
    # explicit 'without discount' wins over generic 'with discount'
    apply_discount = not without_discount if not with_discount else not without_discount
    if without_discount:
        apply_discount = False
    elif with_discount:
        apply_discount = True
    return {
        "apply_discount": apply_discount,
        "without_discount": without_discount,
        "with_discount": with_discount,
        "only_debit": _has_any(m, ONLY_DEBIT_KEYWORDS),
        "only_credit": _has_any(m, ONLY_CREDIT_KEYWORDS),
        "without_vat": _has_any(m, WITHOUT_VAT_KEYWORDS) or True,  # VAT never counts as sales revenue
        "table_only": _has_any(m, TABULAR_ONLY_KEYWORDS) and not _has_any(m, CHART_ONLY_KEYWORDS),
        "chart_only": _has_any(m, CHART_ONLY_KEYWORDS),
        "monthly": _has_any(m, MONTHLY_SALES_KEYWORDS) or "monthly" in m.lower(),
    }


def detect_dashboard_intent(message: str) -> bool:
    return _has_any(message or "", DASHBOARD_KEYWORDS)


def detect_compare_intent(message: str) -> bool:
    return _has_any(message or "", COMPARE_KEYWORDS)
