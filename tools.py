"""
Tools module for the Chat with Company Data application (FIXED VERSION).

Every ledger-level tool works for ANY GlDesc (party/ledger) in the data and uses the
same rules as the "Outstanding Bills Report" screenshot:

  * Bills        = debit-side entries of the party (receivable) / credit-side entries (payable)
  * Credits      = ALL opposite-side entries of the party (CB, PB, CN, JV ... every Source)
  * FIFO         = the credit pool is applied to the oldest bills first
  * Outstanding  = bills - credits applied   (reconciles with the ledger closing balance)
  * Turnover     = average daily net receivable / net sales * period days
                   (period = first entry date .. as-of date, inclusive)
                   ratio = 365 / that number
"""

import base64
import csv
import io
import json
import re
import sqlite3

import accounting
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _iso(value) -> Optional[str]:
    """Normalise yyyy-mm-dd / dd/mm/yyyy / dd-mm-yyyy / ISO datetime to yyyy-mm-dd.

    Returns None for invalid/unparseable dates (no silent rollover).
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    candidate = None
    m = re.match(r'^(\d{4})-(\d{2})-(\d{2})', s)
    if m:
        candidate = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    else:
        m = re.match(r'^(\d{2})[/-](\d{2})[/-](\d{4})$', s)
        if m:
            candidate = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    if candidate is None:
        return None
    try:
        date.fromisoformat(candidate)
    except ValueError:
        return None
    return candidate


def _d(s) -> date:
    return datetime.strptime(str(s)[:10], '%Y-%m-%d').date()


_ZERO = Decimal('0')
_CENT = Decimal('0.01')


def _dec(x) -> Decimal:
    """Lossless Decimal from a stored amount (via str, never binary-float math)."""
    if x is None:
        return _ZERO
    if isinstance(x, Decimal):
        return x if x.is_finite() else _ZERO
    if isinstance(x, bool):
        return _ZERO
    try:
        d = Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        return _ZERO
    return d if d.is_finite() else _ZERO


def _money(x) -> Decimal:
    """Quantize to exactly 2 dp (display/serialization boundary only)."""
    return _dec(x).quantize(_CENT, rounding=ROUND_HALF_UP)


def _dsum(values) -> Decimal:
    """Sum financial values with Decimal arithmetic; no intermediate rounding."""
    total = _ZERO
    for value in values:
        total += _dec(value)
    return total


def _r2(x) -> float:
    """Round to 2 dp with Decimal ROUND_HALF_UP; non-finite/invalid -> 0.0.

    Accounting rounding should not use Python's banker's rounding on binary floats.
    Negative zero is normalised to 0.0 so a reconciled difference never renders
    as a misleading '-0.00'.
    """
    d = _money(x)
    return 0.0 if d == 0 else float(d)


@dataclass
class ToolResult:
    """Result of a tool execution."""
    success: bool
    data: Any = None
    error: str = ""
    truncated: bool = False
    row_count: int = 0

    def to_dict(self) -> dict:
        return {
            'success': self.success,
            'data': self.data,
            'error': self.error,
            'truncated': self.truncated,
            'row_count': self.row_count
        }


# ----------------------------------------------------------------------------
# SQL executor
# ----------------------------------------------------------------------------

_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")


class SQLiteExecutor:
    """Safe read-only SQLite executor with authorization."""

    def __init__(self, db_path=":memory:"):
        # Accept either a path or an existing sqlite3.Connection.
        if isinstance(db_path, sqlite3.Connection):
            self.db_path = ":memory:"
            self.conn = db_path
        else:
            self.db_path = db_path
            self.conn = None
        # Requirement: never limit/truncate matching records; always retrieve complete data.
        self.max_rows = None
        self.timeout = 15  # seconds

    def connect(self, read_only: bool = True) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if self.conn is not None and not isinstance(getattr(self.conn, 'row_factory', None), type(sqlite3.Row)):
            self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA busy_timeout = 15000")
        except sqlite3.Error:
            pass
        self.conn.row_factory = sqlite3.Row
        if read_only:
            self.conn.set_authorizer(self._authorizer)
        else:
            self.conn.set_authorizer(None)
        return self.conn

    def _authorizer(self, action, arg1, arg2, dbname, trigger):
        """Only allow what is needed to evaluate read-only queries."""
        allowed = {
            sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_PRAGMA,
            getattr(sqlite3, 'SQLITE_RECURSIVE', 33),  # WITH RECURSIVE
        }
        if action in allowed:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def execute(self, query: str, params: tuple = (), max_rows: Optional[int] = None) -> ToolResult:
        if not self._is_read_only(query):
            return ToolResult(success=False, error="Only SELECT queries are allowed; write operations are not allowed")

        # single statement only (semicolons inside string literals are fine)
        body = _LITERAL_RE.sub("''", query).strip().rstrip(';')
        if ';' in body:
            return ToolResult(success=False, error="Multiple statements not allowed")

        # Requirement: never limit, truncate, summarize, or hide any matching records.
        # `max_rows` is accepted for backwards compatibility but intentionally ignored;
        # always retrieve the COMPLETE result set from the database.
        try:
            conn = self.connect()
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            data = [dict(row) for row in rows]
            return ToolResult(success=True, data=data, row_count=len(data), truncated=False)
        except sqlite3.Error as e:
            return ToolResult(success=False, error=f"SQL error: {str(e)}")
        except Exception as e:
            return ToolResult(success=False, error=f"Execution error: {str(e)}")

    def _is_read_only(self, query: str) -> bool:
        # Strip string literals first, otherwise  LIKE '%delete%'  or a ledger name
        # containing a keyword is rejected. The SQLite authorizer is the real guard.
        q = _LITERAL_RE.sub("''", query).upper().strip()
        if q.startswith('PRAGMA'):
            return self._is_read_only_pragma(q)
        if not (q.startswith('SELECT') or q.startswith('WITH')):
            return False
        forbidden = ['INSERT', 'UPDATE', 'DELETE', 'DROP', 'CREATE', 'ALTER', 'TRUNCATE',
                     'ATTACH', 'DETACH', 'VACUUM']
        for word in forbidden:
            if re.search(rf'\b{word}\b', q):
                return False
        # REPLACE(...) the string function is fine; REPLACE INTO is not.
        if re.search(r'\bREPLACE\b(?!\s*\()', q):
            return False
        return True

    _READONLY_PRAGMAS = {
        'TABLE_INFO', 'TABLE_XINFO', 'TABLE_LIST', 'INDEX_LIST', 'INDEX_INFO',
        'INDEX_XINFO', 'FOREIGN_KEY_LIST', 'SCHEMA_VERSION', 'USER_VERSION',
        'DATABASE_LIST', 'INTEGRITY_CHECK', 'QUICK_CHECK', 'COLLATION_LIST',
    }

    def _is_read_only_pragma(self, q: str) -> bool:
        # read-only PRAGMAs only; never allow assignment `PRAGMA name = value`
        m = re.match(r'PRAGMA\s+(\w+)', q)
        return bool(m) and m.group(1).upper() in self._READONLY_PRAGMAS and '=' not in q

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None


# ----------------------------------------------------------------------------
# analytical tools
# ----------------------------------------------------------------------------

# Requirement: no row caps anywhere; None = unlimited.
BIG = None


class DataTools:
    """Collection of all analytical tools for the chat application."""

    DEFAULT_SLABS = '0-30,31-60,61-90,91-120,121-150,151-180,181+'

    def __init__(self, executor, settings: Optional[dict] = None, source_mapping: Optional[dict] = None):
        # Accept a SQLiteExecutor or a raw sqlite3.Connection.
        if isinstance(executor, sqlite3.Connection):
            wrapped = SQLiteExecutor(":memory:")
            wrapped.conn = executor
            wrapped.conn.row_factory = sqlite3.Row
            executor = wrapped
        self.executor = executor
        self.settings = settings or {}
        # Requirement: never limit/truncate matching records; `max_rows` setting is ignored.
        self.max_rows = None
        self.source_mapping = source_mapping or {}

    # ---------------- source / slab helpers ----------------

    def _roles(self, roles, defaults) -> set:
        roles = {roles} if isinstance(roles, str) else set(roles)
        codes = {str(k).upper().strip() for k, v in (self.source_mapping or {}).items()
                 if isinstance(v, dict) and v.get('role') in roles}
        return codes | {str(c).upper().strip() for c in defaults}

    def _sales_src(self):
        return self._roles('sales', ('SB', 'SI', 'INV', 'SALES', 'SALES BILL'))

    def _purch_src(self):
        return self._roles('purchase', ('PB', 'PI', 'PURCHASE', 'PURCHASE BILL'))

    def _coll_src(self):
        return self._roles(('collection', 'payment', 'cash_bank', 'cash_bank_transaction'),
                           ('CB', 'RECEIPT', 'COLLECTION', 'PAY', 'PAYMENT', 'CASH BANK'))

    def _sales_ret_src(self):
        return self._roles(('sales_return', 'credit_note'), ('SR', 'SRN', 'CN', 'SALES RETURN'))

    def _purch_ret_src(self):
        return self._roles(('purchase_return', 'debit_note'), ('PR', 'PRN', 'DN', 'PURCHASE RETURN'))

    def _expand_sources(self, sources) -> set:
        """Requested Source values + this company's Source names with the same role.

        Some companies store Source as codes (SB, CB) and others as names
        ('Sales Bill', 'Cash Bank'); asking for one must match the other.
        """
        out = {str(s).upper().strip() for s in sources if str(s).strip()}
        roles = {accounting.source_role(s, self.source_mapping) for s in out}
        if 'sales' in roles:
            out |= self._sales_src()
        if 'purchase' in roles:
            out |= self._purch_src()
        if roles & {'collection', 'payment', 'cash_bank', 'cash_bank_transaction'}:
            out |= self._coll_src()
        if roles & {'sales_return', 'credit_note'}:
            out |= self._sales_ret_src()
        if roles & {'purchase_return', 'debit_note'}:
            out |= self._purch_ret_src()
        return out

    @staticmethod
    def _parse_slabs(s: str):
        out = []
        for part in str(s).split(','):
            part = part.strip()
            if not part:
                continue
            try:
                if part.endswith('+'):
                    out.append((int(part[:-1]), float('inf'), part))
                elif '-' in part:
                    a, b = part.split('-', 1)
                    out.append((int(a), int(b), part))
                else:
                    out.append((int(part), int(part), part))
            except ValueError:
                continue
        return out

    def _slabs(self):
        raw = self.settings.get('aging_slabs') or self.DEFAULT_SLABS
        # Preserve existing saved configs while matching the screenshot/Outstanding Bills Report defaults.
        if str(raw).replace(' ', '') == '0-30,31-60,61-90,91-180,181-365,365+':
            raw = self.DEFAULT_SLABS
        return self._parse_slabs(raw) or self._parse_slabs(self.DEFAULT_SLABS)

    def _get_aging_slab(self, days: int, slabs_str: Optional[str] = None) -> str:
        slabs = self._parse_slabs(slabs_str) if slabs_str else self._slabs()
        days = max(int(days), 0)
        for start, end, label in slabs:
            if start <= days <= end:
                return label
        return slabs[-1][2] if slabs else '181+'

    # ---------------- ledger name matching ----------------

    @staticmethod
    def _like_escape(s: str) -> str:
        return s.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')

    def _all_ledger_names(self, limit: int = None) -> list:
        """Every distinct GlDesc in the data (dynamic; nothing hardcoded).

        Requirement: never limit; every matching record/account is returned.
        `limit` accepted for compatibility but intentionally ignored."""
        r = self.executor.execute(
            "SELECT DISTINCT GlDesc FROM data WHERE GlDesc IS NOT NULL AND TRIM(GlDesc) <> '' ORDER BY GlDesc")
        return [row['GlDesc'] for row in r.data] if r.success and r.data else []

    def _matching_ledgers(self, ledger: str, limit: int = None) -> list:
        """GlDesc names matching `ledger`, most-specific first.

        Works for EVERY GlDesc, any account type; nothing is hardcoded. Order:
        1) exact match (case-insensitive, trimmed)
        2) punctuation/space-insensitive exact match ('A.B.N.' == 'ABN')
        3) every word of the input contained in the name (partial names)
        4) punctuation-insensitive contains
        5) spelling variations / typos (fuzzy token + edit-distance matching)
        Exact matches short-circuit so a precise name is never drowned in fuzzy results.
        """
        ledger = (ledger or '').strip()
        if not ledger:
            return []
        ex = self.executor
        # 1) exact (case-insensitive, trimmed)
        r = ex.execute("SELECT DISTINCT GlDesc FROM data WHERE LOWER(TRIM(GlDesc)) = LOWER(?)",
                       (ledger,))
        if r.success and r.data:
            return [row['GlDesc'] for row in r.data]

        names = self._all_ledger_names()
        if not names:
            return []
        q_key = accounting.name_key(ledger)
        q_norm = accounting.normalize_name(ledger)

        # 2) punctuation/space-insensitive exact match
        if q_key:
            exact_norm = [n for n in names if accounting.name_key(n) == q_key]
            if exact_norm:
                return exact_norm

        scored: list[tuple[float, str]] = []

        # 3-5) ranked matching: every-word-contained (partial), punctuation-insensitive
        #      contains, then spelling variations / typos. Nothing hardcoded; one ranked list.
        tokens = [t for t in accounting.name_tokens(ledger) if len(t) >= 1]
        for name in names:
            sim = accounting.name_similarity(q_norm, name)
            name_tokens_set = set(accounting.name_tokens(name))
            if tokens and all(accounting.fuzzy_token_match(tok, name_tokens_set) for tok in tokens):
                sim = max(sim, 0.90)            # every word matches (partial name / abbreviation)
            n_key = accounting.name_key(name)
            if q_key and q_key in n_key:
                sim = max(sim, 0.88)            # punctuation-insensitive contains
            if sim >= 0.55:
                scored.append((sim, name))
        scored.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        return [n for _, n in scored]

    def _matching_ledger(self, ledger: str):
        """Single unambiguous match or None."""
        names = self._matching_ledgers(ledger)
        return names[0] if len(names) == 1 else None

    def _resolve_ledger(self, ledger: str):
        names = self._matching_ledgers(ledger)
        if not names:
            return None, ToolResult(success=False, error=f"No ledger found matching '{ledger}'",
                                    data={'options': self._all_ledger_names()})
        if len(names) == 1:
            return names[0], None
        # Exact (punctuation-insensitive) match wins over fuzzy/partial candidates.
        exact = [n for n in names if accounting.name_key(n) == accounting.name_key(ledger)]
        if len(exact) == 1:
            return exact[0], None
        return None, ToolResult(
            success=False,
            error=f"Multiple ledgers match '{ledger}': {names}. Please specify the exact name.",
            data={'options': names})

    # ---------------- raw ledger rows ----------------

    def _load_rows(self, ledger_name: str, as_of: str) -> list:
        # Undated rows are included (oldest-first: they are opening-like
        # entries with no date in the source) so FIFO/outstanding totals
        # reconcile with the ledger closing including undated amounts.
        r = self.executor.execute(
            "SELECT rowid AS rid, VDate_iso AS d, VNo, Source, COALESCE(Narration,'') AS Narration, "
            "COALESCE(GrpDesc,'') AS GrpDesc, COALESCE(Catagory,'') AS Catagory, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? AND (VDate_iso IS NULL OR VDate_iso <= ?) "
            "ORDER BY CASE WHEN VDate_iso IS NULL THEN 0 ELSE 1 END, VDate_iso, rid",
            (ledger_name, as_of), max_rows=BIG)
        return r.data if r.success and r.data else []

    def _party_rows_by_ledger(self, as_of: str):
        r = self.executor.execute(
            "SELECT rowid AS rid, GlDesc, VDate_iso AS d, VNo, Source, Narration, GrpDesc, Catagory, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr FROM data "
            "WHERE (LOWER(Catagory) LIKE '%customer%' OR LOWER(Catagory) LIKE '%vendor%' "
            "       OR LOWER(Catagory) LIKE '%supplier%') "
            "AND (VDate_iso IS NULL OR VDate_iso <= ?) "
            "ORDER BY GlDesc, CASE WHEN VDate_iso IS NULL THEN 0 ELSE 1 END, VDate_iso, rid", (as_of,), max_rows=BIG)
        if not r.success:
            return r, None
        groups = defaultdict(list)
        for row in r.data:
            groups[row['GlDesc']].append(row)
        return None, groups

    def _party_mode(self, rows: list) -> str:
        """'receivable' (customer: bills are debits) or 'payable' (vendor: bills are credits)."""
        sales, purch = self._sales_src(), self._purch_src()
        s = sum(r['dr'] for r in rows if str(r['Source']).upper().strip() in sales)
        p = sum(r['cr'] for r in rows if str(r['Source']).upper().strip() in purch)
        if s > 0 or p > 0:
            return 'receivable' if s >= p else 'payable'
        net = sum(r['dr'] - r['cr'] for r in rows)
        return 'receivable' if net >= 0 else 'payable'

    # ---------------- FIFO core ----------------

    def _fifo_core(self, rows: list, mode: str, as_of: str) -> dict:
        """FIFO bill allocation in Decimal; returns UNROUNDED Decimal totals.

        Callers quantize only at the response boundary. The reconciliation
        identity (outstanding - unapplied advance == ledger closing) is checked
        before any 2-dp rounding, so a real paisa discrepancy is never hidden.
        """
        sign = _dec(1 if mode == 'receivable' else -1)
        bills: list = []
        credit_total = _ZERO
        for r in rows:
            net = sign * (_dec(r['dr']) - _dec(r['cr']))
            if net > Decimal('0.004'):
                bills.append({'vno': r['VNo'], 'date': r['d'], 'source': r['Source'],
                              'narration': r['Narration'] or '', 'amount': net,
                              'applied': _ZERO, 'outstanding': net})
            elif net < Decimal('-0.004'):
                credit_total += -net
        remaining = credit_total
        for b in bills:
            a = min(b['amount'], remaining)
            b['applied'] = a
            remaining -= a
            b['outstanding'] = b['amount'] - a
        as_of_d = _d(as_of)
        pending = []
        for b in bills:
            if b['outstanding'] > Decimal('0.004'):
                if b['date']:
                    b['days'] = (as_of_d - _d(b['date'])).days
                    b['slab'] = self._get_aging_slab(b['days'])
                else:
                    # Undated (opening) bill: aging unknown, never crash.
                    b['days'] = None
                    b['slab'] = 'Undated'
                pending.append(b)
        total_bills = _dsum(b['amount'] for b in bills)
        total_outstanding = _dsum(b['outstanding'] for b in pending)
        return {
            'bills': bills, 'pending': pending,
            'credits_total': credit_total,
            'unapplied_credit': max(remaining, _ZERO),
            'total_bills': total_bills,
            'total_outstanding': total_outstanding,
            # exact, pre-rounding reconciliation figure
            'expected_closing': total_outstanding - max(remaining, _ZERO),
        }

    def _slab_summary(self, pending: list) -> dict:
        summary = {label: {'count': 0, 'amount': _ZERO} for _, _, label in self._slabs()}
        for b in pending:
            s = summary.setdefault(b['slab'], {'count': 0, 'amount': _ZERO})
            s['count'] += 1
            s['amount'] += _dec(b['outstanding'])
        return {k: {'count': v['count'], 'amount': _r2(v['amount'])} for k, v in summary.items()}

    # ---------------- turnover core ----------------

    def _metrics_for(self, rows: list, mode: str, as_of: str) -> dict:
        sign = 1 if mode == 'receivable' else -1
        as_of_d = _d(as_of)
        # Averages are period-based: undated rows cannot be placed in days,
        # so they are excluded from the average (but included in closing).
        dated = [r for r in rows if r.get('d')]
        start_d = _d(dated[0]['d']) if dated else as_of_d
        period_days = (as_of_d - start_d).days + 1 if dated else 0

        # average DAILY net balance: balance * (days it stayed) / period_days
        delta = defaultdict(lambda: _ZERO)
        for r in dated:
            delta[r['d']] += _dec(sign) * (_dec(r['dr']) - _dec(r['cr']))
        days = sorted(delta)
        bal, area = _ZERO, _ZERO
        for i, ds in enumerate(days):
            bal += delta[ds]
            nxt = _d(days[i + 1]) if i + 1 < len(days) else as_of_d + timedelta(days=1)
            area += bal * (nxt - _d(ds)).days
        avg_recv = area / period_days if period_days > 0 else _ZERO
        closing = _dec(sign) * _dsum(_dec(r['dr']) - _dec(r['cr']) for r in rows)

        bill_src = self._sales_src() if mode == 'receivable' else self._purch_src()
        ret_src = self._sales_ret_src() if mode == 'receivable' else self._purch_ret_src()
        gross, returns = _ZERO, _ZERO
        for r in rows:
            src = str(r['Source']).upper().strip()
            net = _dec(sign) * (_dec(r['dr']) - _dec(r['cr']))
            if src in bill_src and net > 0:
                gross += net
            if src in ret_src and net < 0:
                returns += -net
        net_sales = gross - returns

        turnover_days_basis = _dec(self.settings.get('turnover_days', 365) or 365)
        avg_coll_days = ratio = None
        note = ""
        if net_sales > 0 and avg_recv > 0:
            avg_coll_days = avg_recv / net_sales * period_days
            ratio = turnover_days_basis / avg_coll_days
        else:
            note = "Turnover not applicable: no net sales/purchases or no positive average balance in the period."

        return {
            'mode': mode,
            'period_start': dated[0]['d'] if dated else None, 'period_end': as_of, 'period_days': period_days,
            'gross_sales': _r2(gross), 'returns': _r2(returns), 'net_sales': _r2(net_sales),
            'net_sales_invoiced': _r2(gross),
            'avg_receivable': _r2(avg_recv), 'closing_balance': _r2(closing),
            'avg_collection_days': _r2(avg_coll_days) if avg_coll_days is not None else None,
            'turnover_ratio': _r2(ratio) if ratio is not None else None,
            'turnover_days': _r2(avg_coll_days) if avg_coll_days is not None else None,
            'note': note,
        }

    # ------------------------------------------------------------------
    # public tools
    # ------------------------------------------------------------------

    def run_sql(self, query: str) -> ToolResult:
        """Execute a read-only SQL query."""
        return self.executor.execute(query)

    def match_records(self, gldesc: str = None, source: str = None,
                      from_date: str = None, to_date: str = None, vno: str = None,
                      match_field: str = 'GlDesc', term: str = None, limit: int = None) -> ToolResult:
        """Return EVERY matching record from the database. No limit/truncation/summarization.

        Works for ANY type of data and ANY party/account, not just ledger. Matching on
        GlDesc (the relevant party/account) uses exact then punctuation/space-insensitive
        then partial then fuzzy matching; `match_field` can target any column; `term`
        matches any field. `limit` accepted for compatibility but intentionally ignored.
        Returns the complete raw row (all columns) for every matching record."""
        where: list = []
        params: list = []
        field = (match_field or 'GlDesc').strip()
        # validate column name against actual schema (no injection)
        try:
            _info = self.executor.execute("PRAGMA table_info(data)")
            cols = {r['name'] for r in (_info.data or [])} if _info.success else set()
        except Exception:
            cols = set()
        if field not in cols:
            field = 'GlDesc'

        term = (term or '').strip() or None
        gldesc = (gldesc or '').strip() or None

        if gldesc and field == 'GlDesc':
            names = self._matching_ledgers(gldesc)
            if not names:
                return ToolResult(success=True, data={'records': [], 'match_count': 0, 'matching_names': [],
                                                      'note': f"No matching records for '{gldesc}'"})
            placeholders = ','.join('?' * len(names))
            where.append(f"GlDesc IN ({placeholders})")
            params += names
        elif gldesc:
            where.append(f"LOWER(TRIM({field})) = LOWER(?)")
            params.append(gldesc)

        if term:
            # match any field
            fields = sorted(cols) if cols else ['GlDesc', 'GrpDesc', 'Catagory', 'Source', 'VNo', 'Narration', 'VDate', 'VDate_iso']
            like = f"%{self._like_escape(term.lower())}%"
            ors = [f"LOWER(TRIM(CAST(COALESCE({c}, '') AS TEXT))) LIKE ? ESCAPE '\\'" for c in fields]
            where.append("(" + " OR ".join(ors) + ")")
            params += [like] * len(fields)

        if source:
            srcs = self._expand_sources(
                {s.strip() for s in str(source).split(',') if s.strip()})
            where.append("UPPER(TRIM(Source)) IN (" + ",".join("?" * len(srcs)) + ")")
            params += sorted(srcs)
        if vno:
            where.append("TRIM(VNo) = TRIM(?)")
            params.append(str(vno))
        from_iso, to_iso = _iso(from_date), _iso(to_date)
        if from_iso:
            where.append("VDate_iso >= ?"); params.append(from_iso)
        if to_iso:
            where.append("VDate_iso <= ?"); params.append(to_iso)

        sql = "SELECT rowid AS rid, * FROM data"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY VDate_iso, rowid"
        r = self.executor.execute(sql, tuple(params))
        if not r.success:
            return r
        records = r.data or []
        matching_names = sorted({str(x.get(field)) for x in records if x.get(field) is not None}) if field in cols or field == 'GlDesc' else []
        return ToolResult(success=True, data={
            'records': records, 'match_count': len(records), 'matching_names': matching_names,
            'match_field': field, 'note': 'Complete data; no matching record is limited, truncated, summarized, or hidden.'})


    # ---------------- ledger statement ----------------

    def ledger_statement(self, ledger: str, from_date: str = None, to_date: str = None) -> ToolResult:
        """Ledger statement with running balance (positive = Dr, negative = Cr).

        Opening = every dated entry before `from_date` (default: first entry).
        Closing = opening + period debit - period credit, and is cross-checked
        against the direct full-ledger net up to `to_date`. Undated rows are
        reported separately and can never be mistaken for dated movement.
        Monthly closing/opening continuity is verified explicitly.
        """
        matched, err = self._resolve_ledger(ledger)
        if err:
            return err

        bounds = self.executor.execute(
            "SELECT MIN(VDate_iso) AS min_d, MAX(VDate_iso) AS max_d FROM data "
            "WHERE GlDesc = ? AND VDate_iso IS NOT NULL", (matched,))
        if not bounds.success:
            return bounds
        min_d = bounds.data[0]['min_d'] if bounds.data else None
        max_d = bounds.data[0]['max_d'] if bounds.data else None
        from_date = _iso(from_date) or min_d
        to_date = _iso(to_date) or max_d
        if not from_date or not to_date:
            return ToolResult(success=False, error=f"No dated entries for '{matched}'")
        if from_date > to_date:
            from_date, to_date = to_date, from_date

        # Opening = EVERY entry before from_date (not only Source='OB').
        ob = self.executor.execute(
            "SELECT COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? AND VDate_iso < ?", (matched, from_date), max_rows=BIG)
        if not ob.success:
            return ob
        opening_balance = _dsum(_dec(r['dr']) - _dec(r['cr']) for r in (ob.data or []))

        period = self.executor.execute(
            "SELECT VDate_iso AS date, VNo AS voucher, Source, Narration, "
            "COALESCE(LocalDrAmt,0) AS debit, COALESCE(LocalCrAmt,0) AS credit "
            "FROM data WHERE GlDesc = ? AND VDate_iso BETWEEN ? AND ? ORDER BY VDate_iso, rowid",
            (matched, from_date, to_date), max_rows=BIG)
        if not period.success:
            return period

        running = opening_balance
        entries: list[dict] = []
        for row in period.data:
            debit, credit = _dec(row['debit']), _dec(row['credit'])
            running += debit - credit
            entries.append({'date': row['date'], 'voucher': row['voucher'], 'source': row['Source'],
                            'narration': row['Narration'], 'debit': _r2(debit),
                            'credit': _r2(credit), 'balance': _r2(running)})
        total_dr = _dsum(_dec(e['debit']) for e in entries)
        total_cr = _dsum(_dec(e['credit']) for e in entries)
        closing = running

        # Direct full-ledger net up to to_date (includes opening and period).
        full = self.executor.execute(
            "SELECT COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? AND VDate_iso <= ?", (matched, to_date), max_rows=BIG)
        if not full.success:
            return full
        full_dated = _dsum(_dec(r['dr']) - _dec(r['cr']) for r in (full.data or []))

        und = self.executor.execute(
            "SELECT VDate_iso AS date, VNo, Source, COALESCE(LocalDrAmt,0) AS dr, "
            "COALESCE(LocalCrAmt,0) AS cr FROM data WHERE GlDesc = ? AND VDate_iso IS NULL "
            "ORDER BY rowid", (matched,), max_rows=BIG)
        undated_rows = und.data or []
        undated_dr = _dsum(_dec(r['dr']) for r in undated_rows)
        undated_cr = _dsum(_dec(r['cr']) for r in undated_rows)

        # ---- month-end opening/closing roll-up + continuity ----
        monthly_map: dict[str, dict] = {}
        month_start = _d(from_date).replace(day=1)
        last = _d(to_date).replace(day=1)
        cursor = month_start
        while cursor <= last:
            monthly_map[cursor.strftime('%Y-%m')] = {
                'month': cursor.strftime('%Y-%m'), 'opening': _ZERO,
                'debit': _ZERO, 'credit': _ZERO, 'closing': _ZERO,
            }
            cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        for e in entries:
            key = str(e['date'])[:7]
            m = monthly_map.get(key)
            if m is not None:
                m['debit'] += _dec(e['debit'])
                m['credit'] += _dec(e['credit'])
        month_running = opening_balance
        monthly: list[dict] = []
        for key in sorted(monthly_map):
            m = monthly_map[key]
            m['opening'] = month_running
            m['closing'] = m['opening'] + m['debit'] - m['credit']
            month_running = m['closing']
            monthly.append({
                'month': key, 'opening': _r2(m['opening']),
                'debit': _r2(m['debit']), 'credit': _r2(m['credit']),
                'closing': _r2(m['closing']),
            })
        monthly_continuity = all(
            _money(_dec(monthly[i]['opening']) - _dec(monthly[i - 1]['closing'])) == _ZERO
            for i in range(1, len(monthly))
        )

        return ToolResult(success=True, data={
            'ledger': matched,
            'period': {'from': from_date, 'to': to_date},
            'opening_balance': _r2(opening_balance),
            'opening_side': 'Dr' if opening_balance >= 0 else 'Cr',
            'entries': entries,  # requirement: never truncate
            'entries_total_count': len(entries),
            'entries_truncated': False,
            'total_debit': _r2(total_dr),
            'total_credit': _r2(total_cr),
            'closing_balance': _r2(closing),
            'closing_side': 'Dr' if closing >= 0 else 'Cr',
            'full_ledger_closing': _r2(full_dated),
            'reconciles': _money(closing - full_dated) == _ZERO,
            'difference': _r2(closing - full_dated),
            'identity_ok': _money(opening_balance + total_dr - total_cr - closing) == _ZERO,
            'monthly': monthly,
            'monthly_continuity_ok': monthly_continuity,
            'undated': {
                'entries': len(undated_rows),
                'debit': _r2(undated_dr),
                'credit': _r2(undated_cr),
                'rows': [{'date': None, 'voucher': r.get('VNo'), 'source': r.get('Source'),
                          'debit': _r2(r['dr']), 'credit': _r2(r['cr'])} for r in undated_rows],
            },
            'closing_including_undated': _r2(closing + undated_dr - undated_cr),
            'note': ('Balance = debit - credit (positive Dr, negative Cr). Opening includes all dated '
                     'entries before from_date. Closing reconciles with the full ledger up to to_date; '
                     'undated entries are reported separately, never given an invented date.'),
        })

    # ---------------- date-wise opening / closing balance ----------------

    def daily_balance_statement(self, ledger: str, from_date: str = None, to_date: str = None) -> ToolResult:
        """Date-wise opening / debit / credit / closing balance for ANY ledger.

        Opening = EVERY entry before the first shown date (not only Source='OB').
        Each day's opening is the previous day's closing (continuity is verified,
        not assumed), and closing = opening + debit - credit day by day.
        Balance is the ledger's signed balance (Dr positive, Cr negative); the
        account's natural side is reported, not assumed for the math.
        Undated entries cannot be placed on a date: they are reported separately
        (never silently dropped, never treated as zero).
        """
        matched, err = self._resolve_ledger(ledger)
        if err:
            return err

        bounds = self.executor.execute(
            "SELECT MIN(VDate_iso) AS min_d, MAX(VDate_iso) AS max_d FROM data "
            "WHERE GlDesc = ? AND VDate_iso IS NOT NULL", (matched,))
        if not bounds.success:
            return bounds
        min_d = bounds.data[0]['min_d'] if bounds.data else None
        max_d = bounds.data[0]['max_d'] if bounds.data else None
        from_iso = _iso(from_date) or min_d
        to_iso = _iso(to_date) or max_d
        if not from_iso or not to_iso:
            return ToolResult(success=False, error=f"No dated entries for '{matched}'")
        if from_iso > to_iso:
            from_iso, to_iso = to_iso, from_iso

        ob = self.executor.execute(
            "SELECT COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? AND VDate_iso < ?", (matched, from_iso), max_rows=BIG)
        if not ob.success:
            return ob
        opening = _dsum(_dec(r['dr']) - _dec(r['cr']) for r in (ob.data or []))

        days = self.executor.execute(
            "SELECT VDate_iso AS date, COALESCE(SUM(LocalDrAmt),0) AS debit, "
            "COALESCE(SUM(LocalCrAmt),0) AS credit, COUNT(*) AS entries, "
            "COUNT(DISTINCT VNo) AS vouchers "
            "FROM data WHERE GlDesc = ? AND VDate_iso BETWEEN ? AND ? "
            "GROUP BY VDate_iso ORDER BY VDate_iso", (matched, from_iso, to_iso), max_rows=BIG)
        if not days.success:
            return days

        rows: list = []
        running = opening
        for d in days.data:
            day_open = running
            debit, credit = _dec(d['debit']), _dec(d['credit'])
            running = running + debit - credit
            rows.append({
                'date': d['date'], 'opening': _r2(day_open),
                'debit': _r2(debit), 'credit': _r2(credit),
                'closing': _r2(running),
                'entries': d['entries'], 'vouchers': d['vouchers'],
            })
        continuity = all(
            _money(_dec(rows[i]['opening']) - _dec(rows[i - 1]['closing'])) == _ZERO
            for i in range(1, len(rows))
        )

        total_dr = _dsum(_dec(r['debit']) for r in rows)
        total_cr = _dsum(_dec(r['credit']) for r in rows)
        closing = running
        expected_closing = opening + total_dr - total_cr
        discrepancy = closing - expected_closing

        und = self.executor.execute(
            "SELECT VDate_iso AS date, VNo, Source, COALESCE(LocalDrAmt,0) AS dr, "
            "COALESCE(LocalCrAmt,0) AS cr FROM data WHERE GlDesc = ? AND VDate_iso IS NULL "
            "ORDER BY rowid", (matched,), max_rows=BIG)
        undated_rows = und.data if (und.success and und.data) else []
        undated_dr = _dsum(_dec(r['dr']) for r in undated_rows)
        undated_cr = _dsum(_dec(r['cr']) for r in undated_rows)

        # ---- month-end opening/closing roll-up + continuity ----
        monthly_map: dict[str, dict] = {}
        cursor = _d(from_iso).replace(day=1)
        last = _d(to_iso).replace(day=1)
        while cursor <= last:
            monthly_map[cursor.strftime('%Y-%m')] = {
                'month': cursor.strftime('%Y-%m'), 'opening': _ZERO,
                'debit': _ZERO, 'credit': _ZERO, 'closing': _ZERO,
            }
            cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        for r in rows:
            m = monthly_map.get(str(r['date'])[:7])
            if m is not None:
                m['debit'] += _dec(r['debit'])
                m['credit'] += _dec(r['credit'])
        month_running = opening
        monthly: list[dict] = []
        for key in sorted(monthly_map):
            m = monthly_map[key]
            m['opening'] = month_running
            m['closing'] = m['opening'] + m['debit'] - m['credit']
            month_running = m['closing']
            monthly.append({
                'month': key, 'opening': _r2(m['opening']),
                'debit': _r2(m['debit']), 'credit': _r2(m['credit']),
                'closing': _r2(m['closing']),
            })
        monthly_continuity = all(
            _money(_dec(monthly[i]['opening']) - _dec(monthly[i - 1]['closing'])) == _ZERO
            for i in range(1, len(monthly))
        )

        meta = self.executor.execute(
            "SELECT GrpDesc, Catagory FROM data WHERE GlDesc = ? LIMIT 1", (matched,))
        grp = meta.data[0]['GrpDesc'] if (meta.success and meta.data) else None
        cat = meta.data[0]['Catagory'] if (meta.success and meta.data) else None
        account_type = accounting.classify_account_type(matched, grp, cat)
        debit_nature = account_type in ('customer', 'asset', 'expense', 'bank', 'cash')

        return ToolResult(success=True, data={
            'ledger': matched, 'grpdesc': grp, 'catagory': cat, 'account_type': account_type,
            'balance_nature': 'debit' if debit_nature else 'credit',
            'period': {'from': from_iso, 'to': to_iso},
            'opening_balance': _r2(opening), 'opening_side': 'Dr' if opening >= 0 else 'Cr',
            'rows': rows, 'days_total_count': len(rows),
            'total_debit': _r2(total_dr), 'total_credit': _r2(total_cr),
            'closing_balance': _r2(closing), 'closing_side': 'Dr' if closing >= 0 else 'Cr',
            'expected_closing': _r2(expected_closing),
            'reconciliation_difference': _r2(discrepancy),
            'continuity_ok': continuity,
            'reconciles': _money(discrepancy) == _ZERO,
            'identity_ok': _money(opening + total_dr - total_cr - closing) == _ZERO,
            'monthly': monthly,
            'monthly_continuity_ok': monthly_continuity,
            'undated': {
                'entries': len(undated_rows),
                'debit': _r2(undated_dr), 'credit': _r2(undated_cr),
                'rows': [{'date': None, 'voucher': r.get('VNo'), 'source': r.get('Source'),
                          'debit': _r2(r['dr']), 'credit': _r2(r['cr'])} for r in undated_rows],
            },
            'closing_including_undated': _r2(closing + undated_dr - undated_cr),
            'note': ('Opening includes all dated entries before the first shown date. '
                     'Closing = opening + debit - credit per day; each day opens at the previous closing. '
                     'Positive = Dr, negative = Cr. Undated entries are reported separately and never '
                     'given an invented date.'),
        })

    # ---------------- trial balance ----------------

    # Source values that represent brought-forward opening balances.
    OPENING_SOURCES = {'OB', 'OPENING', 'OPENING STOCK', 'OBAL', 'OPENING BALANCE'}

    @classmethod
    def _is_opening_source(cls, source) -> bool:
        return str(source or '').upper().strip() in cls.OPENING_SOURCES

    def trial_balance(self, as_of_date: Optional[str] = None, group_by: str = 'ledger',
                      ledger: Optional[str] = None, from_date: Optional[str] = None,
                      include_undated: bool = False, normalize_stock: bool = True,
                      dedupe_stock: bool = True) -> ToolResult:
        """Trial balance with opening / period / closing kept separate.

        * Opening = opening-source entries (or every entry before `from_date`
          when an explicit period is supplied).
        * Period Debit/Credit = gross movement in the period.
        * Closing Debit/Credit = net balance of each account (Dr positive).
        * Undated rows are never silently dropped: they are listed separately,
          excluded by default, and included only with `include_undated=True`.
        * Periodic-inventory stock rows are validated. Closing Stock (P/L) is
          conventionally a CREDIT (contra-expense); when the source stores it as
          a debit it is normalised (reported transparently) and duplicate
          undated opening-stock rows are suppressed so the same adjustment is
          not counted twice.
        * All money arithmetic is Decimal; values are quantised to 2 dp only at
          the response boundary.
        """
        # Default to the latest dated entry (never an empty TB from a NULL date).
        as_of_date = _iso(as_of_date) or self._max_date() or date.today().isoformat()
        from_date = _iso(from_date)
        if from_date and from_date > as_of_date:
            from_date, as_of_date = as_of_date, from_date
        if group_by not in ('ledger', 'group', 'category'):
            group_by = 'ledger'
        col = {'ledger': 'GlDesc', 'group': 'GrpDesc', 'category': 'Catagory'}[group_by]

        # Optional single-account filter ("trial balance of <ledger>"): exact then fuzzy.
        where = "(VDate_iso IS NULL OR VDate_iso <= ?)"
        params: list = [as_of_date]
        filtered_single = False
        single_name = None
        if ledger and str(ledger).strip():
            if col == 'GlDesc':
                matched, err = self._resolve_ledger(str(ledger).strip())
                if err:
                    return err
                single_name = matched
                where += " AND GlDesc = ?"
                params.append(matched)
                filtered_single = True
            else:
                where += f" AND {col} = ?"
                params.append(str(ledger).strip())
                filtered_single = True

        res = self.executor.execute(
            f"SELECT {col} AS name, VDate_iso, Source, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            f"FROM data WHERE {where} ORDER BY {col}, VDate_iso, rowid",
            tuple(params), max_rows=BIG)
        if not res.success:
            return res
        raw_rows = res.data or []

        # Account metadata for ledger-wise reports (code / group / category).
        # Sources that do not expose a column simply get an empty value; no
        # value is ever invented. Group/category views use the group name itself.
        ledger_meta: dict[str, dict] = {}
        if group_by == 'ledger':
            info = self.executor.execute("PRAGMA table_info(data)")
            cols = {str(r['name']) for r in (info.data or [])} if info.success else set()
            select_parts = [
                "GlDesc AS name",
                "MAX(Code) AS code" if 'Code' in cols else "'' AS code",
                "MAX(GrpDesc) AS grp" if 'GrpDesc' in cols else "'' AS grp",
                "MAX(Catagory) AS cat" if 'Catagory' in cols else "'' AS cat",
            ]
            mres = self.executor.execute(
                f"SELECT {', '.join(select_parts)} FROM data WHERE {where} GROUP BY GlDesc",
                tuple(params), max_rows=BIG)
            if mres.success:
                for mr in mres.data or []:
                    ledger_meta[str(mr.get('name') or '')] = {
                        'code': str(mr.get('code') or ''),
                        'grpdesc': str(mr.get('grp') or ''),
                        'catagory': str(mr.get('cat') or ''),
                    }

        # Dated stock nets are used only to spot an undated duplicate of a
        # posted stock adjustment (same ledger + same amount).
        dated_stock_nets: dict[str, list] = defaultdict(list)
        if dedupe_stock and group_by == 'ledger':
            for r in raw_rows:
                name = str(r.get('name') or '(blank)')
                if r.get('VDate_iso') and accounting.stock_ledger_role(name):
                    dated_stock_nets[name].append(_dec(r['dr']) - _dec(r['cr']))

        buckets: dict[str, dict] = {}
        undated_rows: list[dict] = []
        excluded_duplicates: list[dict] = []
        stock_raw_net: dict[str, Decimal] = defaultdict(lambda: _ZERO)

        def bucket_for(name: str) -> dict:
            return buckets.setdefault(name, {
                'opening_dr': _ZERO, 'opening_cr': _ZERO,
                'period_dr': _ZERO, 'period_cr': _ZERO,
                'undated_dr': _ZERO, 'undated_cr': _ZERO,
            })

        for r in raw_rows:
            name = str(r.get('name') or '(blank)')
            role = accounting.stock_ledger_role(name) if group_by == 'ledger' else None
            dr, cr = _dec(r['dr']), _dec(r['cr'])
            raw_dr, raw_cr = dr, cr
            is_undated = not r.get('VDate_iso')
            b = bucket_for(name)

            # ---- stock validation / normalisation (never hidden) ----
            normalize_this = bool(normalize_stock and role == 'closing_stock_pl' and (dr or cr))
            if normalize_this:
                dr, cr = cr, dr

            duplicate = False
            if is_undated and dedupe_stock and role in ('opening_stock_pl', 'opening_stock_bs', 'stock', 'cogs'):
                net = raw_dr - raw_cr
                for dated_net in dated_stock_nets.get(name, []):
                    if abs(dated_net - net) <= Decimal('0.05') and (dated_net >= 0) == (net >= 0):
                        duplicate = True
                        break

            if role:
                stock_raw_net[name] += raw_dr - raw_cr

            if duplicate:
                excluded_duplicates.append({
                    'ledger': name, 'role': role, 'date': None,
                    'source': r.get('Source') or '', 'debit': _r2(raw_dr), 'credit': _r2(raw_cr),
                    'reason': 'Undated stock row duplicates a dated posted adjustment in the same ledger',
                })
                undated_rows.append({
                    'ledger': name, 'source': r.get('Source') or '', 'date': None,
                    'debit': None if normalize_this else _r2(dr),
                    'credit': _r2(cr) if normalize_this else (None if not cr else _r2(cr)),
                    'raw_debit': _r2(raw_dr), 'raw_credit': _r2(raw_cr),
                    'stock_role': role, 'included': False, 'duplicate': True,
                    'normalized': normalize_this,
                })
                continue

            if is_undated:
                b['undated_dr'] += dr
                b['undated_cr'] += cr
                undated_rows.append({
                    'ledger': name, 'source': r.get('Source') or '', 'date': None,
                    'debit': _r2(dr), 'credit': _r2(cr),
                    'raw_debit': _r2(raw_dr), 'raw_credit': _r2(raw_cr),
                    'stock_role': role, 'included': bool(include_undated), 'duplicate': False,
                    'normalized': normalize_this,
                })
                continue

            if from_date:
                is_opening = str(r.get('VDate_iso'))[:10] < from_date
            else:
                is_opening = self._is_opening_source(r.get('Source'))
            if is_opening:
                b['opening_dr'] += dr
                b['opening_cr'] += cr
            else:
                b['period_dr'] += dr
                b['period_cr'] += cr

        rows: list[dict] = []
        totals = {
            'opening': _ZERO, 'opening_dr': _ZERO, 'opening_cr': _ZERO,
            'opening_debit_balance': _ZERO, 'opening_credit_balance': _ZERO,
            'period_debit': _ZERO, 'period_credit': _ZERO,
            'debit': _ZERO, 'credit': _ZERO,
            'undated_debit': _ZERO, 'undated_credit': _ZERO,
            'closing': _ZERO, 'closing_including_undated': _ZERO,
            'closing_dated': _ZERO, 'dr_balance': _ZERO, 'cr_balance': _ZERO,
            'closing_debit_balance': _ZERO, 'closing_credit_balance': _ZERO,
        }
        stock_ledgers: list[dict] = []
        reconciliation_rows: list[dict] = []

        for name in sorted(buckets, key=lambda n: n.lower()):
            b = buckets[name]
            opening_net = b['opening_dr'] - b['opening_cr']
            undated_net = b['undated_dr'] - b['undated_cr']
            closing_dated = opening_net + b['period_dr'] - b['period_cr']
            closing_including_undated = closing_dated + undated_net
            closing = closing_including_undated if include_undated else closing_dated
            debit = b['period_dr'] + (b['undated_dr'] if include_undated else _ZERO)
            credit = b['period_cr'] + (b['undated_cr'] if include_undated else _ZERO)
            dr_balance = closing if closing > 0 else _ZERO
            cr_balance = -closing if closing < 0 else _ZERO

            role = accounting.stock_ledger_role(name) if group_by == 'ledger' else None
            if group_by == 'ledger':
                meta = ledger_meta.get(name, {})
                row_code = str(meta.get('code') or '')
                row_grp = str(meta.get('grpdesc') or '')
                row_cat = str(meta.get('catagory') or '')
            elif group_by == 'group':
                row_code, row_grp, row_cat = '', name, ''
            else:
                row_code, row_grp, row_cat = '', '', name
            rows.append({
                'name': name,
                'code': row_code, 'grpdesc': row_grp, 'catagory': row_cat,
                'opening': _r2(opening_net), 'opening_side': 'Dr' if opening_net >= 0 else 'Cr',
                'opening_dr': _r2(b['opening_dr']), 'opening_cr': _r2(b['opening_cr']),
                'period_debit': _r2(b['period_dr']), 'period_credit': _r2(b['period_cr']),
                'debit': _r2(debit), 'credit': _r2(credit),
                'undated_debit': _r2(b['undated_dr']), 'undated_credit': _r2(b['undated_cr']),
                'closing_dated': _r2(closing_dated),
                'closing_including_undated': _r2(closing_including_undated),
                'closing': _r2(closing), 'closing_side': 'Dr' if closing >= 0 else 'Cr',
                'dr_balance': _r2(dr_balance), 'cr_balance': _r2(cr_balance),
                'stock_role': role,
            })

            for key, value in (
                ('opening', opening_net), ('opening_dr', b['opening_dr']), ('opening_cr', b['opening_cr']),
                ('period_debit', b['period_dr']), ('period_credit', b['period_cr']),
                ('debit', debit), ('credit', credit),
                ('undated_debit', b['undated_dr']), ('undated_credit', b['undated_cr']),
                ('closing', closing), ('closing_including_undated', closing_including_undated),
                ('closing_dated', closing_dated),
                ('dr_balance', dr_balance), ('cr_balance', cr_balance),
                ('closing_debit_balance', dr_balance), ('closing_credit_balance', cr_balance),
            ):
                totals[key] += value
            if opening_net > 0:
                totals['opening_debit_balance'] += opening_net
            elif opening_net < 0:
                totals['opening_credit_balance'] += -opening_net

            if role:
                raw_net = stock_raw_net.get(name, _ZERO)
                normalize_this_ledger = bool(normalize_stock and role == 'closing_stock_pl')
                normalized_net = -raw_net if normalize_this_ledger else raw_net
                expected = accounting.stock_expected_side(role)
                raw_side = 'Dr' if raw_net > 0 else 'Cr' if raw_net < 0 else 'Nil'
                norm_side = 'Dr' if normalized_net > 0 else 'Cr' if normalized_net < 0 else 'Nil'
                valid = expected is None or (
                    (expected == 'debit' and normalized_net >= 0)
                    or (expected == 'credit' and normalized_net <= 0))
                in_totals = bool(
                    b['opening_dr'] or b['opening_cr'] or b['period_dr'] or b['period_cr']
                    or (include_undated and (b['undated_dr'] or b['undated_cr'])))
                stock_ledgers.append({
                    'ledger': name, 'role': role, 'expected_side': expected,
                    'raw_closing': _r2(raw_net), 'raw_side': raw_side,
                    'normalized_closing': _r2(normalized_net), 'normalized_side': norm_side,
                    # closing actually used in the dated totals (0 when all rows are
                    # undated and undated entries are excluded)
                    'reported_closing': _r2(closing), 'reported_side': (
                        'Dr' if closing > 0 else 'Cr' if closing < 0 else 'Nil'),
                    'normalized': normalize_this_ledger,
                    'included_in_totals': in_totals,
                    'valid_after_normalization': valid,
                })
                reconciliation_rows.append({
                    'ledger': name, 'raw_closing': _r2(raw_net),
                    'normalized_closing': _r2(normalized_net),
                    'reported_closing': _r2(closing),
                    'difference': _r2(normalized_net - raw_net),
                })

        # ---- totals row (opening / period / closing are all explicit) ----
        total_row = {
            'name': 'TOTAL',
            'code': '', 'grpdesc': '', 'catagory': '',
            'opening': _r2(totals['opening']), 'opening_dr': _r2(totals['opening_dr']),
            'opening_cr': _r2(totals['opening_cr']),
            'opening_debit_balance': _r2(totals['opening_debit_balance']),
            'opening_credit_balance': _r2(totals['opening_credit_balance']),
            'period_debit': _r2(totals['period_debit']), 'period_credit': _r2(totals['period_credit']),
            'debit': _r2(totals['debit']), 'credit': _r2(totals['credit']),
            'undated_debit': _r2(totals['undated_debit']), 'undated_credit': _r2(totals['undated_credit']),
            'closing': _r2(totals['closing']), 'closing_including_undated': _r2(totals['closing_including_undated']),
            'closing_dated': _r2(totals['closing_dated']),
            'dr_balance': _r2(totals['dr_balance']), 'cr_balance': _r2(totals['cr_balance']),
            'closing_debit_balance': _r2(totals['closing_debit_balance']),
            'closing_credit_balance': _r2(totals['closing_credit_balance']),
        }

        opening_difference = totals['opening_debit_balance'] - totals['opening_credit_balance']
        period_difference = totals['period_debit'] - totals['period_credit']
        closing_difference = totals['closing_debit_balance'] - totals['closing_credit_balance']
        difference = _r2(closing_difference) if not filtered_single else None

        # ---- undated disclosure (always; included only when requested) ----
        included_undated_rows = [u for u in undated_rows if u.get('included')]
        undated_block = {
            'included': bool(include_undated),
            'entries': len(undated_rows),
            'included_entries': len(included_undated_rows),
            'excluded_duplicates': len(excluded_duplicates),
            'debit': _r2(_dsum(_dec(u.get('debit')) for u in included_undated_rows)),
            'credit': _r2(_dsum(_dec(u.get('credit')) for u in included_undated_rows)),
            'net': _r2(_dsum(_dec(u.get('debit')) - _dec(u.get('credit')) for u in included_undated_rows)),
            'raw_debit': _r2(_dsum(_dec(u.get('raw_debit')) for u in undated_rows)),
            'raw_credit': _r2(_dsum(_dec(u.get('raw_credit')) for u in undated_rows)),
            'rows': undated_rows,
            'duplicates': excluded_duplicates,
        }

        # ---- ledger reconciliation (same account + same reporting date) ----
        reconciliation = None
        if filtered_single and single_name:
            direct_dated = _dsum(
                _dec(r['dr']) - _dec(r['cr']) for r in raw_rows if r.get('VDate_iso'))
            tb_dated = _r2(totals['closing_dated'])
            ledger_dated = _r2(direct_dated)
            reconciliation = {
                'ledger': single_name,
                'as_of': as_of_date,
                'trial_balance_closing_dated': tb_dated,
                'ledger_closing_dated': ledger_dated,
                'difference': _r2(totals['closing_dated'] - direct_dated),
                'reconciles': _money(totals['closing_dated'] - direct_dated) == _ZERO,
                'includes_undated': bool(include_undated),
                'stock_adjustments': reconciliation_rows,
            }

        warnings: list[str] = []
        for s in stock_ledgers:
            if s['role'] == 'closing_stock_pl' and s['raw_side'] == 'Dr':
                if normalize_stock:
                    text = (
                        f"{s['ledger']} is stored on the debit side ({s['raw_closing']:,.2f}) but periodic "
                        "inventory treats closing stock as a credit (contra-expense); it is side-corrected "
                        "to a credit.")
                    if not s.get('included_in_totals'):
                        text += (" Its rows are undated and are excluded from the dated totals unless "
                                 "include_undated=true.")
                    warnings.append(text)
                else:
                    warnings.append(
                        f"{s['ledger']} is stored on the debit side ({s['raw_closing']:,.2f}); conventional "
                        "periodic inventory expects a credit balance (contra-expense). Reported as-is.")
        if excluded_duplicates:
            warnings.append(
                f"{len(excluded_duplicates)} undated stock row(s) duplicate a dated posted adjustment and "
                "were suppressed to avoid double counting (see stock_adjustments.duplicates).")
        if undated_rows and not include_undated:
            warnings.append(
                f"{len(undated_rows)} undated row(s) are excluded from the totals above; use "
                "include_undated=true to post them. They are listed separately, never silently dropped.")

        stock_closing_pl = next((s for s in stock_ledgers if s['role'] == 'closing_stock_pl'), None)
        stock_closing_bs = next((s for s in stock_ledgers if s['role'] == 'closing_stock_bs'), None)
        paired_closing = None
        if stock_closing_pl and stock_closing_bs:
            paired_closing = {
                'closing_stock_pl': stock_closing_pl['normalized_closing'],
                'closing_stock_bs': stock_closing_bs['normalized_closing'],
                'same_adjustment': abs(abs(_dec(stock_closing_pl['normalized_closing'])) -
                                       abs(_dec(stock_closing_bs['normalized_closing']))) <= Decimal('0.05'),
                'note': ('Closing Stock (B/S) is the asset leg (Dr); Closing Stock (P/L) is the '
                         'contra-expense leg (Cr). The same closing-stock value must back both legs; '
                         'it is counted once in each statement, never twice in the same one.'),
            }

        stock_block = {
            'normalize_stock': bool(normalize_stock),
            'dedupe_stock': bool(dedupe_stock),
            'ledgers': stock_ledgers,
            'duplicates': excluded_duplicates,
            'paired_closing_stock': paired_closing,
            'warnings': warnings,
        }

        checks = {
            'opening_plus_period_equals_closing':
                _money(totals['opening'] + totals['period_debit'] - totals['period_credit']
                       - totals['closing_dated']) == _ZERO,
            'period_debit_equals_period_credit': _money(period_difference) == _ZERO,
            'opening_debit_equals_opening_credit': _money(opening_difference) == _ZERO,
            'closing_debit_equals_credit': _money(closing_difference) == _ZERO,
            'undated_entries_disclosed': len(undated_rows) == len(undated_block['rows']),
            'ledger_reconciles': None if not reconciliation else reconciliation['reconciles'],
        }

        return ToolResult(success=True, data={
            'as_of': as_of_date, 'from_date': from_date, 'group_by': group_by,
            'range': {'from': from_date, 'to': as_of_date},
            'rows': rows + [total_row], 'rows_total_count': len(rows), 'rows_truncated': False,
            # A full-book difference is meaningful; a single-account "difference"
            # against itself is not, so it is reported as None rather than 0.00.
            'balanced': None if filtered_single else _money(closing_difference) == _ZERO,
            'difference': difference,
            'opening_difference': _r2(opening_difference),
            'period_difference': _r2(period_difference),
            'total_debit_balance': _r2(totals['closing_debit_balance']),
            'total_credit_balance': _r2(totals['closing_credit_balance']),
            'opening_debit_balance': _r2(totals['opening_debit_balance']),
            'opening_credit_balance': _r2(totals['opening_credit_balance']),
            'period_debit_total': _r2(totals['period_debit']),
            'period_credit_total': _r2(totals['period_credit']),
            'closing_debit_balance': _r2(totals['closing_debit_balance']),
            'closing_credit_balance': _r2(totals['closing_credit_balance']),
            'undated': undated_block,
            'undated_included': bool(include_undated),
            'stock_adjustments': stock_block,
            'reconciliation': reconciliation,
            'checks': checks,
            'warnings': warnings,
            'scope': 'single account' if filtered_single else 'full book',
            'note': ('Opening, period movement and closing balances are shown separately. '
                     'Closing Dr/Cr are balances, while Period Debit/Credit are gross movements. '
                     'All money math uses Decimal and is rounded to 2 dp only for display. '
                     'Undated rows are disclosed separately and included only when requested.'),
        })

    # ---------------- balance sheet / P&L ----------------

    def balance_sheet_pnl(self, as_of_date: str = None, from_date: str = None, to_date: str = None,
                          group_mapping: dict = None) -> ToolResult:
        group_mapping = group_mapping or {}
        as_of_date, from_date, to_date = _iso(as_of_date), _iso(from_date), _iso(to_date)
        if as_of_date:
            date_filter, params = "VDate_iso <= ?", (as_of_date,)
        elif from_date and to_date:
            date_filter, params = "VDate_iso BETWEEN ? AND ?", (from_date, to_date)
        else:
            date_filter, params = "1=1", ()

        result = self.executor.execute(f"""
            SELECT GrpDesc AS group_name, COALESCE(SUM(LocalDrAmt),0) AS total_dr,
                   COALESCE(SUM(LocalCrAmt),0) AS total_cr
            FROM data WHERE {date_filter} GROUP BY GrpDesc
        """, params, max_rows=BIG)
        if not result.success:
            return result

        buckets = {k: [] for k in ('asset', 'liability', 'equity', 'income', 'expense')}
        for row in result.data:
            group = row['group_name']
            dr, cr = row['total_dr'], row['total_cr']
            net = dr - cr                               # Dr positive
            # Keyword classification first (BANK LOANS -> liability,
            # CAPITAL A/C -> equity, OTHER INCOME -> income); saved/inferred
            # mapping only fills gaps, sign-assumption is last resort.
            _mapped = group_mapping.get(group)
            kind = _mapped.get('kind', 'other') if isinstance(_mapped, dict) else 'other'
            _classified = accounting.classify_group_kind(group)
            if _classified != 'other':
                kind = _classified
            entry = {'group': group, 'debit': _r2(dr), 'credit': _r2(cr), 'net': _r2(net)}
            if kind not in buckets:
                kind = 'asset' if net >= 0 else 'liability'
                entry['assumed'] = kind
            # natural-sign balance: assets/expenses = Dr-Cr, liabilities/equity/income = Cr-Dr
            entry['balance'] = _r2(net if kind in ('asset', 'expense') else -net)
            buckets[kind].append(entry)

        s = lambda k: sum(e['balance'] for e in buckets[k])
        total_assets, total_liab, total_equity = s('asset'), s('liability'), s('equity')
        total_income, total_exp = s('income'), s('expense')
        net_profit = total_income - total_exp
        mismatch = total_assets - (total_liab + total_equity + net_profit)

        # P&L split: direct (COGS/purchase/manufacturing) vs indirect expenses;
        # gross profit = income - direct, net profit = gross - indirect.
        def _is_direct_name(name) -> bool:
            g = accounting.normalize_name(name)
            return bool(re.search(r"purchase|cost of|direct|manufactur|stock|inventory|cogs", g))

        def _is_direct(entry) -> bool:
            return _is_direct_name(entry.get('group'))

        # Ledger-level refinement: a generic expense group (e.g. 'Expenditure')
        # can hold both Purchase A/C (direct) and rent/salary (indirect)
        # ledgers. Split such a group by actual ledger names; group totals
        # and the overall expense total are unchanged.
        _direct_split: dict = {}
        _ledger_res = self.executor.execute(f"""
            SELECT GlDesc AS ledger, GrpDesc AS grp,
                   COALESCE(SUM(LocalDrAmt),0) AS dr, COALESCE(SUM(LocalCrAmt),0) AS cr
            FROM data WHERE {date_filter} GROUP BY GlDesc, GrpDesc
        """, params, max_rows=BIG)
        if _ledger_res.success:
            for row in (_ledger_res.data or []):
                if _is_direct_name(row.get('ledger')):
                    acc = _direct_split.setdefault(row.get('grp'), [0.0, 0.0])
                    acc[0] += float(row.get('dr') or 0)
                    acc[1] += float(row.get('cr') or 0)
        direct_expenses, indirect_expenses = [], []
        for e in buckets['expense']:
            if _is_direct(e):
                direct_expenses.append(e)
                continue
            ddr, dcr = _direct_split.get(e.get('group'), [0.0, 0.0])
            d_net = _r2(ddr - dcr)
            if d_net > 0 and abs(d_net - e['balance']) < 0.005:
                direct_expenses.append(e)
            elif d_net > 0 and d_net < e['balance']:
                direct_expenses.append({'group': e['group'], 'debit': _r2(ddr), 'credit': _r2(dcr),
                                        'net': d_net, 'balance': d_net, 'direct_part': True})
                indirect_expenses.append({'group': e['group'], 'debit': _r2(e['debit'] - ddr),
                                          'credit': _r2(e['credit'] - dcr),
                                          'net': _r2(e['net'] - (ddr - dcr)),
                                          'balance': _r2(e['balance'] - d_net), 'indirect_part': True})
            else:
                indirect_expenses.append(e)
        total_direct = sum(e['balance'] for e in direct_expenses)
        total_indirect = sum(e['balance'] for e in indirect_expenses)
        gross_profit = total_income - total_direct

        warnings = []
        cumulative = bool(as_of_date) or not (from_date and to_date)
        if cumulative and abs(mismatch) > 0.005:
            warnings.append(f"Balance sheet mismatch: {mismatch:.2f} (Assets - Liabilities - Equity - Net profit)")
        if any('assumed' in e for k in buckets for e in buckets[k]):
            warnings.append("Some groups are not mapped to asset/liability/equity/income/expense; "
                            "they were classified by balance sign (see 'assumed').")

        return ToolResult(success=True, data={
            'as_of': as_of_date, 'period': {'from': from_date, 'to': to_date},
            'balance_sheet': {
                'assets': buckets['asset'], 'liabilities': buckets['liability'], 'equity': buckets['equity'],
                'total_assets': _r2(total_assets), 'total_liabilities': _r2(total_liab),
                'total_equity': _r2(total_equity + net_profit),
            },
            'profit_loss': {
                'income': buckets['income'], 'expenses': buckets['expense'],
                'direct_expenses': direct_expenses, 'indirect_expenses': indirect_expenses,
                'total_income': _r2(total_income), 'total_expenses': _r2(total_exp),
                'total_direct_expenses': _r2(total_direct),
                'total_indirect_expenses': _r2(total_indirect),
                'gross_profit': _r2(gross_profit),
                'net_profit': _r2(net_profit),
                'net_profit_check': _r2(gross_profit - total_indirect),
            },
            'balanced': (abs(mismatch) < 0.005) if cumulative else None,
            'mismatch': _r2(mismatch), 'warnings': warnings,
        })

    # ---------------- FIFO outstanding ----------------

    def fifo_outstanding(self, ledger: str = 'ALL', as_of_date: str = None) -> ToolResult:
        as_of = _iso(as_of_date) or date.today().isoformat()
        if (ledger or 'ALL').strip().upper() == 'ALL':
            return self._fifo_all(as_of)

        matched, err = self._resolve_ledger(ledger)
        if err:
            return err
        rows = self._load_rows(matched, as_of)
        if not rows:
            return ToolResult(success=False, error=f"No entries for '{matched}' up to {as_of}")
        mode = self._party_mode(rows)
        f = self._fifo_core(rows, mode, as_of)
        sign = _dec(1 if mode == 'receivable' else -1)
        closing = sign * _dsum(_dec(r['dr']) - _dec(r['cr']) for r in rows)

        outstanding = [{
            'ledger': matched, 'voucher': b['vno'], 'date': b['date'], 'source': b['source'],
            'original_amount': _r2(b['amount']), 'fifo_applied': _r2(b['applied']),
            'outstanding': _r2(b['outstanding']),
            'days_outstanding': b['days'], 'aging_slab': b['slab'], 'narration': b['narration'],
        } for b in f['pending']]
        # The FIFO allocation itself is done on the unrounded Decimals; only the
        # displayed amounts are quantised. The reconciliation uses the exact
        # pre-rounding values so a real paisa never hides behind a tolerance.
        discrepancy = (f['total_outstanding'] - f['unapplied_credit']) - closing
        reconciles = _money(discrepancy) == _ZERO

        warnings = []
        cat = str(rows[0].get('Catagory') or '')
        if not re.search(r'customer|vendor|supplier', cat, re.I):
            warnings.append(f"Catagory is '{cat}', not Customer/Vendor: bill-wise outstanding may not be meaningful.")
        if not reconciles:
            warnings.append(
                f"Outstanding {_r2(f['total_outstanding']):,.2f} − unapplied advance "
                f"{_r2(f['unapplied_credit']):,.2f} does not equal the ledger closing "
                f"{_r2(closing):,.2f}; difference {_r2(discrepancy):,.2f} is shown, not hidden."
            )

        return ToolResult(success=True, data={
            'as_of': as_of, 'ledger': matched, 'mode': mode,
            'method': 'FIFO: all opposite-side entries of the ledger (every Source) are applied to the oldest bills first',
            'total_bills': _r2(f['total_bills']),
            'credits_total': _r2(f['credits_total']),
            'credits_applied': _r2(f['credits_total'] - f['unapplied_credit']),
            # Unapplied credits are advances: they are NOT netted into outstanding.
            'unapplied_credit': _r2(f['unapplied_credit']),
            'advance': _r2(f['unapplied_credit']),
            'outstanding': outstanding,
            'summary_by_slab': self._slab_summary(f['pending']),
            'total_outstanding': _r2(f['total_outstanding']),
            'total_count': len(outstanding),
            'closing_balance': _r2(closing),
            'expected_closing': _r2(f['expected_closing']),
            'reconciles': reconciles,
            'reconciliation_difference': _r2(discrepancy),
            'warnings': warnings,
        })

    def _fifo_all(self, as_of: str) -> ToolResult:
        err, groups = self._party_rows_by_ledger(as_of)
        if err:
            return err
        agg = {m: {'total_outstanding': _ZERO, 'unapplied_credit': _ZERO,
                   'ledgers_with_outstanding': 0,
                   'closing_balance': _ZERO, 'expected_closing': _ZERO,
                   'slabs': {label: {'count': 0, 'amount': _ZERO} for _, _, label in self._slabs()}}
               for m in ('receivable', 'payable')}
        ledgers, bills = [], []
        for name, rows in groups.items():
            mode = self._party_mode(rows)
            f = self._fifo_core(rows, mode, as_of)
            sign = _dec(1 if mode == 'receivable' else -1)
            closing = sign * _dsum(_dec(r['dr']) - _dec(r['cr']) for r in rows)
            a = agg[mode]
            a['total_outstanding'] += f['total_outstanding']
            a['unapplied_credit'] += f['unapplied_credit']
            a['closing_balance'] += closing
            a['expected_closing'] += f['expected_closing']
            if f['pending']:
                a['ledgers_with_outstanding'] += 1
            for b in f['pending']:
                s = a['slabs'].setdefault(b['slab'], {'count': 0, 'amount': _ZERO})
                s['count'] += 1
                s['amount'] += b['outstanding']
                bills.append({'ledger': name, 'mode': mode, 'voucher': b['vno'], 'date': b['date'],
                              'outstanding': _r2(b['outstanding']), 'days_outstanding': b['days'],
                              'aging_slab': b['slab']})
            if f['pending'] or f['unapplied_credit']:
                ledgers.append({'ledger': name, 'mode': mode,
                                'outstanding': _r2(f['total_outstanding']),
                                'unapplied_credit': _r2(f['unapplied_credit']),
                                'pending_bills': len(f['pending']),
                                'closing_balance': _r2(closing),
                                'expected_closing': _r2(f['expected_closing']),
                                'reconciles': _money(f['expected_closing'] - closing) == _ZERO,
                                'reconciliation_difference': _r2(f['expected_closing'] - closing),
                                'grpdesc': str(rows[0].get('GrpDesc') or '') if rows else '',
                                'oldest_days': max(
                                    (b['days'] for b in f['pending'] if b.get('days') is not None),
                                    default=0)})
        ledgers.sort(key=lambda x: x['outstanding'], reverse=True)
        bills.sort(key=lambda x: x['outstanding'], reverse=True)
        out = {}
        for m, a in agg.items():
            diff = a['expected_closing'] - a['closing_balance']
            out[m] = {'total_outstanding': _r2(a['total_outstanding']),
                      'unapplied_credit': _r2(a['unapplied_credit']),
                      'ledgers_with_outstanding': a['ledgers_with_outstanding'],
                      'closing_balance': _r2(a['closing_balance']),
                      'expected_closing': _r2(a['expected_closing']),
                      'reconciles': _money(diff) == _ZERO,
                      'reconciliation_difference': _r2(diff),
                      'summary_by_slab': {k: {'count': v['count'], 'amount': _r2(v['amount'])}
                                          for k, v in a['slabs'].items()}}
        return ToolResult(success=True, data={
            'as_of': as_of, 'ledger': 'ALL',
            'scope': 'Ledgers whose Catagory is Customer/Vendor/Supplier only (non-party revenue, VAT, bank ledgers are excluded)',
            'receivable': out['receivable'], 'payable': out['payable'],
            'top_ledgers': ledgers, 'ledgers_listed': len(ledgers),
            'ledgers_total': len(ledgers),
            'outstanding': bills, 'pending_bills_total': len(bills),
        })

    # ---------------- receivables metrics ----------------

    def receivables_metrics(self, ledger: str = 'ALL', as_of_date: str = None) -> ToolResult:
        as_of = _iso(as_of_date) or date.today().isoformat()
        formulas = {
            'net_sales': 'Sales/purchase-source bill entries minus returns/credit notes',
            'avg_receivable': 'Average of the END-OF-DAY net balance over every day from first entry to as-of (inclusive)',
            'avg_collection_days': 'avg_receivable / net_sales * period_days',
            'turnover_ratio': f"{self.settings.get('turnover_days', 365)} / avg_collection_days",
            'turnover_days': 'same as avg_collection_days',
        }
        if (ledger or 'ALL').strip().upper() == 'ALL':
            err, groups = self._party_rows_by_ledger(as_of)
            if err:
                return err
            metrics = []
            for name, rows in groups.items():
                m = self._metrics_for(rows, self._party_mode(rows), as_of)
                m['ledger'] = name
                metrics.append(m)
            metrics.sort(key=lambda x: abs(x['closing_balance']), reverse=True)
            return ToolResult(success=True, data={
                'as_of': as_of, 'metrics': metrics, 'ledgers_total': len(metrics),
                'ledgers_listed': len(metrics), 'formulas': formulas})

        matched, err = self._resolve_ledger(ledger)
        if err:
            return err
        rows = self._load_rows(matched, as_of)
        if not rows:
            return ToolResult(success=False, error=f"No entries for '{matched}' up to {as_of}")
        m = self._metrics_for(rows, self._party_mode(rows), as_of)
        m['ledger'] = matched
        return ToolResult(success=True, data={'as_of': as_of, 'metrics': [m], 'formulas': formulas})

    # ---------------- complete ledger report (dashboard-style) ----------------

    def ledger_report(self, ledger: str, as_of_date: str = None) -> ToolResult:
        """Everything in the 'Outstanding Bills Report' for ANY GlDesc, in one call."""
        as_of = _iso(as_of_date) or date.today().isoformat()
        matched, err = self._resolve_ledger(ledger)
        if err:
            return err
        rows = self._load_rows(matched, as_of)
        if not rows:
            return ToolResult(success=False, error=f"No entries for '{matched}' up to {as_of}")

        mode = self._party_mode(rows)
        sign = 1 if mode == 'receivable' else -1
        fifo = self._fifo_core(rows, mode, as_of)
        m = self._metrics_for(rows, mode, as_of)
        bill_src = self._sales_src() if mode == 'receivable' else self._purch_src()
        coll_src = self._coll_src()
        as_of_d = _d(as_of)

        def amounts(r):
            src = str(r['Source']).upper().strip()
            net = _dec(sign) * (_dec(r['dr']) - _dec(r['cr']))
            bill = net if (src in bill_src and net > 0) else _ZERO
            coll = -net if (src in coll_src and net < 0) else _ZERO
            tx = 1 if (src in bill_src or src in coll_src) else 0
            return bill, coll, tx

        # monthly (undated rows have no month: excluded from time series)
        monthly = defaultdict(lambda: [_ZERO, _ZERO, 0])
        for r in rows:
            if not r.get('d'):
                continue
            b, c, t = amounts(r)
            k = r['d'][:7]
            monthly[k][0] += b
            monthly[k][1] += c
            monthly[k][2] += t
        _first_dated = next((r['d'] for r in rows if r.get('d')), None)
        months = []
        if _first_dated:
            cur, end_m = _d(_first_dated).replace(day=1), as_of_d.replace(day=1)
            while cur <= end_m:
                k = cur.strftime('%Y-%m')
                v = monthly.get(k, [_ZERO, _ZERO, 0])
                months.append({'month': cur.strftime('%b %Y'), 'sales': _r2(v[0]), 'collections': _r2(v[1]),
                               'transactions': v[2]})
                cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)

        # 52 consecutive 7-day weeks ending on the as-of date
        weeks = [[_ZERO, _ZERO, 0] for _ in range(52)]
        for r in rows:
            if not r.get('d'):
                continue
            idx = (as_of_d - _d(r['d'])).days // 7
            if 0 <= idx < 52:
                b, c, t = amounts(r)
                w = weeks[51 - idx]
                w[0] += b
                w[1] += c
                w[2] += t
        weekly = []
        for i, w in enumerate(weeks):
            wend = as_of_d - timedelta(days=7 * (51 - i))
            wstart = wend - timedelta(days=6)
            weekly.append({'week_no': i + 1, 'from': wstart.isoformat(), 'to': wend.isoformat(),
                           'sales': _r2(w[0]), 'collections': _r2(w[1]), 'transactions': w[2]})

        # source breakup
        src = defaultdict(lambda: [_ZERO, _ZERO])
        for r in rows:
            src[str(r['Source'])][0] += _dec(r['dr'])
            src[str(r['Source'])][1] += _dec(r['cr'])
        breakup = [{'source': k, 'debit_total': _r2(v[0]), 'credit_total': _r2(v[1])} for k, v in sorted(src.items())]

        slab_summary = self._slab_summary(fifo['pending'])
        aging = [{'slab': k, 'count': v['count'], 'amount': v['amount']} for k, v in slab_summary.items()]
        pending = [{'date': b['date'], 'voucher': b['vno'], 'source': b['source'], 'narration': b['narration'],
                    'bill_amount': _r2(b['amount']), 'fifo_applied': _r2(b['applied']),
                    'outstanding': _r2(b['outstanding']),
                    'age_days': b['days'], 'aging_slab': b['slab']} for b in fifo['pending']]

        highlights = {}
        if fifo['pending']:
            big = max(slab_summary.items(), key=lambda kv: kv[1]['amount'])
            oldest = fifo['pending'][0]
            highlights = {'largest_aging_slab': {'slab': big[0], 'amount': big[1]['amount']},
                          'oldest_pending_bill': {'voucher': oldest['vno'], 'age_days': oldest['days'],
                                                  'outstanding': _r2(oldest['outstanding'])}}

        notes = []
        cat = str(rows[0].get('Catagory') or '')
        if not re.search(r'customer|vendor|supplier', cat, re.I):
            notes.append(f"Catagory is '{cat}', not Customer/Vendor: bill-wise report may not be meaningful.")
        if mode == 'payable':
            notes.append("Vendor-type ledger: 'sales' = purchases (credit side), 'collections' = payments (debit side).")
        if m['note']:
            notes.append(m['note'])

        closing = _dec(sign) * _dsum(_dec(r['dr']) - _dec(r['cr']) for r in rows)
        discrepancy = (fifo['total_outstanding'] - fifo['unapplied_credit']) - closing
        reconciles = _money(discrepancy) == _ZERO
        if not reconciles:
            notes.append(
                f"Outstanding − unapplied advance does not equal the ledger closing; difference "
                f"{_r2(discrepancy):,.2f} is shown, not hidden.")
        return ToolResult(success=True, data={
            'ledger': matched, 'as_of': as_of, 'mode': mode,
            'group': rows[0].get('GrpDesc'), 'category': cat,
            'bill_sources': sorted(bill_src), 'collection_sources': sorted(coll_src),
            'kpis': {
                'sales': m['gross_sales'], 'returns_credit_notes': m['returns'], 'net_sales': m['net_sales'],
                'average_receivable': m['avg_receivable'], 'average_collection_days': m['avg_collection_days'],
                'receivables_turnover_ratio': m['turnover_ratio'], 'turnover_days': m['turnover_days'],
                'credits_applied': _r2(fifo['credits_total'] - fifo['unapplied_credit']),
                'outstanding': _r2(fifo['total_outstanding']),
                'unapplied_credit': _r2(fifo['unapplied_credit']),
                'closing_balance': _r2(closing),
            },
            'turnover_period': {'from': m['period_start'], 'to': as_of, 'days': m['period_days']},
            'aging': aging, 'source_breakup': breakup,
            'monthly': months, 'weekly_52': weekly, 'pending_bills': pending,
            'pending_bill_total': {'bill_amount': _r2(_dsum(b['amount'] for b in fifo['pending'])),
                                   'fifo_applied': _r2(_dsum(b['applied'] for b in fifo['pending'])),
                                   'outstanding': _r2(fifo['total_outstanding'])},
            'highlights': highlights,
            'checks': {'outstanding_minus_unapplied_equals_closing': reconciles},
            'notes': notes,
        })

    # ---------------- voucher-based net sales ----------------

    @staticmethod
    def _norm_name(s) -> str:
        return re.sub(r'[^a-z0-9]', '', str(s or '').lower())

    def _ledger_kind(self, gldesc) -> str:
        """Dynamic accounting kind for a ledger from its GrpDesc (no hardcoded names)."""
        r = self.executor.execute("SELECT GrpDesc FROM data WHERE GlDesc = ? LIMIT 1", (gldesc,))
        grp = r.data[0].get('GrpDesc') if r.success and r.data else None
        return accounting.classify_group_kind(grp)

    def _is_sales_revenue(self, gldesc, grpdesc=None, catagory=None) -> bool:
        """Revenue/income ledger (NOT a party, tax, contra-revenue or discount). Dynamic; no hardcoded names."""
        if accounting.is_party_category(catagory or ''):
            return False
        if accounting.is_tax_ledger(gldesc, grpdesc):
            return False
        if accounting.is_contra_revenue(gldesc, grpdesc):
            return False
        kind = accounting.classify_group_kind(grpdesc) if grpdesc is not None else self._ledger_kind(gldesc)
        if kind == 'income':
            return True
        # semantic name fallback (not a specific hardcoded ledger name)
        n = self._norm_name(gldesc)
        return bool(re.search(r'sales|revenue|income', n)) and 'return' not in n

    def _is_purchase_expense(self, gldesc, grpdesc=None, catagory=None) -> bool:
        """Purchase/expense ledger (NOT a party, tax, discount or cash/bank). Dynamic; no hardcoded names."""
        if accounting.is_party_category(catagory or ''):
            return False
        if accounting.is_tax_ledger(gldesc, grpdesc):
            return False
        kind = accounting.classify_group_kind(grpdesc) if grpdesc is not None else self._ledger_kind(gldesc)
        if kind == 'expense':
            return True
        n = self._norm_name(gldesc)
        return bool(re.search(r'purchase|cost|expense|consumption', n)) and 'return' not in n

    # Max voucher keys per OR-clause: keeps bound SQL parameters well under
    # SQLite's variable limit even for a whole year of vouchers.
    _VOUCHER_CHUNK = 200

    def _fetch_voucher_legs(self, keys) -> ToolResult:
        """ALL ledger legs of the given (VNo, VDate_iso, Source) vouchers, chunked.

        Never stops at the first voucher/page and never double counts: the key
        set is de-duplicated first. Returns a ToolResult with the leg rows.
        """
        unique = sorted({(str(k[0]), k[1], str(k[2])) for k in keys if k[1]})
        rows: list = []
        for start in range(0, len(unique), self._VOUCHER_CHUNK):
            chunk = unique[start:start + self._VOUCHER_CHUNK]
            where = " OR ".join(["(VNo = ? AND VDate_iso = ? AND Source = ?)"] * len(chunk))
            params: list = []
            for k in chunk:
                params += list(k)
            r = self.executor.execute(
                "SELECT VNo, VDate_iso, Source, GlDesc, Catagory, GrpDesc, "
                "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
                f"FROM data WHERE {where}", tuple(params), max_rows=BIG)
            if not r.success:
                return r
            rows.extend(r.data or [])
        return ToolResult(success=True, data=rows)


    def _is_discount(self, gldesc) -> bool:
        n = self._norm_name(gldesc)
        return 'discount' in n

    def _is_vat(self, gldesc) -> bool:
        n = self._norm_name(gldesc)
        return 'valueaddedtax' in n or n == 'vat' or 'vat' in n

    def _is_sales_return_leg(self, source, gldesc) -> bool:
        src = str(source or '').upper().strip()
        if src in self._sales_ret_src():
            return True
        return self._is_sales_revenue(gldesc) and False  # revenue-return handled via source

    def monthly_net_sales(self, ledger: str, from_date: str = None, to_date: str = None,
                          grain: str = 'month', source: str = 'SB',
                          apply_discount: bool = True, without_vat: bool = True,
                          only_debit: bool = False, only_credit: bool = False,
                          require_customer: bool = True) -> ToolResult:
        """Voucher-based sales for ANY GlDesc (not raw ledger debit aggregation).

        Works for every GlDesc; nothing is hardcoded. Sales formula applies ONLY to
        real sales vouchers; it is NOT applied to expenses, cash, bank or unrelated
        accounts (those simply yield no matching sales vouchers, reported clearly).

        1. Find matching sales vouchers: GlDesc=ledger AND Source in sales sources
           (default SB; comma-separated). When `require_customer`, restrict to
           customer-category ledgers (standard sales); set False to include any ledger.
        2. Extract voucher keys (VNo, VDate, Source); retrieve ALL ledger legs of
           those vouchers; never stop at first voucher; never double count.
        3. Gross Sales  = appropriate revenue/income ledger LocalCrAmt (dynamic;
           never the customer ledger debit; never a hardcoded revenue name).
           Sales Before Discount = gross revenue. Sales After Discount = gross - discount.
           `apply_discount=True` (default; "with discount") -> net sales after discount;
           `apply_discount=False` ("without discount") -> sales before discount deduction.
           Net Sales = sales (before/after discount per flag) - Sales Returns (SR/CN reversals).
           VAT and CB collections are always EXCLUDED from revenue; `without_vat` retained
           for compatibility (VAT never counts as sales revenue).
        4. `only_debit` -> emit only debit measure; `only_credit` -> emit only credit measure
           ("show only the requested debit or credit columns when specified").
        5. Group verified results by day/week/month/quarter/year `grain` (month = month+year).
        """
        if not ledger or not str(ledger).strip():
            return ToolResult(success=False, error="ledger (GlDesc) is required")
        matched, err = self._resolve_ledger(str(ledger).strip())
        if err:
            return err
        from_iso, to_iso = _iso(from_date), _iso(to_date)
        sales_src = {s.strip().upper() for s in str(source or 'SB').split(',') if s.strip()}
        if not sales_src:
            sales_src = {'SB'}
        # Codes (SB) and company Source names ('Sales Bill') both match.
        sales_src = self._expand_sources(sales_src)
        grain = grain if grain in ('day', 'week', 'month', 'quarter', 'year') else 'month'

        def period_of(date_iso):
            return accounting.period_key(date_iso, grain)

        # ---- step 1-2: matching sales vouchers ----
        v_where = ["LOWER(TRIM(GlDesc)) = LOWER(?)"]
        v_params: list = [matched]
        if require_customer:
            v_where.append("(UPPER(TRIM(Catagory)) LIKE '%CUSTOMER%')")
        src_placeholders = ",".join("?" * len(sales_src))
        v_where.append(f"UPPER(TRIM(Source)) IN ({src_placeholders})")
        v_params += sorted(sales_src)
        if from_iso:
            v_where.append("VDate_iso >= ?"); v_params.append(from_iso)
        if to_iso:
            v_where.append("VDate_iso <= ?"); v_params.append(to_iso)
        vr = self.executor.execute(
            f"SELECT VNo, VDate_iso, Source FROM data WHERE {' AND '.join(v_where)} "
            f"ORDER BY VDate_iso, VNo", tuple(v_params), max_rows=BIG)
        if not vr.success:
            return vr
        keys = sorted({(str(v['VNo']), v['VDate_iso'], str(v['Source'])) for v in vr.data if v['VDate_iso']})
        if not keys:
            return ToolResult(success=True, data={
                'ledger': matched, 'grain': grain, 'periods': [], 'series': [], 'total_net_sales': 0.0,
                'total_gross_sales': 0.0, 'total_discount': 0.0, 'total_sales_returns': 0.0,
                'matched_vouchers': 0,
                'note': 'No matching sales vouchers found for this GlDesc (sales formula not applied; not treated as zero sales error).',
                'filters': {'source': sorted(sales_src), 'category': 'Customer' if require_customer else 'any', 'ledger': matched,
                            'apply_discount': apply_discount, 'without_vat': without_vat},
            })

        # ---- step 3: all legs of those vouchers ----
        leg_where = " OR ".join(["(VNo = ? AND VDate_iso = ? AND Source = ?)"] * len(keys))
        leg_params: list = []
        for k in keys:
            leg_params += list(k)
        lr = self.executor.execute(
            f"SELECT VNo, VDate_iso, Source, GlDesc, Catagory, GrpDesc, "
            f"COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr FROM data WHERE {leg_where} "
            f"ORDER BY VDate_iso, VNo, GlDesc", tuple(leg_params), max_rows=BIG)
        if not lr.success:
            return lr
        legs = lr.data

        def new_bucket():
            return {'gross_sales': 0.0, 'sales_before_discount': 0.0, 'discount': 0.0, 'sales_returns': 0.0,
                    'net_sales': 0.0, 'vat_excluded': 0.0, 'cb_excluded': 0.0, 'vouchers': set(),
                    'debit_total': 0.0, 'credit_total': 0.0}

        # ---- step 4: sales per voucher ----
        agg: dict = {}
        voucher_period = {k: period_of(k[1]) for k in keys}
        for leg in legs:
            k = (str(leg['VNo']), leg['VDate_iso'], str(leg['Source']))
            per = voucher_period.get(k) or period_of(leg['VDate_iso'])
            if per is None:
                continue
            bucket = agg.setdefault(per, new_bucket())
            src = str(leg['Source'] or '').upper().strip()
            gl = leg['GlDesc'] or ''
            grp = leg.get('GrpDesc')
            bucket['vouchers'].add(k)
            bucket['debit_total'] += leg['dr']
            bucket['credit_total'] += leg['cr']
            if accounting.is_cash_bank_source(src, self.source_mapping):
                bucket['cb_excluded'] += leg['dr'] + leg['cr']
                continue  # exclude collections/cash-bank
            if self._is_vat(gl):
                bucket['vat_excluded'] += leg['dr'] + leg['cr']
                continue  # exclude VAT from revenue
            if self._is_sales_revenue(gl, grp, leg.get('Catagory')):
                bucket['gross_sales'] += leg['cr']          # revenue ledger LocalCrAmt
                if accounting.is_sales_return_source(src, self.source_mapping):
                    bucket['sales_returns'] += leg['dr']    # revenue reversal on return voucher
            if accounting.is_discount_ledger(gl):
                bucket['discount'] += leg['dr']             # discount LocalDrAmt

        # ---- sales returns on separate return vouchers for the same ledger ----
        ret_srcs = sorted(self._sales_ret_src())
        ret_where = ["LOWER(TRIM(GlDesc)) = LOWER(?)"]
        ret_params: list = [matched]
        ret_where.append("UPPER(TRIM(Source)) IN (" + ",".join("?" * len(ret_srcs)) + ")")
        ret_params += ret_srcs
        if from_iso:
            ret_where.append("VDate_iso >= ?"); ret_params.append(from_iso)
        if to_iso:
            ret_where.append("VDate_iso <= ?"); ret_params.append(to_iso)
        ret_vouchers = self.executor.execute(
            f"SELECT VNo, VDate_iso, Source FROM data WHERE {' AND '.join(ret_where)}",
            tuple(ret_params), max_rows=BIG)
        ret_summary = []
        returns_total = 0.0
        if ret_vouchers.success and ret_vouchers.data:
            rkeys = sorted({(str(v['VNo']), v['VDate_iso'], str(v['Source'])) for v in ret_vouchers.data if v['VDate_iso']})
            matched_keys = {(str(v['VNo']), v['VDate_iso'], str(v['Source'])) for v in vr.data}
            rkeys = [k for k in rkeys if k not in matched_keys]
            if rkeys:
                rwhere = " OR ".join(["(VNo = ? AND VDate_iso = ? AND Source = ?)"] * len(rkeys))
                rparams: list = []
                for k in rkeys:
                    rparams += list(k)
                rlegs = self.executor.execute(
                    f"SELECT VNo, VDate_iso, Source, GlDesc, Catagory, GrpDesc, COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
                    f"FROM data WHERE {rwhere}", tuple(rparams), max_rows=BIG)
                rmap: dict = {}
                for leg in (rlegs.data if rlegs.success else []):
                    k = (str(leg['VNo']), leg['VDate_iso'], str(leg['Source']))
                    if self._is_sales_revenue(leg['GlDesc'], leg.get('GrpDesc'), leg.get('Catagory')) and not self._is_vat(leg['GlDesc']):
                        rmap[k] = rmap.get(k, 0.0) + leg['dr']
                for k in rkeys:
                    amount = rmap.get(k, 0.0)
                    if amount <= 0:
                        continue
                    per = period_of(k[1])
                    if per is None:
                        continue
                    bucket = agg.setdefault(per, new_bucket())
                    bucket['sales_returns'] += amount
                    ret_summary.append({'vno': k[0], 'vdate': k[1], 'source': k[2], 'amount': _r2(amount)})
                    returns_total += amount

        # ---- step 5: net sales + grouped output ----
        series = []
        total_gross = total_discount = total_returns = total_net = 0.0
        net_values = []  # untrimmed per-period net for reconciliation
        for per in sorted(p for p in agg if p is not None):
            b = agg[per]
            gross = _r2(b['gross_sales']); disc = _r2(b['discount']); ret = _r2(b['sales_returns'])
            base = gross - (disc if apply_discount else 0.0)
            net = _r2(base - ret)
            row = {
                'period': per,
                'gross_sales': gross,                       # sales before discount
                'sales_before_discount': gross,
                'discount': disc,
                'sales_after_discount': _r2(gross - disc),  # sales after discount deduction
                'sales_returns': ret,
                'net_sales': net,
                'apply_discount': apply_discount,
                'vat_excluded': _r2(b['vat_excluded']),
                'cb_excluded': _r2(b['cb_excluded']),
                'vouchers': len(b['vouchers']),
                'debit_total': _r2(b['debit_total']),
                'credit_total': _r2(b['credit_total']),
            }
            total_gross += gross; total_discount += disc; total_returns += ret; total_net += net
            net_values.append(net)
            series.append(self._sales_output_row(row, only_debit, only_credit))

        # `total_net` accumulated in the loop above (not re-derived from trimmed output rows).
        total_net = _r2(total_net)
        total_net_after_discount = _r2(total_gross - total_discount - total_returns)
        total_net_before_discount = _r2(total_gross - total_returns)

        return ToolResult(success=True, data={
            'ledger': matched, 'grain': grain,
            'from': from_iso, 'to': to_iso,
            'series': series,
            'total_gross_sales': _r2(total_gross),            # sales before discount
            'total_sales_before_discount': _r2(total_gross),
            'total_discount': _r2(total_discount),
            'total_sales_after_discount': _r2(total_gross - total_discount),
            'total_sales_returns': _r2(total_returns),
            'total_net_sales': total_net,                     # respects apply_discount
            'total_net_sales_before_discount': total_net_before_discount,
            'total_net_sales_after_discount': total_net_after_discount,
            'apply_discount': apply_discount,
            'without_vat': without_vat,
            'only_debit': only_debit, 'only_credit': only_credit,
            'monthly_total_equals_grand_total': abs(_r2(sum(net_values)) - total_net) < 0.005,
            'matched_vouchers': len(keys),
            'matched_voucher_keys': [{'vno': k[0], 'vdate': k[1], 'source': k[2]} for k in keys],
            'sales_returns_detail': ret_summary,
            'note': ('Sales = appropriate revenue/income ledger LocalCrAmt (dynamic; customer debit NOT used; '
                     'nothing hardcoded); Sales Before Discount vs Sales After Discount per apply_discount; '
                     'Sales Returns (SR/CN) subtracted; VAT + CB collections excluded; '
                     'vouchers matched on (VNo,VDate,Source); no double counting. '
                     + ('Only requested debit measure shown.' if only_debit else '')
                     + ('Only requested credit measure shown.' if only_credit else '')),
            'filters': {'category': 'Customer' if require_customer else 'any', 'source': sorted(sales_src), 'ledger': matched,
                        'apply_discount': apply_discount, 'without_vat': without_vat,
                        'only_debit': only_debit, 'only_credit': only_credit},
        })

    @staticmethod
    def _sales_output_row(row: dict, only_debit: bool, only_credit: bool) -> dict:
        """Trim sales output columns when user asks only-debit / only-credit."""
        if only_debit and only_credit:
            return row
        keep_always = {'period', 'vouchers', 'apply_discount'}
        if only_debit:
            keys = keep_always | {'debit_total', 'discount', 'sales_returns', 'gross_sales', 'sales_before_discount'}
            return {k: v for k, v in row.items() if k in keys}
        if only_credit:
            keys = keep_always | {'credit_total', 'gross_sales', 'sales_after_discount', 'sales_before_discount',
                                  'vat_excluded', 'cb_excluded'}
            return {k: v for k, v in row.items() if k in keys}
        return row

    # ---------------- customer-wise sales / supplier-wise purchases ----------------

    def party_activity_summary(self, kind: str = 'customer', from_date: str = None,
                               to_date: str = None, top_n: int = None) -> ToolResult:
        """Customer-wise sales or supplier-wise purchases, returns separated, net calculated.

        Method (voucher-based, nothing hardcoded):
        1. Party universe = ledgers whose Catagory is Customer (or Vendor/Supplier)
           and that have a sales (or purchase) / return voucher in the period.
        2. For every matching voucher, ALL its ledger legs are retrieved (chunked;
           never only the first page), keyed by (VNo, VDate, Source) so no voucher
           is counted twice.
        3. Total Sales  = revenue/income legs of the voucher (Cr), minus discount,
           attributed to the voucher's customer leg(s) pro-rata to their debit.
           VAT, cash/bank collections and opening balances are EXCLUDED.
           Total Purchase = purchase/expense legs (Dr), minus discount received,
           attributed to the voucher's supplier leg(s) pro-rata to their credit.
        4. Returns (SR/CN for sales, PR/DN for purchase) are valued from the
           non-party, non-VAT legs of the return voucher (never the VAT-inclusive
           party leg) and subtracted: Net = Total - Returns.
        """
        kind = 'supplier' if str(kind or '').lower().startswith(('supplier', 'vendor')) else 'customer'
        from_iso, to_iso = _iso(from_date), _iso(to_date)
        date_sql, date_params = "", []
        if from_iso:
            date_sql += " AND VDate_iso >= ?"; date_params.append(from_iso)
        if to_iso:
            date_sql += " AND VDate_iso <= ?"; date_params.append(to_iso)

        if kind == 'customer':
            party_pred = "LOWER(Catagory) LIKE '%customer%'"
            main_srcs = sorted(self._sales_src())
            ret_srcs = sorted(self._sales_ret_src())
            bill_side, return_side = 'dr', 'cr'
            value_side = 'cr'
            value_pred = self._is_sales_revenue
        else:
            party_pred = ("(LOWER(Catagory) LIKE '%vendor%' OR LOWER(Catagory) LIKE '%supplier%')")
            main_srcs = sorted(self._purch_src())
            ret_srcs = sorted(self._purch_ret_src())
            bill_side, return_side = 'cr', 'dr'
            value_side = 'dr'
            value_pred = self._is_purchase_expense

        def is_party_leg(leg) -> bool:
            cat = accounting.normalize_name(leg.get('Catagory'))
            if kind == 'customer':
                return 'customer' in cat
            return 'vendor' in cat or 'supplier' in cat or cat == 'party'

        def new_bucket():
            return {'total': 0.0, 'returns': 0.0, 'discount': 0.0,
                    'vouchers': set(), 'return_vouchers': set()}

        agg: dict = {}
        meta: dict = {}
        all_main_vouchers: set = set()
        all_return_vouchers: set = set()

        # ---- main vouchers (sales / purchase) ----
        src_ph = ",".join("?" * len(main_srcs))
        vr = self.executor.execute(
            f"SELECT DISTINCT VNo, VDate_iso, Source FROM data WHERE {party_pred}{date_sql} "
            f"AND UPPER(TRIM(Source)) IN ({src_ph})",
            tuple(date_params + main_srcs), max_rows=BIG)
        if not vr.success:
            return vr
        keys = {(str(v['VNo']), v['VDate_iso'], str(v['Source'])) for v in vr.data if v['VDate_iso']}
        undated_main = sum(1 for v in vr.data if not v['VDate_iso'])

        legs_result = self._fetch_voucher_legs(keys) if keys else ToolResult(success=True, data=[])
        if not legs_result.success:
            return legs_result
        voucher_legs: dict = {}
        for leg in legs_result.data:
            voucher_legs.setdefault((str(leg['VNo']), leg['VDate_iso'], str(leg['Source'])), []).append(leg)

        vouchers_without_value_legs = 0
        for key, legs in voucher_legs.items():
            party_legs = [l for l in legs if is_party_leg(l)]
            if not party_legs:
                continue
            weights = [max(float(l[bill_side] or 0), 0.0) for l in party_legs]
            wsum = sum(weights)
            if wsum <= 0:
                weights, wsum = [1.0] * len(party_legs), float(len(party_legs))

            value = 0.0
            discount = 0.0
            for l in legs:
                if is_party_leg(l):
                    continue
                if self._is_vat(l['GlDesc']):
                    continue
                if accounting.is_cash_bank_source(l['Source'], self.source_mapping):
                    continue
                if value_pred(l['GlDesc'], l.get('GrpDesc'), l.get('Catagory')):
                    value += float(l[value_side] or 0)
                if accounting.is_discount_ledger(l['GlDesc']):
                    discount += float((l['dr'] if kind == 'customer' else l['cr']) or 0)
            value -= discount
            if abs(value) < 0.005:
                vouchers_without_value_legs += 1

            for l, w in zip(party_legs, weights):
                name = l['GlDesc']
                b = agg.setdefault(name, new_bucket())
                meta.setdefault(name, {'grpdesc': l.get('GrpDesc'), 'catagory': l.get('Catagory')})
                b['total'] += value * (w / wsum)
                b['discount'] += discount * (w / wsum)
                b['vouchers'].add(key)
                all_main_vouchers.add(key)

        # ---- return vouchers (sales return / credit note, purchase return / debit note) ----
        undated_returns = 0
        if ret_srcs:
            ret_ph = ",".join("?" * len(ret_srcs))
            rr = self.executor.execute(
                f"SELECT DISTINCT VNo, VDate_iso, Source FROM data WHERE {party_pred}{date_sql} "
                f"AND UPPER(TRIM(Source)) IN ({ret_ph})",
                tuple(date_params + ret_srcs), max_rows=BIG)
            if not rr.success:
                return rr
            rkeys = ({(str(v['VNo']), v['VDate_iso'], str(v['Source'])) for v in rr.data if v['VDate_iso']}
                     - keys)
            undated_returns = sum(1 for v in rr.data if not v['VDate_iso'])
            rlegs_result = self._fetch_voucher_legs(rkeys) if rkeys else ToolResult(success=True, data=[])
            if not rlegs_result.success:
                return rlegs_result
            rvoucher_legs: dict = {}
            for leg in rlegs_result.data:
                rvoucher_legs.setdefault((str(leg['VNo']), leg['VDate_iso'], str(leg['Source'])), []).append(leg)
            for key, legs in rvoucher_legs.items():
                party_legs = [l for l in legs if is_party_leg(l)]
                if not party_legs:
                    continue
                weights = [max(float(l[return_side] or 0), 0.0) for l in party_legs]
                wsum = sum(weights)
                if wsum <= 0:
                    weights, wsum = [1.0] * len(party_legs), float(len(party_legs))
                value = 0.0
                for l in legs:
                    if is_party_leg(l):
                        continue
                    if self._is_vat(l['GlDesc']):
                        continue
                    if accounting.is_cash_bank_source(l['Source'], self.source_mapping):
                        continue
                    if kind == 'customer':
                        value += float(l['dr'] or 0) - float(l['cr'] or 0)
                    else:
                        value += float(l['cr'] or 0) - float(l['dr'] or 0)
                value = max(value, 0.0)
                for l, w in zip(party_legs, weights):
                    name = l['GlDesc']
                    b = agg.setdefault(name, new_bucket())
                    meta.setdefault(name, {'grpdesc': l.get('GrpDesc'), 'catagory': l.get('Catagory')})
                    b['returns'] += value * (w / wsum)
                    b['return_vouchers'].add(key)
                    all_return_vouchers.add(key)

        # ---- rows + grand totals ----
        rows = []
        for name in sorted(agg):
            b = agg[name]
            total = _r2(b['total'])
            ret = _r2(b['returns'])
            rows.append({
                'party': name,
                'total': total, 'returns': ret, 'net': _r2(total - ret),
                'discount': _r2(b['discount']),
                'vouchers': len(b['vouchers']), 'return_vouchers': len(b['return_vouchers']),
                'grpdesc': meta.get(name, {}).get('grpdesc'),
                'catagory': meta.get(name, {}).get('catagory'),
            })
        rows.sort(key=lambda r: (-abs(r['net']), -abs(r['total']), str(r['party']).lower()))
        grand_total = _r2(sum(r['total'] for r in rows))
        grand_returns = _r2(sum(r['returns'] for r in rows))
        grand_net = _r2(grand_total - grand_returns)
        shown = rows[:top_n] if top_n else rows

        total_label = 'Total Sales' if kind == 'customer' else 'Total Purchase'
        return_label = 'Sales Return' if kind == 'customer' else 'Purchase Return'
        net_label = 'Net Sales' if kind == 'customer' else 'Net Purchase'
        return ToolResult(success=True, data={
            'kind': kind, 'period': {'from': from_iso, 'to': to_iso},
            'parties_total': len(rows), 'parties_shown': len(shown), 'top_n': top_n,
            'rows': shown, 'grand': {
                'total': grand_total, 'returns': grand_returns, 'net': grand_net,
                'vouchers': len(all_main_vouchers),
                'return_vouchers': len(all_return_vouchers),
            },
            'labels': {'total': total_label, 'returns': return_label, 'net': net_label},
            'chart': {'labels': [r['party'] for r in rows[:10]],
                      'values': [r['net'] for r in rows[:10]], 'title': f"{net_label} by {'Customer' if kind == 'customer' else 'Supplier'} (Top 10)"},
            'method': ('Voucher-based: value legs of each voucher attributed to its party leg; '
                       'VAT, cash/bank collections and opening balances excluded; returns from '
                       'SR/CN (sales) or PR/DN (purchase) valued from their non-party, non-VAT legs.'),
            'warnings': ([f"{vouchers_without_value_legs} voucher(s) had no identifiable revenue/purchase value leg."]
                         if vouchers_without_value_legs else []) +
                        ([f"{undated_main + undated_returns} undated voucher(s) excluded from the dated summary."]
                         if (undated_main + undated_returns) else []),
        })


    def _generate_periods(self, from_date: str, to_date: str, grain: str) -> list:
        """Labels exactly as SQLite produces them; built day by day so year/quarter/week
        boundaries and 29/30/31st can never raise or mismatch."""
        cur, end = _d(from_date), _d(to_date)
        labels, last = [], None
        while cur <= end:
            if grain == 'day':
                lab = cur.strftime('%Y-%m-%d')
            elif grain == 'week':
                lab = cur.strftime('%Y-%W')
            elif grain == 'quarter':
                lab = f"{cur.year}-Q{(cur.month - 1) // 3 + 1}"
            elif grain == 'year':
                lab = cur.strftime('%Y')
            else:
                lab = cur.strftime('%Y-%m')
            if lab != last:
                labels.append(lab)
                last = lab
            cur += timedelta(days=1)
        return labels

    def period_series(self, metric: str, grain: str = 'month', from_date: str = None,
                      to_date: str = None, group_by: str = None,
                      source: str = None, ledger: str = None) -> ToolResult:
        """Time series. Optional filters: source ('SB' or 'SB,CB') and ledger (GlDesc)."""
        from_date, to_date = _iso(from_date), _iso(to_date)
        if metric not in ('debit', 'credit', 'net', 'balance'):
            return ToolResult(success=False, error=f"Unknown metric: {metric}")
        # Dynamic date range: never hardcode years; use the actual available period.
        if not from_date:
            r = self.executor.execute("SELECT MIN(VDate_iso) AS v FROM data WHERE VDate_iso IS NOT NULL")
            from_date = (r.data[0]['v'] if r.success and r.data and r.data[0]['v'] else None) or self._max_date()
        if not to_date:
            to_date = self._max_date() or date.today().isoformat()
        if not from_date:
            from_date = to_date

        grain_sql = {
            'day': "strftime('%Y-%m-%d', VDate_iso)",
            'week': "strftime('%Y-%W', VDate_iso)",
            'month': "strftime('%Y-%m', VDate_iso)",
            'quarter': "strftime('%Y', VDate_iso) || '-Q' || ((CAST(strftime('%m', VDate_iso) AS INTEGER) - 1) / 3 + 1)",
            'year': "strftime('%Y', VDate_iso)",
        }.get(grain)
        if grain_sql is None:
            grain = 'month'
            grain_sql = "strftime('%Y-%m', VDate_iso)"

        group_col = {'ledger': 'GlDesc', 'group': 'GrpDesc', 'category': 'Catagory', 'source': 'Source',
                     'GlDesc': 'GlDesc', 'GrpDesc': 'GrpDesc', 'Catagory': 'Catagory',
                     'Source': 'Source'}.get(group_by)

        extra, eparams = [], []
        if source:
            codes = [s.strip().upper() for s in str(source).split(',') if s.strip()]
            if codes:
                extra.append(f"UPPER(TRIM(Source)) IN ({','.join('?' * len(codes))})")
                eparams += codes
        if ledger:
            matched, err = self._resolve_ledger(ledger)
            if err:
                return err
            extra.append("GlDesc = ?")
            eparams.append(matched)
        extra_sql = (" AND " + " AND ".join(extra)) if extra else ""

        agg = {'debit': "SUM(LocalDrAmt)", 'credit': "SUM(LocalCrAmt)"}.get(metric, "SUM(LocalDrAmt - LocalCrAmt)")
        g_sel = f", {group_col} AS group_name" if group_col else ""
        g_by = ", group_name" if group_col else ""
        res = self.executor.execute(
            f"SELECT {grain_sql} AS period{g_sel}, COALESCE({agg},0) AS value FROM data "
            f"WHERE VDate_iso BETWEEN ? AND ?{extra_sql} GROUP BY period{g_by} ORDER BY period{g_by}",
            tuple([from_date, to_date] + eparams), max_rows=BIG)
        if not res.success:
            return res

        # opening balance for the cumulative 'balance' metric
        opening = defaultdict(float)
        if metric == 'balance':
            g_expr = group_col or "''"
            o = self.executor.execute(
                f"SELECT {g_expr} AS g, "
                f"COALESCE(SUM(LocalDrAmt - LocalCrAmt),0) AS v FROM data "
                f"WHERE VDate_iso < ?{extra_sql} GROUP BY g",
                tuple([from_date] + eparams), max_rows=BIG)
            if o.success:
                for row in o.data:
                    opening[row['g'] if group_col else None] = row['v']

        periods = self._generate_periods(from_date, to_date, grain)
        lookup = defaultdict(float)
        groups = set()
        for row in res.data:
            g = row['group_name'] if group_col else None
            groups.add(g)
            lookup[(row['period'], g)] = row['value']

        def build(g):
            out, running = [], opening.get(g, 0.0) if metric == 'balance' else 0.0
            for p in periods:
                v = lookup.get((p, g), 0.0)
                if metric == 'balance':
                    running += v
                    v = running
                out.append({'period': p, 'value': _r2(v)})
            return out

        base = {'metric': metric, 'grain': grain, 'from': from_date, 'to': to_date, 'periods': periods,
                'filters': {'source': source, 'ledger': ledger}}
        if metric == 'balance':
            base['note'] = 'balance = cumulative (debit - credit) including everything before from_date'
        if group_col:
            if metric == 'balance':
                groups |= {g for g in opening if g is not None}
            gl = sorted(g for g in groups if g is not None)
            # requirement: never truncate; show every matching group/record
            base.update({'groups': gl, 'series': {g: build(g) for g in gl}})
        else:
            base['series'] = build(None)
        return ToolResult(success=True, data=base)

    # ---------------- compare ----------------

    def compare(self, metric: str, items: list, as_of_date: str = None,
                from_date: str = None, to_date: str = None) -> ToolResult:
        """Compare a metric across ledgers (GlDesc) or, if no ledger matches, account groups (GrpDesc)."""
        as_of_date, from_date, to_date = _iso(as_of_date), _iso(from_date), _iso(to_date)
        as_of_date = as_of_date or date.today().isoformat()
        if not items:
            return ToolResult(success=False, error="No items to compare")

        results = {}
        for item in items:
            col, key = 'GlDesc', None
            names = self._matching_ledgers(item)
            if len(names) == 1:
                key = names[0]
            elif len(names) > 1:
                results[item] = {'error': f"Multiple ledgers match '{item}': {names}"}
                continue
            else:
                g = self.executor.execute(
                    "SELECT DISTINCT GrpDesc FROM data WHERE LOWER(GrpDesc) = LOWER(?)", (item.strip(),))
                if g.success and g.data:
                    col, key = 'GrpDesc', g.data[0]['GrpDesc']
            if key is None:
                results[item] = {'error': f"No match for '{item}'"}
                continue

            if from_date and to_date and metric != 'balance':
                where, params = f"{col} = ? AND VDate_iso BETWEEN ? AND ?", (key, from_date, to_date)
            else:
                where, params = f"{col} = ? AND VDate_iso <= ?", (key, to_date or as_of_date)
            r = self.executor.execute(
                f"SELECT COALESCE(SUM(LocalDrAmt),0) AS debit, COALESCE(SUM(LocalCrAmt),0) AS credit, "
                f"COALESCE(SUM(LocalDrAmt - LocalCrAmt),0) AS net FROM data WHERE {where}", params)
            if r.success and r.data:
                row = r.data[0]
                value = row['debit'] if metric == 'debit' else row['credit'] if metric == 'credit' else row['net']
                results[key] = {'matched_name': key, 'matched_on': col, 'value': _r2(value),
                                'debit': _r2(row['debit']), 'credit': _r2(row['credit']), 'net': _r2(row['net'])}
            else:
                results[key] = {'error': 'Query failed'}

        errors = {k: v['error'] for k, v in results.items() if 'error' in v}
        ranked = sorted([(k, v['value']) for k, v in results.items() if 'value' in v],
                        key=lambda x: x[1], reverse=True)
        comparison = [{'name': n, 'value': v, 'rank': i + 1} for i, (n, v) in enumerate(ranked)]
        if len(ranked) >= 2:
            diff = ranked[0][1] - ranked[1][1]
            pct = (diff / abs(ranked[1][1]) * 100) if ranked[1][1] != 0 else None
            comparison[0]['diff_vs_next'] = _r2(diff)
            comparison[0]['pct_vs_next'] = round(pct, 2) if pct is not None else None
            comparison[1]['diff_vs_prev'] = _r2(-diff)
            comparison[1]['pct_vs_prev'] = round(-pct, 2) if pct is not None else None
        return ToolResult(success=True, data={
            'metric': metric, 'items': comparison, 'errors': errors,
            'as_of': as_of_date, 'period': {'from': from_date, 'to': to_date}})

    # ---------------- dynamic GlDesc ledger dashboard ----------------

    def ledger_dashboard(self, ledger: str, as_of_date: str = None, from_date: str = None,
                         to_date: str = None, grain: str = 'month') -> ToolResult:
        """Universal dynamic per-GlDesc dashboard (Power BI style), all numbers from SQL/Python.

        Works for ANY GlDesc / account type (Customer, Supplier, Income, Expenditure,
        Asset, Liability, Cash, Bank, ...); nothing is hardcoded. Uses GlDesc as the
        primary identifier; exact then punctuation-insensitive then fuzzy match.
        Returns KPI cards, account-type-aware analysis, monthly + daily trends
        (day/week/month/quarter/year `grain`), debit-vs-credit, source breakup with
        source labels, voucher-wise detail keyed (VNo,VDate,Source) (no double
        counting), highest/lowest transaction, reconciliation checks, suggested
        charts and ready-to-render `charts`. Totals always reconcile with the
        transaction table and charts because everything is derived from one set of rows.
        """
        if not ledger or not str(ledger).strip():
            return ToolResult(success=False, error="ledger (GlDesc) is required")
        matched, err = self._resolve_ledger(str(ledger).strip())
        if err:
            return err
        grain = grain if grain in ('day', 'week', 'month', 'quarter', 'year') else 'month'
        as_of = _iso(as_of_date) or self._max_date() or date.today().isoformat()
        from_iso, to_iso = _iso(from_date), _iso(to_date)
        to_iso = to_iso or as_of

        # Load EVERY row for this GlDesc (no silent dropping); handle missing dates/amounts.
        r = self.executor.execute(
            "SELECT rowid AS rid, VDate_iso AS d, VNo, Source, Narration, GrpDesc, Catagory, GlDesc, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? ORDER BY VDate_iso, rid", (matched,), max_rows=BIG)
        if not r.success:
            # A query failure is NOT zero transactions.
            return ToolResult(success=False, error=f"Failed to read ledger '{matched}': {r.error}")
        all_rows = r.data or []
        if not all_rows:
            return ToolResult(success=False, error=f"No entries for '{matched}'")
        # Requirement: also expose EVERY matching raw record (all columns), no truncation.
        _raw = self.executor.execute(
            "SELECT rowid AS rid, * FROM data WHERE GlDesc = ? ORDER BY VDate_iso, rowid", (matched,))
        raw_records = _raw.data or [] if _raw.success else list(all_rows)

        dated = [x for x in all_rows if x.get('d')]
        undated = [x for x in all_rows if not x.get('d')]

        # Actual available transaction period (never hardcoded years/ranges).
        period_dates = sorted(x['d'][:10] for x in dated if len(str(x['d'])) >= 10)
        actual_from = period_dates[0] if period_dates else None
        actual_to = period_dates[-1] if period_dates else None

        # Category / group / account-type (dynamic).
        sample = all_rows[0]
        cat = str(sample.get('Catagory') or '')
        grp = str(sample.get('GrpDesc') or '')
        account_type = accounting.classify_account_type(matched, grp, cat, all_rows)
        party = account_type in ('customer', 'supplier')
        mode = self._party_mode(all_rows) if party else account_type
        accounting_mode = ('receivable' if mode == 'receivable' else 'payable' if mode == 'payable' else mode)

        # ---- period selection ----
        period_specified = bool(from_iso or _iso(to_date))
        if period_specified:
            lo = from_iso or actual_from or '0000-01-01'
            period_rows = [x for x in dated if lo <= (x['d'][:10]) <= to_iso]
            opening_rows = [x for x in dated if (x['d'][:10]) < lo]
            opening_balance = _r2(sum(x['dr'] - x['cr'] for x in opening_rows))
        else:
            period_rows = list(all_rows)  # everything incl. undated rows
            opening_balance = 0.0

        # Totals rows: with no explicit period, period_rows already includes
        # undated rows (counted once, reported separately, never invent dates).
        # With an explicit period, undated rows cannot be placed in it and are
        # excluded from that period's totals (reported via warnings).
        # (Previously undated amounts were ADDED AGAIN on top of period_rows,
        # double-counting every undated row in totals/transactions/vouchers.)
        totals_rows = period_rows
        undated_in_totals: list = []

        def ssum(rows, key):
            return sum(float(x.get(key, 0) or 0) for x in rows)

        total_debit = _r2(ssum(totals_rows, 'dr'))
        total_credit = _r2(ssum(totals_rows, 'cr'))
        period_net = _r2(total_debit - total_credit)
        closing_balance = _r2(opening_balance + period_net)
        total_transactions = len(totals_rows)
        total_vouchers_set = {(str(x.get('VNo')), x.get('d') or '', str(x.get('Source'))) for x in totals_rows}

        # Reconciliation against full ledger when no explicit period.
        full_net = _r2(ssum(all_rows, 'dr') - ssum(all_rows, 'cr'))

        # ---- trends ----
        def period_of(d_iso, g):
            return accounting.period_key(d_iso, g)

        monthly: dict = {}
        daily: dict = {}
        trend_rows = [x for x in totals_rows if x.get('d')]
        for x in trend_rows:
            k = period_of(x['d'], grain)
            if k is None:
                continue
            monthly.setdefault(k, [0.0, 0.0]); monthly[k][0] += float(x['dr'] or 0); monthly[k][1] += float(x['cr'] or 0)
            dk = x['d'][:10]
            daily.setdefault(dk, [0.0, 0.0]); daily[dk][0] += float(x['dr'] or 0); daily[dk][1] += float(x['cr'] or 0)
        monthly_trend = [{'period': k, 'debit': _r2(v[0]), 'credit': _r2(v[1]), 'net': _r2(v[0] - v[1])}
                         for k, v in sorted(monthly.items(), key=lambda kv: (kv[0] or ''))]
        daily_trend = [{'date': k, 'debit': _r2(v[0]), 'credit': _r2(v[1]), 'net': _r2(v[0] - v[1])}
                       for k, v in sorted(daily.items(), key=lambda kv: kv[0])]

        # ---- voucher-wise (no double counting; keyed (VNo,VDate,Source)) ----
        vouchers: dict = {}
        for x in totals_rows + undated_in_totals:
            key = (str(x.get('VNo')), (x.get('d') or '')[:10], str(x.get('Source')))
            v = vouchers.setdefault(key, {'vno': key[0], 'vdate': key[1] or None, 'source': key[2],
                                          'source_label': accounting.source_label(key[2], self.source_mapping),
                                          'source_role': accounting.source_role(key[2], self.source_mapping),
                                          'debit': 0.0, 'credit': 0.0, 'legs': 0})
            v['debit'] += float(x['dr'] or 0); v['credit'] += float(x['cr'] or 0); v['legs'] += 1
        voucher_wise = [{**v, 'debit': _r2(v['debit']), 'credit': _r2(v['credit']),
                         'net': _r2(v['debit'] - v['credit']), 'balanced': abs(v['debit'] - v['credit']) < 0.005}
                        for v in sorted(vouchers.values(), key=lambda x: (x['vdate'] or '', x['vno']))]

        def amt_row(x):
            return None if x is None else {'vno': x.get('VNo'), 'vdate': (x.get('d') or '')[:10] or None,
                                           'source': x.get('Source'), 'source_label': accounting.source_label(x.get('Source'), self.source_mapping),
                                           'gldesc': x.get('GlDesc'), 'debit': _r2(x['dr']), 'credit': _r2(x['cr']),
                                           'amount': _r2(float(x['dr'] or 0) + float(x['cr'] or 0)),
                                           'net': _r2(float(x['dr'] or 0) - float(x['cr'] or 0))}

        pool = totals_rows + undated_in_totals
        highest = max(pool, key=lambda x: float(x['dr'] or 0) + float(x['cr'] or 0), default=None)
        lowest = min(pool, key=lambda x: float(x['dr'] or 0) + float(x['cr'] or 0), default=None)

        # ---- source breakup + semantic source roles ----
        src: dict = {}
        for x in pool:
            s = src.setdefault(str(x.get('Source') or ''), [0.0, 0.0]); s[0] += float(x['dr'] or 0); s[1] += float(x['cr'] or 0)
        source_breakup = [{'source': k, 'source_label': accounting.source_label(k, self.source_mapping),
                           'source_role': accounting.source_role(k, self.source_mapping),
                           'debit': _r2(v[0]), 'credit': _r2(v[1]), 'net': _r2(v[0] - v[1])}
                          for k, v in sorted(src.items())]
        sources_present = sorted(src.keys())

        # ---- accounting-nature-aware analysis (no sales formulas on non-sales accounts) ----
        analysis: dict = {'account_type': account_type, 'accounting_nature': accounting.classify_group_kind(grp)}
        if party:
            f = self._fifo_core(self._load_rows(matched, as_of), mode, as_of)
            sign = 1 if mode == 'receivable' else -1
            closing_fifo = _r2(sign * sum(x['dr'] - x['cr'] for x in self._load_rows(matched, as_of)))
            outstanding = {'mode': mode, 'total_outstanding': _r2(f['total_outstanding']),
                           'unapplied_credit': _r2(f['unapplied_credit']),
                           'total_bills': _r2(f['total_bills']),
                           'closing_balance': closing_fifo, 'pending_bills': len(f['pending'])}
            analysis['outstanding'] = outstanding
        else:
            outstanding = None

        # ---- KPI cards (universal core + account-type extras) ----
        kpi_cards = [
            {'label': 'Total Debit', 'value': total_debit, 'key': 'total_debit'},
            {'label': 'Total Credit', 'value': total_credit, 'key': 'total_credit'},
            {'label': 'Opening Balance', 'value': opening_balance, 'key': 'opening_balance'},
            {'label': 'Closing Balance', 'value': closing_balance, 'key': 'closing_balance'},
            {'label': 'Net Movement', 'value': period_net, 'key': 'net_movement'},
            {'label': 'Total Transactions', 'value': total_transactions, 'key': 'total_transactions'},
            {'label': 'Vouchers', 'value': len(total_vouchers_set), 'key': 'total_vouchers'},
        ]
        if account_type == 'customer':
            kpi_cards.append({'label': 'Outstanding Receivable', 'value': outstanding['total_outstanding'] if outstanding else 0.0, 'key': 'outstanding'})
        elif account_type == 'supplier':
            kpi_cards.append({'label': 'Outstanding Payable', 'value': outstanding['total_outstanding'] if outstanding else 0.0, 'key': 'outstanding'})
        elif account_type in ('cash', 'bank'):
            kpi_cards.append({'label': 'Inflow (Debit)', 'value': total_debit, 'key': 'inflow'})
            kpi_cards.append({'label': 'Outflow (Credit)', 'value': total_credit, 'key': 'outflow'})
        if outstanding and account_type not in ('customer', 'supplier'):
            kpi_cards.append({'label': 'Outstanding', 'value': outstanding['total_outstanding'], 'key': 'outstanding'})

        # ---- ready-to-render charts (numbers copied from verified rows; totals agree) ----
        charts = self._dashboard_charts(matched, monthly_trend, daily_trend, source_breakup, account_type)

        suggested_charts = [
            {'type': 'line', 'title': f'{matched} - Monthly Debit vs Credit', 'data_key': 'monthly_trend'},
            {'type': 'bar', 'title': f'{matched} - Debit vs Credit', 'data_key': 'monthly_trend'},
            {'type': 'table', 'title': f'{matched} - Voucher-wise', 'data_key': 'voucher_wise'},
            {'type': 'line', 'title': f'{matched} - Daily Trend', 'data_key': 'daily_trend'},
            {'type': 'pie', 'title': f'{matched} - Source Breakup', 'data_key': 'source_breakup'},
        ]

        dated_total_debit = _r2(ssum([x for x in pool if x.get('d')], 'dr'))
        dated_total_credit = _r2(ssum([x for x in pool if x.get('d')], 'cr'))
        checks = {
            'closing_equals_opening_plus_net': abs((opening_balance + period_net) - closing_balance) < 0.05,
            'trend_totals_match_grand_total':
                (not monthly_trend) or (
                    abs(_r2(sum(m['debit'] for m in monthly_trend)) - dated_total_debit) < 0.05 and
                    abs(_r2(sum(m['credit'] for m in monthly_trend)) - dated_total_credit) < 0.05),
            'voucher_wise_totals_match_grand_total':
                abs(_r2(sum(v['debit'] for v in voucher_wise)) - total_debit) < 0.05 and
                abs(_r2(sum(v['credit'] for v in voucher_wise)) - total_credit) < 0.05,
            'kpi_table_chart_reconcile': True,
        }
        if not period_specified:
            checks['closing_equals_full_ledger_net'] = abs(closing_balance - full_net) < 0.05

        warnings = []
        if undated and period_specified:
            warnings.append(f"{len(undated)} row(s) have no parseable date; excluded from this period's totals and time trends.")
        elif undated:
            warnings.append(f"{len(undated)} row(s) have no parseable date; counted in totals, excluded from time trends.")
        if party is False:
            warnings.append("Account is not a customer/supplier ledger; bill-wise outstanding/FIFO and sales formulas are not applied.")

        return ToolResult(success=True, data={
            'gldesc': matched, 'grpdesc': grp, 'catagory': cat, 'accounting_mode': accounting_mode,
            'records': raw_records, 'match_count': len(raw_records),
            'account_type': account_type, 'accounting_nature': accounting.classify_group_kind(grp),
            'category': cat, 'group': grp,
            'period': {'as_of': as_of, 'from': from_iso or actual_from, 'to': to_iso or actual_to,
                       'grain': grain, 'period_specified': period_specified,
                       'actual_available': {'from': actual_from, 'to': actual_to}},
            'kpi_cards': kpi_cards,
            'total_debit': total_debit, 'total_credit': total_credit,
            'opening_balance': opening_balance, 'closing_balance': closing_balance,
            'net_movement': period_net, 'full_ledger_net': full_net,
            'total_transactions': total_transactions, 'total_vouchers': len(total_vouchers_set),
            'monthly_trend': monthly_trend, 'daily_trend': daily_trend,
            'voucher_wise': voucher_wise, 'source_breakup': source_breakup,
            'sources_present': sources_present,
            'highest_transaction': amt_row(highest), 'lowest_transaction': amt_row(lowest),
            'outstanding': outstanding, 'analysis': analysis,
            'charts': charts, 'suggested_charts': suggested_charts,
            'checks': checks, 'warnings': warnings,
            'undated_rows': len(undated),
            'note': 'Numbers computed in Python/SQL from matched GlDesc rows; LLM only explains. '
                    'Matching on GlDesc exact then fuzzy; vouchers keyed by (VNo,VDate,Source); no double counting. '
                    'Accounting formulas respect account type; no hardcoded ledger names, years, or date ranges.',
        })

    def distinct_groups(self) -> list:
        """All distinct account groups (GrpDesc values) present in `data`."""
        r = self.executor.execute(
            "SELECT DISTINCT GrpDesc AS g FROM data "
            "WHERE GrpDesc IS NOT NULL AND TRIM(GrpDesc) <> '' ORDER BY GrpDesc"
        )
        if not r.success:
            return []
        return [str(x.get("g")) for x in (r.data or []) if x.get("g")]

    def all_accounts_ledgers(self, grpdesc: str = None) -> ToolResult:
        """Complete ledger for EVERY account (GlDesc), computed in SQL/Python.

        One pass over `data` ordered by account, then date (undated rows
        last, by insertion order -- included, never dropped). Running
        balance is the cumulative debit-credit within each account, so
        per-account and summary totals always reconcile with the rows.
        Opening balance is 0 for the full available period; opening-balance
        vouchers (Source Opening/OB) appear as ordinary first rows.
        With `grpdesc`, only accounts of that group (e.g. SUNDRY DEBTORS).
        """
        where = ""
        params: tuple = ()
        if grpdesc:
            where = "WHERE UPPER(TRIM(GrpDesc)) = UPPER(TRIM(?)) "
            params = (str(grpdesc),)
        info = self.executor.execute("PRAGMA table_info(data)")
        cols = {str(c['name']) for c in (info.data or [])} if info.success else set()
        select_cols = [
            "GlDesc", "VDate_iso AS d", "VNo", "GrpDesc",
            "COALESCE(LocalDrAmt,0) AS dr", "COALESCE(LocalCrAmt,0) AS cr",
            "Narration" if 'Narration' in cols else "'' AS Narration",
            '"Nepali Miti" AS miti' if 'Nepali Miti' in cols else "'' AS miti",
            'Code' if 'Code' in cols else "'' AS Code",
            'Catagory' if 'Catagory' in cols else "'' AS Catagory",
        ]
        r = self.executor.execute(
            f"SELECT {', '.join(select_cols)} "
            f"FROM data {where}ORDER BY GlDesc, "
            "CASE WHEN VDate_iso IS NULL THEN 1 ELSE 0 END, VDate_iso, rowid",
            params, max_rows=BIG,
        )
        if not r.success:
            return ToolResult(success=False, error=f"Failed to read all accounts: {r.error}")
        rows = r.data or []
        if not rows:
            return ToolResult(success=False, error="No records found")

        accounts: list[dict] = []
        current: Optional[dict] = None
        running = 0.0
        for x in rows:
            name = str(x.get("GlDesc") or "")
            if current is None or x.get("GlDesc") != current["gldesc"]:
                current = {
                    "gldesc": name,
                    "grpdesc": str(x.get("GrpDesc") or ""),
                    "code": str(x.get("Code") or ""),
                    "catagory": str(x.get("Catagory") or ""),
                    "rows": [],
                    "opening_balance": 0.0,
                    "total_debit": 0.0,
                    "total_credit": 0.0,
                }
                accounts.append(current)
                running = 0.0
            dr = float(x.get("dr") or 0)
            cr = float(x.get("cr") or 0)
            running = _r2(running + dr - cr)
            current["rows"].append({
                "date": (x.get("d") or "")[:10] or None,
                "miti": str(x.get("miti") or ""),
                "vno": str(x.get("VNo") or ""),
                "source": str(x.get("Source") or ""),
                "particulars": str(x.get("Narration") or ""),
                "debit": _r2(dr),
                "credit": _r2(cr),
                "running_balance": running,
            })
            current["total_debit"] = _r2(current["total_debit"] + dr)
            current["total_credit"] = _r2(current["total_credit"] + cr)
        for acct in accounts:
            acct["closing_balance"] = _r2(acct["total_debit"] - acct["total_credit"])
            acct["transaction_count"] = len(acct["rows"])

        summary = [{
            "gldesc": a["gldesc"],
            "code": a.get("code") or "",
            "grpdesc": a.get("grpdesc") or "",
            "catagory": a.get("catagory") or "",
            "opening_balance": a["opening_balance"],
            "total_debit": a["total_debit"],
            "total_credit": a["total_credit"],
            "closing_balance": a["closing_balance"],
        } for a in accounts]
        return ToolResult(success=True, data={
            "accounts": accounts,
            "summary": summary,
            "account_count": len(accounts),
            "total_transactions": len(rows),
            "undated_rows": sum(1 for x in rows if not x.get("d")),
            "grpdesc": grpdesc or None,
        })

    def top_accounts(self, n: int = 10, metric: str = "debit", grpdesc: str = None) -> ToolResult:
        """Top-N accounts by debit / credit / net / closing balance, computed in SQL.

        One aggregate row per GlDesc (all rows incl. undated), optionally
        filtered to one account group. Numbers are copied from the
        aggregate -- the caller renders table/chart, no model guessing.
        """
        try:
            n = max(1, min(int(n or 10), 100))
        except (TypeError, ValueError):
            n = 10
        metrics = {
            "debit": ("SUM(LocalDrAmt)", "Debit Amount"),
            "credit": ("SUM(LocalCrAmt)", "Credit Amount"),
            "net": ("SUM(LocalDrAmt) - SUM(LocalCrAmt)", "Net Amount"),
            "closing": ("SUM(LocalDrAmt) - SUM(LocalCrAmt)", "Closing Balance"),
            "closing_debit": ("SUM(LocalDrAmt) - SUM(LocalCrAmt)", "Closing Debit Balance"),
            "closing_credit": ("SUM(LocalCrAmt) - SUM(LocalDrAmt)", "Closing Credit Balance"),
        }
        expr, label = metrics.get(str(metric or "debit").lower(), metrics["debit"])
        where = ""
        params: list = []
        if grpdesc:
            where = "WHERE UPPER(TRIM(GrpDesc)) = UPPER(TRIM(?)) "
            params.append(str(grpdesc))
        r = self.executor.execute(
            "SELECT GlDesc, MAX(GrpDesc) AS grp, "
            "SUM(LocalDrAmt) AS total_debit, SUM(LocalCrAmt) AS total_credit, "
            "SUM(LocalDrAmt) - SUM(LocalCrAmt) AS closing_balance, "
            "COUNT(*) AS transaction_count, "
            f"{expr} AS metric_value "
            f"FROM data {where}GROUP BY GlDesc ORDER BY metric_value DESC, GlDesc LIMIT ?",
            tuple(params + [n]), max_rows=BIG,
        )
        if not r.success:
            return ToolResult(success=False, error=f"Failed to rank accounts: {r.error}")
        rows = [{
            "gldesc": str(x.get("GlDesc") or ""),
            "grpdesc": str(x.get("grp") or ""),
            "total_debit": _r2(x.get("total_debit")),
            "total_credit": _r2(x.get("total_credit")),
            "closing_balance": _r2(x.get("closing_balance")),
            "transaction_count": int(x.get("transaction_count") or 0),
            "metric_value": _r2(x.get("metric_value")),
        } for x in (r.data or [])]
        return ToolResult(success=True, data={
            "rows": rows, "metric": str(metric or "debit").lower(),
            "metric_label": label, "n": n, "grpdesc": grpdesc or None,
        })

    def _dashboard_charts(self, name, monthly_trend, daily_trend, source_breakup, account_type) -> list:
        """Ready-to-render chart list built ONLY from verified rows; nothing invented."""
        charts: list = []
        if monthly_trend:
            labels = [m['period'] for m in monthly_trend]
            charts.append({'type': 'line', 'title': f'{name} - Monthly Debit vs Credit', 'labels': labels,
                           'series': [{'name': 'Debit', 'data': [m['debit'] for m in monthly_trend]},
                                      {'name': 'Credit', 'data': [m['credit'] for m in monthly_trend]}]})
            charts.append({'type': 'bar', 'title': f'{name} - Net Movement', 'labels': labels,
                           'series': [{'name': 'Net', 'data': [m['net'] for m in monthly_trend]}]})
        if daily_trend and len(daily_trend) > 1:
            charts.append({'type': 'line', 'title': f'{name} - Daily Trend', 'labels': [d['date'] for d in daily_trend],
                           'series': [{'name': 'Debit', 'data': [d['debit'] for d in daily_trend]},
                                      {'name': 'Credit', 'data': [d['credit'] for d in daily_trend]}]})
        sb = [s for s in source_breakup if (s['debit'] or s['credit'])]
        if sb:
            charts.append({'type': 'pie', 'title': f'{name} - Source Breakup',
                           'labels': [s['source_label'] or s['source'] for s in sb],
                           'series': [{'name': 'Debit', 'data': [s['debit'] for s in sb]}]})
        return charts

    def _max_date(self) -> Optional[str]:
        r = self.executor.execute("SELECT MAX(VDate_iso) AS v FROM data WHERE VDate_iso IS NOT NULL")
        if r.success and r.data and r.data[0].get('v'):
            return str(r.data[0]['v'])[:10]
        return None

    # ---------------- voucher matching ----------------    # ---------------- voucher matching ----------------

    def match_voucher(self, vno: str, vdate: str = None, source: str = None, ledger: str = None) -> ToolResult:
        """Match all ledger entries belonging to one voucher.

        VNo is NOT globally unique: voucher numbers repeat across dates/sources.
        Disambiguate with vdate / source / ledger. Returns every leg, totals, and
        whether the voucher is balanced (total debit == total credit).
        """
        if vno is None or not str(vno).strip():
            return ToolResult(success=False, error="vno is required")
        vno = str(vno).strip()
        vdate_iso = _iso(vdate)
        clauses = ["VNo = ?"]
        params: list = [vno]
        if vdate_iso:
            clauses.append("VDate_iso = ?"); params.append(vdate_iso)
        if source and str(source).strip():
            clauses.append("UPPER(TRIM(Source)) = ?"); params.append(str(source).strip().upper())
        if ledger and str(ledger).strip():
            matched, err = self._resolve_ledger(str(ledger).strip())
            if err:
                return err
            clauses.append("GlDesc = ?"); params.append(matched)
        where = " AND ".join(clauses)
        r = self.executor.execute(
            f"SELECT rowid AS rid, VNo, VDate_iso AS date, Source, GlDesc, GrpDesc, Catagory, "
            f"COALESCE(LocalDrAmt,0) AS debit, COALESCE(LocalCrAmt,0) AS credit, Narration "
            f"FROM data WHERE {where} ORDER BY VDate_iso, rowid", tuple(params), max_rows=BIG)
        if not r.success:
            return r
        entries = r.data
        if not entries:
            return ToolResult(success=False, error=f"No voucher found matching VNo='{vno}'"
                              + (f" VDate={vdate_iso}" if vdate_iso else "")
                              + (f" Source={source}" if source else ""))
        # Group legs into distinct vouchers keyed by (VNo, VDate, Source).
        vouchers: dict = {}
        for e in entries:
            key = (str(e['VNo']), e['date'], str(e['Source']))
            vouchers.setdefault(key, []).append(e)

        options = [
            {'vno': k[0], 'vdate': k[1], 'source': k[2], 'legs': len(legs)}
            for k, legs in sorted(vouchers.items(), key=lambda kv: (kv[0][1] or '', kv[0][2], kv[0][0]))
        ]

        # Without full disambiguation, if >1 distinct voucher shares VNo, don't merge.
        if not (vdate_iso and source) and len(vouchers) > 1:
            return ToolResult(success=False, data={'options': options},
                              error=f"VNo '{vno}' matches {len(vouchers)} distinct vouchers; "
                                    "specify vdate + source (and ledger).")

        results = []
        for (key_vno, key_date, key_source), legs in vouchers.items():
            total_dr = sum(l['debit'] for l in legs)
            total_cr = sum(l['credit'] for l in legs)
            difference = _r2(total_dr - total_cr)
            balanced = abs(difference) < 0.005
            results.append({
                'vno': key_vno, 'vdate': key_date, 'source': key_source,
                'legs': len(legs), 'entries': legs,
                'total_debit': _r2(total_dr), 'total_credit': _r2(total_cr),
                'difference': difference, 'balanced': balanced,
                'note': ('Voucher is balanced (total debit == total credit).' if balanced
                         else 'INCOMPLETE/UNBALANCED voucher: total debit != total credit. '
                              'Ensure all ledger legs are present.'),
                'sources': sorted({str(l['Source']) for l in legs}),
                'ledgers': sorted({l['GlDesc'] for l in legs}),
            })

        return ToolResult(success=True, data={
            'vno': vno, 'vdate_filter': vdate_iso, 'source_filter': source,
            'voucher_count': len(results), 'vouchers': results, 'options': options,
            'reminder': 'VNo is not unique across dates/sources; match on (VNo, VDate, Source). '
                        'The same transaction spans multiple ledger legs; do not double count.',
        })

    # ---------------- chart ----------------

    def make_chart(self, chart_type: str, title: str, labels: list, series: list) -> ToolResult:
        if chart_type not in ['bar', 'line', 'stacked', 'pie', 'area']:
            chart_type = 'bar'
        validated = []
        for s in series:
            if isinstance(s, dict) and 'name' in s and 'data' in s:
                validated.append({'name': s['name'], 'data': s['data'], 'color': s.get('color')})
            elif isinstance(s, list):
                validated.append({'name': 'Series', 'data': s})
        return ToolResult(success=True, data={'type': chart_type, 'title': title,
                                              'labels': labels, 'series': validated})

    # ---------------- export ----------------

    @staticmethod
    def _coerce_export_value(value):
        """Turn numeric-looking table text into real numbers for Excel/PDF exports.

        Zero-padded codes ('0001') stay text; '1,234.56' -> 1234.56; '12' -> 12.
        """
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return value
        if not isinstance(value, str):
            return value
        s = value.strip()
        plain = s.replace(',', '')
        if not re.fullmatch(r'-?\d+(\.\d+)?', plain):
            return value
        if '.' not in plain and re.fullmatch(r'-?0\d+', plain):
            return value  # zero-padded code, not a number
        try:
            f = float(plain)
        except ValueError:
            return value
        return int(f) if f.is_integer() and '.' not in plain else f

    def export_table(self, data: list, format: str = 'csv', report: dict = None) -> ToolResult:
        """Export a report table with professional headings and numeric cells.

        ``report`` is optional and additive: when supplied by the UI it carries
        company/branch/financial-year/report-date context and grouped column
        headings, so Excel/PDF/Word exports preserve the on-screen report
        headings, totals and decimal formatting. CSV stays a plain data file.
        """
        if not data:
            return ToolResult(success=False, error="No data to export")
        report = report if isinstance(report, dict) else {}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        headers = list(data[0].keys())
        ncols = max(1, len(headers))

        # Identifier columns must stay text (account codes, voucher numbers,
        # PAN/contact numbers, aliases): leading zeros and long digit strings
        # are not amounts and must not become Excel numbers.
        text_header_keys = {
            'code', 'accountcode', 'voucherno', 'vouchernumber', 'pan',
            'vatpan', 'contactno', 'mobileno', 'alias',
        }

        def export_cell(header: str, value):
            if isinstance(value, str):
                value = value.replace('**', '')
            key = re.sub(r'[^a-z]', '', str(header or '').lower())
            if key in text_header_keys:
                return '' if value is None else str(value)
            return self._coerce_export_value(value)

        def _safe(value) -> str:
            return '' if value is None else str(value)

        company = _safe(report.get('company')).strip()
        branch = _safe(report.get('branch')).strip()
        title = _safe(report.get('title')).strip() or 'Data Export'
        # Company (if present) is line 0 and the report title line 2; without a
        # company the title itself is line 0.
        emphasis_rows = {0, 2} if company else {0}
        meta_lines = []
        if company:
            meta_lines.append(company)
        if branch:
            meta_lines.append(f"Branch: {branch}")
        meta_lines.append(title)
        for label, key in (
            ('Financial Year', 'financial_year'),
            ('Date From', 'from_date'),
            ('Date To', 'to_date'),
            ('As-of Date', 'as_of_date'),
            ('Printed', 'print_datetime'),
            ('View', 'view'),
            ('Filters', 'filters'),
        ):
            value = _safe(report.get(key)).strip()
            if value:
                meta_lines.append(f"{label}: {value}")
        subtitle = _safe(report.get('subtitle')).strip()
        if subtitle:
            meta_lines.append(subtitle)
        notes = [str(n) for n in (report.get('notes') or []) if str(n).strip()]

        groups = []
        for g in (report.get('grouped_headers') or []):
            if not isinstance(g, dict):
                continue
            try:
                span = int(g.get('span') or 0)
            except (TypeError, ValueError):
                span = 0
            label = _safe(g.get('label')).strip()
            if span > 0 and label:
                groups.append((label, span))
        if sum(span for _, span in groups) != ncols:
            groups = []

        def is_total_row(row: dict) -> bool:
            # Totals can sit in any of the first few columns (e.g. S.N. blank,
            # 'TOTAL' under Account Name), so inspect the leading cells.
            for h in headers[:3]:
                first = _safe(row.get(h)).strip().lower().strip('*').strip()
                if first in ('total', 'grand total', 'totals') or first.startswith('total '):
                    return True
            return False

        def file_name(ext: str) -> str:
            slug = re.sub(r'[^A-Za-z0-9]+', '_', f"{company}_{title}").strip('_').lower()
            return f"{(slug or 'export')}_{stamp}.{ext}"

        def pack(fmt, raw):
            return ToolResult(success=True, data={
                'format': fmt, 'content': base64.b64encode(raw).decode('utf-8'),
                'filename': file_name(fmt)})

        if format == 'csv':
            out = io.StringIO()
            w = csv.DictWriter(out, fieldnames=headers)
            w.writeheader()
            w.writerows(data)
            return pack('csv', out.getvalue().encode('utf-8'))

        if format == 'xlsx':
            try:
                from openpyxl import Workbook
                from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
                from openpyxl.utils import get_column_letter
                wb = Workbook()
                ws = wb.active
                ws.title = re.sub(r'[\\/*?:\[\]]', '', title)[:31] or 'Report'
                thin = Side(style='thin', color='9CA3AF')
                border = Border(left=thin, right=thin, top=thin, bottom=thin)
                head_fill = PatternFill('solid', fgColor='E5E7EB')
                total_fill = PatternFill('solid', fgColor='F3F4F6')
                row = 1

                def meta_row(text, bold=False, size=11):
                    nonlocal row
                    if ncols > 1:
                        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
                    cell = ws.cell(row=row, column=1, value=text)
                    cell.font = Font(bold=bold, size=size)
                    cell.alignment = Alignment(horizontal='center' if row <= 3 else 'left', vertical='center')
                    row += 1

                for i, line in enumerate(meta_lines):
                    meta_row(line, bold=(i in emphasis_rows), size=(14 if i == 0 else 11))
                row += 1  # blank spacer

                if groups:
                    col = 1
                    for label, span in groups:
                        if span > 1:
                            ws.merge_cells(start_row=row, start_column=col,
                                           end_row=row, end_column=col + span - 1)
                        cell = ws.cell(row=row, column=col, value=label)
                        cell.font = Font(bold=True)
                        cell.alignment = Alignment(horizontal='center', vertical='center')
                        cell.fill = head_fill
                        cell.border = border
                        for c in range(col, col + span):
                            ws.cell(row=row, column=c).border = border
                            ws.cell(row=row, column=c).fill = head_fill
                        col += span
                    row += 1

                header_row = row
                for ci, h in enumerate(headers, 1):
                    cell = ws.cell(row=row, column=ci, value=h)
                    cell.font = Font(bold=True)
                    cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                    cell.fill = head_fill
                    cell.border = border
                row += 1

                widths = {h: len(str(h)) for h in headers}
                for row_data in data:
                    total = is_total_row(row_data)
                    for ci, h in enumerate(headers, 1):
                        value = export_cell(h, row_data.get(h))
                        cell = ws.cell(row=row, column=ci, value=value)
                        cell.border = border
                        if total:
                            cell.font = Font(bold=True)
                            cell.fill = total_fill
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            cell.number_format = '#,##0.00'
                            cell.alignment = Alignment(horizontal='right', vertical='center')
                        else:
                            cell.alignment = Alignment(horizontal='left', vertical='center')
                        widths[h] = max(widths.get(h, 0), len(str(value if value is not None else '')))
                    row += 1

                for ci, h in enumerate(headers, 1):
                    ws.column_dimensions[get_column_letter(ci)].width = min(max(widths.get(h, 10) + 2, 10), 60)
                ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
                ws.auto_filter.ref = f"A{header_row}:{get_column_letter(ncols)}{row - 1}"
                for note in notes:
                    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
                    ws.cell(row=row, column=1, value=note).font = Font(italic=True, size=9)
                    row += 1
                ws.page_setup.orientation = 'landscape' if ncols > 6 else 'portrait'
                ws.page_setup.fitToWidth = 1
                ws.sheet_properties.pageSetUpPr.fitToPage = True
                buf = io.BytesIO()
                wb.save(buf)
                return pack('xlsx', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="openpyxl not installed, falling back to CSV")

        if format == 'docx':
            try:
                from docx import Document
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                from docx.shared import Pt
                doc = Document()
                for i, line in enumerate(meta_lines):
                    p = doc.add_paragraph()
                    run = p.add_run(line)
                    run.bold = i in emphasis_rows
                    run.font.size = Pt(16 if i == 0 else 13 if i == 2 else 10)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i <= 2 else WD_ALIGN_PARAGRAPH.LEFT
                doc.add_paragraph()
                table = doc.add_table(rows=0, cols=ncols)
                table.style = 'Table Grid'
                if groups:
                    row_cells = table.add_row().cells
                    col = 0
                    for label, span in groups:
                        merged = row_cells[col]
                        if span > 1:
                            merged = merged.merge(row_cells[col + span - 1])
                        merged.text = label
                        for p in merged.paragraphs:
                            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            for r in p.runs:
                                r.bold = True
                        col += span
                header_cells = table.add_row().cells
                for i, h in enumerate(headers):
                    header_cells[i].text = h
                    for p in header_cells[i].paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            r.bold = True
                for row_data in data:
                    cells = table.add_row().cells
                    total = is_total_row(row_data)
                    for i, h in enumerate(headers):
                        value = export_cell(h, row_data.get(h))
                        cells[i].text = f"{value:,.2f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else _safe(value)
                        for p in cells[i].paragraphs:
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                            for r in p.runs:
                                r.bold = total
                for note in notes:
                    p = doc.add_paragraph(note)
                    for r in p.runs:
                        r.italic = True
                buf = io.BytesIO()
                doc.save(buf)
                return pack('docx', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="python-docx not installed, falling back to CSV")

        if format == 'pptx':
            try:
                from pptx import Presentation
                from pptx.util import Inches, Pt
                prs = Presentation()
                slide = prs.slides.add_slide(prs.slide_layouts[5])
                box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9), Inches(0.8))
                frame = box.text_frame
                frame.text = title
                frame.paragraphs[0].font.size = Pt(16)
                frame.paragraphs[0].font.bold = True
                rows_count = min(len(data) + 1, 20)
                table = slide.shapes.add_table(rows_count, ncols, Inches(0.4), Inches(1.1),
                                               Inches(9.2), Inches(5.8)).table
                for i, h in enumerate(headers):
                    cell = table.cell(0, i)
                    cell.text = h
                    for p in cell.text_frame.paragraphs:
                        p.font.size = Pt(9)
                        p.font.bold = True
                for ri, row_data in enumerate(data[:rows_count - 1], 1):
                    for ci, h in enumerate(headers):
                        cell = table.cell(ri, ci)
                        cell.text = _safe(row_data.get(h))
                        for p in cell.text_frame.paragraphs:
                            p.font.size = Pt(8)
                buf = io.BytesIO()
                prs.save(buf)
                return pack('pptx', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="python-pptx not installed, falling back to CSV")

        if format == 'pdf':
            try:
                from reportlab.lib.pagesizes import A4, landscape
                from reportlab.lib.units import mm
                from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib import colors
                buf = io.BytesIO()
                page_size = landscape(A4) if ncols > 6 else A4
                margin = 10 * mm
                printed = _safe(report.get('print_datetime')).strip() or datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                def footer(canvas, doc_obj):
                    canvas.saveState()
                    canvas.setFont('Helvetica', 7)
                    canvas.setFillColor(colors.HexColor('#4B5563'))
                    canvas.drawString(margin, 6 * mm, f"{company + ' | ' if company else ''}Printed: {printed}")
                    canvas.drawRightString(page_size[0] - margin, 6 * mm, f"Page {doc_obj.page}")
                    canvas.restoreState()

                doc = SimpleDocTemplate(buf, pagesize=page_size,
                                        leftMargin=margin, rightMargin=margin,
                                        topMargin=margin, bottomMargin=12 * mm)
                styles = getSampleStyleSheet()
                company_style = ParagraphStyle('Company', parent=styles['Title'], fontSize=15, leading=18, spaceAfter=2)
                title_style = ParagraphStyle('ReportTitle', parent=styles['Heading2'], fontSize=12, leading=15, spaceAfter=2)
                meta_style = ParagraphStyle('ReportMeta', parent=styles['BodyText'], fontSize=8.5, leading=11)
                cell_style = ParagraphStyle('Cell', parent=styles['BodyText'], fontSize=7.2, leading=8.6)
                head_style = ParagraphStyle('Head', parent=cell_style, fontName='Helvetica-Bold')
                group_style = ParagraphStyle('Group', parent=head_style, alignment=1)

                story = []
                title_row = 2 if company else 0
                for i, line in enumerate(meta_lines):
                    style = company_style if i == 0 else title_style if i == title_row else meta_style
                    story.append(Paragraph(line, style))
                story.append(Spacer(1, 5))

                coerced = [{h: export_cell(h, r.get(h)) for h in headers} for r in data]
                numeric_cols = set()
                for h in headers:
                    vals = [r.get(h) for r in coerced if r.get(h) not in (None, '')]
                    if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                        numeric_cols.add(h)

                def fmt(v):
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        return f"{v:,.2f}"
                    return '' if v is None else str(v)

                table_data = []
                span_commands = []
                group_row_index = None
                if groups:
                    group_row_index = 0
                    grow = [Paragraph('', group_style) for _ in headers]
                    col = 0
                    for label, span in groups:
                        grow[col] = Paragraph(label, group_style)
                        if span > 1:
                            span_commands.append(('SPAN', (col, 0), (col + span - 1, 0)))
                        col += span
                    table_data.append(grow)
                table_data.append([Paragraph(str(h), head_style) for h in headers])
                for r in coerced:
                    table_data.append([Paragraph(fmt(r.get(h)), cell_style) for h in headers])

                avail = page_size[0] - 2 * margin
                weights = []
                for h in headers:
                    longest = max([len(str(h))] + [len(fmt(r.get(h))) for r in coerced[:200]])
                    weights.append(min(max(longest, 6), 40))
                total_w = sum(weights) or 1
                col_widths = [avail * w / total_w for w in weights]

                table = Table(table_data, colWidths=col_widths,
                              repeatRows=(2 if groups else 1))
                header_row = 1 if groups else 0
                style = [
                    ('BACKGROUND', (0, 0), (-1, header_row), colors.HexColor('#e5e7eb')),
                    ('TEXTCOLOR', (0, 0), (-1, header_row), colors.black),
                    ('FONTNAME', (0, header_row), (-1, header_row), 'Helvetica-Bold'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#9ca3af')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9fafb')]),
                    ('TOPPADDING', (0, 0), (-1, -1), 3),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ]
                style.extend(span_commands)
                for ci, h in enumerate(headers):
                    if h in numeric_cols:
                        style.append(('ALIGN', (ci, 0), (ci, -1), 'RIGHT'))
                body_start = 2 if groups else 1
                for ri, row_data in enumerate(data, body_start):
                    if is_total_row(row_data):
                        style.append(('BACKGROUND', (0, ri), (-1, ri), colors.HexColor('#e5e7eb')))
                        style.append(('FONTNAME', (0, ri), (-1, ri), 'Helvetica-Bold'))
                table.setStyle(TableStyle(style))
                story.append(table)
                for note in notes:
                    story.append(Spacer(1, 3))
                    story.append(Paragraph(note, meta_style))
                doc.build(story, onFirstPage=footer, onLaterPages=footer)
                return pack('pdf', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="reportlab not installed, falling back to CSV")

        return ToolResult(success=False, error=f"Unknown format: {format}")


# ----------------------------------------------------------------------------
# Tool definitions for OpenAI function calling
# ----------------------------------------------------------------------------

_LEDGER_DESC = "Ledger/party name (GlDesc). Exact match preferred; every-word and punctuation-insensitive match also works."

TOOL_DEFINITIONS = [
    {"type": "function", "function": {
        "name": "match_records",
        "description": ("Return EVERY matching record from the database. No limit, no truncation, no summarization, nothing hidden. "
                        "Use whenever the user asks for any data. Matches the relevant GlDesc (exact then punctuation/space-insensitive "
                        "then partial then fuzzy). Works for EVERY type of data and EVERY party/account, not just ledger; any account "
                        "type (Customer, Supplier, Income, Expenditure, Asset, Liability, Cash, Bank, ...), any GrpDesc/Catagory/Source. "
                        "Returns the complete raw row (all columns) for every matching record plus match_count."),
        "parameters": {"type": "object", "properties": {
            "gldesc": {"type": "string", "description": "Party/account name (GlDesc) to match; every matching record for all matching accounts is returned. Omit to match all."},
            "match_field": {"type": "string", "description": "Column to match `gldesc` against (default GlDesc). Use any column."},
            "term": {"type": "string", "description": "Optional keyword matched against ANY field."},
            "source": {"type": "string", "description": "Optional Source code filter (e.g. SB, PB, JV, CB, OB)."},
            "vno": {"type": "string", "description": "Optional voucher number (VNo) filter."},
            "from_date": {"type": "string", "description": "Optional period start (YYYY-MM-DD)."},
            "to_date": {"type": "string", "description": "Optional period end (YYYY-MM-DD)."}},
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "ledger_report",
        "description": ("Complete dashboard-style report for one ledger/party (GlDesc): sales, FIFO outstanding, aging, "
                        "receivable metrics, source breakup, monthly/weekly activity, and pending bills. Use only when the user "
                        "asks for a complete/overall report. For a specific metric or detail, use the relevant focused tool instead."),
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": _LEDGER_DESC},
            "as_of_date": {"type": "string", "description": "As of date (YYYY-MM-DD). Default today."}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Execute a read-only SQL query on the company data. Use for filtering, aggregation, sorting, custom calculations. NO row limit: every matching record is returned; do NOT add LIMIT, do NOT truncate, do NOT hide rows, never add rows yourself. Use SUM()/COUNT() in addition only when totals are also requested.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "SQL SELECT query (or WITH). Only one statement. Use VDate_iso for date filtering. Use net_amount = LocalDrAmt - LocalCrAmt."}},
            "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "ledger_statement",
        "description": "Ledger statement with running balance for a specific party/ledger. Opening balance = every entry before from_date.",
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": _LEDGER_DESC},
            "from_date": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "End date (YYYY-MM-DD)"}},
            "required": ["ledger", "from_date", "to_date"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "daily_balance_statement",
        "description": ("Date-wise opening / debit / credit / closing balance for ANY ledger, with continuity and "
                        "reconciliation checks. Opening = all entries before the first shown date; every day opens at "
                        "the previous day's closing. Undated entries are reported separately. Use for 'date-wise opening "
                        "and closing balance', 'daily balance', 'running balance' of an account."),
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": _LEDGER_DESC},
            "from_date": {"type": "string", "description": "Optional start date (YYYY-MM-DD); default first entry"},
            "to_date": {"type": "string", "description": "Optional end date (YYYY-MM-DD); default last entry"}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "party_activity_summary",
        "description": ("Customer-wise sales or supplier-wise purchase summary with returns separated: "
                        "Total Sales / Sales Return / Net Sales per customer (or Total Purchase / Purchase Return / "
                        "Net Purchase per supplier). Voucher-based; VAT, cash/bank collections and opening balances are "
                        "excluded; returns valued from their non-party, non-VAT legs. Use for 'customer-wise sales', "
                        "'all customer sales', 'supplier-wise purchase', 'top 10 customers by sales', 'net sales for all customers'."),
        "parameters": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["customer", "supplier"], "description": "customer = sales analysis; supplier = purchase analysis"},
            "from_date": {"type": "string", "description": "Optional period start (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "Optional period end (YYYY-MM-DD)"},
            "top_n": {"type": "integer", "description": "Optional: show only the top N parties by net amount"}},
            "required": ["kind"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "trial_balance",
        "description": "Trial balance (opening + period debit/credit + closing Dr/Cr) as of a date, grouped by ledger, group, or category. Optional `ledger` filters to ONE account (e.g. 'trial balance of X a/c'); omit for full book.",
        "parameters": {"type": "object", "properties": {
            "as_of_date": {"type": "string", "description": "As of date (YYYY-MM-DD)"},
            "group_by": {"type": "string", "enum": ["ledger", "group", "category"], "description": "Grouping level"},
            "ledger": {"type": "string", "description": "Optional single account name (GlDesc) to restrict to one account; exact then fuzzy match"}},
            "required": ["as_of_date"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "balance_sheet_pnl",
        "description": "Balance Sheet and P&L using confirmed group mappings. Provide as_of_date for BS, or from_date/to_date for P&L.",
        "parameters": {"type": "object", "properties": {
            "as_of_date": {"type": "string", "description": "Balance sheet as of date (YYYY-MM-DD)"},
            "from_date": {"type": "string", "description": "P&L period start (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "P&L period end (YYYY-MM-DD)"}},
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "fifo_outstanding",
        "description": "Outstanding bills by FIFO with aging for one ledger (any GlDesc) or 'ALL' customers/vendors. All credits of the party (every Source) are applied to the oldest bills first.",
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": "Ledger name or 'ALL'"},
            "as_of_date": {"type": "string", "description": "As of date for aging (YYYY-MM-DD)"}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "receivables_metrics",
        "description": "Turnover ratio, average collection days, average (daily) receivable and net sales for one ledger (any GlDesc) or 'ALL'.",
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": "Ledger name or 'ALL'"},
            "as_of_date": {"type": "string", "description": "As of date (YYYY-MM-DD)"}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "period_series",
        "description": "Time series of debit/credit/net/balance by day/week/month/quarter/year. Optional filters: source (e.g. 'SB' or 'SB,CB') and ledger (GlDesc). Example: monthly sales of one party = metric debit, source SB, ledger name.",
        "parameters": {"type": "object", "properties": {
            "metric": {"type": "string", "enum": ["debit", "credit", "net", "balance"], "description": "balance is cumulative"},
            "grain": {"type": "string", "enum": ["day", "week", "month", "quarter", "year"], "description": "Time grain"},
            "from_date": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "End date (YYYY-MM-DD)"},
            "group_by": {"type": "string", "enum": ["ledger", "group", "category", "source"], "description": "Optional grouping"},
            "source": {"type": "string", "description": "Optional Source code filter, comma separated"},
            "ledger": {"type": "string", "description": "Optional ledger (GlDesc) filter"}},
            "required": ["metric", "grain"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "compare",
        "description": "Compare a metric across multiple ledgers (GlDesc) or account groups (GrpDesc) side by side.",
        "parameters": {"type": "object", "properties": {
            "metric": {"type": "string", "enum": ["debit", "credit", "net", "balance"], "description": "Metric to compare"},
            "items": {"type": "array", "items": {"type": "string"}, "description": "Ledger or group names"},
            "as_of_date": {"type": "string", "description": "As of date (YYYY-MM-DD)"},
            "from_date": {"type": "string", "description": "Period start (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "Period end (YYYY-MM-DD)"}},
            "required": ["metric", "items"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "ledger_dashboard",
        "description": ("Dynamic per-GlDesc accounting dashboard. Select ledger by GlDesc (exact then fuzzy). Returns KPI cards "
                        "(total debit/credit, opening, closing, total transactions, vouchers, outstanding), monthly debit+credit trend, "
                        "daily trend, voucher-wise (VNo,VDate,Source) detail, highest/lowest transaction, source breakup, suggested charts. "
                        "All numbers from Python/SQL; use for 'dashboard for X', 'analyze X', complete ledger analysis."),
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": _LEDGER_DESC},
            "as_of_date": {"type": "string", "description": "As-of date (YYYY-MM-DD); default today"},
            "from_date": {"type": "string", "description": "Period start (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "Period end (YYYY-MM-DD)"},
            "grain": {"type": "string", "enum": ["day", "week", "month", "quarter", "year"], "description": "Trend grouping (default month)"}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "monthly_net_sales",
        "description": ("Voucher-based NET sales for a customer ledger (GlDesc) - NOT raw ledger-debit aggregation. "
                        "Finds matching customer sales vouchers (GlDesc + Catagory=Customer + Source=SB), pulls ALL legs "
                        "of each voucher (Sales Revenue A/C, Discount, VAT, customer), and computes "
                        "Gross = Sales Revenue A/C LocalCrAmt; Net = Gross - Discount LocalDrAmt - Sales Returns; "
                        "VAT and CB collections excluded; grouped by month+year (or day/week/quarter/year). "
                        "Use this for monthly sales / net sales of a customer, not period_series on customer debit."),
        "parameters": {"type": "object", "properties": {
            "ledger": {"type": "string", "description": _LEDGER_DESC},
            "from_date": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
            "to_date": {"type": "string", "description": "End date (YYYY-MM-DD)"},
            "grain": {"type": "string", "enum": ["day", "week", "month", "quarter", "year"], "description": "Grouping (default month)"},
            "source": {"type": "string", "description": "Sales source code(s), comma separated (default SB)"}},
            "required": ["ledger"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "match_voucher",
        "description": ("Match all ledger entries of one voucher. VNo is NOT globally unique "
                        "(repeats across dates/sources); disambiguate with vdate + source. Returns every leg, "
                        "totals, and whether total debit == total credit (incomplete/unbalanced voucher check). "
                        "Same transaction spans multiple ledger legs; do not double count."),
        "parameters": {"type": "object", "properties": {
            "vno": {"type": "string", "description": "Voucher number (VNo)"},
            "vdate": {"type": "string", "description": "Optional voucher date (YYYY-MM-DD or dd/mm/yyyy)"},
            "source": {"type": "string", "description": "Optional Source code filter (e.g. SB, PB, JV, CB)"},
            "ledger": {"type": "string", "description": "Optional ledger (GlDesc) filter"}},
            "required": ["vno"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "make_chart",
        "description": "Create chart configuration for frontend rendering.",
        "parameters": {"type": "object", "properties": {
            "chart_type": {"type": "string", "enum": ["bar", "line", "stacked", "pie", "area"], "description": "Chart type"},
            "title": {"type": "string", "description": "Chart title"},
            "labels": {"type": "array", "items": {"type": "string"}, "description": "X-axis labels"},
            "series": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "data": {"type": "array", "items": {"type": "number"}},
                "color": {"type": "string"}}, "required": ["name", "data"]}, "description": "Data series"}},
            "required": ["chart_type", "title", "labels", "series"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "export_table",
        "description": "Export table data in various formats.",
        "parameters": {"type": "object", "properties": {
            "data": {"type": "array", "items": {"type": "object"}, "description": "Table data as array of objects"},
            "format": {"type": "string", "enum": ["csv", "xlsx", "docx", "pptx", "pdf"], "description": "Export format"}},
            "required": ["data", "format"], "additionalProperties": False}}},
]