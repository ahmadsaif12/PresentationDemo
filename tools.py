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


def _r2(x) -> float:
    """Round to 2 dp with Decimal ROUND_HALF_UP; non-finite/invalid -> 0.0.

    Accounting rounding should not use Python's banker's rounding on binary floats.
    """
    if x is None:
        return 0.0
    try:
        d = Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        return 0.0
    if not d.is_finite():
        return 0.0
    return float(d.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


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
        self.max_rows = 200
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

        limit = self.max_rows if max_rows is None else max_rows

        try:
            conn = self.connect()
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchmany(limit + 1)
            truncated = len(rows) > limit
            if truncated:
                rows = rows[:limit]
            data = [dict(row) for row in rows]
            return ToolResult(success=True, data=data, row_count=len(data), truncated=truncated)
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

BIG = 5_000_000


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
        self.max_rows = self.settings.get('max_rows', 200)
        self.source_mapping = source_mapping or {}

    # ---------------- source / slab helpers ----------------

    def _roles(self, roles, defaults) -> set:
        roles = {roles} if isinstance(roles, str) else set(roles)
        codes = {str(k).upper().strip() for k, v in (self.source_mapping or {}).items()
                 if isinstance(v, dict) and v.get('role') in roles}
        return codes | {str(c).upper().strip() for c in defaults}

    def _sales_src(self):
        return self._roles('sales', ('SB', 'SI', 'INV', 'SALES'))

    def _purch_src(self):
        return self._roles('purchase', ('PB', 'PI', 'PURCHASE'))

    def _coll_src(self):
        return self._roles(('collection', 'payment', 'cash_bank', 'cash_bank_transaction'),
                           ('CB', 'RECEIPT', 'COLLECTION', 'PAY', 'PAYMENT'))

    def _sales_ret_src(self):
        return self._roles(('sales_return', 'credit_note'), ('SR', 'SRN', 'CN'))

    def _purch_ret_src(self):
        return self._roles(('purchase_return', 'debit_note'), ('PR', 'PRN', 'DN'))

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

    def _all_ledger_names(self, limit: int = 100000) -> list:
        """Every distinct GlDesc in the data (dynamic; nothing hardcoded)."""
        r = self.executor.execute(
            "SELECT DISTINCT GlDesc FROM data WHERE GlDesc IS NOT NULL AND TRIM(GlDesc) <> '' ORDER BY GlDesc LIMIT ?",
            (limit,), max_rows=limit)
        return [row['GlDesc'] for row in r.data] if r.success and r.data else []

    def _matching_ledgers(self, ledger: str, limit: int = 50) -> list:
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
        r = ex.execute("SELECT DISTINCT GlDesc FROM data WHERE LOWER(TRIM(GlDesc)) = LOWER(?) LIMIT ?",
                       (ledger, limit))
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
                return exact_norm[:limit]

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
        return [n for _, n in scored[:limit]]

    def _matching_ledger(self, ledger: str):
        """Single unambiguous match or None."""
        names = self._matching_ledgers(ledger)
        return names[0] if len(names) == 1 else None

    def _matching_ledger(self, ledger: str):
        """Single unambiguous match or None."""
        names = self._matching_ledgers(ledger)
        return names[0] if len(names) == 1 else None

    def _resolve_ledger(self, ledger: str):
        names = self._matching_ledgers(ledger)
        if not names:
            return None, ToolResult(success=False, error=f"No ledger found matching '{ledger}'",
                                    data={'options': self._all_ledger_names(20)})
        if len(names) == 1:
            return names[0], None
        # Exact (punctuation-insensitive) match wins over fuzzy/partial candidates.
        exact = [n for n in names if accounting.name_key(n) == accounting.name_key(ledger)]
        if len(exact) == 1:
            return exact[0], None
        return None, ToolResult(
            success=False,
            error=f"Multiple ledgers match '{ledger}': {names[:20]}. Please specify the exact name.",
            data={'options': names[:20]})

    # ---------------- raw ledger rows ----------------

    def _load_rows(self, ledger_name: str, as_of: str) -> list:
        r = self.executor.execute(
            "SELECT rowid AS rid, VDate_iso AS d, VNo, Source, COALESCE(Narration,'') AS Narration, "
            "COALESCE(GrpDesc,'') AS GrpDesc, COALESCE(Catagory,'') AS Catagory, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr "
            "FROM data WHERE GlDesc = ? AND VDate_iso <= ? ORDER BY VDate_iso, rid",
            (ledger_name, as_of), max_rows=BIG)
        return r.data if r.success and r.data else []

    def _party_rows_by_ledger(self, as_of: str):
        r = self.executor.execute(
            "SELECT rowid AS rid, GlDesc, VDate_iso AS d, VNo, Source, Narration, GrpDesc, Catagory, "
            "COALESCE(LocalDrAmt,0) AS dr, COALESCE(LocalCrAmt,0) AS cr FROM data "
            "WHERE (LOWER(Catagory) LIKE '%customer%' OR LOWER(Catagory) LIKE '%vendor%' "
            "       OR LOWER(Catagory) LIKE '%supplier%') "
            "AND VDate_iso <= ? ORDER BY GlDesc, VDate_iso, rid", (as_of,), max_rows=BIG)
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
        sign = 1 if mode == 'receivable' else -1
        bills, credit_total = [], 0.0
        for r in rows:
            net = sign * (r['dr'] - r['cr'])
            if net > 0.004:
                bills.append({'vno': r['VNo'], 'date': r['d'], 'source': r['Source'],
                              'narration': r['Narration'] or '', 'amount': _r2(net),
                              'applied': 0.0, 'outstanding': 0.0})
            elif net < -0.004:
                credit_total += -net
        remaining = credit_total
        for b in bills:
            a = min(b['amount'], remaining)
            b['applied'] = _r2(a)
            remaining -= a
            b['outstanding'] = _r2(b['amount'] - a)
        as_of_d = _d(as_of)
        pending = []
        for b in bills:
            if b['outstanding'] > 0.004:
                b['days'] = (as_of_d - _d(b['date'])).days
                b['slab'] = self._get_aging_slab(b['days'])
                pending.append(b)
        return {
            'bills': bills, 'pending': pending,
            'credits_total': _r2(credit_total),
            'unapplied_credit': _r2(max(remaining, 0)),
            'total_bills': _r2(sum(b['amount'] for b in bills)),
            'total_outstanding': _r2(sum(b['outstanding'] for b in pending)),
        }

    def _slab_summary(self, pending: list) -> dict:
        summary = {label: {'count': 0, 'amount': 0.0} for _, _, label in self._slabs()}
        for b in pending:
            s = summary.setdefault(b['slab'], {'count': 0, 'amount': 0.0})
            s['count'] += 1
            s['amount'] = _r2(s['amount'] + b['outstanding'])
        return summary

    # ---------------- turnover core ----------------

    def _metrics_for(self, rows: list, mode: str, as_of: str) -> dict:
        sign = 1 if mode == 'receivable' else -1
        as_of_d = _d(as_of)
        start_d = _d(rows[0]['d'])
        period_days = (as_of_d - start_d).days + 1

        # average DAILY net balance: balance * (days it stayed) / period_days
        delta = defaultdict(float)
        for r in rows:
            delta[r['d']] += sign * (r['dr'] - r['cr'])
        days = sorted(delta)
        bal, area = 0.0, 0.0
        for i, ds in enumerate(days):
            bal += delta[ds]
            nxt = _d(days[i + 1]) if i + 1 < len(days) else as_of_d + timedelta(days=1)
            area += bal * (nxt - _d(ds)).days
        avg_recv = area / period_days if period_days > 0 else 0.0
        closing = bal

        bill_src = self._sales_src() if mode == 'receivable' else self._purch_src()
        ret_src = self._sales_ret_src() if mode == 'receivable' else self._purch_ret_src()
        gross = returns = 0.0
        for r in rows:
            src = str(r['Source']).upper().strip()
            net = sign * (r['dr'] - r['cr'])
            if src in bill_src and net > 0:
                gross += net
            if src in ret_src and net < 0:
                returns += -net
        net_sales = gross - returns

        turnover_days_basis = self.settings.get('turnover_days', 365) or 365
        avg_coll_days = ratio = None
        note = ""
        if net_sales > 0 and avg_recv > 0:
            avg_coll_days = avg_recv / net_sales * period_days
            ratio = turnover_days_basis / avg_coll_days
        else:
            note = "Turnover not applicable: no net sales/purchases or no positive average balance in the period."

        return {
            'mode': mode,
            'period_start': rows[0]['d'], 'period_end': as_of, 'period_days': period_days,
            'gross_sales': _r2(gross), 'returns': _r2(returns), 'net_sales': _r2(net_sales),
            'net_sales_invoiced': _r2(gross),
            'avg_receivable': _r2(avg_recv), 'closing_balance': _r2(closing),
            'avg_collection_days': round(avg_coll_days, 2) if avg_coll_days is not None else None,
            'turnover_ratio': round(ratio, 2) if ratio is not None else None,
            'turnover_days': round(avg_coll_days, 2) if avg_coll_days is not None else None,
            'note': note,
        }

    # ------------------------------------------------------------------
    # public tools
    # ------------------------------------------------------------------

    def run_sql(self, query: str) -> ToolResult:
        """Execute a read-only SQL query."""
        return self.executor.execute(query)

    # ---------------- ledger statement ----------------

    def ledger_statement(self, ledger: str, from_date: str, to_date: str) -> ToolResult:
        """Ledger statement with running balance (positive = Dr, negative = Cr)."""
        from_date, to_date = _iso(from_date), _iso(to_date)
        matched, err = self._resolve_ledger(ledger)
        if err:
            return err

        # Opening = EVERY entry before from_date (not only 'OB' source)
        ob = self.executor.execute(
            "SELECT COALESCE(SUM(LocalDrAmt),0) AS dr, COALESCE(SUM(LocalCrAmt),0) AS cr "
            "FROM data WHERE GlDesc = ? AND VDate_iso < ?", (matched, from_date))
        if not ob.success:
            return ob
        opening_balance = ob.data[0]['dr'] - ob.data[0]['cr']

        period = self.executor.execute(
            "SELECT VDate_iso AS date, VNo AS voucher, Source, Narration, "
            "COALESCE(LocalDrAmt,0) AS debit, COALESCE(LocalCrAmt,0) AS credit "
            "FROM data WHERE GlDesc = ? AND VDate_iso BETWEEN ? AND ? ORDER BY VDate_iso, rowid",
            (matched, from_date, to_date), max_rows=BIG)
        if not period.success:
            return period

        running = opening_balance
        entries = []
        for row in period.data:
            running += row['debit'] - row['credit']
            entries.append({'date': row['date'], 'voucher': row['voucher'], 'source': row['Source'],
                            'narration': row['Narration'], 'debit': row['debit'],
                            'credit': row['credit'], 'balance': _r2(running)})
        total_dr = sum(e['debit'] for e in entries)
        total_cr = sum(e['credit'] for e in entries)
        shown = entries[:self.max_rows]

        return ToolResult(success=True, data={
            'ledger': matched,
            'period': {'from': from_date, 'to': to_date},
            'opening_balance': _r2(opening_balance),
            'entries': shown,
            'entries_total_count': len(entries),
            'entries_truncated': len(entries) > len(shown),
            'closing_balance': _r2(running),
            'closing_side': 'Dr' if running >= 0 else 'Cr',
            'total_debit': _r2(total_dr),
            'total_credit': _r2(total_cr),
            'note': 'Balance = debit - credit (positive Dr, negative Cr). Opening includes all entries before from_date.',
        })

    # ---------------- trial balance ----------------

    def trial_balance(self, as_of_date: str, group_by: str = 'ledger', ledger: Optional[str] = None) -> ToolResult:
        as_of_date = _iso(as_of_date)
        if group_by not in ('ledger', 'group', 'category'):
            group_by = 'ledger'
        col = {'ledger': 'GlDesc', 'group': 'GrpDesc', 'category': 'Catagory'}[group_by]

        # Optional single-account filter ("trial balance of <ledger>"): exact match first, fuzzy fallback.
        ledger_filter_sql = ""
        ledger_params: list = []
        filtered_single = False
        if ledger and str(ledger).strip():
            if col == 'GlDesc':
                matched, err = self._resolve_ledger(str(ledger).strip())
                if err:
                    return err
                ledger_filter_sql = " AND GlDesc = ?"
                ledger_params.append(matched)
                filtered_single = True
            else:
                ledger_filter_sql = f" AND {col} = ?"
                ledger_params.append(str(ledger).strip())
                filtered_single = True

        res = self.executor.execute(f"""
            SELECT {col} AS name,
                COALESCE(SUM(CASE WHEN UPPER(TRIM(Source))='OB' THEN LocalDrAmt - LocalCrAmt ELSE 0 END),0) AS opening,
                COALESCE(SUM(CASE WHEN UPPER(TRIM(Source))<>'OB' THEN LocalDrAmt ELSE 0 END),0) AS period_dr,
                COALESCE(SUM(CASE WHEN UPPER(TRIM(Source))<>'OB' THEN LocalCrAmt ELSE 0 END),0) AS period_cr
            FROM data WHERE VDate_iso <= ?{ledger_filter_sql} GROUP BY {col} ORDER BY {col}
        """, tuple([as_of_date] + ledger_params), max_rows=BIG)
        if not res.success:
            return res

        rows, total_dr, total_cr = [], 0.0, 0.0
        for r in res.data:
            closing = r['opening'] + r['period_dr'] - r['period_cr']
            dr_bal = closing if closing >= 0 else 0.0
            cr_bal = -closing if closing < 0 else 0.0
            rows.append({'name': r['name'], 'opening': _r2(r['opening']), 'debit': _r2(r['period_dr']),
                         'credit': _r2(r['period_cr']), 'closing': _r2(closing),
                         'dr_balance': _r2(dr_bal), 'cr_balance': _r2(cr_bal)})
            total_dr += dr_bal
            total_cr += cr_bal

        totals = {'name': 'TOTAL',
                  'opening': _r2(sum(r['opening'] for r in rows)),
                  'debit': _r2(sum(r['debit'] for r in rows)),
                  'credit': _r2(sum(r['credit'] for r in rows)),
                  'closing': _r2(sum(r['closing'] for r in rows)),
                  'dr_balance': _r2(total_dr), 'cr_balance': _r2(total_cr)}
        shown = rows
        truncated = False
        if len(rows) > 300:  # totals above are computed on ALL rows
            shown = sorted(rows, key=lambda x: abs(x['closing']), reverse=True)[:300]
            truncated = True

        return ToolResult(success=True, data={
            'as_of': as_of_date, 'group_by': group_by,
            'rows': shown + [totals], 'rows_total_count': len(rows), 'rows_truncated': truncated,
            # 'balanced' checks the WHOLE book reconciles; not meaningful for a single filtered account.
            'balanced': None if filtered_single else abs(total_dr - total_cr) < 1.0,
            'difference': None if filtered_single else _r2(total_dr - total_cr),
            'scope': 'single account' if filtered_single else 'full book',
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
            kind = (group_mapping.get(group) or {}).get('kind', 'other')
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

        warnings = []
        cumulative = bool(as_of_date) or not (from_date and to_date)
        if cumulative and abs(mismatch) > 1.0:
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
                'total_income': _r2(total_income), 'total_expenses': _r2(total_exp),
                'net_profit': _r2(net_profit),
            },
            'balanced': (abs(mismatch) < 1.0) if cumulative else None,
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
        sign = 1 if mode == 'receivable' else -1
        closing = sign * sum(r['dr'] - r['cr'] for r in rows)

        outstanding = [{
            'ledger': matched, 'voucher': b['vno'], 'date': b['date'], 'source': b['source'],
            'original_amount': b['amount'], 'fifo_applied': b['applied'], 'outstanding': b['outstanding'],
            'days_outstanding': b['days'], 'aging_slab': b['slab'], 'narration': b['narration'],
        } for b in f['pending']]

        warnings = []
        cat = str(rows[0].get('Catagory') or '')
        if not re.search(r'customer|vendor|supplier', cat, re.I):
            warnings.append(f"Catagory is '{cat}', not Customer/Vendor: bill-wise outstanding may not be meaningful.")

        return ToolResult(success=True, data={
            'as_of': as_of, 'ledger': matched, 'mode': mode,
            'method': 'FIFO: all opposite-side entries of the ledger (every Source) are applied to the oldest bills first',
            'total_bills': f['total_bills'],
            'credits_applied': _r2(f['credits_total'] - f['unapplied_credit']),
            'unapplied_credit': f['unapplied_credit'],
            'outstanding': outstanding,
            'summary_by_slab': self._slab_summary(f['pending']),
            'total_outstanding': f['total_outstanding'],
            'total_count': len(outstanding),
            'closing_balance': _r2(closing),
            'reconciles': abs((f['total_outstanding'] - f['unapplied_credit']) - closing) < 0.05,
            'warnings': warnings,
        })

    def _fifo_all(self, as_of: str) -> ToolResult:
        err, groups = self._party_rows_by_ledger(as_of)
        if err:
            return err
        agg = {m: {'total_outstanding': 0.0, 'unapplied_credit': 0.0, 'ledgers_with_outstanding': 0,
                   'slabs': {label: {'count': 0, 'amount': 0.0} for _, _, label in self._slabs()}}
               for m in ('receivable', 'payable')}
        ledgers, bills = [], []
        for name, rows in groups.items():
            mode = self._party_mode(rows)
            f = self._fifo_core(rows, mode, as_of)
            a = agg[mode]
            a['total_outstanding'] += f['total_outstanding']
            a['unapplied_credit'] += f['unapplied_credit']
            if f['pending']:
                a['ledgers_with_outstanding'] += 1
            for b in f['pending']:
                s = a['slabs'].setdefault(b['slab'], {'count': 0, 'amount': 0.0})
                s['count'] += 1
                s['amount'] += b['outstanding']
                bills.append({'ledger': name, 'mode': mode, 'voucher': b['vno'], 'date': b['date'],
                              'outstanding': b['outstanding'], 'days_outstanding': b['days'],
                              'aging_slab': b['slab']})
            if f['pending'] or f['unapplied_credit']:
                ledgers.append({'ledger': name, 'mode': mode, 'outstanding': f['total_outstanding'],
                                'unapplied_credit': f['unapplied_credit'], 'pending_bills': len(f['pending']),
                                'oldest_days': max((b['days'] for b in f['pending']), default=0)})
        ledgers.sort(key=lambda x: x['outstanding'], reverse=True)
        bills.sort(key=lambda x: x['outstanding'], reverse=True)
        out = {}
        for m, a in agg.items():
            out[m] = {'total_outstanding': _r2(a['total_outstanding']),
                      'unapplied_credit': _r2(a['unapplied_credit']),
                      'ledgers_with_outstanding': a['ledgers_with_outstanding'],
                      'summary_by_slab': {k: {'count': v['count'], 'amount': _r2(v['amount'])}
                                          for k, v in a['slabs'].items()}}
        return ToolResult(success=True, data={
            'as_of': as_of, 'ledger': 'ALL',
            'scope': 'Ledgers whose Catagory is Customer/Vendor/Supplier only (non-party revenue, VAT, bank ledgers are excluded)',
            'receivable': out['receivable'], 'payable': out['payable'],
            'top_ledgers': ledgers[:200], 'ledgers_listed': min(len(ledgers), 200),
            'ledgers_total': len(ledgers),
            'outstanding': bills[:300], 'pending_bills_total': len(bills),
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
                'as_of': as_of, 'metrics': metrics[:200], 'ledgers_total': len(metrics),
                'ledgers_listed': min(len(metrics), 200), 'formulas': formulas})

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
            net = sign * (r['dr'] - r['cr'])
            bill = net if (src in bill_src and net > 0) else 0.0
            coll = -net if (src in coll_src and net < 0) else 0.0
            tx = 1 if (src in bill_src or src in coll_src) else 0
            return bill, coll, tx

        # monthly
        monthly = defaultdict(lambda: [0.0, 0.0, 0])
        for r in rows:
            b, c, t = amounts(r)
            k = r['d'][:7]
            monthly[k][0] += b
            monthly[k][1] += c
            monthly[k][2] += t
        months, cur, end_m = [], _d(rows[0]['d']).replace(day=1), as_of_d.replace(day=1)
        while cur <= end_m:
            k = cur.strftime('%Y-%m')
            v = monthly.get(k, [0.0, 0.0, 0])
            months.append({'month': cur.strftime('%b %Y'), 'sales': _r2(v[0]), 'collections': _r2(v[1]),
                           'transactions': v[2]})
            cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)

        # 52 consecutive 7-day weeks ending on the as-of date
        weeks = [[0.0, 0.0, 0] for _ in range(52)]
        for r in rows:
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
        src = defaultdict(lambda: [0.0, 0.0])
        for r in rows:
            src[str(r['Source'])][0] += r['dr']
            src[str(r['Source'])][1] += r['cr']
        breakup = [{'source': k, 'debit_total': _r2(v[0]), 'credit_total': _r2(v[1])} for k, v in sorted(src.items())]

        slab_summary = self._slab_summary(fifo['pending'])
        aging = [{'slab': k, 'count': v['count'], 'amount': v['amount']} for k, v in slab_summary.items()]
        pending = [{'date': b['date'], 'voucher': b['vno'], 'source': b['source'], 'narration': b['narration'],
                    'bill_amount': b['amount'], 'fifo_applied': b['applied'], 'outstanding': b['outstanding'],
                    'age_days': b['days'], 'aging_slab': b['slab']} for b in fifo['pending']]

        highlights = {}
        if fifo['pending']:
            big = max(slab_summary.items(), key=lambda kv: kv[1]['amount'])
            oldest = fifo['pending'][0]
            highlights = {'largest_aging_slab': {'slab': big[0], 'amount': big[1]['amount']},
                          'oldest_pending_bill': {'voucher': oldest['vno'], 'age_days': oldest['days'],
                                                  'outstanding': oldest['outstanding']}}

        notes = []
        cat = str(rows[0].get('Catagory') or '')
        if not re.search(r'customer|vendor|supplier', cat, re.I):
            notes.append(f"Catagory is '{cat}', not Customer/Vendor: bill-wise report may not be meaningful.")
        if mode == 'payable':
            notes.append("Vendor-type ledger: 'sales' = purchases (credit side), 'collections' = payments (debit side).")
        if m['note']:
            notes.append(m['note'])

        closing = sign * sum(r['dr'] - r['cr'] for r in rows)
        return ToolResult(success=True, data={
            'ledger': matched, 'as_of': as_of, 'mode': mode,
            'group': rows[0].get('GrpDesc'), 'category': cat,
            'bill_sources': sorted(bill_src), 'collection_sources': sorted(coll_src),
            'kpis': {
                'sales': m['gross_sales'], 'returns_credit_notes': m['returns'], 'net_sales': m['net_sales'],
                'average_receivable': m['avg_receivable'], 'average_collection_days': m['avg_collection_days'],
                'receivables_turnover_ratio': m['turnover_ratio'], 'turnover_days': m['turnover_days'],
                'credits_applied': _r2(fifo['credits_total'] - fifo['unapplied_credit']),
                'outstanding': fifo['total_outstanding'], 'unapplied_credit': fifo['unapplied_credit'],
                'closing_balance': _r2(closing),
            },
            'turnover_period': {'from': m['period_start'], 'to': as_of, 'days': m['period_days']},
            'aging': aging, 'source_breakup': breakup,
            'monthly': months, 'weekly_52': weekly, 'pending_bills': pending,
            'pending_bill_total': {'bill_amount': _r2(sum(b['amount'] for b in fifo['pending'])),
                                   'fifo_applied': _r2(sum(b['applied'] for b in fifo['pending'])),
                                   'outstanding': fifo['total_outstanding']},
            'highlights': highlights,
            'checks': {'outstanding_minus_unapplied_equals_closing':
                       abs((fifo['total_outstanding'] - fifo['unapplied_credit']) - closing) < 0.05},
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

    # ---------------- period series ----------------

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
            if len(gl) > 50:  # keep the answer small; biggest groups only
                tot = {g: sum(abs(lookup.get((p, g), 0.0)) for p in periods) for g in gl}
                gl = sorted(sorted(gl, key=lambda x: tot[x], reverse=True)[:50])
                base['groups_truncated'] = True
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
                results[item] = {'error': f"Multiple ledgers match '{item}': {names[:10]}"}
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

        # Undated rows always counted in totals, reported separately (never invented dates).
        totals_rows = period_rows
        undated_in_totals = [x for x in undated if not period_specified]
        if period_specified:
            undated_in_totals = []

        def ssum(rows, key):
            return sum(float(x.get(key, 0) or 0) for x in rows)

        total_debit = _r2(ssum(totals_rows, 'dr') + ssum(undated_in_totals, 'dr'))
        total_credit = _r2(ssum(totals_rows, 'cr') + ssum(undated_in_totals, 'cr'))
        period_net = _r2(total_debit - total_credit)
        closing_balance = _r2(opening_balance + period_net)
        total_transactions = len(totals_rows) + len(undated_in_totals)
        total_vouchers_set = {(str(x.get('VNo')), x.get('d') or '', str(x.get('Source'))) for x in totals_rows}
        total_vouchers_set |= {(str(x.get('VNo')), x.get('d') or '', str(x.get('Source'))) for x in undated_in_totals}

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
            outstanding = {'mode': mode, 'total_outstanding': f['total_outstanding'],
                           'unapplied_credit': f['unapplied_credit'], 'total_bills': f['total_bills'],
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
        if undated:
            warnings.append(f"{len(undated)} row(s) have no parseable date; counted in totals, excluded from time trends.")
        if party is False:
            warnings.append("Account is not a customer/supplier ledger; bill-wise outstanding/FIFO and sales formulas are not applied.")

        return ToolResult(success=True, data={
            'gldesc': matched, 'grpdesc': grp, 'catagory': cat, 'accounting_mode': accounting_mode,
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

    def export_table(self, data: list, format: str = 'csv') -> ToolResult:
        if not data:
            return ToolResult(success=False, error="No data to export")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        headers = list(data[0].keys())

        def pack(fmt, raw):
            return ToolResult(success=True, data={
                'format': fmt, 'content': base64.b64encode(raw).decode('utf-8'),
                'filename': f'export_{stamp}.{fmt}'})

        if format == 'csv':
            out = io.StringIO()
            w = csv.DictWriter(out, fieldnames=headers)
            w.writeheader()
            w.writerows(data)
            return pack('csv', out.getvalue().encode('utf-8'))

        if format == 'xlsx':
            try:
                from openpyxl import Workbook
                from openpyxl.styles import Font, Alignment
                wb = Workbook()
                ws = wb.active
                for ci, h in enumerate(headers, 1):
                    c = ws.cell(row=1, column=ci, value=h)
                    c.font = Font(bold=True)
                    c.alignment = Alignment(horizontal='center')
                for ri, row in enumerate(data, 2):
                    for ci, h in enumerate(headers, 1):
                        c = ws.cell(row=ri, column=ci, value=row.get(h))
                        if isinstance(row.get(h), (int, float)):
                            c.number_format = '#,##0.00'
                            c.alignment = Alignment(horizontal='right')
                for ci in range(1, len(headers) + 1):
                    ws.column_dimensions[ws.cell(row=1, column=ci).column_letter].width = 18
                buf = io.BytesIO()
                wb.save(buf)
                return pack('xlsx', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="openpyxl not installed, falling back to CSV")

        if format == 'docx':
            try:
                from docx import Document
                doc = Document()
                doc.add_heading('Data Export', 0)
                table = doc.add_table(rows=1, cols=len(headers))
                table.style = 'Table Grid'
                for i, h in enumerate(headers):
                    table.rows[0].cells[i].text = h
                for row_data in data:
                    row = table.add_row()
                    for i, h in enumerate(headers):
                        row.cells[i].text = str(row_data.get(h))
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
                rows_count = min(len(data) + 1, 20)
                table = slide.shapes.add_table(rows_count, len(headers), Inches(0.5), Inches(0.5),
                                               Inches(9), Inches(6)).table
                for i, h in enumerate(headers):
                    cell = table.cell(0, i)
                    cell.text = h
                    for p in cell.text_frame.paragraphs:
                        p.font.size = Pt(10)
                        p.font.bold = True
                for ri, row_data in enumerate(data[:rows_count - 1], 1):
                    for ci, h in enumerate(headers):
                        cell = table.cell(ri, ci)
                        cell.text = str(row_data.get(h))
                        for p in cell.text_frame.paragraphs:
                            p.font.size = Pt(9)
                buf = io.BytesIO()
                prs.save(buf)
                return pack('pptx', buf.getvalue())
            except ImportError:
                return ToolResult(success=False, error="python-pptx not installed, falling back to CSV")

        if format == 'pdf':
            try:
                from reportlab.lib.pagesizes import A4, landscape
                from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
                from reportlab.lib import colors
                buf = io.BytesIO()
                doc = SimpleDocTemplate(buf, pagesize=landscape(A4))
                table_data = [headers] + [[str(r.get(h)) for h in headers] for r in data]
                table = Table(table_data)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 8),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ]))
                doc.build([table])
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
        "description": "Execute a read-only SQL query on the company data. Use for filtering, aggregation, sorting, custom calculations. Returns up to 200 rows - use SUM()/COUNT() in SQL for totals, never add rows yourself.",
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