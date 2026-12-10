"""
Data profiling module for auto-detecting column types, statistics, and generating
semantic mappings for source codes and group descriptions.
"""

import json
import math
import re
from collections import Counter
from datetime import datetime, date
from typing import Any
import sqlite3


def detect_column_type(values: list[Any]) -> str:
    """Detect the type of a column based on its values."""
    non_null = [v for v in values if v is not None and v != '']
    if not non_null:
        return 'text'

    # Try numeric
    numeric_count = 0
    for v in non_null[:100]:
        try:
            if math.isfinite(float(str(v).replace(',', ''))):
                numeric_count += 1
        except (ValueError, TypeError):
            pass

    if numeric_count / len(non_null[:100]) > 0.8:
        return 'number'

    # Try date: reuse parse_date so every accepted format counts here too
    # (dd/mm/yyyy, yyyy-mm-dd, ISO datetimes like 2025-07-16T00:00:00, ...).
    date_count = 0
    for v in non_null[:100]:
        if parse_date(v) is not None:
            date_count += 1

    if date_count / len(non_null[:100]) > 0.8:
        return 'date'

    return 'text'


def parse_amount(value: Any) -> float:
    """Parse amount to a finite float; missing/null/invalid -> 0.0.

    Handles numeric strings with thousands separators (incl. Indian `1,00,000`)
    and surrounding spaces. Rejects NaN/Infinity and booleans so they cannot
    corrupt downstream accounting sums.
    """
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        s = str(value).strip().replace(',', '').replace(' ', '')
        if not s:
            return 0.0
        try:
            result = float(s)
        except (ValueError, TypeError):
            return 0.0
    if math.isnan(result) or math.isinf(result):
        return 0.0
    return result


def parse_date(value: Any) -> str | None:
    """Parse date string to ISO format (YYYY-MM-DD).

    Accepts yyyy-mm-dd, dd/mm/yyyy and dd-mm-yyyy (1-2 digit day/month) and
    ISO datetimes such as "2025-07-16T00:00:00" / "2025-07-16 12:30:00"
    (the AccountTransaction API format -- anchored full-string matching used
    to reject every one of those rows, leaving VDate_iso NULL everywhere).
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None

    year = month = day = None
    match = re.match(r'^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?$', s)
    if match:
        year, month, day = (int(g) for g in match.groups())
    else:
        match = re.match(r'^(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?:[ ].*)?$', s)
        if match:
            day, month, year = (int(g) for g in match.groups())

    if year is None:
        return None
    # Validate a real calendar date so invalid dates (e.g. 31/02, month 13)
    # are not stored in VDate_iso (SQLite would silently roll them over).
    try:
        return date(year, month, day).isoformat()
    except (ValueError, OverflowError):
        return None


# Aliases -> canonical app column names. Fills canonical keys when missing (never overwrites).
_COLUMN_ALIASES = {
    # 'Pdesc' = DatewiseMonthlySalesRegister's main description column
    # (item/party/product description behind each sales row).
    'GlDesc': ('GlDesc', 'Ledger', 'Account Name', 'AccountName', 'Account', 'GLDesc', 'gldesc', 'Party', 'Name', 'Pdesc', 'PDesc'),
    'GrpDesc': ('GrpDesc', 'Grpdesc', 'Account Group', 'Group', 'Group Name', 'GrpName', 'AccountGroup'),
    'Catagory': ('Catagory', 'Category'),
    'VNo': ('VNo', 'Voucher Number', 'Voucher No', 'VoucherNumber', 'VoucherNo'),
    'VDate': ('VDate', 'Date', 'Voucher Date', 'VoucherDate'),
    'Narration': ('Narration', 'Description', 'Nar', 'Remarks', 'Narration.', 'Particulars'),
    # 'Value' = DatewiseMonthlySalesRegister's sales amount column.
    'DrAmt': ('DrAmt', 'LocalDrAmt', 'Debit Amount', 'Debit', 'DebitAmount', 'DebitAmt', 'Value', 'Amount'),
    'CrAmt': ('CrAmt', 'LocalCrAmt', 'Credit Amount', 'Credit', 'CreditAmount', 'CreditAmt'),
}
# Numeric canonical amount columns that should mirror DrAmt/CrAmt.
_AMOUNT_MIRRORS = {
    'DrAmt': ('LocalDrAmt',),
    'CrAmt': ('LocalCrAmt',),
}

# Canonical columns guaranteed to exist (so no query/index ever hits "no such column").
_CANONICAL_DEFAULTS = {
    'GlDesc': '',
    'GrpDesc': '',
    'Catagory': '',
    'Source': '',
    'VNo': '',
    'Narration': '',
    'DrAmt': 0.0,
    'CrAmt': 0.0,
    'LocalDrAmt': 0.0,
    'LocalCrAmt': 0.0,
}


def _find_key_ci(mapping: dict, name: str):
    """Return the actual key in `mapping` matching `name`, case-insensitively (None if absent).

    SQLite identifiers are case-insensitive, so `GrpDesc`/`Grpdesc`/`GRPDESC`
    refer to the same column; source schemas vary in key case.
    """
    if name in mapping:
        return name
    lname = name.lower()
    for key in mapping:
        if key.lower() == lname:
            return key
    return None


def _first_present(rec: dict, names: tuple) -> tuple[bool, object]:
    # first pass: non-empty value (exact key, then case-insensitive key match)
    for n in names:
        key = _find_key_ci(rec, n)
        if key is not None and rec[key] is not None and rec[key] != '':
            return True, rec[key]
    # second pass allow empty-but-present
    for n in names:
        key = _find_key_ci(rec, n)
        if key is not None:
            return True, rec[key]
    return False, None


def normalize_records(records: list[dict]) -> list[dict]:
    """Map source-specific field names to canonical app columns (additive; keeps originals).

    E.g. API 'Ledger' -> 'GlDesc', 'Account Group' -> 'GrpDesc', 'Debit Amount'/'Credit Amount'
    -> 'DrAmt'/'CrAmt' (+ LocalDrAmt/LocalCrAmt). Any URL/source schema becomes loadable.
    """
    out = []
    for rec in records:
        if not isinstance(rec, dict):
            out.append(rec)
            continue
        new = dict(rec)
        for canonical, names in _COLUMN_ALIASES.items():
            # Case-insensitive: source `Grpdesc`/`GRPDESC` already satisfy canonical `GrpDesc`
            # (SQLite identifiers are case-insensitive); never add a second, colliding key.
            # When the canonical column exists under a different case, fill THAT key
            # (e.g. `Grpdesc`) instead of adding a duplicate `GrpDesc` key.
            existing_key = _find_key_ci(new, canonical)
            if existing_key is not None and new[existing_key] not in (None, ''):
                continue
            found, value = _first_present(rec, names)
            if found:
                new[existing_key or canonical] = value
        # Mirror amounts for code that reads LocalDrAmt/LocalCrAmt.
        for canonical, mirrors in _AMOUNT_MIRRORS.items():
            if canonical in new:
                for m in mirrors:
                    if m not in new or new[m] in (None, ''):
                        try:
                            new[m] = parse_amount(new[canonical])
                        except Exception:
                            new[m] = new[canonical]
        # Guarantee canonical columns exist (empty defaults) so nothing hits "no such column".
        # Case-insensitive presence check: never add `GrpDesc` when source already has `Grpdesc`;
        # fill the existing (case-variant) key instead of creating a duplicate.
        for canonical, default in _CANONICAL_DEFAULTS.items():
            existing_key = _find_key_ci(new, canonical)
            if existing_key is None:
                new[canonical] = default
            elif new[existing_key] is None:
                new[existing_key] = default
        out.append(new)
    return out


def profile_records(records: list[dict]) -> dict:
    """Generate comprehensive profile of records."""
    if not records:
        return {}

    columns = list(records[0].keys())
    profile = {
        'record_count': len(records),
        'columns': {},
        'date_range': {'min': None, 'max': None},
        'distinct_counts': {},
        'top_values': {},
        'numeric_stats': {}
    }

    _alt_ranges: list[tuple[str, str]] = []  # ranges of non-primary date columns (fallback only)

    # Collect values per column
    col_values = {col: [] for col in columns}
    for rec in records:
        for col in columns:
            col_values[col].append(rec.get(col))

    for col in columns:
        values = col_values[col]
        non_null = [v for v in values if v is not None and v != '']
        null_count = len(values) - len(non_null)

        col_type = detect_column_type(non_null)
        # Voucher number (VNo) is an identifier, never a numeric quantity:
        # keep text to preserve leading zeros and enable exact voucher matching.
        if col == 'VNo':
            col_type = 'text'

        col_profile = {
            'type': col_type,
            'total': len(values),
            'null_count': null_count,
            'distinct_count': len(set(str(v) for v in non_null)),
        }

        if col_type == 'number':
            nums = [parse_amount(v) for v in non_null]
            if nums:
                col_profile.update({
                    'min': min(nums),
                    'max': max(nums),
                    'sum': sum(nums),
                    'avg': sum(nums) / len(nums),
                })
                profile['numeric_stats'][col] = col_profile

        elif col_type == 'date':
            dates = [parse_date(v) for v in non_null if parse_date(v)]
            if dates:
                col_profile['min'] = min(dates)
                col_profile['max'] = max(dates)
                # Global date_range comes from the primary voucher-date
                # column (VDate/Date) when present: other date-like columns
                # (e.g. Nepali Miti BS dates like 32/03/2082) must not pollute
                # the AD period with BS years (2082/2083).
                if col.lower() in ('vdate', 'date'):
                    if profile['date_range']['min'] is None or col_profile['min'] < profile['date_range']['min']:
                        profile['date_range']['min'] = col_profile['min']
                    if profile['date_range']['max'] is None or col_profile['max'] > profile['date_range']['max']:
                        profile['date_range']['max'] = col_profile['max']
                else:
                    _alt_ranges.append((col_profile['min'], col_profile['max']))

        # Top values (for categorical columns)
        if col_type == 'text' and non_null:
            counter = Counter(str(v) for v in non_null)
            profile['top_values'][col] = counter.most_common(10)
            profile['distinct_counts'][col] = col_profile['distinct_count']

        profile['columns'][col] = col_profile

    # Fallback: no VDate/Date column -- use the widest span of other date columns.
    if profile['date_range']['min'] is None and _alt_ranges:
        profile['date_range']['min'] = min(lo for lo, _ in _alt_ranges)
        profile['date_range']['max'] = max(hi for _, hi in _alt_ranges)

    return profile


def infer_source_roles(records: list[dict], profile: dict) -> dict:
    """Infer semantic roles for Source codes using LLM-friendly analysis."""
    source_col = 'Source'
    if source_col not in profile['columns']:
        # Try to find source-like column
        for col in profile['columns']:
            if col.lower() in ('source', 'srctype', 'vtype', 'transtype'):
                source_col = col
                break

    if source_col not in profile['columns']:
        return {}

    top_sources = profile['top_values'].get(source_col, [])
    source_roles = {}

    # Heuristic mapping based on common patterns
    for source, count in top_sources:
        source_upper = str(source).upper().strip()

        # Get sample records for this source
        source_records = [r for r in records if str(r.get(source_col, '')).upper().strip() == source_upper]
        dr_total = sum(parse_amount(r.get('LocalDrAmt', r.get('DrAmt', 0))) for r in source_records)
        cr_total = sum(parse_amount(r.get('LocalCrAmt', r.get('CrAmt', 0))) for r in source_records)

        # Sample narrations
        narrations = [str(r.get('Narration', r.get('Nar', ''))) for r in source_records[:5] if r.get('Narration') or r.get('Nar')]

        # Canonical accounting transaction mapping. Keep screenshot/user-instructed codes exact.
        role = 'other'
        if source_upper in ('OB', 'OPENING', 'OPENING BALANCE', 'OBAL'):
            role = 'opening_balance'
        elif source_upper in ('SB', 'SALES', 'SALE', 'INV', 'INVOICE', 'SI'):
            role = 'sales'
        elif source_upper == 'PB' or source_upper in ('PURCHASE', 'PUR', 'PI', 'PURCHASE INVOICE'):
            role = 'purchase'
        elif source_upper == 'PR' or source_upper in ('PURCHASE RETURN', 'PURCHASE RETURNS', 'PRN'):
            role = 'purchase_return'
        elif source_upper == 'SR' or source_upper in ('SALES RETURN', 'SALES RETURNS', 'SRN'):
            role = 'sales_return'
        elif source_upper in ('CB', 'COLLECTION', 'RECEIPT', 'RECV', 'RCPT', 'CR'):
            role = 'cash_bank' if source_upper == 'CB' else 'collection'
        elif source_upper in ('PAY', 'PAYMENT', 'PMT', 'PYMT'):
            role = 'payment'
        elif source_upper in ('JV', 'JOURNAL', 'JRNL', 'JE'):
            role = 'journal'
        elif source_upper in ('CN', 'CREDIT NOTE', 'CRNOTE'):
            role = 'credit_note'
        elif source_upper in ('DN', 'DEBIT NOTE', 'DRNOTE'):
            role = 'debit_note'
        elif source_upper == 'ISB':
            role = 'branch_transfer'
        elif source_upper == 'IPB':
            role = 'branch_received'
        elif dr_total > 0 and cr_total == 0:
            role = 'debit_entry'
        elif cr_total > 0 and dr_total == 0:
            role = 'credit_entry'

        source_roles[source] = {
            'role': role,
            'count': count,
            'dr_total': dr_total,
            'cr_total': cr_total,
            'sample_narrations': narrations[:3]
        }

    return source_roles


def infer_group_kinds(records: list[dict], profile: dict) -> dict:
    """Infer semantic kinds for Group descriptions."""
    group_col = 'GrpDesc'
    if group_col not in profile['columns']:
        for col in profile['columns']:
            if col.lower() in ('grpdesc', 'group', 'groupdesc', 'acctgroup', 'accountgroup'):
                group_col = col
                break

    if group_col not in profile['columns']:
        return {}

    top_groups = profile['top_values'].get(group_col, [])
    group_kinds = {}

    for group, count in top_groups:
        group_upper = str(group).upper().strip()

        # Get sample records
        group_records = [r for r in records if str(r.get(group_col, '')).upper().strip() == group_upper]
        dr_total = sum(parse_amount(r.get('LocalDrAmt', r.get('DrAmt', 0))) for r in group_records)
        cr_total = sum(parse_amount(r.get('LocalCrAmt', r.get('CrAmt', 0))) for r in group_records)

        # Heuristic inference based on common accounting group names
        kind = 'other'
        group_lower = group_upper.lower()

        if any(kw in group_lower for kw in ['asset', 'current asset', 'fixed asset', 'cash', 'bank', 'debtor', 'receivable', 'inventory', 'stock']):
            kind = 'asset'
        elif any(kw in group_lower for kw in ['liability', 'liabilities', 'current liability', 'current liabilities', 'creditor', 'creditors', 'payable', 'payables', 'loan', 'borrowing']):
            kind = 'liability'
        elif any(kw in group_lower for kw in ['equity', 'capital', 'reserve', 'retained earning', "owner's equity"]):
            kind = 'equity'
        elif any(kw in group_lower for kw in ['income', 'revenue', 'sales', 'turnover', 'fee', 'interest income', 'other income']):
            kind = 'income'
        elif any(kw in group_lower for kw in ['expense', 'expenditure', 'cost', 'purchase', 'salary', 'rent', 'interest expense', 'depreciation']):
            kind = 'expense'
        elif dr_total > cr_total * 2:
            kind = 'asset'
        elif cr_total > dr_total * 2:
            kind = 'liability'

        group_kinds[group] = {
            'kind': kind,
            'count': count,
            'dr_total': dr_total,
            'cr_total': cr_total
        }

    return group_kinds


def build_schema_description(profile: dict, source_mapping: dict, group_mapping: dict) -> str:
    """Build a schema description string for the LLM system prompt."""
    lines = []
    lines.append("DATABASE SCHEMA: Table `data` with the following columns:")

    for col, info in profile['columns'].items():
        col_type = info['type']
        nullable = "NULLABLE" if info['null_count'] > 0 else "NOT NULL"
        distinct = info['distinct_count']

        extra = ""
        if col_type == 'number':
            extra = f" (min={info.get('min', 0):.2f}, max={info.get('max', 0):.2f}, sum={info.get('sum', 0):.2f})"
        elif col_type == 'date':
            extra = f" (range: {info.get('min', '')} to {info.get('max', '')})"

        # Add semantic info for known columns
        semantic = ""
        if col == 'Source':
            roles = {k: v['role'] for k, v in source_mapping.items()}
            if roles:
                semantic = f" [Source codes: {roles}]"
        elif col == 'GrpDesc':
            kinds = {k: v['kind'] for k, v in group_mapping.items()}
            if kinds:
                semantic = f" [Groups: {kinds}]"
        elif col in ('LocalDrAmt', 'DrAmt'):
            semantic = " [DEBIT amount]"
        elif col in ('LocalCrAmt', 'CrAmt'):
            semantic = " [CREDIT amount]"
        elif col in ('VDate', 'Date'):
            semantic = " [Voucher date, use VDate_iso for filtering]"
        elif col == 'VNo':
            semantic = " [Voucher number]"
        elif col == 'GlDesc':
            semantic = " [Party/Ledger name]"
        elif col == 'Catagory':
            semantic = " [Category]"
        elif col == 'Narration':
            semantic = " [Narration/Description]"

        lines.append(f"  - {col}: {col_type.upper()} {nullable}, distinct={distinct}{extra}{semantic}")

    lines.append("")
    lines.append("DERIVED COLUMNS (available for queries):")
    lines.append("  - VDate_iso: DATE (YYYY-MM-DD) - parsed from VDate")
    lines.append("  - net_amount: REAL (LocalDrAmt - LocalCrAmt)")
    lines.append("  - is_opening: BOOLEAN (Source = 'OB')")
    lines.append("  - year, month, week, day: INTEGER (from VDate_iso)")
    lines.append("")
    lines.append(f"Total records: {profile['record_count']}")
    if profile['date_range']['min'] and profile['date_range']['max']:
        lines.append(f"Date range: {profile['date_range']['min']} to {profile['date_range']['max']}")

    return "\n".join(lines)


async def analyze_data_with_llm(records: list[dict], profile: dict, openai_client, model: str) -> dict:
    """Use LLM to analyze data and infer semantic mappings."""
    # Prepare summary for LLM
    source_col = 'Source'
    group_col = 'GrpDesc'

    source_values = profile['top_values'].get(source_col, [])
    group_values = profile['top_values'].get(group_col, [])

    # Sample records per source
    source_samples = {}
    for source, _ in source_values[:10]:
        samples = [r for r in records if str(r.get(source_col, '')).strip() == str(source).strip()][:3]
        source_samples[str(source)] = [
            {
                'GlDesc': s.get('GlDesc', ''),
                'LocalDrAmt': s.get('LocalDrAmt', 0),
                'LocalCrAmt': s.get('LocalCrAmt', 0),
                'Narration': s.get('Narration', ''),
                'GrpDesc': s.get('GrpDesc', '')
            }
            for s in samples
        ]

    group_samples = {}
    for group, _ in group_values[:10]:
        samples = [r for r in records if str(r.get(group_col, '')).strip() == str(group).strip()][:3]
        group_samples[str(group)] = [
            {
                'GlDesc': s.get('GlDesc', ''),
                'LocalDrAmt': s.get('LocalDrAmt', 0),
                'LocalCrAmt': s.get('LocalCrAmt', 0),
                'Narration': s.get('Narration', ''),
                'Source': s.get('Source', '')
            }
            for s in samples
        ]

    prompt = f"""Analyze this accounting data and infer semantic meanings.

SOURCE CODES (with sample entries):
{json.dumps(source_samples, indent=2, ensure_ascii=False)}

GROUP DESCRIPTIONS (with sample entries):
{json.dumps(group_samples, indent=2, ensure_ascii=False)}

Return JSON with two mappings:
1. source_roles: {{source_code -> role}} where role is one of: opening_balance, sales, collection, purchase, payment, journal, credit_note, debit_note, other
2. group_kinds: {{group_name -> kind}} where kind is one of: asset, liability, equity, income, expense, other

Only include mappings you're confident about. For ambiguous ones, use "other"."""

    try:
        response = await openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert accounting data analyst. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        result = json.loads(response.choices[0].message.content)
        return result
    except Exception as e:
        print(f"LLM analysis failed: {e}")
        return {"source_roles": {}, "group_kinds": {}}


def create_sqlite_table(conn: sqlite3.Connection, records: list[dict], profile: dict) -> None:
    """Create SQLite table with appropriate columns and derived columns."""
    cursor = conn.cursor()

    # Determine column types. Guard against duplicate / empty column names
    # (e.g. source already has GrpDesc AND an alias maps to it) -> no "duplicate column name".
    # SQLite identifiers are case-insensitive: `GrpDesc`/`Grpdesc`/`GRPDESC` are the SAME
    # column, so dedup must compare lowercase (source `Grpdesc` vs canonical `GrpDesc`).
    DERIVED_NAMES = ('VDate_iso', 'net_amount', 'is_opening', 'year', 'month', 'week', 'day')
    columns = []
    seen_cols = {name.lower() for name in DERIVED_NAMES}  # source columns must not collide with derived columns
    for col, info in profile['columns'].items():
        key = col.lower() if col else ''
        if not col or key in seen_cols:
            continue
        seen_cols.add(key)
        col_type = info['type']
        if col_type == 'number':
            sql_type = 'REAL'
        elif col_type == 'date':
            sql_type = 'TEXT'  # Store as ISO string
        else:
            sql_type = 'TEXT'
        safe_col = col.replace('"', '""')
        columns.append(f'"{safe_col}" {sql_type}')

    # Add derived columns. (Source columns colliding with a derived name are skipped above.)
    derived = [
        ('VDate_iso', 'TEXT'),
        ('net_amount', 'REAL'),
        ('is_opening', 'INTEGER'),
        ('year', 'INTEGER'),
        ('month', 'INTEGER'),
        ('week', 'INTEGER'),
        ('day', 'INTEGER'),
    ]
    for dname, dtype in derived:
        columns.append(f'"{dname}" {dtype}')
        seen_cols.add(dname)

    create_sql = f'CREATE TABLE IF NOT EXISTS data ({", ".join(columns)})'
    cursor.execute(create_sql)

    # Create indexes for common queries, only on columns that actually exist.
    # Case-insensitive match: `GrpDesc` reference matches a `Grpdesc` column in SQLite.
    existing = {row[1] for row in cursor.execute("PRAGMA table_info(data)").fetchall()}
    existing_lower = {name.lower() for name in existing}
    for index_name, column in (
        ('idx_vdate_iso', 'VDate_iso'),
        ('idx_gldesc', 'GlDesc'),
        ('idx_source', 'Source'),
        ('idx_grpdesc', 'GrpDesc'),
        ('idx_catagory', 'Catagory'),
        ('idx_vno', 'VNo'),
    ):
        if column.lower() in existing_lower:
            cursor.execute(f'CREATE INDEX IF NOT EXISTS {index_name} ON data("{column}")')

    conn.commit()


def insert_records(conn: sqlite3.Connection, records: list[dict], profile: dict) -> int:
    """Insert records into SQLite table with derived columns."""
    cursor = conn.cursor()

    # Get column names. Dedup; match table; never re-add derived-name source cols.
    # Case-insensitive matching (SQLite identifiers are case-insensitive).
    DERIVED = ("VDate_iso", "net_amount", "is_opening", "year", "month", "week", "day")
    table_cols = {row[1] for row in conn.execute("PRAGMA table_info(data)").fetchall()}
    table_lower = {name.lower() for name in table_cols}
    derived_lower = {name.lower() for name in DERIVED}
    cols = [c for c in dict.fromkeys(profile['columns'].keys())
            if c and c.lower() in table_lower and c.lower() not in derived_lower]
    # VDate_iso, net_amount, is_opening, year, month, week, and day.
    placeholders = ', '.join(['?'] * (len(cols) + len(DERIVED)))
    quoted_cols = ', '.join(f'"{col.replace(chr(34), chr(34)+chr(34))}"' for col in cols)

    insert_sql = f'INSERT INTO data ({quoted_cols}{", " if quoted_cols else ""}{", ".join(chr(34)+d+chr(34) for d in DERIVED)}) VALUES ({placeholders})'

    count = 0
    for rec in records:
        values = []
        for col in cols:
            val = rec.get(col)
            if val is None:
                values.append(None)
            elif profile['columns'][col]['type'] == 'number':
                values.append(parse_amount(val))
            else:
                values.append(str(val) if val is not None else None)

        # Derived columns
        vdate = rec.get('VDate', rec.get('Date', ''))
        vdate_iso = parse_date(vdate)
        values.append(vdate_iso if vdate_iso else None)

        dr = parse_amount(rec.get('LocalDrAmt', rec.get('DrAmt', 0)))
        cr = parse_amount(rec.get('LocalCrAmt', rec.get('CrAmt', 0)))
        values.append(dr - cr)  # net_amount

        source = str(rec.get('Source', '')).upper().strip()
        values.append(1 if source == 'OB' else 0)  # is_opening

        if vdate_iso:
            try:
                dt = datetime.strptime(vdate_iso, '%Y-%m-%d')
                values.append(dt.year)
                values.append(dt.month)
                values.append(dt.isocalendar()[1])  # week number
                values.append(dt.day)
            except ValueError:
                values.extend([None, None, None, None])
        else:
            values.extend([None, None, None, None])

        # Insert EVERY record from the API. Exact-duplicate rows can be legitimate
        # separate transactions; dropping them would lose data and break totals.
        # (Voucher-level de-duplication happens at analysis time on
        #  (VNo, VDate, Source, ...) keys, never by silently removing rows.)
        cursor.execute(insert_sql, values)
        count += 1

    conn.commit()
    return count
