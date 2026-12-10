"""Standing requirement: never limit, truncate, summarize, or hide any matching records.

Retrieve the COMPLETE data from the database and display it properly; works for
EVERY type of data and EVERY party/account, not just ledger.
"""
import sqlite3

from tools import SQLiteExecutor, DataTools


def _tools(n=500):
    conn = sqlite3.connect(':memory:')
    conn.executescript(
        'CREATE TABLE data (VNo TEXT, VDate_iso TEXT, GlDesc TEXT, GrpDesc TEXT, Catagory TEXT, '
        'Source TEXT, Narration TEXT, LocalDrAmt REAL, LocalCrAmt REAL);'
    )
    rows = []
    # many matching records for one party across every transaction Source
    sources = ['SB', 'CB', 'PB', 'JV', 'OB', 'CN', 'PR', 'OTHER']
    for i in range(n):
        rows.append((str(i), f'2024-01-{(i % 28) + 1:02d}', 'Acme Customer', 'Customer', 'Customer',
                     sources[i % len(sources)], f'n{i}', float(i), float(i % 7)))
    # a non-party / non-ledger account type must also return everything
    for i in range(50):
        rows.append((f'B{i}', '2024-02-01', 'Main Bank', 'Bank', 'Cash', 'CB', 'x', 1.0, 1.0))
    conn.executemany('INSERT INTO data VALUES (?,?,?,?,?,?,?,?,?)', rows)
    conn.commit()
    return DataTools(SQLiteExecutor(conn))


def test_executor_returns_all_rows_no_truncation():
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE data (GlDesc TEXT)')
    conn.executemany('INSERT INTO data VALUES (?)', [('x',) for _ in range(1000)])
    conn.commit()
    ex = SQLiteExecutor(conn)
    r = ex.execute('SELECT * FROM data')           # default would have capped at 200
    assert r.success and len(r.data) == 1000 and r.row_count == 1000 and r.truncated is False
    r2 = ex.execute('SELECT * FROM data', max_rows=5)  # explicit cap is ignored
    assert len(r2.data) == 1000 and r2.truncated is False


def test_match_records_returns_every_matching_record():
    t = _tools(500)
    m = t.match_records(gldesc='Acme Customer').data
    assert m['match_count'] == 500 and len(m['records']) == 500
    # not just ledger: every party/account type
    m2 = t.match_records(gldesc='Main Bank').data
    assert m2['match_count'] == 50 and len(m2['records']) == 50
    # match across any field / no filter returns everything
    assert t.match_records(term='n').data['match_count'] >= 500
    assert t.match_records().data['match_count'] == 550
    # `limit` is intentionally ignored
    assert t.match_records(gldesc='Acme Customer', limit=1).data['match_count'] == 500


def test_ledger_statement_and_trial_balance_not_truncated():
    t = _tools(500)
    ls = t.ledger_statement('Acme Customer', '2024-01-01', '2024-12-31').data
    assert ls['entries_total_count'] == 500 and len(ls['entries']) == 500 and ls['entries_truncated'] is False
    tb = t.trial_balance('2024-12-31', 'ledger').data
    assert tb['rows_truncated'] is False
    assert tb['rows_total_count'] == len(tb['rows']) - 1  # all rows + TOTAL row


def test_ledger_dashboard_exposes_every_raw_record():
    t = _tools(120)
    d = t.ledger_dashboard('Acme Customer').data
    assert d['match_count'] == 120 and len(d['records']) == 120
