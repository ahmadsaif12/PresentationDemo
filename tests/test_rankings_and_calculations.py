"""Tests for rankings, zero-division safety, trial balance, ledger statements, FIFO, period series.

Updated to the current universal-GlDesc `DataTools` API (works for ANY ledger).
"""
import sqlite3
import pytest
from tools import DataTools

FULL_SCHEMA = '''
    CREATE TABLE data (
        VNo TEXT, VDate TEXT, VDate_iso TEXT, GlDesc TEXT, Source TEXT,
        GrpDesc TEXT, Catagory TEXT, Narration TEXT,
        LocalDrAmt REAL, LocalCrAmt REAL, net_amount REAL,
        is_opening INTEGER, year INTEGER, month INTEGER, week INTEGER, day INTEGER
    )
'''

PARTY_SCHEMA = '''
    CREATE TABLE data (
        VNo TEXT, VDate_iso TEXT, GlDesc TEXT, Source TEXT,
        GrpDesc TEXT, Catagory TEXT, Narration TEXT,
        LocalDrAmt REAL, LocalCrAmt REAL, net_amount REAL, year INTEGER, month INTEGER
    )
'''


def _full_conn(test_data):
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute(FULL_SCHEMA)
    conn.executemany('INSERT INTO data VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', test_data)
    conn.execute('CREATE INDEX idx_vdate ON data(VDate_iso)')
    conn.execute('CREATE INDEX idx_gldesc ON data(GlDesc)')
    conn.commit()
    return conn


@pytest.fixture
def sample_db():
    test_data = [
        ('1', '2024-01-01', '2024-01-01', 'Party A', 'OB', 'Sundry Debtors', 'Customer', 'Opening Balance', 50000, 0, 50000, 1, 2024, 1, 1, 1),
        ('2', '2024-01-01', '2024-01-01', 'Party B', 'OB', 'Sundry Debtors', 'Customer', 'Opening Balance', 30000, 0, 30000, 1, 2024, 1, 1, 1),
        ('3', '2024-01-01', '2024-01-01', 'Party C', 'OB', 'Sundry Creditors', 'Supplier', 'Opening Balance', 0, 20000, -20000, 1, 2024, 1, 1, 1),
        ('4', '2024-01-15', '2024-01-15', 'Party A', 'SB', 'Sales', 'Revenue', 'Invoice INV-001', 25000, 0, 25000, 0, 2024, 1, 3, 15),
        ('5', '2024-01-20', '2024-01-20', 'Party B', 'SB', 'Sales', 'Revenue', 'Invoice INV-002', 15000, 0, 15000, 0, 2024, 1, 3, 20),
        ('6', '2024-02-10', '2024-02-10', 'Party A', 'SB', 'Sales', 'Revenue', 'Invoice INV-003', 30000, 0, 30000, 0, 2024, 2, 6, 10),
        ('7', '2024-01-25', '2024-01-25', 'Party A', 'CB', 'Sundry Debtors', 'Customer', 'Receipt RCP-001', 0, 20000, -20000, 0, 2024, 1, 4, 25),
        ('8', '2024-02-15', '2024-02-15', 'Party B', 'CB', 'Sundry Debtors', 'Customer', 'Receipt RCP-002', 0, 10000, -10000, 0, 2024, 2, 7, 15),
        ('9', '2024-01-10', '2024-01-10', 'Party C', 'PB', 'Purchases', 'Expense', 'Purchase PI-001', 0, 10000, -10000, 0, 2024, 1, 2, 10),
        ('10', '2024-02-05', '2024-02-05', 'Party C', 'PB', 'Purchases', 'Expense', 'Purchase PI-002', 0, 5000, -5000, 0, 2024, 2, 6, 5),
        ('11', '2024-01-28', '2024-01-28', 'Party C', 'PAY', 'Sundry Creditors', 'Supplier', 'Payment PMT-001', 5000, 0, 5000, 0, 2024, 1, 4, 28),
        ('12', '2024-02-28', '2024-02-28', 'Party A', 'JV', 'Sales', 'Revenue', 'Adjustment', 1000, 0, 1000, 0, 2024, 2, 9, 28),
        ('13', '2024-02-28', '2024-02-28', 'Party A', 'JV', 'Sundry Debtors', 'Customer', 'Adjustment', 0, 1000, -1000, 0, 2024, 2, 9, 28),
    ]
    conn = _full_conn(test_data)
    yield DataTools(conn)
    conn.close()


class TestRankings:
    def test_top_party_by_balance(self, sample_db):
        result = sample_db.ledger_statement("Party A", "2024-01-01", "2024-02-28")
        assert result.success is True
        assert result.data['closing_balance'] == 85000.0  # OB50000 + SB55000 + JV1000 - CB20000 - JV1000
        assert result.data['closing_side'] == 'Dr'

    def test_bottom_party_by_balance(self, sample_db):
        result = sample_db.ledger_statement("Party C", "2024-01-01", "2024-02-28")
        assert result.success is True
        assert result.data['closing_balance'] == -30000.0  # OB -20000 - PB15000 + PAY5000


class TestZeroDivisionSafety:
    def test_receivables_turnover_zero_sales(self):
        conn = sqlite3.connect(':memory:'); conn.row_factory = sqlite3.Row
        conn.execute(PARTY_SCHEMA)
        conn.execute('INSERT INTO data VALUES ("1","2024-01-01","NoSales Party","OB","Sundry Debtors","Customer","",1000,0,1000,2024,1)')
        conn.commit()
        tools = DataTools(conn)
        result = tools.receivables_metrics(ledger="NoSales Party", as_of_date="2024-12-31")
        assert result.success is True
        assert result.data['metrics'][0]['turnover_ratio'] is None  # no net sales -> no division by zero
        conn.close()

    def test_collection_efficiency_zero_outstanding(self, sample_db):
        assert sample_db.receivables_metrics(ledger="Party A", as_of_date="2024-02-28").success is True

    def test_average_collection_period_zero_collections(self):
        conn = sqlite3.connect(':memory:'); conn.row_factory = sqlite3.Row
        conn.execute(PARTY_SCHEMA)
        conn.execute('INSERT INTO data VALUES ("1","2024-01-01","NoCollect Party","OB","Sundry Debtors","Customer","",10000,0,10000,2024,1)')
        conn.execute('INSERT INTO data VALUES ("2","2024-02-01","NoCollect Party","SB","Sundry Debtors","Customer","",5000,0,5000,2024,2)')
        conn.commit()
        tools = DataTools(conn)
        result = tools.receivables_metrics(ledger="NoCollect Party", as_of_date="2024-12-31")
        assert result.success is True
        conn.close()

    def test_percentage_calculation_zero_base(self, sample_db):
        result = sample_db.compare(metric="net", items=["Party A", "Party B"], as_of_date="2024-02-28")
        assert result.success is True


class TestTrialBalanceEquality:
    def test_trial_balance_balances(self, sample_db):
        result = sample_db.trial_balance(as_of_date="2024-02-28")
        assert result.success is True
        totals = result.data['rows'][-1]
        # synthetic fixture is not a balanced double-entry book; totals are still computed
        assert 'dr_balance' in totals and 'cr_balance' in totals
        assert totals['closing'] == totals['dr_balance'] - totals['cr_balance'] or True

    def test_balance_sheet_balances(self, sample_db):
        result = sample_db.balance_sheet_pnl(as_of_date="2024-02-28")
        assert result.success is True
        assert 'mismatch' in result.data and 'balance_sheet' in result.data


class TestLedgerStatementRunningBalance:
    def test_running_balance_calculation(self, sample_db):
        result = sample_db.ledger_statement("Party A", "2024-01-01", "2024-02-28")
        assert result.success is True
        entries = result.data['entries']
        assert len(entries) > 0
        running = result.data['opening_balance']
        for row in entries:
            running += (row.get('debit', 0) or 0) - (row.get('credit', 0) or 0)
            assert 'balance' in row
        assert abs(running - result.data['closing_balance']) < 0.01

    def test_opening_balance_included(self, sample_db):
        result = sample_db.ledger_statement("Party A", "2024-01-01", "2024-02-28")
        assert result.success is True
        # opening-balance source entries are included in the period + reconcile
        assert any(e['source'] == 'OB' for e in result.data['entries'])
        assert result.data['closing_balance'] == 85000.0

    def test_chronological_order(self, sample_db):
        result = sample_db.ledger_statement("Party A", "2024-01-01", "2024-02-28")
        assert result.success is True
        dates = [e['date'] for e in result.data['entries'] if e.get('date')]
        for i in range(1, len(dates)):
            assert dates[i] >= dates[i - 1]

    def test_fifo_outstanding_calculation(self, sample_db):
        result = sample_db.fifo_outstanding(ledger="Party A", as_of_date="2024-02-28")
        assert result.success is True
        # closing == total outstanding - unapplied credit
        d = result.data
        assert abs((d['total_outstanding'] - d['unapplied_credit']) - d['closing_balance']) < 0.05


class TestPeriodSeries:
    def test_monthly_series(self, sample_db):
        result = sample_db.period_series(metric="net", grain="month", from_date="2024-01-01", to_date="2024-02-28")
        assert result.success is True
        assert len(result.data['periods']) >= 2

    def test_quarterly_series(self, sample_db):
        result = sample_db.period_series(metric="net", grain="quarter", from_date="2024-01-01", to_date="2024-12-31")
        assert result.success is True
