import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from database import add_outcomes, add_payments, connect, connect_read_only, decide, open_cases, save_report


@pytest.fixture
def db():
    connection = connect(":memory:")
    df = pd.DataFrame({
        "trans_num": ["a", "b", "c"], "cc_num": "01", "unix_time": [1, 2, 3],
        "time": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "merchant": "fraud_Shop", "category": "travel", "amt": 5.0, "city": "X",
        "state": "Y", "lat": 0.0, "long": 0.0, "merch_lat": 0.0, "merch_long": 0.0,
        "is_fraud": 1,
    })
    assert add_payments(connection, df) == 3
    assert add_payments(connection, df) == 0  # a second load adds nothing
    yield connection
    connection.close()


def test_only_scores_at_or_above_threshold_become_cases(db):
    assert open_cases(db, ["a", "b", "c"], [0.1, 0.5, 0.9], 0.5) == 2
    found = db.execute("SELECT trans_num, status FROM cases ORDER BY case_id").fetchall()
    assert [tuple(r) for r in found] == [("b", "open"), ("c", "open")]


def test_running_twice_keeps_the_human_decision(db):
    open_cases(db, ["a"], [0.9], 0.5)
    db.execute("UPDATE cases SET status = 'closed', decision = 'genuine'")
    assert open_cases(db, ["a", "b"], [0.7, 0.8], 0.5) == 1
    row = db.execute("SELECT score, decision FROM cases WHERE trans_num = 'a'").fetchone()
    assert tuple(row) == (0.9, "genuine")


def test_labels_exist_only_in_past_outcomes(db):
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    with_label = [t for t in tables
                  if "is_fraud" in [c["name"] for c in db.execute(f"PRAGMA table_info({t})")]]
    assert with_label == ["past_outcomes"]
    # The misleading merchant prefix is gone too.
    assert db.execute("SELECT DISTINCT merchant FROM payments").fetchone()[0] == "Shop"


@pytest.mark.parametrize("change", [
    "status = 'banana'",
    "status = 'closed'",                          # closed without a decision
    "decision = 'fraud'",                         # decided but still open
    "status = 'closed', decision = 'maybe'",
    "verdict = 'definitely_fraud'",
])
def test_invalid_updates_are_rejected(db, change):
    open_cases(db, ["a"], [0.9], 0.5)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(f"UPDATE cases SET {change}")


def test_2020_outcomes_are_rejected(db):
    df = pd.DataFrame({"trans_num": ["old", "new"], "unix_time": [1, 2],
                       "time": pd.to_datetime(["2019-12-31 23:59:59", "2020-01-01 00:00:00"]),
                       "category": "travel", "amt": 5.0, "is_fraud": 1})
    assert add_outcomes(db, df[:1]) == 1
    with pytest.raises(sqlite3.IntegrityError):
        add_outcomes(db, df[1:])


def test_read_only_connection_refuses_changes(tmp_path):
    connect(tmp_path / "my cases.db").close()
    reader = connect_read_only(tmp_path / "my cases.db")
    assert reader.execute("SELECT COUNT(*) FROM cases").fetchone()[0] == 0
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.execute("DELETE FROM cases")
    reader.close()


def test_case_needs_a_real_payment(db):
    with pytest.raises(sqlite3.IntegrityError):
        open_cases(db, ["missing"], [0.9], 0.5)


def test_a_decision_closes_the_case_for_good(db):
    open_cases(db, ["a"], [0.9], 0.5)
    assert decide(db, 1, "fraud")
    assert not decide(db, 1, "genuine")             # cannot be changed
    assert not save_report(db, 1, "unsure", "{}")   # nor can the report
    row = db.execute("SELECT status, decision, decided_at, verdict FROM cases").fetchone()
    assert (row["status"], row["decision"], row["verdict"]) == ("closed", "fraud", None)
    assert row["decided_at"] is not None


def test_only_fraud_or_genuine_can_be_decided(db):
    open_cases(db, ["a"], [0.9], 0.5)
    with pytest.raises(sqlite3.IntegrityError):
        decide(db, 1, "maybe")
