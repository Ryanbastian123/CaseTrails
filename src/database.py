"""Steps 4-5: the SQLite database that holds payments, cases and past outcomes.

The agent's tools read from here, so the safest way to hide an answer is to never
store it. Fraud labels exist only in past_outcomes, which accepts 2019 payments
only. Every case is from 2020 or later, so no case's own label can be in here.
"""
import sqlite3
from pathlib import Path

from check_data import DATA_DIR

DB_PATH = DATA_DIR / "casetrail.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS payments (
    trans_num   TEXT PRIMARY KEY,
    cc_num      TEXT NOT NULL,
    unix_time   INTEGER NOT NULL,   -- used for "before this payment"
    time        TEXT NOT NULL,      -- used for display and hour of day
    merchant    TEXT NOT NULL,
    category    TEXT NOT NULL,
    amt         REAL NOT NULL,
    city        TEXT NOT NULL,
    state       TEXT NOT NULL,
    lat         REAL NOT NULL,      -- customer's home
    long        REAL NOT NULL,
    merch_lat   REAL NOT NULL,
    merch_long  REAL NOT NULL
);
-- Makes "this card's payments before time t" fast.
CREATE INDEX IF NOT EXISTS payments_by_card ON payments (cc_num, unix_time);

CREATE TABLE IF NOT EXISTS cases (
    case_id     INTEGER PRIMARY KEY,
    trans_num   TEXT NOT NULL UNIQUE REFERENCES payments (trans_num),
    score       REAL NOT NULL,
    threshold   REAL NOT NULL,      -- the threshold in use when it was opened
    status      TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'investigated', 'closed')),
    opened_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    verdict     TEXT CHECK (verdict IN ('likely_fraud', 'likely_genuine', 'unsure')),
    report      TEXT,               -- the agent's full report, as JSON
    decision    TEXT CHECK (decision IN ('fraud', 'genuine')),
    decided_at  TEXT,
    -- A case is closed exactly when a person has decided.
    CHECK ((status = 'closed') = (decision IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS past_outcomes (
    trans_num   TEXT PRIMARY KEY,
    unix_time   INTEGER NOT NULL,
    time        TEXT NOT NULL CHECK (time < '2020-01-01'),
    category    TEXT NOT NULL,
    amt         REAL NOT NULL,
    hour        INTEGER NOT NULL,
    is_fraud    INTEGER NOT NULL CHECK (is_fraud IN (0, 1))
);
CREATE INDEX IF NOT EXISTS outcomes_by_amount ON past_outcomes (category, amt);
"""

PAYMENT_COLUMNS = ["trans_num", "cc_num", "unix_time", "time", "merchant", "category",
                   "amt", "city", "state", "lat", "long", "merch_lat", "merch_long"]


def connect(path=DB_PATH):
    """Open the database, creating the tables if they do not exist."""
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row  # lets us write row["amt"]
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    return db


def connect_read_only(path=DB_PATH):
    """Open the database for the agent's tools. SQLite itself refuses any change."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def add_payments(db, df):
    """Store payments, skipping any already there. Returns how many were added."""
    rows = df.assign(
        time=df["time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        # Every merchant starts with "fraud_", even genuine ones (see Step 1).
        merchant=df["merchant"].str.removeprefix("fraud_"),
    )[PAYMENT_COLUMNS]
    marks = ", ".join("?" * len(PAYMENT_COLUMNS))
    return _insert(db, f"INSERT INTO payments ({', '.join(PAYMENT_COLUMNS)}) VALUES ({marks}) "
                       "ON CONFLICT (trans_num) DO NOTHING",
                   zip(*(rows[c].tolist() for c in PAYMENT_COLUMNS)))


def add_outcomes(db, df):
    """Store the known outcomes of old payments. Payments from 2020 are rejected."""
    rows = zip(df["trans_num"], df["unix_time"].tolist(),
               df["time"].dt.strftime("%Y-%m-%d %H:%M:%S"), df["category"],
               df["amt"].tolist(), df["time"].dt.hour.tolist(), df["is_fraud"].tolist())
    return _insert(db, "INSERT INTO past_outcomes VALUES (?, ?, ?, ?, ?, ?, ?) "
                       "ON CONFLICT (trans_num) DO NOTHING", rows)


def open_cases(db, trans_nums, scores, threshold):
    """Open one case per payment scoring at or above the threshold.

    A payment that already has a case is skipped, so running this again never
    duplicates a case or overwrites a report or a human decision.
    """
    rows = [(t, float(s), float(threshold))
            for t, s in zip(trans_nums, scores) if s >= threshold]
    return _insert(db, "INSERT INTO cases (trans_num, score, threshold) VALUES (?, ?, ?) "
                       "ON CONFLICT (trans_num) DO NOTHING", rows)


def save_report(db, case_id, verdict, report_json):
    """Store the agent's report. A case a person has closed is never changed."""
    with db:
        done = db.execute(
            "UPDATE cases SET verdict = ?, report = ?, status = 'investigated' "
            "WHERE case_id = ? AND status != 'closed'", (verdict, report_json, case_id))
    return done.rowcount == 1


def decide(db, case_id, decision):
    """Record a person's final decision and close the case. It cannot be changed later.

    A person may decide without the agent, so open cases can be decided too.
    """
    with db:
        done = db.execute(
            "UPDATE cases SET decision = ?, decided_at = CURRENT_TIMESTAMP, status = 'closed' "
            "WHERE case_id = ? AND status != 'closed'", (decision, case_id))
    return done.rowcount == 1


def _insert(db, sql, rows):
    before = db.total_changes
    with db:  # all rows are saved together, or none are
        db.executemany(sql, rows)
    return db.total_changes - before
