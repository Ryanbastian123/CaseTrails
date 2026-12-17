import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from database import add_outcomes, add_payments, connect, open_cases
from tools import TOOLS, check_location, find_similar_cases, get_recent_activity, get_spending_history

CASE_TIME = pd.Timestamp("2020-02-01 23:00:00")


def make_payments(rows, card="A", prefix="p"):
    """rows: list of (hours relative to the case payment, amount, category)."""
    df = pd.DataFrame(rows, columns=["h", "amt", "category"])
    df["time"] = CASE_TIME + pd.to_timedelta(df["h"], unit="h")
    df["unix_time"] = 1_000_000_000 + (df["h"] * 3600).astype(int)
    df["trans_num"] = [f"{prefix}{i}" for i in range(len(df))]
    return df.assign(cc_num=card, merchant="fraud_Shop", city="X", state="Y",
                     lat=0.0, long=0.0, merch_lat=0.0, merch_long=1.0)


def make_db(rows, outcomes=()):
    """The first row becomes case 1."""
    db = connect(":memory:")
    add_payments(db, make_payments(rows))
    open_cases(db, ["p0"], [0.9], 0.5)
    if outcomes:
        df = pd.DataFrame(outcomes, columns=["amt", "hour", "category", "is_fraud"])
        df["time"] = pd.Timestamp("2019-06-01") + pd.to_timedelta(df["hour"], unit="h")
        add_outcomes(db, df.assign(unix_time=1, trans_num=[f"o{i}" for i in range(len(df))]))
    return db


HISTORY = [(0, 300, "travel"), (-1000, 10, "travel"), (-48, 20, "food"), (-5, 30, "food"), (-2, 40, "food")]


def test_spending_history():
    facts = get_spending_history(make_db(HISTORY), 1)
    assert facts["earlier_payments"] == 4
    assert facts["average_amount"] == 25
    assert facts["this_amount_vs_average"] == 12
    assert facts["percent_of_earlier_payments_this_large"] == 0
    assert facts["earlier_payments_in_this_category"] == 1
    assert facts["this_amount_vs_category_average"] == 30


def test_hours_wrap_around_midnight():
    # The case is at 23:00. A payment at 00:30 is one clock hour away.
    facts = get_spending_history(make_db([(0, 9, "food"), (-22.5, 9, "food"), (-12, 9, "food")]), 1)
    assert facts["percent_of_earlier_payments_within_1_hour_of_this_time"] == 50


def test_location():
    facts = check_location(make_db(HISTORY), 1)
    assert facts["km_from_home"] == facts["usual_km_from_home"] == 111.2
    assert facts["percent_of_earlier_payments_at_least_this_far"] == 100


def test_recent_activity():
    db = make_db(HISTORY)
    facts = get_recent_activity(db, 1)
    assert (facts["payments"], facts["total_spent"]) == (2, 70)
    # Before the last day: $30 over the 976 hours from -1000 to -24.
    assert facts["total_spent_vs_usual"] == round(70 / (30 / (976 / 24)), 1)
    assert [p["hours_before"] for p in facts["latest_payments"]] == [2, 5]
    assert get_recent_activity(db, 1, hours=48)["payments"] == 3
    for bad in (0, 169, "24", 2.5, True):
        with pytest.raises(ValueError):
            get_recent_activity(db, 1, hours=bad)


def test_similar_cases_uses_the_strict_search_when_it_finds_enough():
    good = [(300, 23, "travel", 1)] * 15 + [(310, 0, "travel", 0)] * 5
    ignored = [(300, 23, "food", 0), (100, 23, "travel", 0), (300, 12, "travel", 0), (400, 23, "travel", 0)]
    facts = find_similar_cases(make_db(HISTORY, good + ignored), 1)
    assert (facts["similar_payments"], facts["percent_fraud"]) == (20, 75)
    assert "note" not in facts


def test_similar_cases_widens_then_admits_weak_evidence():
    facts = find_similar_cases(make_db(HISTORY, [(400, 20, "travel", 1)]), 1)
    assert "within 50%" in facts["searched_for"]
    assert facts["similar_payments"] == 1 and "weak evidence" in facts["note"]


@pytest.mark.parametrize("name", TOOLS)
def test_later_and_other_customers_payments_change_nothing(name):
    db = make_db(HISTORY)
    before = TOOLS[name](db, 1)
    later = make_payments([(0, 999, "food"), (0.1, 999, "travel"), (50, 999, "travel")], prefix="later")
    other = make_payments([(-3, 999, "travel")], card="B", prefix="other")
    assert add_payments(db, later) + add_payments(db, other) == 4
    assert TOOLS[name](db, 1) == before


@pytest.mark.parametrize("name", TOOLS)
def test_no_history_unknown_case_and_json(name):
    db = make_db([(0, 300, "travel")])
    facts = TOOLS[name](db, 1)
    assert "note" in facts  # says so instead of inventing a comparison
    json.dumps(facts)       # must be plain data the language model can read
    with pytest.raises(ValueError):
        TOOLS[name](db, 999)
