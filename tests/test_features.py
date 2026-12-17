import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import HOUR, build_features

START = 1_325_376_000


def payments(rows):
    """rows: list of (card, hours after start, amount)."""
    df = pd.DataFrame(rows, columns=["cc_num", "h", "amt"])
    df["unix_time"] = START + (df["h"] * HOUR).astype(int)
    df["time"] = pd.to_datetime(df["unix_time"], unit="s")
    return df.assign(category="travel", lat=0.0, long=0.0, merch_lat=0.0,
                     merch_long=1.0, is_fraud=0)


def test_values_match_hand_calculation():
    f = build_features(payments([("A", 0, 10), ("A", 0.5, 30), ("A", 10, 40), ("A", 40, 80)]))
    ratio = np.exp(f["log_amt_vs_usual"])
    # Usual = average of EARLIER payments: none, 10, 20, 26.67
    assert ratio.tolist() == pytest.approx([1, 3, 2, 3])
    assert np.expm1(f["log_payments_1h"]).tolist() == pytest.approx([0, 1, 0, 0])
    assert np.expm1(f["log_payments_24h"]).tolist() == pytest.approx([0, 1, 2, 0])


def test_future_payments_never_change_earlier_features():
    rng = np.random.default_rng(0)
    rows = [(rng.choice(["A", "B"]), h, rng.uniform(1, 100)) for h in range(60)]
    full = payments(rows)
    changed = full.copy()
    changed.loc[40:, "amt"] *= 1000
    before = build_features(full)
    pd.testing.assert_frame_equal(before.loc[:39], build_features(changed).loc[:39])
    pd.testing.assert_frame_equal(before.loc[:39], build_features(full.loc[:39]))


def test_same_second_is_not_before():
    f = build_features(payments([("A", 0, 10), ("A", 1, 20), ("A", 1, 500)]))
    assert np.exp(f["log_amt_vs_usual"]).tolist() == pytest.approx([1, 2, 50])


def test_cards_do_not_mix_and_row_order_is_kept():
    df = payments([("B", 5, 100), ("A", 1, 10), ("B", 1, 50), ("A", 2, 10)])
    f = build_features(df)
    assert f.index.tolist() == df.index.tolist()
    assert np.exp(f["log_amt_vs_usual"]).tolist() == pytest.approx([2, 1, 1, 1])


def test_label_is_not_used():
    df = payments([("A", 0, 10), ("A", 1, 20)])
    pd.testing.assert_frame_equal(build_features(df), build_features(df.assign(is_fraud=1)))
    assert "is_fraud" not in build_features(df)


def test_category_usual_and_24h_spending():
    df = payments([("A", 0, 10), ("A", 1, 100), ("A", 2, 20), ("A", 30, 5)])
    df["category"] = ["food", "travel", "food", "food"]
    f = build_features(df)
    # Row 1 has no travel history, so it falls back to the card's usual (10).
    # Row 3 compares with food only: (10 + 20) / 2 = 15.
    assert np.exp(f["log_amt_vs_usual_category"]).tolist() == pytest.approx([1, 10, 2, 1 / 3])
    assert np.expm1(f["log_spent_24h"]).tolist() == pytest.approx([0, 10, 110, 0])
