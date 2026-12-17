import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from choose_rules import best_f1_cutoff, counts
from compare import f1_gap, says_fraud
from rules import CUTOFF, approach_a, approach_b


def test_cutoff_with_the_highest_f1_is_chosen():
    # At 0.6: 2 caught, 0 alarms, 1 missed, so F1 = 0.8. At 0.2: 3 caught, 2 alarms, F1 = 0.75.
    assert best_f1_cutoff([1, 1, 0, 0, 1, 0], [0.9, 0.6, 0.5, 0.3, 0.2, 0.1]) == 0.6


def test_counts():
    found = counts([1, 1, 0, 0], [True, False, True, False])
    assert found == {"fraud caught": 1, "false alarms": 1, "precision": 0.5, "recall": 0.5, "F1": 0.5}


def test_a_uses_only_the_cutoff():
    assert approach_a(CUTOFF) == "likely_fraud"
    assert approach_a(CUTOFF - 0.001) == "likely_genuine"


@pytest.mark.parametrize("score, spent, similar, verdict", [
    (0.1, 5.1, 10, "likely_fraud"),       # raised by a rule
    (0.1, 5.0, 10, "likely_genuine"),     # just misses the rule, so the score decides
    (0.9, 2.0, 9.9, "likely_genuine"),    # lowered by a rule
    (0.9, 2.1, 9.9, "likely_fraud"),
    (0.9, None, 0, "likely_fraud"),       # missing fact, so the score decides
])
def test_b_rules(score, spent, similar, verdict):
    assert approach_b(score, {"spent_vs_usual": spent, "percent_fraud": similar}) == verdict


def test_unsure_is_not_a_catch_or_an_alarm_unless_asked():
    verdicts = ["likely_fraud", "unsure", "likely_genuine"]
    assert says_fraud(verdicts).tolist() == [True, False, False]
    assert says_fraud(verdicts, "fraud").tolist() == [True, True, False]


def test_f1_gap():
    y = np.array([1, 0] * 50)
    assert f1_gap(y, y, y) == (0, 0, 0)
    gap, low, high = f1_gap(y, y, np.ones(100))  # perfect against "everything is fraud"
    assert gap == pytest.approx(1 / 3) and 0 < low < gap < high
