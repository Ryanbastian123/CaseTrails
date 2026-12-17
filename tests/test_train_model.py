import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from train_model import choose_threshold, first_in_burst


def test_threshold_catches_most_fraud_at_required_precision():
    y = np.array([0, 0, 0, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
    # Flagging from 0.4 gives 2 frauds out of 3. From 0.3 it is 2 of 4 = 50%.
    assert choose_threshold(y, score, 0.5) == 0.3
    assert choose_threshold(y, score, 0.6) == 0.4


def test_impossible_precision_is_reported():
    with pytest.raises(ValueError):
        choose_threshold(np.array([1, 0]), np.array([0.1, 0.9]), 0.9)


def test_first_in_burst():
    df = pd.DataFrame({"cc_num": ["A", "A", "A", "B", "A"],
                       "unix_time": [0, 3600, 200_000, 3600, 100],
                       "is_fraud": [1, 1, 1, 1, 0]})
    assert sorted(first_in_burst(df)) == [0, 2, 3]
