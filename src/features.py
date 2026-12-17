"""Steps 2-3: turn raw payments into features the model can learn from.

Golden rule: every feature uses only the current payment and payments made on
the same card STRICTLY BEFORE it. The fraud label is never read here.
"""
import numpy as np
import pandas as pd

from check_data import distance_km

HOUR = 3600  # unix_time is in seconds

# Step 2 features, used by the baseline.
NUMERIC = ["log_amt", "log_amt_vs_usual", "km_from_home",
           "log_payments_1h", "log_payments_24h"]
CATEGORICAL = ["category", "hour"]
# Added in Step 3.
EXTRA = ["log_amt_vs_usual_category", "log_spent_24h"]


def past_stats(times, amounts):
    """Look back from each payment in ONE group. `times` must be sorted.

    searchsorted(times, t, "left") counts how many payments happened before t.
    Payments in the same second do not count as "before".
    """
    n_before = np.searchsorted(times, times, side="left")
    n_before_1h = np.searchsorted(times, times - HOUR, side="left")
    n_before_24h = np.searchsorted(times, times - 24 * HOUR, side="left")

    # running_total[k] is the sum of the first k payments, so
    # running_total[n_before] adds up exactly the earlier ones.
    running_total = np.concatenate([[0.0], np.cumsum(amounts)])
    usual = np.full(len(times), np.nan)  # NaN = no history yet
    has_past = n_before > 0
    usual[has_past] = running_total[n_before[has_past]] / n_before[has_past]
    return np.column_stack([
        usual,
        n_before - n_before_1h,
        n_before - n_before_24h,
        running_total[n_before] - running_total[n_before_24h],
    ])


def past_stats_by(df, keys):
    """Run past_stats separately for each group (e.g. each card)."""
    ordered = df.sort_values([*keys, "unix_time"], kind="stable")
    times, amounts = ordered["unix_time"].to_numpy(), ordered["amt"].to_numpy()
    sizes = ordered.groupby(keys, sort=True).size()

    parts, start = [], 0
    for size in sizes:
        parts.append(past_stats(times[start:start + size], amounts[start:start + size]))
        start += size
    return pd.DataFrame(np.vstack(parts), index=ordered.index,
                        columns=["usual", "payments_1h", "payments_24h", "spent_24h"]
                        ).loc[df.index]


def build_features(df):
    """Return one row of features per payment, in the same order as df."""
    card = past_stats_by(df, ["cc_num"])
    in_category = past_stats_by(df, ["cc_num", "category"])

    # No history: assume the amount is normal (ratio 1, so log ratio 0).
    vs_usual = np.log(df["amt"] / card["usual"]).fillna(0.0)
    # No history in this category: fall back to the card's overall usual.
    vs_usual_category = np.log(df["amt"] / in_category["usual"]).fillna(vs_usual)

    # log() squeezes huge values, so a $10,000 payment does not dominate.
    return pd.DataFrame({
        "log_amt": np.log(df["amt"]),
        "log_amt_vs_usual": vs_usual,
        "km_from_home": distance_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"]),
        "log_payments_1h": np.log1p(card["payments_1h"]),
        "log_payments_24h": np.log1p(card["payments_24h"]),
        "log_amt_vs_usual_category": vs_usual_category,
        "log_spent_24h": np.log1p(card["spent_24h"]),
        "category": df["category"],
        "hour": df["time"].dt.hour,
    })
