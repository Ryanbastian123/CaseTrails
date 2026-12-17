"""Step 5: do the tools give useful evidence on real cases?

Run:  .venv\\Scripts\\python src\\check_tools.py

Runs all four tools on 500 random cases from the tuning period, then compares the
results for real fraud and genuine payments. The labels come from the original
CSV and are used only here, for marking. The tools never see them.
"""
import random
import time
from contextlib import closing

import numpy as np
import pandas as pd

from check_data import DATA_DIR, load
from database import connect_read_only
from features import build_features
from tools import TOOLS

FACTS = {
    "get_spending_history": ["this_amount_vs_average", "this_amount_vs_category_average",
                             "percent_of_earlier_payments_within_1_hour_of_this_time"],
    "check_location": ["km_from_home", "percent_of_earlier_payments_at_least_this_far"],
    "get_recent_activity": ["payments", "total_spent"],
    "find_similar_cases": ["similar_payments", "percent_fraud"],
}


def main():
    df = load(DATA_DIR / "fraudTrain.csv").set_index("trans_num", drop=False)
    features = build_features(df)
    with closing(connect_read_only()) as db:
        cases = [tuple(r) for r in db.execute("SELECT case_id, trans_num FROM cases ORDER BY case_id")]
        sample = random.Random(0).sample(cases, 500)
        rows, seconds, largest_gap = [], {name: [] for name in TOOLS}, 0
        for case_id, trans_num in sample:
            row = {"is_fraud": df.at[trans_num, "is_fraud"]}
            for name, tool in TOOLS.items():
                start = time.perf_counter()
                facts = tool(db, case_id)
                seconds[name].append(time.perf_counter() - start)
                row |= {f"{name}: {fact}": facts.get(fact, np.nan) for fact in FACTS[name]}
            rows.append(row)
            # The tools and the model calculate 24-hour spending separately.
            spent = np.expm1(features.at[trans_num, "log_spent_24h"])
            largest_gap = max(largest_gap, abs(spent - row["get_recent_activity: total_spent"]))

    results = pd.DataFrame(rows)
    print(f"{len(results)} cases: {results['is_fraud'].sum()} fraud, "
          f"{(results['is_fraud'] == 0).sum()} genuine")
    print("\n=== Median result for genuine (0) and fraud (1) ===")
    print(results.groupby("is_fraud").median().T.round(1).to_string())
    print("\n=== Average time per call ===")
    for name, values in seconds.items():
        print(f"{name}: {1000 * np.mean(values):.0f} ms")
    print(f"\nLargest difference from the model's 24-hour spending: ${largest_gap:.2f}")

    share = results["find_similar_cases: percent_fraud"]
    print("\n=== find_similar_cases: how often is it right? ===")
    for low, high in [(0, 10), (10, 50), (50, 90), (90, 100.1)]:
        group = results[(share >= low) & (share < high)]
        print(f"{low}% to {min(high, 100)}% of similar payments were fraud: {len(group)} cases, "
              f"{group['is_fraud'].mean():.0%} really fraud")
    print(f"No similar payments found: {share.isna().sum()} cases")


if __name__ == "__main__":
    main()
