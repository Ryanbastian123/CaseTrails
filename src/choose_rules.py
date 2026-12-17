"""Step 7, part 1: fix approaches A and B on the practice cases.

Run:  .venv\\Scripts\\python src\\choose_rules.py

Uses only January-June 2020. fraudTest.csv is not opened. The chosen values are
then written into rules.py by hand, and stay fixed for the final comparison.
"""
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from check_data import DATA_DIR
from database import connect_read_only
from tools import find_similar_cases, get_recent_activity

FACTS_PATH = DATA_DIR / "practice_facts.csv"


def best_f1_cutoff(y, score):
    """The cut-off with the highest F1, which balances precision and recall."""
    precision, recall, cutoffs = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[f1[:-1].argmax()])


def counts(y, says_fraud):
    """Fraud caught, false alarms, precision, recall and F1."""
    y, says_fraud = np.asarray(y) == 1, np.asarray(says_fraud, dtype=bool)
    caught, alarms = int((y & says_fraud).sum()), int((~y & says_fraud).sum())
    flagged, frauds = caught + alarms, int(y.sum())
    return {"fraud caught": caught, "false alarms": alarms,
            "precision": caught / flagged if flagged else 0.0,
            "recall": caught / frauds if frauds else 0.0,
            "F1": 2 * caught / (flagged + frauds) if flagged + frauds else 0.0}


def practice_facts():
    """Score, label and the two strongest facts for every practice case."""
    if FACTS_PATH.exists():
        return pd.read_csv(FACTS_PATH)
    labels = pd.read_csv(DATA_DIR / "fraudTrain.csv", usecols=["trans_num", "is_fraud"])
    labels = labels.set_index("trans_num")["is_fraud"]
    with closing(connect_read_only()) as db:
        rows = [{"case_id": c["case_id"], "score": c["score"], "is_fraud": labels[c["trans_num"]],
                 "spent_vs_usual": get_recent_activity(db, c["case_id"]).get("total_spent_vs_usual"),
                 "percent_fraud": find_similar_cases(db, c["case_id"]).get("percent_fraud")}
                for c in db.execute("SELECT case_id, trans_num, score FROM cases ORDER BY case_id").fetchall()]
    facts = pd.DataFrame(rows)
    facts.to_csv(FACTS_PATH, index=False)
    return facts


def main():
    facts = practice_facts()
    y, score = facts["is_fraud"], facts["score"]
    spent, similar = facts["spent_vs_usual"], facts["percent_fraud"]
    cutoff = best_f1_cutoff(y, score)
    print(f"{len(facts):,} practice cases, {y.sum():,} fraud")
    print(f"A's cut-off: {cutoff:.4f}")

    above = score >= cutoff
    raises = {"none": above & False,
              "similar >= 10 and spent > 5": (similar >= 10) & (spent > 5),
              "similar >= 50 and spent > 5": (similar >= 50) & (spent > 5),
              "similar >= 90": similar >= 90}
    lowers = {"none": above & False,
              "similar < 10 and spent <= 2": (similar < 10) & (spent <= 2),
              "similar < 10 and spent <= 1": (similar < 10) & (spent <= 1)}
    rows = [{"raise to fraud if": up, "lower to genuine if": down,
             **counts(y, (above | raises[up]) & ~lowers[down])} for up in raises for down in lowers]
    print(pd.DataFrame(rows).sort_values("F1", ascending=False).round(4).to_string(index=False))

    print("\nCases each rule would change, and how many of them are fraud:")
    for name, rule, changed in [*((f"raise: {k}", v, ~above & v) for k, v in raises.items()),
                                *((f"lower: {k}", v, above & v) for k, v in lowers.items())]:
        print(f"  {name}: {changed.sum()} cases, {int(y[changed].sum())} fraud")


if __name__ == "__main__":
    main()
