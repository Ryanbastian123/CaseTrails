"""Step 6: measure the agent on random cases from the tuning period.

Run:  .venv\\Scripts\\python src\\check_agent.py 40

This is practice, used to improve the agent. The fair comparison is Step 7.
The labels come from the original CSV and are used only here, for marking.
"""
import json
import random
import sys
from collections import Counter
from contextlib import closing

import pandas as pd

from agent import investigate
from check_data import DATA_DIR
from database import connect_read_only


def misread(reason):
    """Is the number right but clearly read the wrong way round?"""
    fact, value, side = reason["fact"], reason["value"], reason["points_to"]
    if fact in ("this_amount_vs_average", "this_amount_vs_category_average"):
        return (value < 1 and side == "fraud") or (value > 3 and side == "genuine")
    if fact == "total_spent_vs_usual":
        return (value < 1 and side == "fraud") or (value > 5 and side == "genuine")
    if fact == "percent_fraud":
        return (value < 1 and side == "fraud") or (value > 50 and side == "genuine")
    return False


def check(case_ids_and_labels, db):
    results = []
    for number, (case_id, is_fraud) in enumerate(case_ids_and_labels, 1):
        report = investigate(db, case_id)
        results.append({"case_id": case_id, "is_fraud": int(is_fraud), **report})
        print(f"{number}. case {case_id}: {report['verdict']} "
              f"(really {'fraud' if is_fraud else 'genuine'})", flush=True)
    return results


def summarise(results):
    n = len(results)
    verdicts = Counter((r["is_fraud"], r["verdict"]) for r in results)
    reasons = [x for r in results for x in r["reasons"]]
    print(f"\n{n} cases")
    print(pd.DataFrame({v: {"really fraud": verdicts[1, v], "really genuine": verdicts[0, v]}
                        for v in ("likely_fraud", "likely_genuine", "unsure")}).to_string())
    print(f"First report accepted: {sum(not r['rejected_attempts'] for r in results)} of {n}")
    print(f"Failed twice, so marked unsure: {sum(not r['valid'] for r in results)}")
    print(f"Clearly misread numbers: {sum(map(misread, reasons))} of {len(reasons)} reasons")
    print(f"Average tool calls: {sum(len(r['tool_calls']) for r in results) / n:.1f}")
    print(f"Average time: {sum(r['seconds'] for r in results) / n:.1f} seconds")


def sample_cases(db, n, seed):
    labels = pd.read_csv(DATA_DIR / "fraudTrain.csv", usecols=["trans_num", "is_fraud"])
    labels = labels.set_index("trans_num")["is_fraud"]
    cases = db.execute("SELECT case_id, trans_num FROM cases ORDER BY case_id").fetchall()
    return [(c["case_id"], labels[c["trans_num"]]) for c in random.Random(seed).sample(cases, n)]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    with closing(connect_read_only()) as db:
        results = check(sample_cases(db, n, seed), db)
    summarise(results)
    path = DATA_DIR.parent / "results" / f"agent_check_{n}_seed{seed}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
