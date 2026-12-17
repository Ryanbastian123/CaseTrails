"""Step 7, part 2: compare the three approaches on 200 flagged test cases.

Run:  .venv\\Scripts\\python src\\compare.py

This is the only script that scores fraudTest.csv, and it is meant to run ONCE.
Everything it uses (model, threshold, A's cut-off, B's rules, C's agent) was fixed
first. Each answer is saved straight away and never recomputed, so running it
again continues after a crash, or just prints the saved results.
"""
import json
import random
import time
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from agent import evidence_problems, investigate, Report
from check_agent import misread
from check_data import DATA_DIR, load
from choose_rules import counts
from database import add_outcomes, add_payments, connect, connect_read_only, open_cases
from features import build_features
from rules import approach_a, approach_b, rule_facts
from train_baseline import TUNE_START, fraud_only_cards
from train_model import MODEL_PATH

RESULTS = DATA_DIR.parent / "results"
TEST_DB = DATA_DIR / "test_cases.db"  # separate, so test cases never mix with practice ones
SAMPLE_PATH = RESULTS / "comparison_cases.json"
ANSWERS_PATH = RESULTS / "comparison_answers.jsonl"
N_CASES, SEED = 200, 7


def prepare():
    """Score the test file, open its cases, and pick 200 of them at random."""
    saved = joblib.load(MODEL_PATH)
    train, test = load(DATA_DIR / "fraudTrain.csv"), load(DATA_DIR / "fraudTest.csv")
    if test["unix_time"].min() <= train["unix_time"].max():
        raise SystemExit("The test file does not start after the training file.")
    # Test payments need each card's earlier history, so features see both files.
    df = pd.concat([train, test], ignore_index=True)
    is_test = np.arange(len(df)) >= len(train)
    test = df[is_test]
    score = saved["model"].predict_proba(build_features(df)[is_test])[:, 1]

    with closing(connect(TEST_DB)) as db:
        add_payments(db, df)
        add_outcomes(db, df[df["time"] < TUNE_START])
        open_cases(db, test["trans_num"], score, saved["threshold"])
        cases = db.execute("SELECT case_id, trans_num, score FROM cases ORDER BY case_id").fetchall()

    y = test["is_fraud"].to_numpy()
    odd = test["cc_num"].isin(fraud_only_cards(df)).to_numpy()
    model = {name: {"payments": int(keep.sum()), "frauds": int(y[keep].sum()),
                    "cases": int((score[keep] >= saved["threshold"]).sum()),
                    "PR-AUC": average_precision_score(y[keep], score[keep]),
                    **counts(y[keep], score[keep] >= saved["threshold"])}
             for name, keep in [("all cards", np.ones(len(y), bool)), ("without fraud-only cards", ~odd)]}
    info = test.assign(odd=odd).set_index("trans_num")
    sample = [{"case_id": c["case_id"], "trans_num": c["trans_num"], "score": c["score"],
               "is_fraud": int(info.at[c["trans_num"], "is_fraud"]),
               "fraud_only_card": bool(info.at[c["trans_num"], "odd"])}
              for c in random.Random(SEED).sample(cases, N_CASES)]
    SAMPLE_PATH.write_text(json.dumps({"model_on_test": model, "cases": sample}, indent=1), encoding="utf-8")


def read_answers():
    if not ANSWERS_PATH.exists():
        return []
    return [json.loads(line) for line in ANSWERS_PATH.read_text(encoding="utf-8").splitlines()]


def answer_cases(sample):
    """Run A, B and C on each case that has no saved answer yet."""
    done = {a["case_id"] for a in read_answers()}
    todo = [c for c in sample if c["case_id"] not in done]
    if not todo:
        return
    with closing(connect_read_only()) as practice:
        investigate(practice, 4)  # loads the model, so loading does not count as case time
    with closing(connect_read_only(TEST_DB)) as db, ANSWERS_PATH.open("a", encoding="utf-8") as out:
        for case in todo:
            start = time.perf_counter()
            facts = rule_facts(db, case["case_id"])
            b = approach_b(case["score"], facts)
            b_seconds = time.perf_counter() - start
            report = investigate(db, case["case_id"])
            out.write(json.dumps({"case_id": case["case_id"], "A": approach_a(case["score"]),
                                  "B": b, "B_facts": facts, "B_seconds": b_seconds,
                                  "C": report["verdict"], "C_report": report}) + "\n")
            out.flush()
            # No verdicts or labels here, so nobody is tempted to adjust anything halfway.
            print(f"case {case['case_id']} done in {report['seconds']} s", flush=True)


def says_fraud(verdicts, unsure_as="genuine"):
    """Treating unsure as genuine also gives the locked rule: it is neither a catch nor an alarm."""
    return np.array([v == "likely_fraud" or (v == "unsure" and unsure_as == "fraud") for v in verdicts])


def f1_gap(y, first, second, rounds=10_000):
    """F1 of first minus second, with a 95% range from resampling the same cases for both."""
    y, first, second = (np.asarray(v, dtype=bool) for v in (y, first, second))
    picks = np.random.default_rng(0).integers(0, len(y), (rounds, len(y)))

    def f1(says, rows):
        caught = (says[rows] & y[rows]).sum(axis=-1)
        return 2 * caught / np.maximum(says[rows].sum(axis=-1) + y[rows].sum(axis=-1), 1)

    everyone = np.arange(len(y))
    low, high = np.percentile(f1(first, picks) - f1(second, picks), [2.5, 97.5])
    return f1(first, everyone) - f1(second, everyone), low, high


def show_results(saved, answers):
    by_id = {a["case_id"]: a for a in answers}
    cases = pd.DataFrame(saved["cases"])
    for name in "ABC":
        cases[name] = [by_id[i][name] for i in cases["case_id"]]
    print("=== The ML model on the whole test file ===")
    print(pd.DataFrame(saved["model_on_test"]).round(4).to_string())

    for title, group in [("all 200 cases", cases), ("without fraud-only cards", cases[~cases["fraud_only_card"]])]:
        y = group["is_fraud"]
        print(f"\n=== {title}: {len(group)} cases, {y.sum()} fraud, {(y == 0).sum()} genuine ===")
        rows = {}
        for name in "ABC":
            unsure = group[name] == "unsure"
            rows[name] = {**counts(y, says_fraud(group[name])), "unsure": unsure.sum(),
                          "unsure, really fraud": (unsure & (y == 1)).sum()}
            if unsure.any():
                rows[f"{name}, unsure as fraud"] = counts(y, says_fraud(group[name], "fraud"))
        print(pd.DataFrame(rows).T.round(3).to_string())
        for treat in ("genuine", "fraud"):
            for first, second in ["CA", "CB", "BA"]:
                gap, low, high = f1_gap(y, says_fraud(group[first], treat), says_fraud(group[second], treat))
                print(f"F1 of {first} minus {second}, unsure as {treat}: {gap:+.3f} (95% range {low:+.3f} to {high:+.3f})")

    reports = [a["C_report"] for a in answers]
    reasons = [r for report in reports for r in report["reasons"]]
    wrong_values = sum(len(evidence_problems(Report(**r), r["tool_calls"])) for r in reports if r["valid"])
    seconds = np.array([r["seconds"] for r in reports])
    print("\n=== Evidence and time ===")
    print(f"Reports accepted first time: {sum(not r['rejected_attempts'] for r in reports)}, "
          f"failed twice: {sum(not r['valid'] for r in reports)}")
    print(f"Reasons whose number does not match the tool result: {wrong_values} of {len(reasons)}")
    print(f"Reasons clearly read the wrong way: {sum(map(misread, reasons))} of {len(reasons)}, "
          f"in {sum(any(map(misread, r['reasons'])) for r in reports)} reports")
    print(f"Average tool calls: {np.mean([len(r['tool_calls']) for r in reports]):.1f}")
    # Median, because a laptop going to sleep mid-case adds hours to that one case.
    print(f"Median time per case: B {1000 * np.median([a['B_seconds'] for a in answers]):.0f} ms, "
          f"C {np.median(seconds):.1f} s. A only compares two numbers.")
    print(f"Cases interrupted by sleep (over 10 minutes): {(seconds > 600).sum()}")


def main():
    # Also rebuilds the test database on a new computer. The fixed seed picks the same
    # 200 cases, and saved answers are never recomputed.
    if not SAMPLE_PATH.exists() or not TEST_DB.exists():
        prepare()
    saved = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    answer_cases(saved["cases"])
    show_results(saved, read_answers())


if __name__ == "__main__":
    main()
