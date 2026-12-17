"""Step 4: score payments and open a case for each suspicious one.

Run:  .venv\\Scripts\\python src\\open_cases.py

Scores January-June 2020, the tuning period. We build and improve the agent on
these cases. fraudTest.csv stays closed until the final comparison in Step 7.
"""
from contextlib import closing

import joblib

from check_data import DATA_DIR, load
from database import DB_PATH, add_outcomes, add_payments, connect, open_cases
from features import build_features
from train_baseline import TUNE_START
from train_model import MODEL_PATH


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model. Run src\\train_model.py first.")
    saved = joblib.load(MODEL_PATH)
    df = load(DATA_DIR / "fraudTrain.csv")

    # Features need each card's full history, but only 2020 payments are scored.
    recent = df["time"] >= TUNE_START
    score = saved["model"].predict_proba(build_features(df)[recent])[:, 1]

    with closing(connect()) as db:
        print(f"Payments added: {add_payments(db, df):,}")
        print(f"2019 outcomes added: {add_outcomes(db, df[~recent]):,}")
        new = open_cases(db, df.loc[recent, "trans_num"], score, saved["threshold"])
        total = db.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        print(f"Payments scored: {recent.sum():,}")
        print(f"New cases opened: {new:,} (threshold {saved['threshold']:.4f})")
        print(f"Cases in the database: {total:,}")

        print("\nA few cases:")
        for row in db.execute("""
                SELECT case_id, status, score, time, amt, category, merchant
                FROM cases JOIN payments USING (trans_num)
                ORDER BY case_id LIMIT 5"""):
            print(f"  #{row['case_id']} {row['status']}  score {row['score']:.3f}  {row['time']}"
                  f"  ${row['amt']:,.2f}  {row['category']}  {row['merchant']}")
    print(f"\nDatabase: {DB_PATH}")


if __name__ == "__main__":
    main()
