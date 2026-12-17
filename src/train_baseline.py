"""Step 2: train and measure the logistic regression baseline.

Run:  .venv\\Scripts\\python src\\train_baseline.py

Learns from 2019, measured on January-June 2020. fraudTest.csv is not opened.
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from check_data import DATA_DIR, load
from features import CATEGORICAL, NUMERIC, build_features

TUNE_START = pd.Timestamp("2020-01-01")


def make_baseline(numeric=NUMERIC):
    """Scale the numbers, give each category and hour its own 0/1 column, fit."""
    prepare = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        verbose_feature_names_out=False,
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


def fraud_only_cards(df):
    """Cards whose every payment is fraud: a simulator quirk. Reporting only."""
    share = df.groupby("cc_num")["is_fraud"].mean()
    return set(share[share == 1].index)


def at_thresholds(y, score, thresholds):
    rows = []
    for t in thresholds:
        flagged = score >= t
        rows.append({"threshold": t, "flagged": int(flagged.sum()),
                     "fraud caught": int((flagged & (y == 1)).sum()),
                     "false alarms": int((flagged & (y == 0)).sum()),
                     "precision": precision_score(y, flagged, zero_division=0),
                     "recall": recall_score(y, flagged)})
    return pd.DataFrame(rows).set_index("threshold").round(3)


def main():
    df = load(DATA_DIR / "fraudTrain.csv")
    X, y = build_features(df), df["is_fraud"].to_numpy()
    tune = (df["time"] >= TUNE_START).to_numpy()
    print(f"Train: {(~tune).sum():,} payments, {y[~tune].sum():,} fraud (2019)")
    print(f"Tune:  {tune.sum():,} payments, {y[tune].sum():,} fraud (Jan-Jun 2020)")

    model = make_baseline().fit(X[~tune], y[~tune])
    score, y_tune = model.predict_proba(X[tune])[:, 1], y[tune]

    normal = ~df.loc[tune, "cc_num"].isin(fraud_only_cards(df)).to_numpy()
    rankings = {"random guessing": None,
                "amount alone": X.loc[tune, "log_amt"].to_numpy(),
                "logistic regression": score}
    print("\n=== PR-AUC on tuning data (higher is better, 1.0 is perfect) ===")
    print(pd.DataFrame({
        label: {name: y_tune[keep].mean() if s is None
                else average_precision_score(y_tune[keep], s[keep])
                for name, s in rankings.items()}
        for label, keep in [("all cards", np.ones(len(y_tune), bool)),
                            ("without fraud-only cards", normal)]
    }).round(3).to_string())
    print(f"Fraud-only cards hold {y_tune[~normal].sum():,} of the "
          f"{y_tune.sum():,} frauds in the tuning data.")

    print("\n=== Example thresholds, all cards (we choose one in Step 3) ===")
    print(at_thresholds(y_tune, score, [0.05, 0.1, 0.2, 0.3, 0.5]).to_string())

    names = model[0].get_feature_names_out()
    weights = pd.Series(model[-1].coef_[0], index=names).sort_values(ascending=False)
    print("\n=== Weights: above 0 pushes towards fraud, below 0 towards genuine ===")
    print("Number features (scaled, so comparable with each other):")
    print(weights[NUMERIC].round(2).to_string())
    print("Strongest category and hour columns:")
    others = weights.drop(NUMERIC)
    print(pd.concat([others.head(6), others.tail(4)]).round(2).to_string())


if __name__ == "__main__":
    main()
