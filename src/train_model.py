"""Step 3: train gradient boosting, choose the case threshold, save both.

Run:  .venv\\Scripts\\python src\\train_model.py

Learns from 2019. Every choice is made on January-June 2020.
fraudTest.csv is not opened.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from check_data import DATA_DIR, load
from features import EXTRA, NUMERIC, build_features
from train_baseline import TUNE_START, at_thresholds, fraud_only_cards, make_baseline

MODEL_PATH = DATA_DIR.parent / "models" / "model.joblib"
MIN_PRECISION = 0.5  # at least half of all cases should be real fraud


def make_boosting(numeric):
    """Trees need no scaling; category names just become code numbers.

    min_samples_leaf and l2_regularization stop the trees from overreacting to
    a handful of payments. Fraud is so rare that training is unstable without them.
    """
    prepare = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), ["category"]),
        ("passthrough", [*numeric, "hour"]),
    )
    return make_pipeline(prepare, HistGradientBoostingClassifier(
        categorical_features=[0], max_iter=300, learning_rate=0.05,
        min_samples_leaf=100, l2_regularization=5, early_stopping=False, random_state=0))


def choose_threshold(y, score, min_precision=MIN_PRECISION):
    """Lowest threshold whose precision is at least min_precision.

    The lowest one catches the most fraud. Fraud below the threshold is lost for
    good, while a false alarm can still be cleared during the investigation.
    """
    precision, _, thresholds = precision_recall_curve(y, score)
    good = thresholds[precision[:-1] >= min_precision]
    if len(good) == 0:
        raise ValueError(f"No threshold reaches precision {min_precision}")
    return float(good.min())


def first_in_burst(df):
    """Frauds with no other fraud on the same card in the 24 hours before."""
    fraud = df[df["is_fraud"] == 1].sort_values(["cc_num", "unix_time"])
    gap = fraud.groupby("cc_num")["unix_time"].diff()
    return fraud.index[gap.isna() | (gap > 24 * 3600)]


def main():
    df = load(DATA_DIR / "fraudTrain.csv")
    X, y = build_features(df), df["is_fraud"].to_numpy()
    tune = (df["time"] >= TUNE_START).to_numpy()
    y_tune = y[tune]
    normal = ~df.loc[tune, "cc_num"].isin(fraud_only_cards(df)).to_numpy()

    candidates = {
        "logistic regression, Step 2 features": make_baseline(),
        "logistic regression, + new features": make_baseline(NUMERIC + EXTRA),
        "gradient boosting, Step 2 features": make_boosting(NUMERIC),
        "gradient boosting, + new features": make_boosting(NUMERIC + EXTRA),
    }
    rows = {}
    for name, model in candidates.items():
        score = model.fit(X[~tune], y[~tune]).predict_proba(X[tune])[:, 1]
        rows[name] = {"without fraud-only cards": average_precision_score(y_tune[normal], score[normal]),
                      "all cards": average_precision_score(y_tune, score)}
    print("=== PR-AUC on tuning data (first column is our main measure) ===")
    print(pd.DataFrame(rows).T.round(3).to_string())
    # `model` and `score` now belong to the last candidate, the one we keep.

    threshold = choose_threshold(y_tune[normal], score[normal])
    print(f"\n=== Chosen case threshold: {threshold:.4f} ===")
    table = [threshold, 0.05, 0.1, 0.3, 0.5]
    print("Without fraud-only cards:")
    print(at_thresholds(y_tune[normal], score[normal], table).to_string())
    print("All cards:")
    print(at_thresholds(y_tune, score, table).to_string())
    days = (df.loc[tune, "time"].max() - TUNE_START).days + 1
    print(f"About {(score >= threshold).sum() / days:.0f} cases per day, "
          f"from {tune.sum() / days:,.0f} payments per day.")

    is_first = df.index[tune].isin(first_in_burst(df))
    is_later = (y_tune == 1) & ~is_first
    print("\n=== Is the first fraud in a burst harder to catch? (all cards) ===")
    for name, group in [("first fraud in 24 hours", is_first), ("later frauds", is_later)]:
        print(f"{name}: {group.sum():,} frauds, {(score[group] >= threshold).mean():.1%} become "
              f"cases, {(score[group] >= 0.5).mean():.1%} score 0.5 or more")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, MODEL_PATH)
    print(f"\nSaved model and threshold to {MODEL_PATH}")


if __name__ == "__main__":
    main()
