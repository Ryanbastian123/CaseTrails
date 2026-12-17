"""Step 1: check the raw data before relying on it.

Run:  .venv\\Scripts\\python src\\check_data.py

fraudTest.csv is our final exam, so here we only check its structure (columns,
rows, dates, fraud rate). We look for fraud PATTERNS in fraudTrain.csv only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXPECTED_COLUMNS = {
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "first",
    "last", "gender", "street", "city", "state", "zip", "lat", "long",
    "city_pop", "job", "dob", "trans_num", "unix_time", "merch_lat",
    "merch_long", "is_fraud",
}


def load(path):
    """Read one CSV. Card numbers are identifiers, so keep them as text."""
    df = pd.read_csv(path, dtype={"cc_num": str, "zip": str})
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{Path(path).name} is missing columns: {sorted(missing)}")
    df["time"] = pd.to_datetime(df["trans_date_trans_time"])
    return df


def distance_km(lat1, lon1, lat2, lon2):
    """Haversine formula: straight-line distance over the Earth's surface."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def structure(df):
    """Basic facts that are safe to look at for both files."""
    return {
        "rows": len(df),
        "columns": len(df.columns) - 1,  # do not count our own "time" column
        "customers (cards)": df["cc_num"].nunique(),
        "merchants": df["merchant"].nunique(),
        "first payment": df["time"].min(),
        "last payment": df["time"].max(),
        "fraud payments": int(df["is_fraud"].sum()),
        "fraud rate": f"{df['is_fraud'].mean():.3%}",
        "missing values": int(df.isna().sum().sum()),
        "repeated trans_num": int(df["trans_num"].duplicated().sum()),
        "amounts <= 0": int((df["amt"] <= 0).sum()),
        "labels other than 0/1": int((~df["is_fraud"].isin([0, 1])).sum()),
        "sorted by time": bool(df["time"].is_monotonic_increasing),
        "merchants starting 'fraud_'": f"{df['merchant'].str.startswith('fraud_').mean():.1%}",
    }


def fraud_rate_by(df, key):
    """Payments, frauds and fraud rate (%) for each value of key."""
    out = df.groupby(key)["is_fraud"].agg(payments="size", frauds="sum")
    out["fraud_rate_%"] = (100 * out["frauds"] / out["payments"]).round(3)
    return out


def show(title, value):
    print(f"\n=== {title} ===")
    print(value.to_string())


def main():
    paths = [DATA_DIR / "fraudTrain.csv", DATA_DIR / "fraudTest.csv"]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        raise SystemExit(f"Missing {absent}. Put them in {DATA_DIR}")
    train, test = (load(p) for p in paths)

    show("STRUCTURE", pd.DataFrame({"fraudTrain": structure(train),
                                    "fraudTest": structure(test)}))
    show("DO THE FILES OVERLAP?", pd.Series({
        "test starts after train ends": test["time"].min() > train["time"].max(),
        "payments in both files": len(set(train["trans_num"]) & set(test["trans_num"])),
        "test cards never seen in train": len(set(test["cc_num"]) - set(train["cc_num"])),
    }))

    # Everything below uses fraudTrain only.
    train["km_from_home"] = distance_km(train["lat"], train["long"],
                                        train["merch_lat"], train["merch_long"])
    by_label = train.groupby("is_fraud")
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    show("TRAIN: amount, genuine (0) vs fraud (1)", by_label["amt"].quantile(quantiles).unstack().round(2))
    show("TRAIN: km from home, genuine (0) vs fraud (1)", by_label["km_from_home"].quantile(quantiles).unstack().round(1))
    show("TRAIN: fraud by hour of day", fraud_rate_by(train, train["time"].dt.hour.rename("hour")))
    show("TRAIN: fraud by category", fraud_rate_by(train, "category").sort_values("fraud_rate_%", ascending=False))
    show("TRAIN: fraud by month", fraud_rate_by(train, train["time"].dt.strftime("%Y-%m").rename("month")))
    show("TRAIN: payments per card", train.groupby("cc_num").size().describe().round(1))


if __name__ == "__main__":
    main()
