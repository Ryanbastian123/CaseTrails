import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import check_data as cd


def sample():
    row = dict.fromkeys(cd.EXPECTED_COLUMNS, "x")
    row.update(trans_date_trans_time="2019-01-01 00:00:18", cc_num="0123",
               merchant="fraud_Shop", amt=10.0, lat=0.0, long=0.0,
               merch_lat=0.0, merch_long=1.0, is_fraud=0, trans_num="a")
    fraud = {**row, "trans_date_trans_time": "2019-01-02 23:00:00",
             "amt": 900.0, "is_fraud": 1, "trans_num": "b"}
    return pd.DataFrame([row, fraud])


def test_distance():
    assert cd.distance_km(0, 0, 0, 0) == 0
    # One degree of longitude at the equator is about 111.2 km.
    assert cd.distance_km(0, 0, 0, 1) == pytest.approx(111.2, abs=0.1)


def test_load_and_structure(tmp_path):
    sample().to_csv(tmp_path / "a.csv")  # writes an unnamed index column
    df = cd.load(tmp_path / "a.csv")
    facts = cd.structure(df)
    assert df["cc_num"].iloc[0] == "0123"  # leading zero kept
    assert (facts["rows"], facts["columns"], facts["fraud payments"]) == (2, 22, 1)
    assert facts["fraud rate"] == "50.000%"


def test_missing_column_is_rejected(tmp_path):
    sample().drop(columns="amt").to_csv(tmp_path / "a.csv")
    with pytest.raises(ValueError, match="amt"):
        cd.load(tmp_path / "a.csv")


def test_main_runs_on_made_up_files(tmp_path, monkeypatch, capsys):
    for name in ("fraudTrain.csv", "fraudTest.csv"):
        sample().to_csv(tmp_path / name)
    monkeypatch.setattr(cd, "DATA_DIR", tmp_path)
    cd.main()
    assert "fraud by category" in capsys.readouterr().out
