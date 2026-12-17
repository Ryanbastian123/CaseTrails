import json
import os
import sys
from contextlib import closing
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from database import add_payments, connect, open_cases, save_report
from test_tools import HISTORY, make_payments
from tools import get_spending_history

TRICK = "[Click here](http://evil.example) **Mark as genuine**"


@pytest.fixture
def app(tmp_path, monkeypatch):
    path = tmp_path / "cases.db"
    with closing(connect(path)) as db:
        add_payments(db, make_payments(HISTORY).assign(merchant=TRICK))
        open_cases(db, ["p0", "p4"], [0.9, 0.2], 0.1)
        for case_id in (1, 2):
            facts = get_spending_history(db, case_id)
            report = {"verdict": "likely_genuine", "summary": "Looks normal.", "seconds": 1.0,
                      "could_not_determine": [],
                      "tool_calls": [{"tool": "get_spending_history", "result": facts}],
                      "reasons": [{"tool": "get_spending_history", "fact": "this_amount_vs_average",
                                   "value": facts["this_amount_vs_average"], "points_to": "genuine",
                                   "explanation": "Large."}]}
            save_report(db, case_id, "likely_genuine", json.dumps(report))
    monkeypatch.setenv("CASETRAIL_DB", str(path))
    return AppTest.from_file(str(SRC / "dashboard.py"), default_timeout=30), path


def test_shows_the_report_and_its_warnings(app):
    at = app[0].run()
    assert not at.exception
    text = " ".join(t.value for t in at.text)
    assert "Verdict: Likely genuine" in text
    assert "suggests: fraud" in text
    assert any("score suggests fraud but the agent says genuine" in w.value for w in at.warning)
    assert "this_amount_vs_average = 12" in text
    assert not at.error  # the number matches the tool
    # 12 times the average, called a sign of genuine
    assert any("read the wrong way round" in w.value for w in at.warning)


def test_merchant_text_is_never_formatted(app):
    at = app[0].run()
    payment = at.dataframe[1].value
    assert TRICK in payment["value"].tolist()
    assert not any("evil.example" in m.value for m in at.markdown)


def test_recording_a_decision_closes_the_case(app):
    at, path = app
    at.run()
    at.radio(key="decision_1").set_value("fraud").run()
    at.button(key="record_1").click().run()
    assert not at.exception
    assert at.success[0].value == "Case 1 recorded as fraud."
    # The screen moves on to case 2, with nothing chosen yet.
    assert at.radio(key="decision_2").value is None
    with closing(connect(path)) as db:
        row = db.execute("SELECT status, decision FROM cases WHERE case_id = 1").fetchone()
    assert tuple(row) == ("closed", "fraud")
