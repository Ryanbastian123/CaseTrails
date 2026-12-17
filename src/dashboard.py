"""Step 8: the screen where a person reviews cases and makes the final decision.

Run:  .venv\\Scripts\\streamlit run src\\dashboard.py

Step 7 found the score alone was more accurate than the agent. So the screen shows
the score's suggestion first, and the agent's report as evidence to check, not as
the answer. Every piece of text from the data or the agent is shown as plain text,
never as formatted text, so it cannot add links or change the page.
"""
import json
import os
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import investigate, same_value
from check_agent import misread
from database import DB_PATH, connect, connect_read_only, decide, save_report
from rules import CUTOFF

DATABASES = {"Test cases (Jun to Dec 2020)": DB_PATH.parent / "test_cases.db",
             "Practice cases (Jan to Jun 2020)": DB_PATH}
if os.environ.get("CASETRAIL_DB"):  # used by the tests and the demo GIF
    DATABASES = {"Test cases (a copy)": Path(os.environ["CASETRAIL_DB"])}

VERDICT_NAMES = {"likely_fraud": "Likely fraud", "likely_genuine": "Likely genuine", "unsure": "Unsure"}
STATUSES = ["investigated", "open", "closed"]


def load_cases(db, statuses):
    marks = ", ".join("?" * len(statuses))
    return pd.read_sql_query(
        f"SELECT case_id, status, score, verdict, decision, time, amt, category "
        f"FROM cases JOIN payments USING (trans_num) WHERE status IN ({marks}) ORDER BY case_id",
        db, params=statuses)


def evidence_table(report):
    """One row per reason, with what the code found when it checked it."""
    rows = []
    for r in report["reasons"]:
        values = [c["result"][r["fact"]] for c in report["tool_calls"] if r["fact"] in c["result"]]
        rows.append({
            "points to": r["points_to"], "fact": r["fact"], "value": r["value"], "from tool": r["tool"],
            "number checked": "matches the tool" if any(same_value(r["value"], v) for v in values)
                              else "DOES NOT MATCH",
            "warning": "may be read the wrong way" if misread(r) else "",
            "agent's explanation": r["explanation"]})
    return pd.DataFrame(rows)


def show_payment(case):
    st.subheader("Payment")
    details = {"Time": case["time"], "Amount": f"${case['amt']:,.2f}", "Category": case["category"],
               "Merchant": case["merchant"], "Place": f"{case['city']}, {case['state']}"}
    st.dataframe(pd.DataFrame(details.items(), columns=["", "value"]), hide_index=True, width="stretch")


def show_score(case):
    st.subheader("Fraud score")
    score_says = "fraud" if case["score"] >= CUTOFF else "genuine"
    st.metric("ML score", f"{case['score']:.3f}", help="0 is safest, 1 is most suspicious")
    st.text(f"The score alone suggests: {score_says} (cut-off {CUTOFF})")
    st.caption("In the final test the score alone was more accurate than the agent "
               "(F1 0.90 against 0.73), so treat the agent's report as evidence to check.")
    return score_says


def show_report(case, score_says):
    st.subheader("Agent's report")
    report = json.loads(case["report"])
    verdict = VERDICT_NAMES[report["verdict"]]
    st.text(f"Verdict: {verdict}    ({len(report['tool_calls'])} tool calls, {report['seconds']} seconds)")
    agent_says = {"likely_fraud": "fraud", "likely_genuine": "genuine"}.get(report["verdict"])
    if agent_says is None:
        st.warning("The agent is unsure. Please look at the evidence yourself.")
    elif agent_says != score_says:
        st.warning(f"The score suggests {score_says} but the agent says {agent_says}. "
                   "Look at the evidence before deciding.")
    st.text(report["summary"])
    for _, reason in evidence_table(report).iterrows():
        with st.container(border=True):
            st.text(f"Points to {reason['points to']}:  {reason['fact']} = {reason['value']:g}"
                    f"   (from {reason['from tool']})")
            st.text(reason["agent's explanation"])
            if reason["number checked"] != "matches the tool":
                st.error("This number does not match what the tool returned.")
            if reason["warning"]:
                st.warning("This number may be read the wrong way round. Check it yourself.")
    if report["could_not_determine"]:
        st.text("Could not determine:\n" + "\n".join(f"- {gap}" for gap in report["could_not_determine"]))
    with st.expander("Everything the tools returned"):
        for call in report["tool_calls"]:
            st.text(call["tool"])
            st.json(call["result"])


def run_agent(path, case_id):
    try:
        with closing(connect_read_only(path)) as reader:
            report = investigate(reader, case_id)
    except Exception as error:  # Ollama not running, for example
        st.error(f"The agent could not run: {error}")
        return
    with closing(connect(path)) as db:
        save_report(db, case_id, report["verdict"], json.dumps(report))
    st.rerun()


def show_decision(path, case):
    st.subheader("Your decision")
    if case["status"] == "closed":
        st.success(f"Decided: {case['decision']} at {case['decided_at']} (UTC). Decisions cannot be changed.")
        return
    case_id = int(case["case_id"])
    # One key per case, so a choice made on one case never carries over to the next.
    choice = st.radio("This payment is", ["fraud", "genuine"], index=None, horizontal=True,
                      key=f"decision_{case_id}")
    if st.button("Record decision", type="primary", disabled=choice is None, key=f"record_{case_id}"):
        with closing(connect(path)) as db:
            decide(db, case_id, choice)
        st.session_state["last_decision"] = f"Case {case_id} recorded as {choice}."
        st.rerun()
    st.caption("A decision closes the case and cannot be changed.")


def main():
    st.set_page_config(page_title="CaseTrail", layout="wide")
    st.title("CaseTrail")
    if "last_decision" in st.session_state:
        st.success(st.session_state.pop("last_decision"))
    path = DATABASES[st.sidebar.radio("Cases", list(DATABASES))]
    if not path.exists():
        st.error(f"No database at {path}. See PROJECT_GUIDE.md for how to create it.")
        st.stop()
    statuses = st.sidebar.multiselect("Status", STATUSES, default=["investigated"])

    with closing(connect_read_only(path)) as db:
        cases = load_cases(db, statuses or STATUSES)
        counts = dict(db.execute("SELECT status, COUNT(*) FROM cases GROUP BY status").fetchall())
    st.sidebar.text("\n".join(f"{s}: {counts.get(s, 0):,}" for s in STATUSES))
    if cases.empty:
        st.info("No cases with this status.")
        st.stop()

    st.dataframe(cases.assign(verdict=cases["verdict"].map(VERDICT_NAMES)), hide_index=True, height=220,
                 width="stretch",
                 column_config={"score": st.column_config.NumberColumn(format="%.3f"),
                                "amt": st.column_config.NumberColumn("amount", format="$%.2f")})
    case_id = st.selectbox("Open case", cases["case_id"], format_func=lambda i: f"Case {i}")

    with closing(connect_read_only(path)) as db:
        case = db.execute("SELECT * FROM cases JOIN payments USING (trans_num) WHERE case_id = ?",
                          (int(case_id),)).fetchone()
    st.header(f"Case {case_id} ({case['status']})")
    left, right = st.columns([1, 2])
    with left:
        show_payment(case)
        score_says = show_score(case)
    with right:
        if case["report"]:
            show_report(case, score_says)
        else:
            st.subheader("Agent's report")
            st.text("The agent has not investigated this case.")
            if case["status"] == "open" and st.button("Run the agent (about 20 seconds)"):
                with st.spinner("Investigating..."):
                    run_agent(path, int(case_id))
        show_decision(path, case)


main()
