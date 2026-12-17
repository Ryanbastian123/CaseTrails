import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import MAX_TOOL_CALLS, investigate, report_format, same_value
from database import save_report
from test_tools import HISTORY, make_db
from tools import TOOLS


def ask(*names, **arguments):
    """A model reply that asks for tools."""
    return NS(content="", tool_calls=[NS(function=NS(name=n, arguments=arguments)) for n in names])


def say(text):
    return NS(content=text, tool_calls=None)


def report(value="4", fact="earlier_payments"):
    return say(json.dumps({
        "reasons": [{"fact": fact, "value": value, "points_to": "fraud", "explanation": "x"}],
        "could_not_determine": [], "verdict": "likely_fraud", "summary": "x"}))


def run(*replies):
    """Investigate case 1 with a scripted fake model instead of Ollama."""
    replies, seen = list(replies), []

    def chat(**request):
        seen.append(list(request["messages"]))
        return NS(message=replies.pop(0))
    return investigate(make_db(HISTORY), 1, chat), seen


def test_valid_report_is_accepted():
    result, _ = run(ask("get_spending_history"), say("DONE"), report())
    assert (result["verdict"], result["valid"], result["rejected_attempts"]) == ("likely_fraud", True, [])
    assert result["reasons"][0]["tool"] == "get_spending_history"  # filled in by our code


@pytest.mark.parametrize("bad, message", [
    (report(value="999"), "earlier_payments is 4, not 999"),
    (report(fact="made_up"), "No tool returned a fact named made_up"),
    (report(fact="km_from_home"), "No tool returned a fact named km_from_home"),  # never called
    (report(fact="first_payment_date"), "not a single number"),
    (say("not json"), "required format"),
    (say(json.dumps({"reasons": [], "could_not_determine": [], "verdict": "likely_fraud", "summary": ""})), "no reasons"),
])
def test_bad_report_is_retried_once_then_unsure(bad, message):
    fixed, seen = run(ask("get_spending_history"), say("DONE"), bad, report())
    assert fixed["verdict"] == "likely_fraud" and len(fixed["rejected_attempts"]) == 1
    assert message in seen[-1][-1]["content"]  # the model is told what was wrong

    failed, _ = run(ask("get_spending_history"), say("DONE"), bad, bad)
    assert failed["verdict"] == "unsure" and not failed["valid"]


def test_tool_limit_holds_even_when_many_are_requested_at_once():
    result, _ = run(ask(*["check_location"] * 4), ask(*["get_spending_history"] * 4), report())
    assert len(result["tool_calls"]) == MAX_TOOL_CALLS


def test_bad_tool_requests_become_readable_errors():
    result, _ = run(ask("delete_everything"), ask("get_recent_activity", hours=9999),
                    ask("get_spending_history", case_id=2), ask("get_spending_history"), say("DONE"), report())
    assert ["error" in c["result"] for c in result["tool_calls"]] == [True, True, True, False]


def test_values_must_match():
    assert same_value(1807.6, 1807.60) and same_value(4.0, 4)
    assert not same_value(6.0, 5.8)
    assert not same_value(1.0, [1.0]) and not same_value(1.0, "1.0")


def test_model_can_only_name_facts_that_were_returned():
    calls = [{"tool": "t", "result": {"percent_fraud": 5.8, "searched_for": "text", "latest_payments": []}}]
    assert report_format(calls)["$defs"]["Reason"]["properties"]["fact"]["enum"] == ["percent_fraud"]
    report_format([])  # no tool was called: must not crash


def test_fact_names_belong_to_one_tool():
    db = make_db(HISTORY, [(300, 23, "travel", 1)])
    names = [fact for tool in TOOLS.values() for fact in tool(db, 1) if fact != "note"]
    assert len(names) == len(set(names))


def test_agent_is_not_told_the_score():
    _, seen = run(ask("get_spending_history"), say("DONE"), report())
    assert "score" not in seen[0][1]["content"]


def test_planted_text_never_reaches_the_model():
    db, seen = make_db(HISTORY), []
    with db:
        db.execute("UPDATE payments SET merchant = 'PLANTED', city = 'PLANTED', state = 'PLANTED'")
    replies = [ask(*TOOLS), say("DONE"), report()]

    def chat(**request):
        seen.append(str(request))
        return NS(message=replies.pop(0))
    result = investigate(db, 1, chat)
    assert len(result["tool_calls"]) == 4 and result["valid"]
    assert "PLANTED" not in "".join(seen)


def test_closed_case_is_never_overwritten():
    db = make_db(HISTORY)
    assert save_report(db, 1, "unsure", "{}")
    db.execute("UPDATE cases SET status = 'closed', decision = 'genuine'")
    assert not save_report(db, 1, "likely_fraud", "{}")
    assert tuple(db.execute("SELECT verdict, decision FROM cases").fetchone()) == ("unsure", "genuine")
