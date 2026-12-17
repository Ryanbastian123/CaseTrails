"""Step 7: approaches A and B. Values fixed on practice cases by choose_rules.py.

Locked on 16 December 2026, before fraudTest.csv was scored. Do not change them.
"""
from tools import find_similar_cases, get_recent_activity

CUTOFF = 0.3854  # highest F1 on the practice cases


def rule_facts(db, case_id):
    """The two strongest facts. They come from the same tools the agent uses."""
    return {"spent_vs_usual": get_recent_activity(db, case_id).get("total_spent_vs_usual"),
            "percent_fraud": find_similar_cases(db, case_id).get("percent_fraud")}


def approach_a(score):
    """The ML score alone."""
    return "likely_fraud" if score >= CUTOFF else "likely_genuine"


def approach_b(score, facts):
    """The ML score, plus two rules that can overrule it."""
    spent, similar = facts["spent_vs_usual"], facts["percent_fraud"]
    if spent is not None and similar is not None:
        if similar >= 10 and spent > 5:
            return "likely_fraud"
        if similar < 10 and spent <= 2:
            return "likely_genuine"
    return approach_a(score)  # no rule applies, or a fact is missing
