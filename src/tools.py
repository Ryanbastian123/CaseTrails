"""Step 5: the four read-only tools the agent can use.

Each tool returns a small dictionary of facts. The tools do the arithmetic,
because language models are unreliable at it, and they never give a verdict.

No tool returns merchant names or any other free text. In our tests, instructions
hidden in a merchant name changed the agent's verdict, so it never sees them.

Every history lookup goes through payments_before(), so the rule "only payments
made before this one" lives in a single place.

Try them on one case:  .venv\\Scripts\\python src\\tools.py 4
"""
import json
import sys
from contextlib import closing

import numpy as np

from check_data import distance_km
from database import connect_read_only

MIN_MATCHES = 20  # find_similar_cases widens its search below this
MAX_LISTED = 8    # keep results short enough for a small language model


def get_payment(db, case_id):
    """The payment behind a case."""
    row = db.execute("SELECT payments.* FROM cases JOIN payments USING (trans_num) "
                     "WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        raise ValueError(f"There is no case {case_id}")
    return row


def payments_before(db, payment, since=None):
    """Payments on the same card made strictly before this one, oldest first."""
    return db.execute(
        "SELECT * FROM payments WHERE cc_num = ? AND unix_time < ? AND unix_time >= ? "
        "ORDER BY unix_time",
        (payment["cc_num"], payment["unix_time"], since or 0)).fetchall()


def hour_of(payment):
    return int(payment["time"][11:13])


def hours_apart(a, b):
    """Distance on a 24-hour clock, so 23:00 and 01:00 are 2 hours apart."""
    gap = abs(a - b)
    return min(gap, 24 - gap)


def percent(part, whole):
    return round(100 * part / whole, 1)


def get_spending_history(db, case_id):
    """The customer's usual amounts, categories and hours, compared with this payment."""
    payment = get_payment(db, case_id)
    past = payments_before(db, payment)
    facts = {"this_amount": payment["amt"], "this_category": payment["category"],
             "this_hour": hour_of(payment), "earlier_payments": len(past)}
    if not past:
        return {**facts, "note": "No earlier payments, so there is no usual behaviour to compare with."}

    amounts = np.array([p["amt"] for p in past])
    same_category = np.array([p["amt"] for p in past if p["category"] == payment["category"]])
    near_hour = sum(hours_apart(hour_of(p), hour_of(payment)) <= 1 for p in past)
    facts |= {
        "first_payment_date": past[0]["time"][:10],
        "average_amount": round(amounts.mean(), 2),
        "largest_amount": round(amounts.max(), 2),
        "this_amount_vs_average": round(payment["amt"] / amounts.mean(), 1),
        "percent_of_earlier_payments_this_large": percent((amounts >= payment["amt"]).sum(), len(past)),
        "earlier_payments_in_this_category": len(same_category),
        "percent_of_earlier_payments_within_1_hour_of_this_time": percent(near_hour, len(past)),
    }
    if len(same_category):
        facts["average_amount_in_this_category"] = round(same_category.mean(), 2)
        facts["largest_amount_in_this_category"] = round(same_category.max(), 2)
        facts["this_amount_vs_category_average"] = round(payment["amt"] / same_category.mean(), 1)
    return facts


def check_location(db, case_id):
    """Distance from the customer's home to the merchant, and whether that is usual."""
    payment = get_payment(db, case_id)

    def km(p):
        return distance_km(p["lat"], p["long"], p["merch_lat"], p["merch_long"])

    here = km(payment)
    facts = {"km_from_home": round(here, 1)}
    past = np.array([km(p) for p in payments_before(db, payment)])
    if len(past) == 0:
        return {**facts, "note": "No earlier payments, so there is no usual distance to compare with."}
    return {**facts,
            "usual_km_from_home": round(np.median(past), 1),
            "largest_earlier_km": round(past.max(), 1),
            "percent_of_earlier_payments_at_least_this_far": percent((past >= here).sum(), len(past))}


def get_recent_activity(db, case_id, hours=24):
    """Payments on this card in the hours before this one (1 to 168 hours)."""
    if not isinstance(hours, int) or isinstance(hours, bool) or not 1 <= hours <= 168:
        raise ValueError("hours must be a whole number from 1 to 168")
    payment = get_payment(db, case_id)
    past = payments_before(db, payment)
    start = payment["unix_time"] - hours * 3600
    recent = [p for p in past if p["unix_time"] >= start]
    older = [p for p in past if p["unix_time"] < start]

    facts = {"hours_checked": hours, "payments": len(recent),
             "total_spent": round(sum(p["amt"] for p in recent), 2)}
    if older:
        # What this customer normally does in a window of the same length.
        windows = max((start - older[0]["unix_time"]) / (hours * 3600), 1)
        usual_spent = sum(p["amt"] for p in older) / windows
        facts["usual_payments_in_this_many_hours"] = round(len(older) / windows, 1)
        facts["usual_spent_in_this_many_hours"] = round(usual_spent, 2)
        facts["total_spent_vs_usual"] = round(facts["total_spent"] / usual_spent, 1)
    else:
        facts["note"] = "No payments before this window, so there is no usual activity to compare with."
    facts["latest_payments"] = [
        {"hours_before": round((payment["unix_time"] - p["unix_time"]) / 3600, 1),
         "amount": p["amt"], "category": p["category"]}
        for p in reversed(recent[-MAX_LISTED:])]
    return facts


def find_similar_cases(db, case_id):
    """2019 payments like this one, from all customers, and how many were fraud.

    Similar means same category, close amount and close hour. If that finds too
    few, the search widens once, and the result says which version was used.
    """
    payment = get_payment(db, case_id)
    for amount_margin, hour_margin in [(0.2, 1), (0.5, 3)]:
        matches = db.execute(
            "SELECT amt, hour, is_fraud FROM past_outcomes "
            "WHERE category = ? AND amt BETWEEN ? AND ? AND unix_time < ? "
            "AND MIN(ABS(hour - ?), 24 - ABS(hour - ?)) <= ?",
            (payment["category"], payment["amt"] * (1 - amount_margin),
             payment["amt"] * (1 + amount_margin), payment["unix_time"],
             hour_of(payment), hour_of(payment), hour_margin)).fetchall()
        if len(matches) >= MIN_MATCHES:
            break

    facts = {"searched_for": f"2019 payments in {payment['category']}, amount within "
                             f"{amount_margin:.0%}, time within {hour_margin} hour(s)",
             "similar_payments": len(matches)}
    if matches:
        fraud = sum(m["is_fraud"] for m in matches)
        facts |= {"of_which_fraud": fraud, "percent_fraud": percent(fraud, len(matches))}
    if len(matches) < MIN_MATCHES:
        facts["note"] = f"Fewer than {MIN_MATCHES} similar payments, so this is weak evidence."
    total, fraud = db.execute("SELECT COUNT(*), SUM(is_fraud) FROM past_outcomes").fetchone()
    facts["percent_fraud_among_all_2019_payments"] = round(100 * fraud / total, 2) if total else None
    return facts


TOOLS = {tool.__name__: tool for tool in
         (get_spending_history, check_location, get_recent_activity, find_similar_cases)}


def main():
    case_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with closing(connect_read_only()) as db:
        payment = get_payment(db, case_id)
        print(f"Case {case_id}: ${payment['amt']:,.2f} at {payment['merchant']} "
              f"({payment['category']}) on {payment['time']}")
        for name, tool in TOOLS.items():
            print(f"\n{name}\n{json.dumps(tool(db, case_id), indent=2)}")


if __name__ == "__main__":
    main()
