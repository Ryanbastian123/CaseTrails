"""Step 8: put the agent's 200 Step 7 reports into the test database.

Run:  .venv\\Scripts\\python src\\load_test_reports.py

They were saved to a file during the comparison. Copying them here lets the
dashboard show real reports without running the agent for another hour.
Cases a person has already closed are left alone.
"""
import json
from contextlib import closing

from compare import TEST_DB, read_answers
from database import connect, save_report


def main():
    with closing(connect(TEST_DB)) as db:
        saved = sum(save_report(db, a["case_id"], a["C"], json.dumps(a["C_report"])) for a in read_answers())
    print(f"Reports saved: {saved}")


if __name__ == "__main__":
    main()
