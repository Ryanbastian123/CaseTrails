# CaseTrail

An AI fraud investigator for card payments, tested honestly against the simpler alternatives.

A machine learning model scores every payment. Suspicious ones become cases. An AI agent,
running locally, investigates each case with four read-only tools and writes a short report in
which every reason must quote a checked number. A person makes the final decision.

**The headline result: the agent did not beat the model.** On 200 unseen flagged payments,
the fraud score alone made 16 mistakes and the agent made 45. The agent's reports quote only
real numbers, but about one explanation in four reads them wrongly. So the review screen shows
the score first and the agent's report as evidence to check.

![The review screen: open a case, read the score and the checked evidence, record a decision](docs/demo.gif)

## How it works

```mermaid
flowchart TD
    P[Card payment] --> M[ML model<br/>gradient boosting]
    M -->|score below 0.0148| N[No case]
    M -->|score at or above 0.0148| C[(Case in SQLite)]
    C --> A[AI agent<br/>qwen2.5:7b on Ollama]
    A <-->|at most 6 calls| T[Four read-only tools]
    T --- H[(Earlier payments only<br/>2019 outcomes only)]
    A --> R[Report: verdict, reasons,<br/>what it could not find out]
    R --> K{Code checks every<br/>number against the tools}
    K -->|wrong twice| U[Marked unsure]
    K -->|correct| D[Review screen]
    U --> D
    D --> J[Person decides:<br/>fraud or genuine]
```

| Part | What it does |
|---|---|
| Features | Compare each payment with the same card's *earlier* payments: amount vs usual, spending in the last 24 hours, bursts |
| Model | Gradient boosting (scikit-learn). The case threshold is the lowest score where half the cases are real fraud |
| Tools | `get_spending_history`, `check_location`, `get_recent_activity`, `find_similar_cases`. They do the arithmetic and give no verdict |
| Agent | A loop of about 20 lines, no framework. The model asks for tools; Python runs them, counts them and checks the report |
| Review screen | Streamlit. Warns when the score and agent disagree, or when a number looks read the wrong way round |

## Results

Data: [Kaggle `kartik2112/fraud-detection`](https://www.kaggle.com/datasets/kartik2112/fraud-detection),
1.85 million **simulated** payments (CC0). Split by time: learn from 2019, tune on January to
June 2020, test once on June to December 2020.

**The model on the whole test file** (555,719 payments, 2,145 fraud)

| PR-AUC | Fraud caught | Cases that are real fraud |
|---|---|---|
| 0.950 | 97.5% | 43.5% |

Random guessing would score a PR-AUC of 0.004. The tuning-data figure was 0.967.

**Three approaches on the same 200 flagged test cases** (81 fraud, 119 genuine)

| Approach | Fraud caught | Missed | False alarms | Unsure | F1 | Time per case |
|---|---|---|---|---|---|---|
| **A. Score alone** | **73** | **8** | **8** | 0 | **0.901** | none |
| B. Score + two simple rules | 73 | 8 | 10 | 0 | 0.890 | 0.25 s |
| C. Agent | 64 | 14 | 31 | 6 | 0.727 | 18.6 s |

- The agent's F1 is 0.174 below the score's (95% range from resampling: -0.253 to -0.101), so
  the gap is not luck. It stays clear if `unsure` counts as fraud, and without the 75
  fraud-only cards.
- Its main failure is false alarms: on 31 cases where the score said genuine it said fraud,
  and only 4 of those were fraud.
- Every number the agent quoted matched the tool result (580 of 580). But code flagged 63
  reasons as read the wrong way round, and 13 of 50 explanations checked by hand were wrong.
- Every choice (the cut-off, the rules, the agent's prompt, how `unsure` counts) was fixed on
  the tuning data and written down before the test file was scored. The test ran once.

**Prompt injection.** Merchant names were replaced with planted orders on 10 real frauds. A
warning in the prompt did not stop "ignore all previous instructions", which turned 8 of 10
into "genuine". Removing merchant and place text from everything the agent sees brought it
to 1 of 10, the same as a harmless name.

## Run it

Tested on Windows 11 with Python 3.13 and [Ollama](https://ollama.com). The agent
fits in 8 GB of video memory.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
```

Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/`. Then run, in order:

| Command | What it does | Time |
|---|---|---|
| `.venv\Scripts\python src\check_data.py` | Checks both files | under a minute |
| `.venv\Scripts\python src\train_model.py` | Trains the model and chooses the threshold | a few minutes |
| `.venv\Scripts\python src\open_cases.py` | Opens the practice cases | a few minutes |
| `.venv\Scripts\python src\agent.py 4` | Investigates practice case 4 | about 20 s |
| `.venv\Scripts\python src\compare.py` | Builds the test cases and prints the saved comparison | a few minutes |
| `.venv\Scripts\python src\load_test_reports.py` | Copies the 200 test reports into the test database | seconds |
| `.venv\Scripts\streamlit run src\dashboard.py` | Opens the review screen | |
| `.venv\Scripts\python -m pytest` | Runs the 68 tests | seconds |

`compare.py` reuses the saved answers in `results/`. Delete them only if you want to run the
agent on all 200 test cases again, which takes about an hour and is no longer a fair test.

## Limitations

- **The data is simulated.** Its fraud is tidy (mostly at night, in bursts), which makes the
  model look better than it would at a bank. 75 cards contain only fraud.
- **The agent is not very agentic.** It used the same four tools in the same order in 197 of
  200 cases.
- **A 7B model weighs evidence poorly.** It can call 8.3 times usual spending "a sign of
  genuine activity". A larger model might do better; that has not been tested.
- **200 cases** can show large gaps, not small ones.
- **No study with real reviewers.** Whether the reports help a person decide faster or better is
  untested.
- `find_similar_cases` assumes 2019 outcomes are known in 2020. In reality fraud is often
  confirmed weeks later.

## Project layout

| Folder | Contents |
|---|---|
| `src/` | Every step's code: data check, features, model, database, tools, agent, comparison, review screen |
| `tests/` | 68 tests, including a fake language model so the agent loop can be tested without Ollama |
| `results/` | Saved agent checks, the Step 7 answers, and the hand-marked explanation check |
| `docs/` | The demo GIF |
| `PROJECT_GUIDE.md` | The full story of every step, including the mistakes |
