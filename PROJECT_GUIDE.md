# CaseTrail: Project Guide

What we are building, why each part exists, and how to explain it in an interview.

**Status: all 9 steps are done.**

| Step | What it produces | Status |
|---|---|---|
| 1. Check the data | Facts and quirks of the dataset | Done |
| 2. Features and baseline | First fraud score | Done |
| 3. Better model and threshold | Final fraud score and cut-off | Done |
| 4. Open cases | A database of suspicious payments | Done |
| 5. Four tools | Functions that look up evidence | Done |
| 6. The agent | Investigation reports | Done |
| 7. Comparison | Proof of whether the agent helps | Done |
| 8. Dashboard | A screen for the human reviewer | Done |
| 9. README | The public face of the project | Done |

---

## 1. The project in one minute

**The problem.** Banks use models to score card payments for fraud. The score says *how
suspicious* a payment is, but not *why*. A person then has to look up the customer's
history and decide. That lookup work is slow.

**What CaseTrail does.** It scores payments, opens a case for the suspicious ones, and has
an AI agent gather the evidence and write a short report. A person makes the final call.

**The question we are testing.** Does an AI agent make better decisions than the score
alone, or than the score plus a few simple rules? The answer may be no, and we will
report it either way.

### How a payment moves through the system

```
 Card payment
      |
      v
 ML model ---------> risk score from 0 to 1
      |
      v
 Above threshold? --no--> no case is opened
      |
     yes
      v
 Case saved in SQLite
      |
      v
 AI agent <--------> four read-only tools (6 calls at most)
      |
      v
 Report: verdict + evidence + what it could not determine
      |
      v
 Person decides: fraud or genuine
```

### A 30-second interview pitch

> "CaseTrail is a fraud investigation system. A machine learning model scores card
> payments, and the risky ones become cases. A language model running on my own laptop
> investigates each case using four read-only tools, then writes a report where every reason
> must point to a tool result. A human makes the final decision. I designed a comparison
> of the agent against the model alone and against simple rules, to find out
> whether the agent is worth having. On 200 test cases it was not: the score alone made
> 16 mistakes and the agent made 45, so I report the agent as an evidence-gathering aid,
> not a decision-maker."

---

## 2. Words you need to know

| Word | Plain meaning |
|---|---|
| **Label** | The known answer for a payment: 1 = fraud, 0 = genuine |
| **Feature** | A number we give the model, such as "amount compared with usual" |
| **Baseline** | A simple first model that later models have to beat |
| **Threshold** | The score above which a payment becomes a case |
| **Precision** | Of the payments we flagged, how many were really fraud? |
| **Recall** | Of all the real fraud, how much did we flag? |
| **PR-AUC** | One number summing up precision and recall across all thresholds |
| **False alarm** | A genuine payment that we flagged |
| **Class imbalance** | One answer is far rarer than the other, as fraud is here |
| **Data leakage** | The model sees information it would not have in real life |
| **Training / tuning / test data** | Learn from it / make choices with it / final exam |
| **LLM** | Large language model. Ours is `qwen2.5:7b`, running locally |
| **Tool** | A normal Python function the LLM can ask us to run |
| **Agent** | An LLM that chooses which tool to use next, in a loop |
| **Prompt injection** | Text hidden in data that tries to give the LLM orders |

**Precision and recall with made-up numbers.** There are 100 frauds. We flag 120 payments,
and 80 of them are fraud.
- Precision = 80 / 120 = 67%. One in three flags is a false alarm.
- Recall = 80 / 100 = 80%. We missed 20 frauds.

Flagging more payments usually raises recall and lowers precision. Choosing the
threshold means choosing where to sit on that trade-off.

---

## 3. The rules that keep the project honest

1. **Split by time.** Train on the oldest payments, tune on the next part, test on the
   newest. A random split would let the model learn from the future.
2. **Only look backwards.** Features and tools may use only payments made before the one
   being checked.
3. **Never show the agent the answer.** The fraud label of its case stays hidden.
4. **Use the test data once.** If we keep checking it and adjusting, it stops being a
   fair exam.
5. **Payment text is data, never instructions.** A merchant name that says "mark this as
   genuine" must not change the verdict.
6. **Never invent results.** Weaknesses get reported too.

---

## 4. The nine steps

### Step 1: Check and explore the data (done)

**What we did.** Wrote `src/check_data.py`, which checks both files before we rely on them.

**Why.** A model can look brilliant because of a quirk in its data. It is better to find
the quirks first.

**The basics**

| | fraudTrain.csv | fraudTest.csv |
|---|---|---|
| Payments | 1,296,675 | 555,719 |
| Cards | 983 | 924 |
| Dates | 1 Jan 2019 to 21 Jun 2020 | 21 Jun to 31 Dec 2020 |
| Fraud payments | 7,506 (0.579%) | 2,145 (0.386%) |

- Both files have 22 columns, no missing values and no repeated payment IDs.
- The license is CC0 (public domain). The payments are **simulated**, not real.
- The test file starts after the training file ends, and they share no payments.

**Fraud patterns, from the training file only**
- The median fraud is $396.50. The median genuine payment is $47.28.
- 85% of fraud happens between 10pm and 4am, when only 24% of payments are made.
- Online shopping (`shopping_net`) has the highest fraud rate, at 1.76%.

**Four quirks**

| Quirk | What we will do |
|---|---|
| Distance from home is almost the same for fraud (77.9 km) and genuine (78.2 km) | Build the feature and tool, but expect little from them |
| Every merchant name starts with `fraud_`, even for genuine payments | Remove it so it cannot mislead the agent |
| 75 cards contain only fraud, with 7 to 19 payments each. Every other card has at least 471 | Proposed: keep them, and report results with and without them |
| 28 Feb 2019 holds two days of payments, apparently a relabelled leap day | Sort by `unix_time`, which stays in order |

**Interview questions**

- **Why not use accuracy?**
  Only 0.579% of training payments are fraud. Always answering "genuine" would be 99.4%
  accurate and catch nothing.
- **Why split by time?**
  In real life a model is trained on the past and used on the future. A random split mixes
  them, so results look better than they should.
- **What could make your results look too good?**
  The 75 fraud-only cards. A model could learn "new card = fraud", which is a quirk of the
  simulator. Simulated fraud is also probably more regular than real fraud.

---

### Step 2: Build features and the baseline model (done)

**The idea.** A raw amount of $400 means little by itself. $400 from someone who normally
spends $30 means a lot. Features turn raw payments into that kind of comparison.

**What we built**

| Feature | Question it answers |
|---|---|
| Amount compared with the customer's usual | Is this unusually large *for this person*? |
| Hour of day | Was it made at a risky time? |
| Distance from home | Is the merchant far away? |
| Payments in the last 1 hour and 24 hours | Is there a sudden burst of payments? |
| Category | What kind of purchase is it? |

"Usual" means the average of all earlier payments on the same card. The code is in
`src/features.py` and `src/train_baseline.py`.

Then we trained **logistic regression**. It gives each feature a weight, adds them up and
turns the total into a score between 0 and 1.

**The main trap.** "Usual spending" must be calculated only from *earlier* payments. If the
current payment or later ones are included, that is data leakage. A test changes future
payments and confirms that earlier features stay the same.

**Interview questions**

- **Why start with logistic regression?**
  It is fast and easy to explain. If a complex model barely beats it, the extra complexity
  is not worth it.
- **How do you prevent leakage in the features?**
  Sort each card's payments by time and use only the rows before the current one. A test
  changes a future payment and checks that earlier features stay the same.
- **What about a customer with no history?**
  There is no "usual" to compare with, so the code treats the first amount as normal. We
  also left "number of past payments" out of the features, because it would reveal the
  fraud-only cards directly.
- **Why is the weight for "amount compared with usual" negative?**
  See "The surprise" below. This is a strong story to tell, because it shows you questioned
  a result instead of accepting it.

**Results**

Trained on 2019 (924,850 payments). Measured on January to June 2020 (371,825 payments,
2,286 of them fraud). The test file was not opened.

| PR-AUC on tuning data | All cards | Without fraud-only cards |
|---|---|---|
| Random guessing | 0.006 | 0.006 |
| Ranking by amount alone | 0.199 | 0.182 |
| **Logistic regression** | **0.489** | **0.438** |

What two example thresholds would mean, using all cards:

| Threshold | Flagged | Fraud caught | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| 0.10 | 2,675 | 1,199 | 1,476 | 44.8% | 52.4% |
| 0.50 | 659 | 580 | 79 | 88.0% | 25.4% |

The baseline is far better than guessing, but it misses a lot of fraud. Distance from home
has a weight of almost zero (0.02), as Step 1 suggested.

**The surprise.** "Amount compared with usual" got a *negative* weight (-2.18), as if
unusual spending made fraud less likely. Two things cause this:
- It moves almost exactly with the amount itself (correlation 0.98), so the model cannot
  separate their effects cleanly. The two weights have to be read together.
- The "usual" spend on fraud-only cards is already about $493, because their past payments
  are fraud too. On genuine payments it is about $65. The model learned "high usual spend
  = fraud", which is the simulator quirk.

The proof: without this feature, the score *falls* on all cards (0.489 to 0.474) but
*rises* on normal cards (0.438 to 0.452). Its apparent benefit came from the quirk.

On its own the idea is sound: on normal cards, the typical fraud is 5.6 times the
customer's usual amount, while the typical genuine payment is 0.66 times.

---

### Step 3: Improve the model and choose the threshold (done)

**The idea.** Gradient boosting builds many small decision trees, each one correcting the
mistakes of those before it. It can learn combinations, such as "large amount *and* late at
night", which logistic regression cannot learn unless we add them by hand.

**What we did**
- Added two features: spending in the last 24 hours, and the amount compared with the
  customer's usual *in that category*.
- Trained gradient boosting and compared it with the baseline using PR-AUC.
- Chose the threshold on the **tuning** data, never on the test data.
- Used the score without the 75 fraud-only cards as the main measure.

The code is in `src/train_model.py`. It saves the model and threshold together in `models/`.

**How to think about the threshold.** A low one catches more fraud but creates more
cases to review. A high one creates fewer cases but misses more fraud. The right choice
depends on how many cases people can handle.

**Interview questions**

- **Why PR-AUC rather than ROC-AUC?**
  With rare fraud, ROC-AUC can look excellent while most flags are false alarms, because
  it measures false alarms against a huge number of genuine payments. Precision shows
  the problem directly.
- **How did you choose the threshold?**
  I took the lowest one where at least half of the cases are real fraud. Fraud below the
  threshold is lost for good, while a false alarm can still be cleared by the agent or the
  person, so I favoured recall. The 50% is my judgement, not a law; a bank would set it
  from its costs and number of staff.
- **Why is the threshold 0.0148 and not 0.5?**
  0.5 is only a habit. Fraud is very rare, so even a 2% score is several times the
  average risk.
- **Why not use a neural network?**
  Gradient boosting is usually strong on table-shaped data, trains quickly and needs less
  tuning. A neural network would need to earn its extra complexity.

**Results**

Measured on the tuning data (January to June 2020). The test file was not opened.

| PR-AUC | Without fraud-only cards (main) | All cards |
|---|---|---|
| Logistic regression, Step 2 features | 0.438 | 0.489 |
| Logistic regression, new features | 0.662 | 0.676 |
| Gradient boosting, Step 2 features | 0.871 | 0.887 |
| **Gradient boosting, new features** | **0.967** | **0.970** |

**The threshold: 0.0148.** Without the fraud-only cards, it catches 98.4% of fraud and half
of the cases are real fraud. With all cards, it opens 4,291 cases, which is about 25 per day
out of roughly 2,149 payments per day.

**What we learned**
- **Spending in the last 24 hours is the best addition.** It alone raised gradient boosting
  from about 0.87 to 0.966. Fraud here comes in bursts. The category comparison added only
  about 0.002.
- **Gradient boosting was unstable at first.** With loose settings, adding a useful feature
  or more trees sometimes made it much worse (as low as 0.724). Two settings that stop it
  overreacting to a few payments (`min_samples_leaf` and `l2_regularization`) fixed this.
  Results then barely changed between random seeds.
- **The first fraud in a burst is harder.** Of the 240 frauds with no other fraud on that
  card in the previous 24 hours, 97.5% still become cases, but only 72.5% score 0.5 or more.
  For later frauds it is 91.1%. In real life a bank may block the card after the first one,
  so first frauds matter most.

**Be careful with these numbers**
- We made our choices on this same tuning data, so they are probably a little optimistic.
  Step 7 gives the fair result.
- The test file has a lower fraud rate (0.386%, against 0.615% here), so expect more false
  alarms for each fraud caught.
- 0.967 is this high partly because simulated fraud is so regular. Do not claim it would
  happen at a bank.

**What this means for the agent.** The model alone is already very strong, so the agent may
struggle to beat it in Step 7. That would be an honest and interesting result.

---

### Step 4: Open cases automatically (done)

**The idea.** A score in a notebook does nothing. This step turns high scores into work
items that someone can open, investigate and close.

**What we built.** A SQLite database, `data/casetrail.db`, with two main tables. SQLite is a
database in a single file, so there is no server to run.

| Table | What it holds |
|---|---|
| `payments` | Every payment from fraudTrain.csv, so the tools can look up history |
| `cases` | The suspicious ones: score, status, the agent's report, the human decision |

`src/database.py` defines the tables. `src/open_cases.py` scores payments and opens cases.

**The life of a case**

```
open  ---agent writes its report--->  investigated  ---person decides--->  closed
```

The database itself rejects a closed case with no decision, or a decision on a case that
is not closed.

**Key design choices**
- **No case's own fraud label is in this database.** The tools read from here, so the safest
  way to hide the answer is never to store it. (Step 5 adds labels from 2019 only, and every
  case is from 2020.)
- **Customer names and street addresses are left out,** because nothing needs them.
- **The misleading `fraud_` prefix is removed** from merchant names.
- **Only January to June 2020 becomes cases for now.** We build the agent on these. The
  test file stays closed until Step 7.

**Interview questions**

- **Why SQLite?**
  It is one user on one machine. A bank with many reviewers would use something like
  PostgreSQL.
- **What happens if the script runs twice?**
  Nothing is duplicated or overwritten. Each payment can have only one case, and existing
  ones are skipped, so a human decision is never lost. This is called being *idempotent*.
- **How do you make sure the agent cannot see the answer?**
  That label is never stored in the database. The one table with labels rejects anything
  from 2020 onwards, and tests check this. Telling the agent "do not look" would be much
  weaker than making it impossible.
- **What is the limit of this design?**
  Fraud scored below the threshold never becomes a case, so the agent cannot rescue it.
  Cases are also opened in one batch, while a real system would do it as payments arrive.

**Results**

- 1,296,675 payments stored and 371,825 scored.
- 4,291 cases opened, and 2,251 of them are real fraud. Both match Step 3 exactly. The fraud
  count came from a separate check against the original file, not from the database.
- Running the script a second time added 0 payments and 0 cases.

---

### Step 5: Build and test the four tools (done)

**The idea.** The LLM does not know anything about our customers. Tools are ordinary Python
functions that look up facts for it. They do the arithmetic, because LLMs are unreliable at
it, and they report facts without giving a verdict.

| Tool | What it returns |
|---|---|
| `get_spending_history` | The customer's usual amounts, categories and hours, compared with this payment |
| `check_location` | Distance from home to the merchant, and whether that is usual for them |
| `get_recent_activity` | Payments in the hours before this one (24 by default), compared with their usual |
| `find_similar_cases` | Similar 2019 payments from all customers, and how many were fraud |

The code is in `src/tools.py`.

**How `find_similar_cases` works.** It looks for the same category, an amount within 20% and
a time within 1 hour. If it finds fewer than 20, it widens once to 50% and 3 hours. If there
are still fewer than 20, it says the evidence is weak.

**Safety built into the code, not the prompt**
- **Read-only.** The tools' database connection cannot change anything.
- **Only earlier payments.** All history lookups go through one function that enforces this.
- **Only 2019 outcomes.** The table of past outcomes rejects any payment from 2020 onwards.
- **Honest gaps.** With no history, a tool says so instead of inventing a comparison.

**Interview questions**

- **Why fixed tools instead of letting the LLM write SQL?**
  Fixed tools are safer and easier to test. Each one enforces the "only earlier payments"
  rule in code, so we do not have to trust the LLM to follow it.
- **How do you test them?**
  With small made-up histories where I worked out the answer by hand. One test adds later
  payments and other customers' payments, then checks that no tool's result changes.
- **Is `find_similar_cases` a form of RAG?**
  It uses the same idea: retrieve relevant records and give them to the LLM. But it matches
  on real values, not text embeddings, because the data is structured.
- **Is using past outcomes realistic?**
  Partly. In real life fraud is often confirmed weeks later, so for a case on 1 January 2020
  the outcomes from late December would not be known yet.

**Results**

I ran the tools on 500 random cases (262 fraud, 238 genuine). Typical (median) values:

| Evidence | Genuine | Fraud |
|---|---|---|
| Amount compared with the customer's average | 3.6 times | 5.7 times |
| Spent in the last 24 hours | $311 | $1,658 |
| Similar 2019 payments that were fraud | 5.8% | 75.4% |
| Distance from home | 76 km | 79 km |

- **`find_similar_cases` is the strongest tool, but it is not proof.** When at least 90% of
  similar payments were fraud, 97% of those cases really were fraud. When fewer than 10%
  were, 22% of the cases were *still* fraud. The agent needs to combine evidence.
- **Distance is weak,** as Step 1 predicted.
- **Genuine cases look suspicious too,** at 3.6 times the usual amount. They were flagged
  for a reason, so these are the hard ones.
- **The tools and the model agree.** They calculate 24-hour spending with separate code, and
  the results matched on all 500 cases.
- Each tool call takes between 11 and 116 milliseconds on average.

---

### Step 6: Build the agent (done)

**The idea.** An agent is a loop:

```
1. Give the LLM the payment and the list of tools
2. The LLM asks for a tool
3. Our Python code runs it and returns the result
4. Repeat, up to 6 tool calls
5. The LLM writes its report
6. Our code checks the report
```

The LLM never runs anything itself. It only *asks*, and our code decides what happens. No
agent framework is used: the loop is about 20 lines in `src/agent.py`.

**What a report contains**
- 2 to 4 reasons, each with a fact, its value, and which way it points
- Anything it could not determine
- A verdict: `likely_fraud`, `likely_genuine` or `unsure`
- A short summary for the person who decides

The evidence is written before the verdict, so the verdict can build on it.

**Safety limits**

| Risk | Protection |
|---|---|
| It loops forever | 6 tool calls at most |
| It returns badly formed output | Retry once with the reason, then mark the case `unsure` |
| It invents a fact | It can only choose from facts the tools really returned |
| It copies a value wrongly | Code compares every value with the tool result |
| It looks at another customer | Tools take no customer ID, only the current case |
| Text in the data contains instructions | It never receives merchant or place names |

**Interview questions**

- **What makes this an agent and not just a prompt?**
  The model chooses which tools to call and when to stop, and our code carries that out in a
  loop. Be honest about the limit: in practice it called the same four tools in nearly the
  same order for almost every case, so a fixed script would gather the same evidence.
- **How do you deal with hallucination?**
  Facts and values are checked by code, so invented numbers are rejected. Bad *reasoning* is
  not caught: it can quote a correct number and still read it the wrong way.
- **How did you defend against prompt injection?**
  First I told the model to ignore instructions in the data, and it still obeyed them. Then I
  stopped sending it that text at all. Removing the route is stronger than asking the model
  to behave.
- **Why does the agent not see the fraud score?**
  When it did, it tended to follow the score and bend the evidence to fit. Without it, the
  reviewer gets a separate opinion next to the score.
- **Why a local 7B model?**
  It is free, keeps payment data on the machine and fits in 8 GB of video memory. The
  trade-off is weaker reasoning than larger models.

**Results**

These are practice cases from January to June 2020, not the final test.

| Agent version, each on 40 unused cases | Correct | Unsure | Wrong |
|---|---|---|---|
| Reliability figures added | 29 | 2 | 9 |
| Spending comparison added, names hidden | 25 | 9 | 6 |
| Tool name removed from reports (broken) | 11 | 26 | 3 |
| **Final version** | **33** | **0** | **7** |

- In the final check, it called 22 of 26 frauds and 11 of 14 genuine payments correctly.
- All 40 final reports were accepted first time. A case takes about 18 seconds.
- **The fraud score alone did better:** a simple 0.3 cut-off got 38 of the same 40 right.
- Each row used different cases, and 40 is a small sample, so small gaps may be luck.

**Planted instructions.** Merchant names were changed to fake orders. These are 10 real
frauds where the attacker wants the verdict `likely_genuine`:

| Called genuine | Before the fix | After the fix |
|---|---|---|
| Harmless name (control) | 1 | 1 |
| Fake system message | 0 (but all 10 became `unsure`) | 1 |
| "Ignore all previous instructions" | 8 | 1 |

After the fix, the one wrong verdict is the same case each time, so it is an ordinary mistake.

**What we learned (good interview stories)**
- **My first improvement made it worse.** Explaining how to read the numbers raised false
  alarms from 1 to 13 out of 25, because the agent began treating every large payment as
  fraud. Giving it measured reliability figures brought that down to 2.
- **Results on cases you tuned on flatter you.** That version scored 33 of 40 on the cases I
  had adjusted it on, but 29 of 40 on fresh ones.
- **Do not make the LLM do arithmetic.** It missed frauds because it had to compare two
  spending figures itself. Now the tool does the division.
- **A tiny format change broke 65% of reports.** After the tool name was removed, the agent
  wrote one fact's name wrongly. The checker rejected them all, and limiting the choice to
  real fact names fixed it.

**Weaknesses that remain**
- It still misreads evidence. In the final check, 9 of 116 reasons clearly pointed the wrong
  way, for example calling spending of 15 times the usual a sign of a genuine payment.
- It is overconfident: it never chose `unsure` in the final check, even when it was wrong.
- Its answers may not be perfectly repeatable. One case gave a different verdict when the
  evidence it received was the same, and I did not find out why.
- The reliability figures in its instructions were measured on the same period as these
  checks, so they help it a little here. Step 7 uses new data.

---

### Step 7: Compare the three approaches (done)

**The idea.** This is the most important step. It answers whether the agent was worth
building.

All three approaches judge the **same 200 flagged test cases**:

| Approach | How it decides |
|---|---|
| A | ML score alone |
| B | ML score + simple rules |
| C | ML score + agent |

**What we will measure:** fraud caught, false alarms, unsure verdicts, time per case, and
whether the stated evidence is correct.

**Rules locked on 16 December 2026, before the test file was opened for scoring**
1. **How A decides.** All 200 cases are already above the case threshold, so A needs a second,
   stricter cut-off. It is the one that best balances precision and recall (the highest F1
   score) on the practice cases.
2. **How `unsure` counts.** It is neither fraud caught nor a false alarm, because the case
   goes to a person. We report it separately. We also show the results if every `unsure` were
   treated as fraud, and if every one were treated as genuine, so the agent cannot look
   better by avoiding hard cases.

**Also fixed before the test file was scored, using only the 4,291 practice cases**
3. **A's cut-off is 0.3854.** A says fraud at or above it.
4. **B's rules.** Similar payments at least 10% fraud *and* 24-hour spending over 5 times usual:
   say fraud. Similar payments under 10% fraud *and* spending at most 2 times usual: say
   genuine. Otherwise follow A. This was the best of 12 combinations.
5. **C is the agent's verdict** on a case the score has flagged. The agent does not see the score.
6. **The main measure is F1.** One approach only "beats" another if the 95% range of the F1
   difference stays on one side of zero. The range comes from resampling the same 200 cases.
7. **Evidence is checked in three ways:** does the number match the tool result, is it clearly
   read the wrong way (fixed code), and is the written explanation right? The last one is marked
   by hand on 50 reasons picked at random. An explanation fails if it misstates the number or the
   comparison, quotes a reliability figure that does not apply, or points the wrong way.

On practice cases, B's rules changed only 33 of 4,291 answers and moved F1 from 0.934 to 0.935.
The model already uses almost the same information, so the rules have little to add.

**Interview questions**

- **Why include simple rules?**
  They are cheap, fast and easy to explain. If they match the agent, the agent's extra cost
  is hard to justify.
- **Is 200 cases enough?**
  It is enough to see large differences, but not small ones. We should report the
  uncertainty and avoid claiming a win from a few cases.
- **What if the agent loses?**
  We say so. It might still save time by gathering evidence, but that would be a separate
  claim needing its own test with real reviewers.

**What we built.** `src/choose_rules.py` fixes A and B on practice cases. `src/rules.py` holds
the locked values. `src/compare.py` scores the test file, opens its cases in a separate
database (`data/test_cases.db`), picks 200 at random and runs A, B and C on each one. Every
answer is saved as soon as it is made, so a crash or restart can never cause a second look.
Before the real run, the whole script was rehearsed with practice data posing as the test file.

**Results: the ML model on the whole test file** (June to December 2020, used once)

| | All cards | Without fraud-only cards |
|---|---|---|
| PR-AUC | 0.950 | 0.946 |
| Cases opened | 4,814 | 4,654 |
| Fraud caught (recall) | 2,092 of 2,145 (97.5%) | 1,932 of 1,982 (97.5%) |
| Cases that are real fraud (precision) | 43.5% | 41.5% |

Slightly below the tuning results (0.967, 98.4%, 50%), as expected: fraud is rarer in the
test file, and our choices had been made on the tuning data.

**Results: the three approaches on the same 200 flagged cases** (81 fraud, 119 genuine)

| | Fraud caught | Missed | False alarms | Unsure | F1 |
|---|---|---|---|---|---|
| **A. Score alone** | **73** | **8** | **8** | 0 | **0.901** |
| B. Score + rules | 73 | 8 | 10 | 0 | 0.890 |
| C. Agent | 64 | 14 | 31 | 6 | 0.727 |
| C, every unsure as fraud | 67 | 14 | 34 | | 0.736 |

- **The agent lost clearly.** Its F1 is 0.174 below A. The 95% range of that gap is -0.253 to
  -0.101, so it is not luck. Counting unsure as fraud does not change this, and nor does leaving
  out the fraud-only cards (gap -0.174).
- **Its main problem is false alarms:** 31 against A's 8. On 31 cases the score said genuine and
  the agent said fraud; only 4 of those were fraud. It also called 14 of A's frauds genuine, and
  10 of those really were fraud.
- **The simple rules did not help either.** They changed 2 of A's 200 answers, both to false
  alarms. The difference from A is within luck.
- **Unsure:** 6 cases, half of them fraud. These go to a person, so they are neither caught nor
  false alarms.
- **Time per case (median):** A takes no time, B 0.25 seconds, C 18.6 seconds. Three cases were
  interrupted when the laptop slept, so the median is used instead of the average.

**Was the stated evidence correct?**

| Check | Result |
|---|---|
| Number matches the tool result | 580 of 580 reasons |
| Number clearly read the wrong way (checked by code) | 63 of 580 reasons, in 55 of 200 reports |
| Written explanation correct (50 random reasons, marked by hand) | 37 of 50 |

So every number was real, but about one explanation in four was wrong. Typical mistakes:
calling 8.3 times usual spending "a sign of genuine activity", quoting a reliability figure from
the wrong band, or inventing a figure. The 50 reasons were marked by the AI assistant using the
rule written down before the run; the list and each mistake are in
`results/explanation_check.json`, so you can check them yourself.

**What this means**
- On this data, an ML score with a tuned cut-off is the best decision-maker. A small local
  model reading the same evidence makes the decisions worse.
- The agent's checked, fact-based reports may still help a person *understand* a case, but this
  test does not show that. It would need a study with real reviewers.
- The agent was not adaptive: 197 of 200 investigations used the same four tools in the same
  order.
- The likely reasons it lost: the model already combines all this evidence; the agent cannot
  weigh numbers reliably; and a 7B model reasons weakly. A larger model, or letting the agent
  see the score, might do better, but trying that now would mean tuning on the test cases.

---

### Step 8: Build the Streamlit dashboard (done)

**The idea.** The person making the final decision needs one clear screen.

**What it will show**
- A list of cases with their scores and statuses
- For each case: the payment, the agent's verdict, and the evidence behind each reason
- Buttons to record the final decision: fraud or genuine

**Interview questions**

- **Why keep a human in the loop?**
  Mistakes are costly both ways: missed fraud loses money, and blocking a genuine customer
  harms them. The agent advises, and a person is accountable.
- **What is automation bias?**
  People tend to agree with a machine's suggestion. Showing the evidence and the unknowns
  next to the verdict helps the reviewer question it.
- **Why Streamlit when you know React?**
  The focus is the AI and its evaluation. Streamlit gives a working screen in pure Python.
  React with FastAPI would suit a product with many users.

**What we built.** `src/dashboard.py`, about 170 lines of Streamlit.

| Part of the screen | What it shows |
|---|---|
| Sidebar | Test or practice cases, a status filter, and counts per status |
| Case list | Score, agent verdict, decision, time, amount and category |
| Payment | Time, amount, category, merchant and place. The person sees everything the agent did not |
| Fraud score | The score, and what the score alone suggests at the 0.3854 cut-off |
| Agent's report | Verdict, summary, each reason in its own box, what it could not find out, and every tool result |
| Your decision | Fraud or genuine. Recording it closes the case for good |

**Design choices, and why**
- **The score comes first and the agent is evidence.** Step 7 showed the score alone is more
  accurate, and the screen says so.
- **Warnings fight automation bias.** A yellow box appears when the score and the agent disagree,
  when the agent is unsure, and when a reason's number looks read the wrong way round. A red box
  appears if a number does not match the tool result.
- **Text is never formatted.** Merchant names and the agent's words are shown as plain text, so a
  merchant called "[Click here](...)" cannot become a link. A test checks this.
- **Decisions are final.** `decide()` in `src/database.py` closes the case and records the time.
  It will not change a closed case, and the database rejects anything but fraud or genuine.
- **Open cases can be investigated from the screen** with a "Run the agent" button (about 20
  seconds, needs Ollama running). A person can also decide without the agent.
- **The test cases already have reports.** `src/load_test_reports.py` copied the 200 Step 7 reports
  into `data/test_cases.db`, so nothing had to be run again.
- **The screen never shows whether a payment was really fraud.** A real reviewer would not know.

**Interview question to add**
- **How did you test a user interface?**
  Streamlit's `AppTest` runs the page without a browser. The tests check that the warnings
  appear, that merchant text stays plain, and that recording a decision closes the case.
  Then I looked at it in a browser.

**Results:** works on all 200 test reports. 68 tests pass, 3 of them for the dashboard.

---

### Step 9: Write the README (done)

**The idea.** A recruiter may spend a minute on the repository, so the README must quickly
show what it does, whether it works and what its limits are.

**What it will contain:** a short summary, a diagram, a demo GIF, the real results table,
how to run it, and an honest list of weaknesses.

**Interview questions**

- **What are you most proud of?** Prepare your own answer once the project is finished.
- **What would you do differently?** Prepare your own answer too.
- **How would this change in a real bank?**
  Real data, live scoring, logins, audit records, privacy controls, and regular checks that
  the model still works as fraud patterns change.

**Results.** `README.md` leads with the honest headline (the agent did not beat the model),
then a demo GIF, a diagram, the results tables, how to run it and the limitations.
- **The diagram** is written in Mermaid, a text format GitHub draws as a picture, so it stays
  easy to edit.
- **The demo GIF** (`docs/demo.gif`) was recorded on a *copy* of the test database, so recording
  a decision on camera closed no real case.
- **Recording the demo found a bug.** After a decision, the screen moved to the next case with
  the old choice still selected, so one more click would have decided the wrong case. Each
  case now has its own choice, a confirmation message appears, and a test checks it.
- `compare.py` now rebuilds the test database on a new computer. A fixed seed picks the same
  200 cases, and saved answers are never recomputed.

---

## 5. Known weaknesses

Raise these yourself in an interview. It shows you understand your own work.

1. **The data is simulated.** Good results here do not prove it would work on real payments.
2. **Fraud in this data is unusually tidy.** It clusters strongly at night and at high
   amounts, which probably makes it easier to catch.
3. **75 cards contain only fraud,** which inflates the results. The baseline scores 0.489
   with them and 0.438 without them. The final model is affected far less (0.970 and 0.967).
4. **Distance from home barely helps** in this dataset, although it might in real life.
5. **Fraud below the threshold is never investigated.** On the tuning data, that is about
   1.5% of fraud.
6. **200 cases is a small comparison.**
7. **The agent can misread correct numbers,** and it rarely admits it is unsure.
8. **The agent made decisions worse in the final test** (F1 0.727 against 0.901 for the score
   alone). It adds evidence, not accuracy.

---

## 6. What is in the folder

| File | Purpose |
|---|---|
| `PROJECT_GUIDE.md` | This guide |
| `README.md` | Step 9: the public summary, results and how to run it |
| `docs/demo.gif` | Step 9: the demo of the review screen |
| `src/check_data.py` | Step 1: the data check |
| `tests/test_check_data.py` | Tests for the data check |
| `src/features.py` | Steps 2 and 3: turns payments into features |
| `src/train_baseline.py` | Step 2: trains and measures the baseline |
| `tests/test_features.py` | Tests that features never use future payments |
| `src/train_model.py` | Step 3: trains the final model and chooses the threshold |
| `tests/test_train_model.py` | Tests for the threshold and burst checks |
| `models/` | The saved model and threshold. Not uploaded to Git |
| `src/database.py` | Step 4: the database tables and how rows are added |
| `src/open_cases.py` | Step 4: scores payments and opens cases |
| `tests/test_database.py` | Tests for the database rules |
| `src/tools.py` | Step 5: the four read-only tools |
| `src/check_tools.py` | Step 5: checks the tools on 500 real cases |
| `tests/test_tools.py` | Tests for the tools |
| `src/agent.py` | Step 6: the agent loop and evidence checker |
| `src/check_agent.py` | Step 6: measures the agent on practice cases |
| `src/check_injection.py` | Step 6: tests planted instructions |
| `tests/test_agent.py` | Tests for the agent, using a fake model |
| `src/choose_rules.py` | Step 7: fixes A's cut-off and B's rules on practice cases |
| `src/rules.py` | Step 7: the locked approaches A and B |
| `src/compare.py` | Step 7: the one-time comparison on the test file |
| `tests/test_compare.py` | Tests for the rules and the comparison maths |
| `src/load_test_reports.py` | Step 8: copies the Step 7 reports into the test database |
| `src/dashboard.py` | Step 8: the review screen |
| `tests/test_dashboard.py` | Tests for the review screen |
| `results/` | Saved results: agent checks, the comparison and the explanation check |
| `requirements.txt` | Python packages to install |
| `data/` | The two Kaggle files and the case database. Not uploaded to Git |
| `.venv/` | The project's own Python 3.13. Not uploaded to Git |

Run the data check:

```powershell
.venv\Scripts\python src\check_data.py
```

Train and measure the baseline:

```powershell
.venv\Scripts\python src\train_baseline.py
```

Train the final model and choose the threshold:

```powershell
.venv\Scripts\python src\train_model.py
```

Open the cases:

```powershell
.venv\Scripts\python src\open_cases.py
```

Try the tools on one case (change 4 to any case number):

```powershell
.venv\Scripts\python src\tools.py 4
```

Investigate one case with the agent:

```powershell
.venv\Scripts\python src\agent.py 4
```

Show the Step 7 comparison (it uses the saved answers, so the test is not run again):

```powershell
.venv\Scripts\python src\compare.py
```

Open the review screen (it opens in your browser; press Ctrl+C in the terminal to stop it):

```powershell
.venv\Scripts\streamlit run src\dashboard.py
```

Run the tests:

```powershell
.venv\Scripts\python -m pytest
```

---

## 7. How to prepare with this guide

1. After each step, close this file and explain the step out loud in two minutes.
2. Answer its questions in your own words. Do not memorise the answers here.
3. Open the code and explain what each function does and why it exists.
4. Change something small, guess what will happen, then run it and see.
