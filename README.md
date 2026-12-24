# Second Look

**A cash-flow model approves more people than a credit-score model at the same default rate, and every decision comes with specific, plain-language reasons that are tested to be faithful.**

This is a transparent, small-scale version of the experiment Propel Holdings described in its 18 Nov 2026 announcement ("Propel Launches Next-Generation AI Cash-Flow Underwriting Model, Partners with Plaid"). Propel said its model reads six months of bank transactions and can "approve more consumers at the same risk thresholds." This project shows how that claim is **measured**, **explained** and **defended**. The main data is synthetic, and the same feature code is also checked on **real bank transactions** (the Berka dataset).

![Approval rate vs default rate](figures/approval_vs_default.png)

| Results page | An applicant the credit score declines and Second Look approves |
|---|---|
| ![Results page](figures/app_results.jpg) | ![Applicant page](figures/app_applicant.jpg) |

## Results at a glance

| | Result | Evidence |
|---|---|---|
| **Extra approvals at the same default rate** | **+62%** in the main run; **+62% to +120%** across 5 independent populations (median +89%) | [validation §1](docs/VALIDATION_REPORT.md) |
| **Trained only on loans a lender can see** (selection bias) | Past approvals only: **+1%**. With a 5% random test-and-learn sample (210 extra loans): **+47%** | [validation §9](docs/VALIDATION_REPORT.md) |
| Against a stronger score + income baseline | +23% to +80% (median +50%) | [validation §1](docs/VALIDATION_REPORT.md) |
| AUC: credit score → cash flow only → both | 0.655 → 0.669 → **0.728** (main run) | [validation §1](docs/VALIDATION_REPORT.md) |
| Applicants with no credit score | 3% → **71%** approved, default rate after approval 15.9% | [validation §6](docs/VALIDATION_REPORT.md) |
| **Reasons are faithful**: fixing the #1 reason lowers the risk | **100%** of declines (a random factor: 55%) | [validation §7](docs/VALIDATION_REPORT.md) |
| Reasons are stable across 5 retrains | 0.89 overlap | [validation §7](docs/VALIDATION_REPORT.md) |
| Gaming: money parked before applying | flipped 11–25% of declined applicants to approve → **0%** with the defense | [validation §5](docs/VALIDATION_REPORT.md) |
| Robustness | 10% missing transactions: AUC 0.728 → 0.709 · unseen earner types: within ~0.02 AUC | [validation §3–4](docs/VALIDATION_REPORT.md) |
| **Real bank data** (Berka, Czech bank, 598 loans) | same features reach **AUC 0.85** vs 0.69 for application info alone; 8 of 9 testable features behave as assumed | [validation §8](docs/VALIDATION_REPORT.md) |

Tough questions with answers and evidence are in **[docs/CHALLENGES.md](docs/CHALLENGES.md)**. Intended use and limits are in **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.

## The core strength: reasons you can trust
Every decision shows the 3 factors that moved *this* applicant's risk the most, using their own numbers:

> **Applicant #8603: declined**
> - Credit score of 502
> - Spent $347 more than earned per month on average
> - Account was overdrawn by $651 on average the day before payday

Declined applicants also see **what would change the decision**:

> - With **a credit score of 675** (typical of approved applicants): risk 27% → **12%**, would be approved
> - With **rent at 34% of income**: risk 27% → **23%**, still declined

They also get a **sample decline letter** in the format US lending rules expect, built from a template rather than an LLM. Each reason is labelled with the matching **Regulation B (Form C-1) checklist item** when one fits, e.g. *"Excessive obligations in relation to income: rent takes 47% of monthly income"*. Otherwise it uses "Other, specify" rather than ticking the closest box, as the CFPB requires. The letter also carries the ECOA and FCRA notices.

![Sample decline letter](figures/app_decline_letter.jpg)

The reasons come from the decision model itself (SHAP on the LightGBM model), not from a separate approximation. They are tested for **faithfulness** (fixing the reason must lower the risk), **stability** (they survive retraining) and **accuracy** (every number matches the applicant's data).

## Key ideas (one line each)
- **Default ("bad")**: missed 2 payments in a row within 6 months of getting the loan.
- **Observation window**: the 6 months of bank data *before* the application. Features may only use this, and a test enforces it.
- **AUC**: how well a model ranks risky people above safe ones (0.5 = random, 1.0 = perfect).
- **Swap-set**: comparing two models at the **same default rate** to see which approves more people.
- **PSI**: whether a score's distribution has shifted between two periods (<0.10 = stable).

## How it works
1. **`generate_data.py`** simulates 10,000 applicants across 4 earner types, each with 12 months of daily bank activity and a $1,000 loan whose first six monthly $100 payments are tracked. **Default happens because the balance can't cover a payment.** Risk the bank data can't see (job loss after applying, unseen life events, label noise, willingness to repay) keeps it realistic.
2. **`features.py`** builds 12 features from the 6 months before the application. It counts only *earned* money, which is the gaming defense.
3. **`train.py`** trains model A (logistic regression on the credit score) and model B (LightGBM with **monotonic constraints**), then runs the swap-set with bootstrap confidence intervals.
4. **`reasons.py`** builds SHAP-based reasons, plus "what would change this decision".
5. **`validate.py`** answers every challenge with a test: 5 populations, a stronger baseline, an ablation, calibration, PSI, held-out earner types, missing data, gaming, fairness and reason quality. It writes [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md).
6. **`berka_check.py`** runs the same features on real Czech bank transactions with real loan outcomes.
7. **`app.py`** is a 5-page Streamlit app:
   - **Results**: the headline, with a control for how many applicants a lender approves today. The gain, its range and the chart follow it.
   - **Applicant**: decisions, reasons, what would change it, a sample letter and a balance chart.
   - **Try it yourself**: sliders that rebuild an applicant and re-decide live.
   - **Be the underwriter**: a game where you approve or decline real test applicants and get scored against both models.
   - **Validation**: every challenge test.

## Run it
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # macOS/Linux: .venv/bin/python
.venv/Scripts/python run_all.py                             # data → models → reasons → validation → tests (~2 min)
.venv/Scripts/python -m streamlit run app.py
```
On Windows, once that setup is done, double-click `Second Look.cmd` to open the app. Pages and the control have their own links, for example `?page=Validation` or `?today=60`.

The app does not watch its files, which keeps opening it fast. While editing the code, add `--server.fileWatcherType auto` to the last command.

Skipping `run_all.py` is fine: on a fresh clone (or a cloud deploy) the app builds the synthetic data and models itself on first start, in about a minute.
The 31 tests cover:
- leakage
- the swap-set maths (with a hand-worked example), and the control on Results giving the same answers
- the test-and-learn sampler
- reason faithfulness and accuracy
- the Reg B checklist mapping and the decline letter
- the real-data adapter
- every app page, including the sliders and the game

CI runs them on every push ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Decisions made along the way (and why)
- **Tested the classic credit-modelling trap: selection bias.** Trained only on the loans a real lender would have outcomes for (its past approvals), the gain fell to +1%, because the old policy never approved anyone without a credit score. A 5% random test-and-learn sample brought it back to +47%. This is the project's most practical lesson for a real rollout.
- **Tuned the simulation down from a +123% first result.** It was not believable, so the credit score got more informative and more unseen risk was added.
- **Fixed the headline metric after a test caught a flaw.** It now matches at the crossing nearest the baseline's operating point.
- **Dropped a calibration step.** It helped on 1 of 3 seeds and hurt on 2.
- **Added the earned-money-only gaming defense** after the attack test flipped up to 25% of declines.

## Limits
- **Every simulated applicant's outcome is known; a real lender's is not.** Without a test-and-learn sample the gain mostly disappears (+1%). See validation §9.
- **The main data is synthetic.** The results show the method works, not how it would perform on real loans. The real-data check (Berka) is small (61 defaults) and from the 1990s, so it confirms the direction of the signals, not production accuracy. How much cash flow helps depends on how much real default risk shows up in bank data.
- **The baseline is deliberately simple.** Propel compares its new model with an already strong model, so these lifts are **not comparable** with Propel's "up to 15%" estimate.
- **Propel's real advantage is its repayment history from 2M+ real loans**, which no public project can reproduce.

## Files
```
generate_data.py   synthetic applicants and transactions
features.py        12 features (earned-money-only gaming defense) + daily balance helper
train.py           models, AUC, swap-set, bootstrap, calibration metrics, chart
reasons.py         SHAP reasons + "what would change this decision"
validate.py        validation suite (incl. test-and-learn) -> docs/VALIDATION_REPORT.md
berka_check.py     same features on real bank data (download 3 files into berka_raw/, see the docstring)
run_all.py         one command for everything
ui_theme.py, ui/    how the app looks: one stylesheet, page parts and the chart style
app.py             Streamlit app (Results · Applicant · Try it yourself · Be the underwriter · Validation)
tests/             leakage, swap-set, reasons, app smoke tests
docs/              MODEL_CARD.md · CHALLENGES.md · VALIDATION_REPORT.md
figures/           exported charts
```
