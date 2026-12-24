# Model card: Second Look

## What it is
A credit-risk model that predicts whether a loan applicant will miss two payments in a row within 6 months. It combines a credit score with 10 cash-flow features computed from the 6 months of bank transactions *before* the application. Every decision comes with up to 3 specific, plain-language reasons.

**Not for real lending.** This model was trained and tested only on synthetic data. It is a portfolio demonstration of method, inspired by Propel Holdings' AI cash-flow underwriting announcement (18 Nov 2026).

## Intended use
- Show how cash-flow underwriting is **measured** (swap-set at an equal default rate) and **explained** (specific reasons, a "what would change this decision" view).
- Audience: risk, analytics and data teams evaluating the approach.

## Out-of-scope uses
Real credit decisions, any real person's data, pricing, or limit setting.

## Data
- `generate_data.py`: 10,000 simulated applicants in 4 earner types (steady salaried 38%, hourly 30%, gig 20%, struggling 12%). Each has 364 days of daily bank activity and a $1,000 loan. The first six monthly payments of $100 are tracked to decide whether the borrower defaulted (they are the start of the repayment schedule, not the whole loan).
- **Default** is caused by the simulation: a payment is missed when the balance can't cover it, or when a hidden low "willingness to repay" applies. **Bad** = 2 consecutive missed payments.
- Risk the bank data can't see is built in on purpose: job loss and extra shocks after the application, 4% unseen-cause defaults, and 5% label noise.
- The credit score reflects hidden willingness (strongly) and financial health (partly). 25% of applicants have no score.
- Split: the oldest 70% of applications train the models, and the newest 30% test them (out of time). The default rate is about 24%.

## Models
| | Inputs | Algorithm |
|---|---|---|
| A (baseline) | credit score, thin-file flag | logistic regression |
| A2 (challenger, in validation) | + stated monthly income | logistic regression |
| **B (Second Look)** | credit score, thin-file flag + 10 cash-flow features | LightGBM, 300 trees, 15 leaves, **monotonic constraints** |

The monotonic constraints mean, for example, that more overdrafts can never *lower* the predicted risk. That keeps the reasons logically consistent.

## Performance (see `docs/VALIDATION_REPORT.md` for every number)
- AUC: A ≈ 0.61–0.66, A2 ≈ 0.67–0.69, cash flow only ≈ 0.67–0.69, **B ≈ 0.72–0.74** (5 populations).
- **Extra approvals at the same default rate**, at a 40% approval operating point: median **+89%** (range +62% to +120%) vs A, and median **+50%** (range +23% to +80%) vs A2.
- Calibration: B's predicted default rates are within about 1–3 points of actual rates. A separate calibration step was tested and **not adopted** because it did not reliably help.
- Score stability between the training and test periods: PSI < 0.01.

## Real-data check (Berka, PKDD'99)
The same feature code was run on real transactions from a Czech bank (1993–1998): 598 loans with at least 6 months of history, 10.2% defaulted, and no credit score. Using 5-fold cross-validation repeated 10 times:
- The cash-flow model reaches **AUC 0.85** (2.5th–97.5th percentile of folds: 0.70–0.95), vs 0.69 for application information alone.
- 8 of 9 testable features point the direction the model assumes. Rent share is the exception: households with regular bill payments were safer.
- This is a direction check, not proof of performance on today's loans: there are 61 defaults, from the 1990s.

## Explanations (the core strength)
- **Method:** SHAP values from the decision model itself (LightGBM's own exact calculation on model B). This follows the CFPB's position that adverse action reasons must be *specific and accurate* even for complex models (Circulars 2022-03 and 2023-03).
- Credit score and thin-file flag are merged into one "credit history" reason.
- **Faithfulness:** setting the #1 decline reason to the typical approved value lowers the risk for **100%** of tested declines, vs **55%** when a random factor is changed.
- **Stability:** top-3 reasons overlap **0.89** (Jaccard) across 5 retrained models.
- **Sample decline letter:** built from a template (no LLM) with the decision, the specific reasons, steps that could help, and the ECOA and FCRA notices. It's clearly marked as a fictional lender and a demo.
- **Coverage:** every decline has ≥1 reason, 93% have ≥2 and 83% have 3. When only 1–2 factors actually raised an applicant's risk, only those are shown, rather than padding the list with inaccurate reasons.

## Fairness view
Synthetic data has no protected characteristics. Approval and default rates are reported by credit-file status and earner type.
- Applicants with no credit score go from about 3% approved (model A) to about 71% (model B), with a default rate after approval in line with everyone else's.
- The only group approved less often (struggling earners) has a default rate above 50%.
- With real data, fairness testing would use proxy methods (e.g. BISG, which estimates demographics from name and location) and adverse impact ratios.

## Robustness and gaming
- 10% of transactions missing: AUC drops from about 0.73 to 0.71. Never trained on a given earner type: AUC within about 0.02.
- **Gaming defense:** balance and cash-flow features count only *earned* money (pay deposits), so money parked in the account before applying is ignored. Without the defense, a $2,000 to $5,000 deposit flipped 11–25% of declined applicants to approve; with it, 0%.
  - **Trade-off:** a genuine transfer from the applicant's own savings is ignored too.

## Limits
1. The data is synthetic. The results show the method works, not how it would perform on real loans. How much the cash-flow data helps depends on how much real default risk shows up in bank data (shown by the "half shocks" test).
2. The baseline is deliberately simple. Propel compares against an already strong model, so these lifts are **not comparable** with Propel's "up to 15%" estimate.
3. One loan product, one outcome definition, a 6-month window, and no macroeconomic changes over time.
4. Propel's real advantage, repayment history from more than 2 million real loans, cannot be reproduced with public data.
5. **Selection bias:** here every applicant's outcome is known. A real lender only observes outcomes for loans it made. Trained only on past approvals, the gain falls to +1%; a 5% random test-and-learn sample restores it to +47% (validation §9). A real rollout needs a controlled exploration sample.

## Monitoring ideas (for a real deployment)
Track PSI of the score and of each feature every month, compare actual vs predicted default rates for each new loan cohort, and track reason-code frequencies (a sudden shift means the data or the population changed). Revalidate when PSI exceeds 0.25 or calibration error exceeds 5 points.
