# Challenges & answers

Every hard question a recruiter, risk team or model validator could ask, with the evidence behind each answer. Numbers come from `docs/VALIDATION_REPORT.md`, which `python validate.py` regenerates.

---

**"It's synthetic data. Doesn't the model just learn the rules you wrote?"**
Partly, and the project is built to limit that and to show it openly:
- Default is caused by what happens *after* the application: job loss, extra shocks, 4% unseen-cause defaults and 5% label noise. The features can't see any of it.
- A model trained **without** gig, struggling or hourly earners scores within about 0.02 AUC on that group.
- With half as many shocks, the gain shrinks from +62% to +46%. The result moves in the direction you'd expect when bank data carries less signal.

- **Real data:** the same feature code was run on the Berka dataset (real Czech bank transactions, 598 loans with real outcomes). The cash-flow model reaches **AUC 0.85** vs 0.69 for application information alone, and 8 of 9 testable features behave as the model assumes. The one exception, rent share, is reported rather than hidden.

The project claims the *method* works. It does not claim this is how the model would perform on today's loans: Berka is small (61 defaults) and from the 1990s.

**"+62% sounds too good. Is it one lucky run?"**
It was tested on 5 independent synthetic populations:
- **+62% to +120%** (median +89%) at a 40% approval operating point, positive in 5 out of 5.
- It is largest when the lender is strict, and smaller at higher approval levels (+38% to +52% at 60%).

The app's headline is the most conservative of the 5 runs.

**"Your baseline is a straw man."**
There is a second challenger, credit score **+ stated income**, the classic application data:
- Second Look still approves **+23% to +80% more** (median +50%) at the same default rate.
- **Cash flow alone** (no credit score) beats the score alone in all 5 populations, and the combination beats both everywhere.

**"Isn't the lift just people with no credit score?"**
They are a big part of it:
- The score-only model approves about 3% of them; Second Look approves about 71%, with a default rate after approval of about 16%, in line with everyone else's.
- The lift also holds for applicants who *have* a score: their approval rate goes from 53% to 63% (main run).

**"Are the reasons real, or decoration?"**
They were tested three ways:
- **Faithfulness:** setting a declined applicant's #1 reason to the typical approved value lowers their risk **100%** of the time. A random factor does so only **55%** of the time.
- **Stability:** the top-3 reasons overlap **0.89** across 5 retrained models.
- **Accuracy:** unit tests check that every number in a reason matches the applicant's own data.

The reasons come from the decision model itself, not a separate approximation. That's what Reg B's "specific and accurate" standard requires.

**"Why do some declines show only 1 or 2 reasons?"**
Only factors that actually pushed *that* applicant's risk up are shown (93% get ≥2, 83% get 3). Padding the list with factors that didn't count against someone would make the reasons inaccurate.

**"Can people game it by parking money in their account?"**
Yes, before the fix:
- A $2,000 deposit 7 days before applying flipped **11%** of declined applicants to approve. $5,000 parked for 45 days flipped **25%**.
- The defense: balances and cash flow only count **earned** money (pay deposits). Every attack now flips **0%**.
- Trade-off: a genuine transfer from savings is ignored too. A real lender could reverse that only for transfers verified as coming from the applicant's own older accounts.

**"Are the probabilities calibrated?"**
- Predicted default rates are within about 1–3 points of actual rates (Brier 0.152 vs 0.171 for the score model).
- An isotonic or Platt calibration step was tested on 3 seeds. It helped once and hurt twice, so it was **left out**. The decision is documented rather than hidden.

**"Did you test the headline metric itself?"**
Yes, and a test caught a real flaw:
- The first version took the largest approval count *anywhere* on the curve that stayed within the target default rate, so noise far down the curve could inflate the result.
- It now uses the crossing **nearest to the baseline's operating point**, and a test checks that two identical models show about 0 lift.
- There's also a hand-worked 10-applicant example with known answers.

**"You trained on everyone's outcome. A real lender only sees how the people it approved repay."**
Right, and this was tested directly, because it is the classic credit-modelling trap (selection bias / reject inference):
- Trained **only** on the credit-score policy's past approvals, Second Look's gain almost disappears: **+1%**. The old policy approved almost nobody without a credit score, so the model never sees one repay, and those are exactly the people cash flow helps most.
- Approving a small **random** share of declined applicants to learn from (a *test-and-learn* sample) fixes it. **5% (210 extra loans) brings the gain back to +47%**, and 10% to +56%.
- The lesson for a lender like Propel: a cash-flow model is only as good as the outcomes you let yourself observe. A controlled champion/challenger rollout that deliberately approves some declined applicants is what makes the gain real.

Classic statistical fixes (parceling, augmentation) were not used: research finds their gains modest and unreliable ([Kozodoi & Lessmann 2024](https://arxiv.org/abs/2407.13009)). Evidence: [validation §9](VALIDATION_REPORT.md).

**"Propel uses time-series deep learning. Why didn't you?"**
On purpose:
- With 7,000 training loans and 12 well-designed features, gradient-boosted trees match or beat deep models. Tree ensembles are the standard winner on tabular credit data.
- LightGBM supports **monotonic constraints** (more overdrafts can never lower risk) and **exact TreeSHAP** explanations. Those two properties make the reasons faithful and stable, which is the project's core strength. A sequence model would need approximate explanations.
- Deep learning pays off with what Propel has: raw transaction sequences for **2M+ real loans**, where the model can find patterns no hand-made feature captures. The features here are the human-readable version of the same signals (income, spending, buffers, overdrafts).

**"Is it fair?"**
- There are no protected characteristics in synthetic data, so approval and default rates are reported by credit-file status and earner type.
- Every earner type is approved more often except "struggling", whose default rate is above 50%. The difference tracks risk, not group membership.
- Real data would need proxy-based testing (e.g. BISG) and adverse impact ratios.

**"Does the score drift between training and test periods?"**
PSI (Population Stability Index) is below 0.01 in every population. The usual alarm level is 0.25.

**"How does this compare with what Propel built?"**
Same idea, much smaller and fully transparent:
- Propel's model is in-house time-series deep learning on 6 months of Plaid bank data, trained on repayment outcomes from more than 2 million real loans. That data is its real advantage.
- This project shows how such a model is **measured** (swap-set at an equal default rate), **explained** (faithful, stable, specific reasons) and **defended** (against gaming), which are the parts Propel hasn't published.

**"Can I reproduce it?"**
`python run_all.py` rebuilds everything from scratch in about 2 minutes, with fixed seeds and pinned packages. CI runs the test suite on every push.
