"""Step 6 - Turn Second Look's decisions into 3 specific, plain-language reasons.

How it works:
  1. SHAP values measure how much each feature pushed THIS applicant's risk up or down.
     LightGBM works them out itself, exactly, for its own trees.
  2. Credit score + thin-file flag are merged into one "credit history" reason.
  3. Declines: the 3 features that pushed risk UP the most.
     Approvals: the 3 features that pushed risk DOWN the most.
  4. Each reason is filled in with the applicant's own numbers.

Usage:
    python reasons.py            # writes models/reasons.parquet, prints 20 examples to hand-check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES

N_REASONS = 3


def money(v: float) -> str:
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def pct(v: float) -> str:
    return f"{v:.0%}"


# feature -> (reason when it pushed risk UP, reason when it pushed risk DOWN)
TEMPLATES = {
    "avg_monthly_income": (
        lambda r: f"Average monthly income of {money(r.avg_monthly_income)} is low for this loan",
        lambda r: f"Average monthly income of {money(r.avg_monthly_income)}",
    ),
    "income_variability": (
        lambda r: f"Irregular income: pay deposits varied by {pct(r.income_variability)} from one to the next",
        lambda r: f"Steady pay: deposits varied by only {pct(r.income_variability)}",
    ),
    "months_expenses_over_income": (
        lambda r: f"Spending was more than income in {r.months_expenses_over_income:.0f} of the last 6 months",
        lambda r: f"Spending stayed below income in {6 - r.months_expenses_over_income:.0f} of the last 6 months",
    ),
    "avg_monthly_net_cash_flow": (
        lambda r: (f"Spent {money(-r.avg_monthly_net_cash_flow)} more than earned per month on average"
                   if r.avg_monthly_net_cash_flow < 0 else
                   f"Only {money(r.avg_monthly_net_cash_flow)} left over per month on average"),
        lambda r: f"Average of {money(r.avg_monthly_net_cash_flow)} left over each month",
    ),
    "rent_to_income": (
        lambda r: f"Rent takes {pct(r.rent_to_income)} of monthly income",
        lambda r: f"Rent takes a manageable {pct(r.rent_to_income)} of monthly income",
    ),
    "loan_payments_to_income": (
        lambda r: f"Existing loan payments take {pct(r.loan_payments_to_income)} of monthly income",
        lambda r: ("No existing loan payments" if r.loan_payments_to_income == 0 else
                   f"Existing loan payments are only {pct(r.loan_payments_to_income)} of monthly income"),
    ),
    "overdraft_fees": (
        lambda r: f"{r.overdraft_fees:.0f} overdraft fees in the last 6 months",
        lambda r: ("No overdraft fees in the last 6 months" if r.overdraft_fees == 0 else
                   f"Only {r.overdraft_fees:.0f} overdraft fee{'s' if r.overdraft_fees > 1 else ''} in the last 6 months"),
    ),
    "pct_days_negative": (
        lambda r: f"Account balance was below $0 on {pct(r.pct_days_negative)} of days",
        lambda r: ("Account balance never went below $0" if r.pct_days_negative == 0 else
                   f"Account balance was below $0 on only {pct(r.pct_days_negative)} of days"),
    ),
    "min_balance": (
        lambda r: f"Lowest balance in the last 6 months was {money(r.min_balance)}",
        lambda r: f"Balance never fell below {money(r.min_balance)}",
    ),
    "avg_balance_before_payday": (
        lambda r: (f"Account was overdrawn by {money(-r.avg_balance_before_payday)} on average the day before payday"
                   if r.avg_balance_before_payday < 0 else
                   f"Only {money(r.avg_balance_before_payday)} left on average the day before payday"),
        lambda r: f"{money(r.avg_balance_before_payday)} still in the account on average the day before payday",
    ),
    "credit_history": (
        lambda r: ("Limited credit history (no credit score)" if r.thin_file else
                   f"Credit score of {r.credit_score:.0f}"),
        lambda r: ("No credit score, so the decision rests on bank activity" if r.thin_file else
                   f"Good credit score of {r.credit_score:.0f}" if r.credit_score >= 670 else
                   f"Credit score of {r.credit_score:.0f}"),
    ),
}
GROUPS = [f for f in FEATURE_NAMES if f not in ("credit_score", "thin_file")] + ["credit_history"]

# Regulation B, Appendix C, Form C-1 checklist wording (12 CFR 1002). A reason is mapped to a
# checklist item ONLY when that item accurately describes it. Cash-flow behaviour has no accurate
# checklist item, so it uses "Other, specify" - Appendix C tells creditors to add reasons rather
# than tick the closest box, and CFPB Circular 2023-03 says the same for complex models.
REG_B_CHECKLIST = [
    "Credit application incomplete", "Insufficient number of credit references provided",
    "Unacceptable type of credit references provided", "Unable to verify credit references",
    "Temporary or irregular employment", "Unable to verify employment", "Length of employment",
    "Income insufficient for amount of credit requested", "Excessive obligations in relation to income",
    "Unable to verify income", "Length of residence", "Temporary residence", "Unable to verify residence",
    "No credit file", "Limited credit experience", "Poor credit performance with us",
    "Delinquent past or present credit obligations with others", "Collection action or judgment",
    "Garnishment or attachment", "Foreclosure or repossession", "Bankruptcy",
    "Number of recent inquiries on credit bureau report", "Value or type of collateral not sufficient",
    "Other, specify",
]
_REG_B = {
    "avg_monthly_income": "Income insufficient for amount of credit requested",
    "rent_to_income": "Excessive obligations in relation to income",
    "loan_payments_to_income": "Excessive obligations in relation to income",
}


def reg_b_category(group: str, thin_file: bool) -> str:
    """Form C-1 checklist item for a decline reason group."""
    if group == "credit_history":
        return "No credit file" if thin_file else "Other, specify"
    return _REG_B.get(group, "Other, specify")


# Short phrases for "What would change this decision" (value = typical approved applicant).
LEVER_TEXT = {
    "avg_monthly_income": lambda v: f"monthly income of {money(v)}",
    "income_variability": lambda v: f"steadier pay (deposits varying by {pct(v)})",
    "months_expenses_over_income": lambda v: f"spending above income in only {v:.0f} of 6 months",
    "avg_monthly_net_cash_flow": lambda v: f"{money(v)} left over each month",
    "rent_to_income": lambda v: f"rent at {pct(v)} of income",
    "loan_payments_to_income": lambda v: f"existing loan payments at {pct(v)} of income",
    "overdraft_fees": lambda v: f"{v:.0f} overdraft fees",
    "pct_days_negative": lambda v: f"balance below $0 on {pct(v)} of days",
    "min_balance": lambda v: f"a lowest balance of {money(v)}",
    "avg_balance_before_payday": lambda v: f"{money(v)} left the day before payday",
    "credit_history": lambda v: f"a credit score of {v:.0f}",
}


def group_features(group: str) -> list[str]:
    return ["credit_score", "thin_file"] if group == "credit_history" else [group]


def reference_profile(scored: pd.DataFrame) -> dict:
    """Typical (median) values among applicants Second Look approves."""
    ref = scored.loc[scored["approved_b"], FEATURE_NAMES].median().to_dict()
    ref["thin_file"] = 0.0
    return {k: float(v) for k, v in ref.items()}


def decision_levers(model, row: pd.Series, groups: list[str], reference: dict) -> list[dict]:
    """For each reason, re-score the applicant with that factor at the typical approved level.

    This is also the faithfulness check: if a reason is real, fixing it must lower the risk.
    """
    base = pd.DataFrame([row[FEATURE_NAMES].astype(float)])
    p0 = float(model.predict_proba(base)[:, 1][0])
    out = []
    for g in groups:
        changed = base.copy()
        for f in group_features(g):
            changed[f] = reference[f]
        p1 = float(model.predict_proba(changed)[:, 1][0])
        value = reference["credit_score"] if g == "credit_history" else reference[g]
        out.append({"group": g, "text": LEVER_TEXT[g](value), "risk_before": p0, "risk_after": p1})
    return out


class Explainer:
    def __init__(self, model):
        self.model = model

    def group_contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value per reason group (positive = pushed risk UP).

        Asking LightGBM directly gives the same numbers as the `shap` package, without the seven seconds
        that package takes to load. The last column is the starting point everyone shares.
        """
        sv = self.model.predict(X[FEATURE_NAMES], pred_contrib=True)[:, :-1]
        sv = pd.DataFrame(sv, columns=FEATURE_NAMES, index=X.index)
        sv["credit_history"] = sv.pop("credit_score") + sv.pop("thin_file")
        return sv[GROUPS]

    @staticmethod
    def pick_groups(contrib_row: pd.Series, approved: bool) -> list[str]:
        if approved:   # approvals: what pushed risk DOWN the most
            return list(contrib_row[contrib_row < 0].sort_values().index[:N_REASONS])
        return list(contrib_row[contrib_row > 0].sort_values(ascending=False).index[:N_REASONS])

    def reasons(self, X: pd.DataFrame, approved: np.ndarray, with_groups: bool = False):
        contrib = self.group_contributions(X)
        out, groups = [], []
        for (idx, row), ok in zip(X.iterrows(), approved):
            picks = self.pick_groups(contrib.loc[idx], bool(ok))
            out.append([TEMPLATES[g][0 if not ok else 1](row) for g in picks])
            groups.append(picks)
        return (out, groups) if with_groups else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    args = ap.parse_args()
    import joblib  # only needed here, so importing this module stays quick

    m = Path(args.models)
    model_b = joblib.load(m / "model_b.joblib")
    scored = pd.read_parquet(m / "test_scored.parquet")

    explainer = Explainer(model_b)
    reasons, groups = explainer.reasons(scored, scored["approved_b"].to_numpy(), with_groups=True)
    contrib = explainer.group_contributions(scored)

    out = pd.DataFrame({"applicant_id": scored["applicant_id"],
                        "reasons": [json.dumps(r) for r in reasons],
                        "reason_groups": [json.dumps(g) for g in groups]})
    out = pd.concat([out, contrib.add_prefix("shap_").reset_index(drop=True)], axis=1)
    out.to_parquet(m / "reasons.parquet", index=False)
    (m / "reference_profile.json").write_text(json.dumps(reference_profile(scored), indent=2))

    counts = pd.Series([len(r) for r in reasons]).value_counts().sort_index()
    print("reasons per applicant:", counts.to_dict())

    # 20 examples to hand-check (10 swap-ins, 5 approved by both, 5 declined by both)
    swap_in = scored.index[~scored.approved_a & scored.approved_b][:10]
    both = scored.index[scored.approved_a & scored.approved_b][:5]
    neither = scored.index[~scored.approved_a & ~scored.approved_b][:5]
    for i in [*swap_in, *both, *neither]:
        r = scored.loc[i]
        tag = ("SWAP-IN" if not r.approved_a and r.approved_b else
               "BOTH APPROVE" if r.approved_b else "BOTH DECLINE")
        print(f"\n#{r.applicant_id} [{tag}] defaulted={r.bad}  PD_A={r.pd_a:.2f} PD_B={r.pd_b:.2f}")
        for txt in reasons[i]:
            print("   -", txt)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- sample decline letter
LENDER = "Second Look Demo Lending (fictional)"


def decline_letter(applicant_id: int, reasons: list[str], levers: list[dict] | None = None,
                   uses_credit_score: bool = True, date: str | None = None,
                   categories: list[str] | None = None) -> str:
    """A SAMPLE adverse action notice built from the model's own reasons (template, no LLM).

    Follows the structure Regulation B expects: the decision, the specific principal reasons,
    the ECOA anti-discrimination notice, and (when a credit report was used) the FCRA notice.
    For a portfolio demo only - not legal advice and not a real lender.
    """
    date = date or pd.Timestamp.today().strftime("%B %d, %Y")
    lines = [
        "**SAMPLE - DEMO ONLY - NOT A REAL CREDIT DECISION**", "",
        f"**{LENDER}**  ", f"{date}", "",
        f"**Re: Your application (reference #{applicant_id})**", "",
        "Thank you for applying. We are unable to approve your application at this time.", "",
        "**Principal reasons for our decision:**",
    ]
    if categories:  # Regulation B Form C-1 checklist item, then the specific reason
        reasons = [f"**{c}:** {r}" for c, r in zip(categories, reasons)]
    lines += [f"{i}. {r}" for i, r in enumerate(reasons, 1)] or ["1. (no single factor stood out)"]
    if levers:
        helpful = [lv for lv in levers if lv["risk_after"] < lv["risk_before"]]
        if helpful:
            lines += ["", "**What could help a future application:**"]
            lines += [f"- {lv['text'][0].upper() + lv['text'][1:]}" for lv in helpful]
    lines += [
        "", "**Your rights**", "",
        "The federal Equal Credit Opportunity Act prohibits creditors from discriminating against credit "
        "applicants on the basis of race, color, religion, national origin, sex, marital status, or age "
        "(provided the applicant has the capacity to contract); because all or part of the applicant's income "
        "derives from any public assistance program; or because the applicant has in good faith exercised any "
        "right under the Consumer Credit Protection Act.",
    ]
    if uses_credit_score:
        lines += ["", "Our decision was based in part on information from a consumer reporting agency. "
                      "You have the right to a free copy of your report from that agency within 60 days, and "
                      "to dispute the accuracy or completeness of any information in it."]
    lines += ["", "Our decision also used information from the bank account you chose to share with us "
                  "(the last 6 months of transactions)."]
    return "\n".join(lines)
