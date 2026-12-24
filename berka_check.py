"""Real-data check on the Berka dataset (PKDD'99, a real Czech bank, 1993-1998).

Question: do the SAME cash-flow features, computed by the SAME code (features.py),
predict default on real bank transactions?

Berka has 682 loans with outcomes and every account's transaction history. There is
no credit score, so this tests the cash-flow part only.

Get the data (3 files from https://github.com/jlacko/berka-dataset) into berka_raw/:
    loan.asc, account.asc, trans.asc
Then:
    python berka_check.py        # writes models/berka_results.json

Category mapping (Czech -> this project):
    PRIJEM (credit) = money in, VYDAJ / VYBER (debit / withdrawal) = money out
    k_symbol DUCHOD (pension) or operation "PREVOD Z UCTU" (transfer from another bank) -> INCOME_WAGES
    k_symbol SIPO (household payment)        -> RENT
    k_symbol POJISTNE (insurance)            -> BILLS_UTILITIES
    k_symbol UVER (loan payment)             -> LOAN_PAYMENTS_EXISTING
    k_symbol "SANKC. UROK" (penalty interest when the balance is negative) -> BANK_FEES_OVERDRAFT
    other money out -> GENERAL_SPENDING, other money in (cash deposits, interest) -> OTHER_INFLOW
Loan status B (finished, not paid) or D (running, in debt) = bad.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from features import FEATURES, OBS_DAYS, build_features

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RAW = ROOT / "berka_raw"
CASH_FLOW = [f for f in FEATURES if f not in ("credit_score", "thin_file")]


def berka_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(int).astype(str), format="%y%m%d")


def load_berka():
    loans = pd.read_csv(RAW / "loan.asc", sep=";")
    tx = pd.read_csv(RAW / "trans.asc", sep=";", low_memory=False,
                     usecols=["account_id", "date", "type", "operation", "amount", "balance", "k_symbol"])
    loans["date"] = berka_date(loans["date"])
    tx["date"] = berka_date(tx["date"])
    tx["k_symbol"] = tx["k_symbol"].fillna("").str.strip()
    tx["operation"] = tx["operation"].fillna("").str.strip()

    money_in = tx["type"].eq("PRIJEM")
    tx["signed"] = np.where(money_in, tx["amount"], -tx["amount"])
    cat = np.where(money_in, "OTHER_INFLOW", "GENERAL_SPENDING").astype(object)
    cat[money_in & (tx["k_symbol"].eq("DUCHOD") | tx["operation"].eq("PREVOD Z UCTU"))] = "INCOME_WAGES"
    cat[~money_in & tx["k_symbol"].eq("SIPO")] = "RENT"
    cat[~money_in & tx["k_symbol"].eq("POJISTNE")] = "BILLS_UTILITIES"
    cat[~money_in & tx["k_symbol"].eq("UVER")] = "LOAN_PAYMENTS_EXISTING"
    cat[~money_in & tx["k_symbol"].eq("SANKC. UROK")] = "BANK_FEES_OVERDRAFT"
    tx["category"] = cat
    return loans, tx


def to_project_format(loans: pd.DataFrame, tx: pd.DataFrame):
    """One 'applicant' per loan; application date = loan date. Keep loans with 6+ months of history."""
    loans = loans.rename(columns={"date": "application_date"})
    loans["bad"] = loans["status"].isin(["B", "D"]).astype(int)
    first_tx = tx.groupby("account_id")["date"].min()
    loans = loans[loans["account_id"].map(first_tx) <= loans["application_date"] - pd.Timedelta(days=OBS_DAYS)]

    # Opening balance = the real balance after the last transaction BEFORE the 6-month window.
    t = tx.merge(loans[["account_id", "application_date"]], on="account_id")
    start = t["application_date"] - pd.Timedelta(days=OBS_DAYS)
    before = t[t["date"] < start].sort_values(["account_id", "date"], kind="stable")
    opening = before.groupby("account_id")["balance"].last()

    applicants = pd.DataFrame({
        "applicant_id": loans["account_id"].to_numpy(),
        "application_date": loans["application_date"].to_numpy(),
        "opening_balance": loans["account_id"].map(opening).fillna(0).to_numpy(),
        "credit_score": np.nan, "thin_file": 1,
        "bad": loans["bad"].to_numpy(),
        "loan_payment": loans["payments"].to_numpy(),
    })
    project_tx = tx.rename(columns={"account_id": "applicant_id"})[["applicant_id", "date", "signed", "category"]]
    project_tx = project_tx.rename(columns={"signed": "amount"})
    return applicants.reset_index(drop=True), project_tx


def cv_auc(make_model, X, y, n_splits=5, n_repeats=10, seed=42):
    aucs = []
    for tr, te in RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, y):
        m = make_model().fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main():
    if not (RAW / "trans.asc").exists():
        raise SystemExit("Berka files not found in berka_raw/ - see the docstring for where to get them.")
    loans, tx = load_berka()
    applicants, ptx = to_project_format(loans, tx)
    # Berka's money-in includes cash deposits as a normal way of being paid, and the bank's
    # own balance column is available, so balances use ALL money (no earned-money-only filter).
    feats = build_features(applicants, ptx, earned_money_only=False)
    df = applicants.merge(feats.drop(columns=["credit_score", "thin_file"]), on="applicant_id")
    df["payment_to_income"] = df["loan_payment"] / df["avg_monthly_income"].clip(lower=1)
    y = df["bad"].to_numpy()

    cons = [FEATURES[f][1] for f in CASH_FLOW]
    gbm = lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                                     monotone_constraints=cons, random_state=42, verbose=-1)
    app_only = lambda: LogisticRegression(max_iter=1000)

    auc_cf = cv_auc(gbm, df[CASH_FLOW], y)
    X_app = np.log1p(df[["payment_to_income"]].clip(lower=0))
    auc_app = cv_auc(app_only, X_app, y)

    # Does each feature point the SAME way on real data as the model assumes?
    direction = {}
    for f in CASH_FLOW:
        x = df[f].fillna(df[f].median())
        if x.nunique() <= 1:
            direction[f] = {"auc_alone": None, "matches_assumed_direction": None,
                            "note": "not testable: the same value for every loan (e.g. no earlier loans in the data)"}
            continue
        auc = roc_auc_score(y, x)
        expected_up = FEATURES[f][1] == +1  # higher value should mean higher risk
        direction[f] = {"auc_alone": round(float(max(auc, 1 - auc)), 3),
                        "matches_assumed_direction": bool((auc > 0.5) == expected_up)}

    res = {
        "loans_total": int(len(loans)), "loans_used": int(len(df)), "bad_loans": int(y.sum()),
        "bad_rate": round(float(y.mean()), 4),
        "auc_cash_flow_model": [round(v, 3) for v in auc_cf],
        "auc_application_only_payment_to_income": [round(v, 3) for v in auc_app],
        "features": direction,
        "directions_matching": int(sum(bool(d["matches_assumed_direction"]) for d in direction.values())),
        "directions_testable": int(sum(d["matches_assumed_direction"] is not None for d in direction.values())),
        "note": "5-fold stratified CV repeated 10 times; [mean, 2.5th pct, 97.5th pct] of fold AUCs",
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "berka_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
