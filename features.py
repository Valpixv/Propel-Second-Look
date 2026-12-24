"""Step 3 - Turn raw bank transactions into 12 underwriting features.

Every feature uses ONLY the 6 months (182 days) before the application date.
`observation_window()` is the single place that enforces this; the leakage test
in tests/test_features.py checks it.

Usage:
    python features.py              # reads data/, writes data/features.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OBS_DAYS = 182
N_MONTHS = 6

# name -> (plain description, direction: +1 = higher means riskier, -1 = higher means safer)
FEATURES = {
    "avg_monthly_income":          ("Average monthly income", -1),
    "income_variability":          ("How much pay deposits vary (std / mean)", +1),
    "months_expenses_over_income": ("Months where spending was more than income (0-6)", +1),
    "avg_monthly_net_cash_flow":   ("Average monthly money left over (in - out)", -1),
    "rent_to_income":              ("Rent as a share of income", +1),
    "loan_payments_to_income":     ("Existing loan payments as a share of income", +1),
    "overdraft_fees":              ("Number of overdraft fees", +1),
    "pct_days_negative":           ("Share of days with a balance below $0", +1),
    "min_balance":                 ("Lowest balance", -1),
    "avg_balance_before_payday":   ("Average balance the day before payday", -1),
    "credit_score":                ("Credit score (missing = no score)", -1),
    "thin_file":                   ("Limited credit history flag", +1),
}
FEATURE_NAMES = list(FEATURES)


def observation_window(tx: pd.DataFrame, applicants: pd.DataFrame) -> pd.DataFrame:
    """Keep only transactions in the 182 days BEFORE each applicant's application date.

    Adds `day` (0..181) = days since the start of the observation window.
    """
    t = tx.merge(applicants[["applicant_id", "application_date"]], on="applicant_id", how="inner")
    start = t["application_date"] - pd.Timedelta(days=OBS_DAYS)
    t = t[(t["date"] >= start) & (t["date"] < t["application_date"])].copy()
    t["day"] = (t["date"] - start.loc[t.index]).dt.days.astype(int)
    return t.drop(columns="application_date")


def _daily_matrix(t: pd.DataFrame, row: np.ndarray, n: int, mask=None) -> np.ndarray:
    """Sum amounts into an (n applicants x 182 days) matrix."""
    m = np.zeros((n, OBS_DAYS))
    sel = slice(None) if mask is None else mask.to_numpy()
    np.add.at(m, (row[sel], t["day"].to_numpy()[sel]), t["amount"].to_numpy()[sel])
    return m


INCOME_CATEGORIES = {"INCOME_WAGES"}


def build_features(applicants: pd.DataFrame, tx: pd.DataFrame, earned_money_only: bool = True) -> pd.DataFrame:
    """Build the 12 features.

    earned_money_only (gaming defense, default ON): money coming in counts only if it is
    income. Transfers from elsewhere (e.g. $2,000 parked in the account just before
    applying) are ignored for balance and cash-flow features, so they can't buy an approval.
    Trade-off: a genuine transfer from the applicant's own savings is ignored too.
    """
    applicants = applicants.reset_index(drop=True)
    n = len(applicants)
    t = observation_window(tx, applicants)
    if earned_money_only:
        t = t[(t["amount"] < 0) | t["category"].astype(str).isin(INCOME_CATEGORIES)]
    row = pd.Series(np.arange(n), index=applicants["applicant_id"]).loc[t["applicant_id"]].to_numpy()

    cat = t["category"].astype(str)
    income_d = _daily_matrix(t, row, n, cat == "INCOME_WAGES")
    net_d = _daily_matrix(t, row, n)
    outflow_d = -_daily_matrix(t, row, n, t["amount"] < 0)
    rent_d = -_daily_matrix(t, row, n, cat == "RENT")
    loans_d = -_daily_matrix(t, row, n, cat == "LOAN_PAYMENTS_EXISTING")
    od_count = np.bincount(row[(cat == "BANK_FEES_OVERDRAFT").to_numpy()], minlength=n)

    month = np.arange(OBS_DAYS) * N_MONTHS // OBS_DAYS  # 0..5
    inc_m = np.stack([income_d[:, month == k].sum(1) for k in range(N_MONTHS)], axis=1)
    out_m = np.stack([outflow_d[:, month == k].sum(1) for k in range(N_MONTHS)], axis=1)

    total_income = income_d.sum(1)
    safe_income = np.maximum(total_income, 1.0)

    balance = applicants["opening_balance"].to_numpy()[:, None] + np.cumsum(net_d, axis=1)
    # Balance at the end of the day BEFORE each payday (paydays on day 0 are skipped).
    paydays = income_d > 0
    paydays[:, 0] = False
    prev_bal = np.roll(balance, 1, axis=1)
    with np.errstate(invalid="ignore"):
        avg_before_payday = np.where(paydays.any(1),
                                     (prev_bal * paydays).sum(1) / np.maximum(paydays.sum(1), 1),
                                     np.nan)
        # Variability between individual pay deposits (std / mean). Monthly totals
        # would be misleading: biweekly payers get 2 or 3 paycheques per month.
        is_pay = (cat == "INCOME_WAGES").to_numpy()
        pay_amt = t["amount"].to_numpy()[is_pay]
        cnt = np.bincount(row[is_pay], minlength=n)
        s1 = np.bincount(row[is_pay], weights=pay_amt, minlength=n)
        s2 = np.bincount(row[is_pay], weights=pay_amt ** 2, minlength=n)
        mean = s1 / np.maximum(cnt, 1)
        std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean ** 2, 0))
        income_var = np.where(cnt >= 2, std / np.maximum(mean, 1e-9), 1.0)

    feats = pd.DataFrame({
        "applicant_id": applicants["applicant_id"].to_numpy(),
        "avg_monthly_income": total_income / N_MONTHS,
        "income_variability": income_var,
        "months_expenses_over_income": (out_m > inc_m).sum(1),
        "avg_monthly_net_cash_flow": net_d.sum(1) / N_MONTHS,
        "rent_to_income": rent_d.sum(1) / safe_income,
        "loan_payments_to_income": loans_d.sum(1) / safe_income,
        "overdraft_fees": od_count,
        "pct_days_negative": (balance < 0).mean(1),
        "min_balance": balance.min(1),
        "avg_balance_before_payday": avg_before_payday,
        "credit_score": applicants["credit_score"].to_numpy(),
        "thin_file": applicants["thin_file"].to_numpy(),
    })
    return feats.round(4)


def daily_balance(applicant: pd.Series, tx: pd.DataFrame) -> pd.DataFrame:
    """Daily balance, income and spending for ONE applicant's observation window (for charts)."""
    one = applicant.to_frame().T.astype({"applicant_id": int})
    one["application_date"] = pd.to_datetime(one["application_date"])
    t = observation_window(tx[tx["applicant_id"] == applicant["applicant_id"]], one)
    days = np.arange(OBS_DAYS)
    net = np.bincount(t["day"], weights=t["amount"], minlength=OBS_DAYS)
    inflow = np.bincount(t["day"], weights=t["amount"].clip(lower=0), minlength=OBS_DAYS)
    outflow = np.bincount(t["day"], weights=(-t["amount"]).clip(lower=0), minlength=OBS_DAYS)
    start = one["application_date"].iloc[0] - pd.Timedelta(days=OBS_DAYS)
    return pd.DataFrame({
        "date": start + pd.to_timedelta(days, unit="D"),
        "balance": float(applicant["opening_balance"]) + np.cumsum(net),
        "money_in": inflow,
        "money_out": outflow,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    d = Path(args.data)
    applicants = pd.read_parquet(d / "applicants.parquet")
    tx = pd.read_parquet(d / "transactions.parquet")
    feats = build_features(applicants, tx)
    feats.to_parquet(d / "features.parquet", index=False)
    print(feats.describe().T.round(2))


if __name__ == "__main__":
    main()
