"""Step 2 - Generate a synthetic population of loan applicants.

Every applicant gets 364 days of simulated bank activity:
  days   0..181  observation window  (the 6 months BEFORE the application)
  day    182     application date   (a $1,000 loan is paid out)
  days 183..363  performance window (6 monthly $100 payments are due)

Default ("bad") is not a random label: a payment is missed when the account
balance can't cover it, and bad = 2 missed payments in a row. Some causes of
default (job loss after the application, label noise) are deliberately
invisible to the features, like in real life.

Amount convention: positive = money IN, negative = money OUT.

Usage:
    python generate_data.py                 # 10,000 applicants, seed 42
    python generate_data.py --n 2000        # smaller, faster
    python generate_data.py --shock-scale 0.5 --out data_half_shocks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DAYS = 364
APP_DAY = 182
LOAN_AMOUNT = 1000.0
LOAN_PAYMENT = 100.0
PAYMENT_DAYS = [APP_DAY + 30 * k for k in range(1, 7)]  # 212, 242, ..., 362
OVERDRAFT_FEE = 35.0
LABEL_NOISE = 0.05

# Each persona sets the "typical" behaviour; hidden financial health h ~ N(0,1)
# then shifts each person up or down within their persona.
PERSONAS = {
    #             share  income  month_cv  pay          rent range    save  buffer shocks/yr miss_pay job_loss credit
    "steady":     (0.38, 3800, 0.04, "biweekly", (0.25, 0.40), 0.13, 1.20, 1.0, 0.00, 0.03, +1.0),
    "hourly":     (0.30, 2900, 0.18, "biweekly", (0.28, 0.45), 0.14, 0.60, 1.4, 0.03, 0.06, 0.0),
    "gig":        (0.20, 2600, 0.35, "gig",      (0.28, 0.45), 0.14, 0.50, 1.6, 0.00, 0.08, -0.3),
    "struggling": (0.12, 2300, 0.25, "biweekly", (0.38, 0.55), 0.07, 0.20, 2.5, 0.06, 0.12, -1.0),
}


def simulate(n: int, seed: int, shock_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    names = list(PERSONAS)
    shares = np.array([PERSONAS[p][0] for p in names])
    persona_idx = rng.choice(len(names), size=n, p=shares / shares.sum())
    persona = np.array(names)[persona_idx]

    def col(i):
        return np.array([PERSONAS[p][i] for p in names])[persona_idx]

    h = rng.standard_normal(n)  # hidden financial health (shows up in cash flow)
    w = rng.standard_normal(n)  # hidden willingness to repay (shows up mostly in the credit score)
    # Chance of skipping a payment even when the money is there.
    willful_miss_p = 1 / (1 + np.exp(3.1 + 1.6 * w))

    monthly_income = col(1) * np.exp(0.20 * h + 0.15 * rng.standard_normal(n))
    month_cv = col(2)
    is_gig = col(3) == "gig"
    rent_lo, rent_hi = np.array([PERSONAS[p][4] for p in names]).T
    rent_share = rng.uniform(rent_lo[persona_idx], rent_hi[persona_idx])
    save_rate = col(5) + 0.13 + 0.03 * h
    buffer = col(6) * np.exp(0.4 * h + 0.4 * rng.standard_normal(n))
    shock_rate = col(7) * np.exp(-0.3 * h) * shock_scale  # shocks per year
    miss_pay = col(8)
    job_loss_p = 2.0 * col(9) * np.exp(-0.3 * h)
    credit_effect = col(10)

    has_loan = rng.random(n) < np.where(persona == "struggling", 0.65, 0.40)
    loan_share = np.where(has_loan, rng.uniform(0.03, 0.15, n) + 0.04 * (persona == "struggling"), 0.0)
    bills_share = 0.08 * (1 + 0.05 * rng.standard_normal(n))

    # Calendar: application dates spread across 2025.
    app_date = np.datetime64("2025-01-01") + rng.integers(0, 365, n).astype("timedelta64[D]")
    start_date = app_date - np.timedelta64(APP_DAY, "D")
    dates = start_date[:, None] + np.arange(DAYS).astype("timedelta64[D]")[None, :]
    dom = (dates - dates.astype("datetime64[M]")).astype(int) + 1  # day of month

    # ---- Income -------------------------------------------------------------
    month_block = np.arange(DAYS) // 30  # 0..12
    month_factor = np.clip(1 + month_cv[:, None] * rng.standard_normal((n, 13)), 0.2, None)[:, month_block]

    wages = np.zeros((n, DAYS))
    # Biweekly payers
    offset = rng.integers(0, 14, n)
    paydays = ((np.arange(DAYS)[None, :] - offset[:, None]) % 14 == 0) & ~is_gig[:, None]
    pay_amt = monthly_income * 12 / 26
    paid = rng.random((n, DAYS)) >= miss_pay[:, None]
    wages += paydays * paid * pay_amt[:, None]
    # Gig workers: ~3 small deposits a week
    gig_days = (rng.random((n, DAYS)) < 3 / 7) & is_gig[:, None]
    gig_amt = monthly_income * 12 / 365 / (3 / 7)
    wages += gig_days * gig_amt[:, None] * rng.lognormal(-0.18, 0.6, (n, DAYS))
    wages *= month_factor

    # Job loss AFTER the application only (invisible to the features).
    loses_job = rng.random(n) < job_loss_p
    loss_day = rng.integers(APP_DAY, 300, n)
    after_loss = (np.arange(DAYS)[None, :] >= loss_day[:, None]) & loses_job[:, None]
    wages = np.where(after_loss, wages * 0.4, wages)

    # ---- Fixed costs --------------------------------------------------------
    rent = (dom == 1) * (rent_share * monthly_income)[:, None]
    bills = (dom == 15) * (bills_share * monthly_income)[:, None]
    loan_pay = (dom == 20) * (loan_share * monthly_income)[:, None]

    # ---- Day-to-day spending & shocks -----------------------------------------
    disc_share = np.clip(1 - rent_share - bills_share - loan_share - save_rate, 0.12, None)
    daily_spend = disc_share * monthly_income / 30.4
    spend_noise = rng.gamma(2.0, 0.5, (n, DAYS))
    # Shocks are 50% more frequent after the application: life events the bank data could not see coming.
    after_app = np.where(np.arange(DAYS) >= APP_DAY, 1.5, 1.0)[None, :]
    shock_hit = rng.random((n, DAYS)) < (shock_rate / 365)[:, None] * after_app
    shocks = shock_hit * monthly_income[:, None] * rng.uniform(0.25, 0.8, (n, DAYS))

    # ---- Day-by-day balance simulation ---------------------------------------
    opening = buffer * monthly_income
    bal = opening.copy()
    spend = np.zeros((n, DAYS))
    fees = np.zeros((n, DAYS))
    loan_in = np.zeros((n, DAYS))
    loan_out = np.zeros((n, DAYS))
    missed = np.zeros((n, len(PAYMENT_DAYS)), dtype=bool)
    neg_days = np.zeros(n, dtype=int)

    for d in range(DAYS):
        # People cut back when they are deep in overdraft.
        cut = np.where(bal < -300, 0.5, 1.0)
        spend[:, d] = daily_spend * spend_noise[:, d] * cut
        bal += wages[:, d] - rent[:, d] - bills[:, d] - loan_pay[:, d] - spend[:, d] - shocks[:, d]
        if d == APP_DAY:
            loan_in[:, d] = LOAN_AMOUNT
            bal += LOAN_AMOUNT
        if d in PAYMENT_DAYS:
            k = PAYMENT_DAYS.index(d)
            can_pay = (bal >= LOAN_PAYMENT) & (rng.random(n) >= willful_miss_p)
            missed[:, k] = ~can_pay
            loan_out[:, d] = np.where(can_pay, LOAN_PAYMENT, 0.0)
            bal -= loan_out[:, d]
        # Overdraft fee when the balance first drops below $0, plus an
        # "extended overdraft" fee every 7 days it stays negative.
        neg_days = np.where(bal < 0, neg_days + 1, 0)
        fee = (neg_days == 1) | ((neg_days > 1) & (neg_days % 7 == 0))
        fees[:, d] = fee * OVERDRAFT_FEE
        bal -= fees[:, d]

    # Some defaults have causes no bank data or credit file can see (illness, family breakdown...).
    unseen_default = rng.random(n) < 0.04
    two_in_a_row = (missed[:, 1:] & missed[:, :-1]).any(axis=1) | unseen_default
    flip = rng.random(n) < LABEL_NOISE
    bad = np.where(flip, ~two_in_a_row, two_in_a_row).astype(int)

    # ---- Credit bureau (only partly linked to real cash-flow health) ---------
    score = 640 + 45 * h + 55 * w + 20 * credit_effect + rng.normal(0, 35, n)
    score = np.clip(np.round(score), 300, 850)
    thin_file = rng.random(n) < 0.25
    score = np.where(thin_file, np.nan, score)

    applicants = pd.DataFrame({
        "applicant_id": np.arange(n),
        "application_date": app_date.astype("datetime64[ns]"),
        "opening_balance": np.round(opening, 2),  # balance on the first day of the observation window
        "credit_score": score,
        "thin_file": thin_file.astype(int),
        "bad": bad,
        # Hidden simulation truth - kept for analysis only, NEVER used as a feature.
        "_persona": persona,
        "_health": np.round(h, 3),
        "_willingness": np.round(w, 3),
    })

    # ---- Flatten into a transactions table ------------------------------------
    streams = [
        ("INCOME_WAGES", wages, +1),
        ("RENT", rent, -1),
        ("BILLS_UTILITIES", bills, -1),
        ("LOAN_PAYMENTS_EXISTING", loan_pay, -1),
        ("GENERAL_SPENDING", spend, -1),
        ("LARGE_EXPENSE", shocks, -1),
        ("BANK_FEES_OVERDRAFT", fees, -1),
        ("LOAN_DISBURSEMENT", loan_in, +1),
        ("LOAN_PAYMENTS_NEW", loan_out, -1),
    ]
    parts = []
    for category, arr, sign in streams:
        i, d = np.nonzero(arr > 0.005)
        parts.append(pd.DataFrame({
            "applicant_id": i.astype(np.int32),
            "date": dates[i, d].astype("datetime64[ns]"),
            "amount": np.round(sign * arr[i, d], 2),
            "category": category,
        }))
    tx = pd.concat(parts, ignore_index=True).sort_values(["applicant_id", "date"], kind="stable")
    tx["category"] = tx["category"].astype("category")
    return applicants, tx.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shock-scale", type=float, default=1.0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    applicants, tx = simulate(args.n, args.seed, args.shock_scale)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    applicants.to_parquet(out / "applicants.parquet", index=False)
    tx.to_parquet(out / "transactions.parquet", index=False)

    print(f"applicants: {len(applicants):,}   transactions: {len(tx):,}")
    print(f"bad rate: {applicants.bad.mean():.1%}")
    print(applicants.groupby("_persona")["bad"].agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
