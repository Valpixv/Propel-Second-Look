"""Steps 4-5 - Train both models and compute the headline swap-set result.

Model A (baseline):     logistic regression on credit score + thin-file flag only.
Model B (Second Look):  LightGBM on all 12 features (credit + cash flow).

Headline: at the SAME default rate as Model A approving 40% of applicants,
how many MORE applicants can Model B approve?

Usage:
    python train.py                                   # data/ -> models/, figures/
    python train.py --data data_half_shocks --out results_half_shocks   # sensitivity check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, FEATURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_APPROVAL_RATE = 0.40
WHAT_IF_RATES = [pct / 100 for pct in range(20, 85, 5)]  # lenders that approve more or fewer people today
N_BOOTSTRAP = 500
SEED = 42
BASELINE_COLS = ["credit_score", "thin_file"]


# ---------------------------------------------------------------- models
class BaselineModel:
    """Logistic regression on credit score (missing -> training median) + thin-file flag."""

    def fit(self, X: pd.DataFrame, y):
        self.median_ = float(X["credit_score"].median())
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model_.fit(self._prep(X), y)
        return self

    def _prep(self, X):
        return np.column_stack([X["credit_score"].fillna(self.median_), X["thin_file"]])

    def predict_proba(self, X):
        return self.model_.predict_proba(self._prep(X))[:, 1]


def train_second_look(X: pd.DataFrame, y) -> lgb.LGBMClassifier:
    # Monotonic constraints: risk can only go UP with "bad" features (overdrafts...)
    # and only DOWN with "good" ones (income, balances...). Keeps reasons sensible.
    constraints = [FEATURES[f][1] for f in FEATURE_NAMES]
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
        monotone_constraints=constraints, random_state=SEED, verbose=-1,
    )
    return model.fit(X[FEATURE_NAMES], y)


# ---------------------------------------------------------------- swap-set
def nearest_crossing(within: np.ndarray, k: int) -> int:
    """`within[i]` says whether approving i + 1 people keeps the default rate on target. Starting from `k` people,
    move to the NEAREST count where that stops (or starts) being true.

    Taking the largest count anywhere would let noise far down the curve inflate the result: a unit test
    caught that identical models scored a "+150% lift" that way.
    """
    if within[k - 1]:
        stops = np.flatnonzero(~within[k:])
        return k + int(stops[0]) if len(stops) else len(within)
    holds = np.flatnonzero(within[:k - 1])
    return int(holds[-1]) + 1 if len(holds) else 0


def swap_set(y: np.ndarray, pd_a: np.ndarray, pd_b: np.ndarray, base_rate=BASE_APPROVAL_RATE) -> dict:
    """Approve the safest `base_rate` share with Model A, then find how many Model B
    can approve while keeping the SAME bad rate among approved applicants."""
    n = len(y)
    k_a = int(round(base_rate * n))
    order_a = np.argsort(pd_a, kind="stable")
    approved_a = np.zeros(n, bool)
    approved_a[order_a[:k_a]] = True
    bad_rate_a = y[approved_a].mean()

    order_b = np.argsort(pd_b, kind="stable")
    cum_bad_rate_b = np.cumsum(y[order_b]) / np.arange(1, n + 1)
    k_b = nearest_crossing(cum_bad_rate_b <= bad_rate_a + 1e-12, k_a)
    approved_b = np.zeros(n, bool)
    approved_b[order_b[:k_b]] = True

    def cell(mask):
        return {"count": int(mask.sum()), "bad_rate": float(y[mask].mean()) if mask.any() else None}

    return {
        "approval_rate_a": k_a / n,
        "approval_rate_b": k_b / n,
        "bad_rate_a": float(bad_rate_a),
        "bad_rate_b": float(y[approved_b].mean()) if k_b else None,
        "relative_lift": (k_b / k_a - 1) if k_a else None,
        "cutoff_a": float(pd_a[order_a[k_a - 1]]),
        "cutoff_b": float(pd_b[order_b[k_b - 1]]) if k_b else None,
        "swap_table": {
            "approved_by_both": cell(approved_a & approved_b),
            "swap_in (B only)": cell(~approved_a & approved_b),
            "swap_out (A only)": cell(approved_a & ~approved_b),
            "declined_by_both": cell(~approved_a & ~approved_b),
        },
        "_approved_a": approved_a,
        "_approved_b": approved_b,
    }


def bootstrap_lift(y, pd_a, pd_b, n_boot=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    lifts = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        lifts.append(swap_set(y[i], pd_a[i], pd_b[i])["relative_lift"])
    return np.percentile(lifts, [2.5, 97.5]).tolist()


def what_if(y, pd_a, pd_b, rates=WHAT_IF_RATES, n_boot=N_BOOTSTRAP, seed=SEED) -> list[dict]:
    """The two ways a lender could use a better model, for lenders that approve different shares today.

    More people: approve as many as possible at today's default rate (what `swap_set` measures).
    Less risk:   approve the same number of people, and see how far the default rate falls.
    Each 95% range comes from the same re-samples as the headline range.
    """
    n = len(y)
    counts = [int(round(r * n)) for r in rates]
    people = np.arange(1, n + 1)

    def measure(i):
        by_a = np.cumsum(y[i][np.argsort(pd_a[i], kind="stable")]) / people
        by_b = np.cumsum(y[i][np.argsort(pd_b[i], kind="stable")]) / people
        more = np.array([nearest_crossing(by_b <= by_a[k - 1] + 1e-12, k) for k in counts])
        at = np.array(counts) - 1
        return by_a[at], more / n, more / counts - 1, by_b[at]

    today, approve, lift, same = measure(np.arange(n))
    rng = np.random.default_rng(seed)
    draws = [measure(rng.integers(0, n, n)) for _ in range(n_boot)]
    lift_range = np.percentile([d[2] for d in draws], [2.5, 97.5], axis=0)
    fall_range = np.percentile([d[3] - d[0] for d in draws], [2.5, 97.5], axis=0)
    return [{"today": r, "bad_rate": float(today[j]), "approve": float(approve[j]), "relative_lift": float(lift[j]),
             "relative_lift_ci95": lift_range[:, j].tolist(), "bad_rate_same_approvals": float(same[j]),
             "bad_rate_change_ci95": fall_range[:, j].tolist()} for j, r in enumerate(rates)]


def tradeoff_curve(y, p, points=50):
    """Bad rate among approved applicants for approval rates from 5% to 95%."""
    order = np.argsort(p, kind="stable")
    cum = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    rates = np.linspace(0.05, 0.95, points)
    return rates.tolist(), [float(cum[int(r * len(y)) - 1]) for r in rates]


def policy_sample(p_policy: np.ndarray, approve_rate: float, explore_share: float, rng) -> np.ndarray:
    """Which applicants would a real lender have an outcome for?

    Those its current policy approved (the lowest-risk `approve_rate` share), plus a random
    `explore_share` of the ones it declined: a "test-and-learn" sample approved on purpose
    to learn how they repay. Everyone else was declined, so their outcome is never observed.
    """
    p_policy = np.asarray(p_policy)
    approved = p_policy <= np.quantile(p_policy, approve_rate)
    explore = ~approved & (rng.random(len(p_policy)) < explore_share)
    return approved | explore


# ---------------------------------------------------------------- shared helpers
def time_split(applicants: pd.DataFrame, feats: pd.DataFrame, train_share=0.7):
    """Oldest 70% of applications train the models, newest 30% test them (out of time)."""
    cols = ["applicant_id", "application_date", "bad"] + (["_persona"] if "_persona" in applicants else [])
    df = applicants[cols].merge(feats, on="applicant_id")
    df = df.sort_values("application_date", kind="stable").reset_index(drop=True)
    cut = int(len(df) * train_share)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def fit_models(train: pd.DataFrame):
    """Model A and Model B, both trained on all training data.

    A separate calibration step (isotonic and Platt, fitted on the newest 20% of the training
    period) was tested on 3 seeds: it improved calibration on one and worsened it on two, and
    raw LightGBM probabilities were already within 1-3 points of actual default rates. So no
    calibrator is used; calibration is measured and reported instead (see validate.py).
    """
    model_a = BaselineModel().fit(train[BASELINE_COLS], train["bad"])
    model_b = train_second_look(train, train["bad"])
    return model_a, model_b


def calibration_metrics(y, p, bins=10) -> dict:
    """Brier score and expected calibration error (gap between predicted and actual default rate)."""
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").mean()
    return {"brier": round(float(brier_score_loss(y, p)), 4),
            "ece": round(float((g["y"] - g["p"]).abs().mean()), 4),
            "bins": {"predicted": g["p"].round(4).tolist(), "actual": g["y"].round(4).tolist()}}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    applicants = pd.read_parquet(data / "applicants.parquet")
    feats = pd.read_parquet(data / "features.parquet")
    train, test = time_split(applicants, feats)
    model_a, model_b = fit_models(train)

    y = test["bad"].to_numpy()
    pd_a = model_a.predict_proba(test[BASELINE_COLS])
    pd_b = model_b.predict_proba(test[FEATURE_NAMES])[:, 1]
    calib = {"A": calibration_metrics(y, pd_a), "B": calibration_metrics(y, pd_b)}

    thin = test["thin_file"].to_numpy() == 1
    auc = {
        "overall": {"A": roc_auc_score(y, pd_a), "B": roc_auc_score(y, pd_b)},
        "thin_file": {"A": roc_auc_score(y[thin], pd_a[thin]), "B": roc_auc_score(y[thin], pd_b[thin])},
        "has_score": {"A": roc_auc_score(y[~thin], pd_a[~thin]), "B": roc_auc_score(y[~thin], pd_b[~thin])},
    }

    swap = swap_set(y, pd_a, pd_b)
    ci = bootstrap_lift(y, pd_a, pd_b)
    curve_a = tradeoff_curve(y, pd_a)
    curve_b = tradeoff_curve(y, pd_b)

    results = {
        "n_train": len(train), "n_test": len(test),
        "test_bad_rate": float(y.mean()),
        "auc": {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in auc.items()},
        "swap_set": {k: v for k, v in swap.items() if not k.startswith("_")},
        "relative_lift_ci95": ci,
        "what_if": what_if(y, pd_a, pd_b),
        "curve": {"approval_rate": curve_a[0], "bad_rate_A": curve_a[1], "bad_rate_B": curve_b[1]},
        "calibration": calib,
    }
    with open(out / "models" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # Save plain parts (not the custom class) so any script, e.g. the app, can reload it.
    joblib.dump({"credit_score_median": model_a.median_, "pipeline": model_a.model_}, out / "models" / "model_a.joblib")
    joblib.dump(model_b, out / "models" / "model_b.joblib")

    scored = test.drop(columns=[c for c in test.columns if c.startswith("_")]).copy()
    scored["pd_a"], scored["pd_b"] = pd_a, pd_b
    scored["approved_a"], scored["approved_b"] = swap["_approved_a"], swap["_approved_b"]
    scored.to_parquet(out / "models" / "test_scored.parquet", index=False)

    # Chart: approval rate vs bad rate
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve_a[0], curve_a[1], color="#8a8a8a", lw=2, label="A: credit score only")
    ax.plot(curve_a[0], curve_b[1], color="#1f6feb", lw=2, label="B: Second Look (credit + cash flow)")
    ax.axhline(swap["bad_rate_a"], color="#bbbbbb", ls=":", lw=1)
    ax.scatter([swap["approval_rate_a"], swap["approval_rate_b"]], [swap["bad_rate_a"]] * 2,
               color=["#8a8a8a", "#1f6feb"], zorder=3)
    ax.annotate(f"+{swap['relative_lift']:.0%} approvals\nat the same default rate",
                xy=(swap["approval_rate_b"], swap["bad_rate_a"]),
                xytext=(swap["approval_rate_b"] + 0.04, swap["bad_rate_a"] - 0.06),
                arrowprops=dict(arrowstyle="->", color="#1f6feb"), color="#1f6feb")
    ax.set_xlabel("Share of applicants approved")
    ax.set_ylabel("Default rate among approved")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "figures" / "approval_vs_default.png", dpi=150)

    s = results["swap_set"]
    print(f"test applicants: {len(test):,}   default rate: {y.mean():.1%}")
    print(f"AUC overall   A={auc['overall']['A']:.3f}  B={auc['overall']['B']:.3f}")
    print(f"AUC thin-file A={auc['thin_file']['A']:.3f}  B={auc['thin_file']['B']:.3f}")
    print(f"A approves {s['approval_rate_a']:.1%} at default rate {s['bad_rate_a']:.1%}")
    print(f"B approves {s['approval_rate_b']:.1%} at default rate {s['bad_rate_b']:.1%}")
    print(f"HEADLINE: +{s['relative_lift']:.1%} more approvals at the same default rate "
          f"(95% range {ci[0]:+.1%} to {ci[1]:+.1%})")
    for k, v in s["swap_table"].items():
        print(f"  {k:20s} {v['count']:5d}  default rate {v['bad_rate'] if v['bad_rate'] is None else round(v['bad_rate'], 3)}")


if __name__ == "__main__":
    main()
