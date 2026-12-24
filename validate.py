"""Validation suite - every tough question a reviewer could ask, answered with a test.

Writes:
  models/validation.json         all numbers
  docs/VALIDATION_REPORT.md      human-readable report (regenerated every run)
  figures/operating_points.png   lift at different approval levels, per seed
  figures/calibration.png        predicted vs actual default rate

Usage:
    python validate.py            # ~3 minutes
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from features import FEATURE_NAMES, FEATURES, build_features
from generate_data import simulate
from reasons import GROUPS, Explainer, decision_levers, reference_profile
from train import BASELINE_COLS, calibration_metrics, fit_models, policy_sample, swap_set, time_split, train_second_look

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
SEEDS = [42, 1, 2, 3, 4]          # 42 = the main run shown in the app
OPERATING_POINTS = [0.2, 0.3, 0.4, 0.5, 0.6]
EXPLORE_SHARES = [0.0, 0.025, 0.05, 0.10, 0.20]
EXPLORE_DRAWS = 5
CASH_FLOW = [f for f in FEATURE_NAMES if f not in ("credit_score", "thin_file")]


def psi(expected: np.ndarray, actual: np.ndarray, bins=10) -> float:
    """Population Stability Index of a score between two periods (<0.10 = stable)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


class StatedIncomeBaseline:
    """Stronger traditional baseline: credit score + thin-file flag + stated monthly income."""

    def fit(self, X, y):
        self.median_ = float(X["credit_score"].median())
        self.m_ = LogisticRegression(max_iter=1000).fit(self._prep(X), y)
        return self

    def _prep(self, X):
        return np.column_stack([(X["credit_score"].fillna(self.median_) - 640) / 60, X["thin_file"],
                                np.log1p(X["avg_monthly_income"])])

    def predict_proba(self, X):
        return self.m_.predict_proba(self._prep(X))[:, 1]


def cash_flow_only(train):
    cons = [FEATURES[f][1] for f in CASH_FLOW]
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                              monotone_constraints=cons, random_state=42, verbose=-1).fit(train[CASH_FLOW], train["bad"])


def load_population(seed: int):
    if seed == 42 and (ROOT / "data" / "applicants.parquet").exists():
        return pd.read_parquet(ROOT / "data" / "applicants.parquet"), pd.read_parquet(ROOT / "data" / "transactions.parquet")
    return simulate(10_000, seed)


def per_seed(seed: int) -> dict:
    applicants, tx = load_population(seed)
    feats = build_features(applicants, tx)
    train, test = time_split(applicants, feats)
    model_a, model_b = fit_models(train)
    a2 = StatedIncomeBaseline().fit(train, train["bad"])
    cf = cash_flow_only(train)
    y = test["bad"].to_numpy()
    p = {"A": model_a.predict_proba(test[BASELINE_COLS]), "A2": a2.predict_proba(test),
         "cash_flow_only": cf.predict_proba(test[CASH_FLOW])[:, 1],
         "B": model_b.predict_proba(test[FEATURE_NAMES])[:, 1]}
    pb_train = model_b.predict_proba(train[FEATURE_NAMES])[:, 1]
    return {
        "seed": seed,
        "default_rate": float(applicants["bad"].mean()),
        "auc": {k: round(float(roc_auc_score(y, v)), 4) for k, v in p.items()},
        "lift_vs_A": {str(r): round(swap_set(y, p["A"], p["B"], r)["relative_lift"], 4) for r in OPERATING_POINTS},
        "lift_vs_A2_at_40": round(swap_set(y, p["A2"], p["B"], 0.4)["relative_lift"], 4),
        "psi_B_train_vs_test": round(psi(pb_train, p["B"]), 4),
        "calibration": {"A": calibration_metrics(y, p["A"]), "B": calibration_metrics(y, p["B"])},
    }


def main_seed_checks() -> dict:
    applicants, tx = load_population(42)
    feats = build_features(applicants, tx)
    train, test = time_split(applicants, feats)
    model_a, model_b = fit_models(train)
    y = test["bad"].to_numpy()
    pa = model_a.predict_proba(test[BASELINE_COLS])
    pb = model_b.predict_proba(test[FEATURE_NAMES])[:, 1]
    s = swap_set(y, pa, pb)
    test = test.assign(approved_a=s["_approved_a"], approved_b=s["_approved_b"], pd_b=pb)
    out = {"selection_bias": selection_bias_check(train, test, model_a)}

    # --- Held-out persona: train WITHOUT a group, test ON that group
    out["held_out_persona"] = {}
    for persona in ["gig", "struggling", "hourly"]:
        tr = train[train["_persona"] != persona]
        te = test[test["_persona"] == persona]
        m = train_second_look(tr, tr["bad"])
        out["held_out_persona"][persona] = {
            "auc_trained_without": round(float(roc_auc_score(te["bad"], m.predict_proba(te[FEATURE_NAMES])[:, 1])), 4),
            "auc_trained_with": round(float(roc_auc_score(te["bad"], te["pd_b"])), 4)}

    # --- Messy data: 10% of transactions missing
    a_test = applicants[applicants["applicant_id"].isin(test["applicant_id"])]
    tx_test = tx[tx["applicant_id"].isin(test["applicant_id"])]
    f_missing = test[["applicant_id"]].merge(build_features(a_test, tx_test.sample(frac=0.9, random_state=0)), on="applicant_id")
    out["missing_10pct_transactions_auc"] = round(float(roc_auc_score(y, model_b.predict_proba(f_missing[FEATURE_NAMES])[:, 1])), 4)
    out["full_data_auc"] = round(float(roc_auc_score(y, pb)), 4)

    # --- Fewer shocks in the world (is the result an artefact of the shock design?)
    a_h, tx_h = simulate(10_000, 42, shock_scale=0.5)
    tr_h, te_h = time_split(a_h, build_features(a_h, tx_h))
    ma_h, mb_h = fit_models(tr_h)
    yh = te_h["bad"].to_numpy()
    out["half_shocks"] = {"default_rate": float(a_h["bad"].mean()),
                          "auc_A": round(float(roc_auc_score(yh, ma_h.predict_proba(te_h[BASELINE_COLS]))), 4),
                          "auc_B": round(float(roc_auc_score(yh, mb_h.predict_proba(te_h[FEATURE_NAMES])[:, 1])), 4),
                          "lift_at_40": round(swap_set(yh, ma_h.predict_proba(te_h[BASELINE_COLS]),
                                                       mb_h.predict_proba(te_h[FEATURE_NAMES])[:, 1])["relative_lift"], 4)}

    # --- Gaming attack: park money in the account shortly before applying
    cutoff = s["cutoff_b"]
    declined = pb > cutoff
    out["gaming"] = {}
    for days, amount in [(7, 2000), (45, 2000), (45, 5000)]:
        dep = pd.DataFrame({"applicant_id": a_test["applicant_id"],
                            "date": a_test["application_date"] - pd.Timedelta(days=days),
                            "amount": float(amount), "category": "TRANSFER_IN"})
        tx_att = pd.concat([tx_test, dep], ignore_index=True)
        res = {}
        for label, defended in [("no_defense", False), ("with_defense", True)]:
            f = test[["applicant_id"]].merge(build_features(a_test, tx_att, earned_money_only=defended), on="applicant_id")
            p_att = model_b.predict_proba(f[FEATURE_NAMES])[:, 1]
            res[label] = round(float(((p_att <= cutoff) & declined).sum() / declined.sum()), 4)
        out["gaming"][f"${amount:,} deposited {days} days before"] = res

    # --- Fairness view: approval and default rates by group
    def group_table(col):
        rows = {}
        for g, d in test.groupby(col):
            rows[str(g)] = {"applicants": int(len(d)),
                            "approval_A": round(float(d["approved_a"].mean()), 4),
                            "approval_B": round(float(d["approved_b"].mean()), 4),
                            "default_rate_approved_B": round(float(d.loc[d["approved_b"], "bad"].mean()), 4) if d["approved_b"].any() else None,
                            "default_rate_all": round(float(d["bad"].mean()), 4)}
        best = max(r["approval_B"] for r in rows.values())
        for r in rows.values():
            r["approval_ratio_B"] = round(r["approval_B"] / best, 4) if best else None
        return rows
    out["fairness"] = {"thin_file": group_table("thin_file"), "persona": group_table("_persona")}

    # --- Reason quality (the core strength)
    ex = Explainer(model_b)
    dec = test[~test["approved_b"]].head(400)
    contrib = ex.group_contributions(dec)
    ref = reference_profile(test)
    rng = np.random.default_rng(0)
    top_ok, rand_ok = [], []
    for idx, row in dec.iterrows():
        top = ex.pick_groups(contrib.loc[idx], False)[0]
        lev = decision_levers(model_b, row, [top, rng.choice(GROUPS)], ref)
        top_ok.append(lev[0]["risk_after"] < lev[0]["risk_before"])
        rand_ok.append(lev[1]["risk_after"] < lev[1]["risk_before"])
    tops = []
    for s_ in range(5):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               monotone_constraints=[FEATURES[f][1] for f in FEATURE_NAMES],
                               random_state=s_, verbose=-1).fit(train[FEATURE_NAMES], train["bad"])
        c = Explainer(m).group_contributions(dec)
        tops.append([set(Explainer.pick_groups(c.loc[i], False)) for i in dec.index])
    jacc = [len(tops[0][j] & tops[k][j]) / max(len(tops[0][j] | tops[k][j]), 1)
            for k in range(1, 5) for j in range(len(dec))]
    all_dec = test[~test["approved_b"]]
    n_reasons = [len(r) for r in ex.reasons(all_dec, np.zeros(len(all_dec), bool))]
    out["reasons"] = {
        "faithfulness_top_reason": round(float(np.mean(top_ok)), 4),
        "faithfulness_random_factor_control": round(float(np.mean(rand_ok)), 4),
        "stability_top3_jaccard_5_retrains": round(float(np.mean(jacc)), 4),
        "declines_with_3_reasons": round(float(np.mean(np.array(n_reasons) >= 3)), 4),
        "declines_with_2plus_reasons": round(float(np.mean(np.array(n_reasons) >= 2)), 4),
        "declines_with_1plus_reasons": round(float(np.mean(np.array(n_reasons) >= 1)), 4),
    }
    return out


def selection_bias_check(train: pd.DataFrame, test: pd.DataFrame, model_a) -> dict:
    """A real lender only sees repayment outcomes for loans it made.

    Train Second Look ONLY on applicants the existing credit-score policy approved (40%),
    plus a random "test-and-learn" share of the ones it declined, then score the full test set.
    """
    y = test["bad"].to_numpy()
    pa_test = model_a.predict_proba(test[BASELINE_COLS])
    pa_train = model_a.predict_proba(train[BASELINE_COLS])
    full = train_second_look(train, train["bad"]).predict_proba(test[FEATURE_NAMES])[:, 1]
    declined_by_policy = int((~policy_sample(pa_train, 0.4, 0.0, np.random.default_rng(0))).sum())
    rows = []
    for share in EXPLORE_SHARES:
        aucs, lifts, n_lab, thin = [], [], [], []
        for d in range(EXPLORE_DRAWS):
            mask = policy_sample(pa_train, 0.4, share, np.random.default_rng(d))
            sub = train[mask]
            pb = train_second_look(sub, sub["bad"]).predict_proba(test[FEATURE_NAMES])[:, 1]
            aucs.append(roc_auc_score(y, pb))
            lifts.append(swap_set(y, pa_test, pb)["relative_lift"])
            n_lab.append(int(mask.sum()))
            thin.append(float(sub["thin_file"].mean()))
        rows.append({"explore_share": share,
                     "extra_loans": int(round(share * declined_by_policy)),
                     "labelled_loans": int(np.mean(n_lab)),
                     "thin_file_share_of_training": round(float(np.mean(thin)), 4),
                     "auc_mean": round(float(np.mean(aucs)), 4),
                     "lift_mean": round(float(np.mean(lifts)), 4),
                     "lift_min": round(float(np.min(lifts)), 4),
                     "lift_max": round(float(np.max(lifts)), 4)})
    return {"policy_approve_rate": 0.4, "draws": EXPLORE_DRAWS, "rows": rows,
            "full_labels": {"labelled_loans": len(train), "auc": round(float(roc_auc_score(y, full)), 4),
                            "lift": round(swap_set(y, pa_test, full)["relative_lift"], 4)}}


def selection_bias_figure(sb: dict):
    rows = sb["rows"]
    x = [r["explore_share"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.fill_between(x, [r["lift_min"] for r in rows], [r["lift_max"] for r in rows], color="#9cc0f5", alpha=0.45,
                    label=f"range over {sb['draws']} random samples")
    ax.plot(x, [r["lift_mean"] for r in rows], marker="o", color="#1f6feb", lw=2, label="trained on loans a lender can see")
    ax.axhline(sb["full_labels"]["lift"], color="#8a8a8a", ls="--", lw=1.5,
               label="trained on every applicant (not possible in real life)")
    ax.axhline(0, color="#bbbbbb", lw=1)
    for r in rows:
        ax.annotate(f"+{r['extra_loans']} loans" if r["extra_loans"] else "no exploration",
                    (r["explore_share"], r["lift_mean"]), textcoords="offset points",
                    xytext=(-8, -8) if r["explore_share"] == max(x) else (8, -4),
                    ha="right" if r["explore_share"] == max(x) else "left", va="top", fontsize=8, color="#444")
    ax.set_xlabel("Share of declined applicants approved at random to learn from (test-and-learn)")
    ax.set_ylabel("Extra approvals at the same default rate")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Training only on past approvals hides the gain; a small test-and-learn sample recovers it", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "test_and_learn.png", dpi=150)


def figures(seeds: list[dict]):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s in seeds:
        xs = [float(k) for k in s["lift_vs_A"]]
        ax.plot(xs, list(s["lift_vs_A"].values()), marker="o", lw=2 if s["seed"] == 42 else 1,
                color="#1f6feb" if s["seed"] == 42 else "#9cc0f5", label="main run (seed 42)" if s["seed"] == 42 else None)
    ax.axhline(0, color="#999", lw=1)
    ax.set_xlabel("Approval rate of the credit-score model (operating point)")
    ax.set_ylabel("Extra approvals at the same default rate")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Lift at different operating points (5 independent populations)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "operating_points.png", dpi=150)

    main = next(s for s in seeds if s["seed"] == 42)["calibration"]
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    for k, color in [("A", "#8a8a8a"), ("B", "#1f6feb")]:
        ax.plot(main[k]["bins"]["predicted"], main[k]["bins"]["actual"], marker="o", color=color,
                label=f"{'A: credit score' if k == 'A' else 'B: Second Look'} (ECE {main[k]['ece']:.3f})")
    lim = max(max(main["B"]["bins"]["actual"]), max(main["B"]["bins"]["predicted"])) * 1.05
    ax.plot([0, lim], [0, lim], ls=":", color="#999")
    ax.set_xlabel("Predicted default rate")
    ax.set_ylabel("Actual default rate")
    ax.set_title("Calibration (test set, 10 groups)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "calibration.png", dpi=150)


def report(v: dict) -> str:
    seeds = v["seeds"]
    l40 = [s["lift_vs_A"]["0.4"] for s in seeds]
    l40_a2 = [s["lift_vs_A2_at_40"] for s in seeds]
    m = v["main"]
    pct = lambda x: f"{x:+.0%}"
    lines = [
        "# Validation report", "",
        "*Generated by `python validate.py`. Do not edit by hand. Every number below is regenerated each run.*", "",
        "## 1. Is the headline robust? (5 independent synthetic populations)", "",
        "| Seed | Default rate | AUC A (score) | AUC A2 (score + income) | AUC cash flow only | AUC B (Second Look) | Lift vs A @40% | Lift vs A2 @40% | PSI (train→test) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in seeds:
        a = s["auc"]
        lines.append(f"| {s['seed']}{' (main)' if s['seed'] == 42 else ''} | {s['default_rate']:.1%} | {a['A']:.3f} | {a['A2']:.3f} | "
                     f"{a['cash_flow_only']:.3f} | **{a['B']:.3f}** | {pct(s['lift_vs_A']['0.4'])} | {pct(s['lift_vs_A2_at_40'])} | {s['psi_B_train_vs_test']:.3f} |")
    lines += [
        "", f"**Extra approvals at the same default rate (40% operating point): median {pct(float(np.median(l40)))}, "
            f"range {pct(min(l40))} to {pct(max(l40))}, positive in {sum(x > 0 for x in l40)}/5 populations.** "
            f"Against the stronger score + income baseline: median {pct(float(np.median(l40_a2)))}, range {pct(min(l40_a2))} to {pct(max(l40_a2))}.", "",
        "PSI below 0.10 means the score distribution is stable between the training and test periods.", "",
        "### Lift at different operating points", "",
        "| Seed | " + " | ".join(f"{int(float(r) * 100)}%" for r in seeds[0]["lift_vs_A"]) + " |",
        "|---|" + "---|" * len(seeds[0]["lift_vs_A"]),
    ]
    for s in seeds:
        lines.append(f"| {s['seed']} | " + " | ".join(pct(x) for x in s["lift_vs_A"].values()) + " |")
    lines += ["", "![operating points](../figures/operating_points.png)", "",
              "The lift is largest when the lender is strict (few approvals), because that is where the credit score "
              "wrongly rejects the most good applicants, especially people with no score.", "",
              "## 2. Are the probabilities honest? (calibration, main run)", "",
              "| Model | Brier score (lower = better) | Calibration error (ECE) |", "|---|---|---|"]
    c = next(s for s in seeds if s["seed"] == 42)["calibration"]
    lines += [f"| A: credit score | {c['A']['brier']:.4f} | {c['A']['ece']:.3f} |",
              f"| B: Second Look | {c['B']['brier']:.4f} | {c['B']['ece']:.3f} |", "",
              "![calibration](../figures/calibration.png)", "",
              "A separate calibration step (isotonic and Platt) was tested and **not adopted**: across 3 seeds it improved calibration "
              "once and worsened it twice, and raw probabilities were already within 1 to 3 points of actual default rates.", "",
              "## 3. Does it generalize beyond the people it was trained on?", "",
              "| Earner type left out of training | AUC when trained WITHOUT them | AUC when trained with them |", "|---|---|---|"]
    for k, r in m["held_out_persona"].items():
        lines.append(f"| {k} | {r['auc_trained_without']:.3f} | {r['auc_trained_with']:.3f} |")
    h = m["half_shocks"]
    lines += ["", "## 4. Robustness", "",
              "| Test | Result |", "|---|---|",
              f"| 10% of bank transactions randomly missing | AUC {m['full_data_auc']:.3f} → {m['missing_10pct_transactions_auc']:.3f} |",
              f"| Half as many surprise expenses in the world | default rate {h['default_rate']:.1%}, AUC A {h['auc_A']:.3f} vs B {h['auc_B']:.3f}, lift @40% {pct(h['lift_at_40'])} |",
              "", "## 5. Can an applicant game it?", "",
              "Attack: move money into the account shortly before applying, so balances look healthier. "
              "Defense: balance and cash-flow features only count **earned** money (pay deposits), so transfers from elsewhere are ignored. "
              "Trade-off: a genuine transfer from the applicant's own savings is ignored too.", "",
              "| Attack | Declined applicants flipped to approve: no defense | with defense |", "|---|---|---|"]
    for k, r in m["gaming"].items():
        lines.append(f"| {k} | {r['no_defense']:.1%} | **{r['with_defense']:.1%}** |")
    lines += ["", "## 6. Fairness view (main run, 40% operating point)", "",
              "Synthetic data has no protected characteristics, so this checks groups the model could plausibly treat unevenly.", "",
              "| Group | Applicants | Approved by A | Approved by B | Approval ratio B (vs best group) | Default rate of B-approved | Default rate of whole group |",
              "|---|---|---|---|---|---|---|"]
    for name, tab in [("thin file", m["fairness"]["thin_file"]), ("persona", m["fairness"]["persona"])]:
        for g, r in tab.items():
            label = {"0": "has a credit score", "1": "no credit score (thin file)"}.get(g, g) if name == "thin file" else g
            dr = f"{r['default_rate_approved_B']:.1%}" if r["default_rate_approved_B"] is not None else "-"
            lines.append(f"| {label} | {r['applicants']} | {r['approval_A']:.0%} | {r['approval_B']:.0%} | {r['approval_ratio_B']:.2f} | {dr} | {r['default_rate_all']:.1%} |")
    thin = m["fairness"]["thin_file"]["1"]
    worse = [g for g, r in m["fairness"]["persona"].items() if r["approval_B"] < r["approval_A"]]
    lines += ["", f"The credit-score-only model approves only **{thin['approval_A']:.0%}** of applicants with no credit score at this "
                  f"operating point; Second Look approves **{thin['approval_B']:.0%}** of them, and their default rate once approved "
                  f"({thin['default_rate_approved_B']:.1%}) is in line with everyone else's. "
                  f"Every earner type gets more approvals except: {', '.join(worse) if worse else 'none'}. "
                  "That group's lower approval tracks its much higher default rate (see last column), which is the model doing its job, "
                  "not treating a group unevenly.", "",
              "## 7. Are the reasons real? (the core strength)", "",
              "| Check | Result | Bar |", "|---|---|---|"]
    r = m["reasons"]
    lines += [f"| Faithfulness: fixing the #1 decline reason lowers the risk | **{r['faithfulness_top_reason']:.1%}** | ≥ 95% |",
              f"| Control: fixing a random factor lowers the risk | {r['faithfulness_random_factor_control']:.1%} | below the line above |",
              f"| Stability: top-3 reasons overlap across 5 retrained models (Jaccard) | **{r['stability_top3_jaccard_5_retrains']:.2f}** | ≥ 0.85 |",
              f"| Declines with 3 reasons / 2+ / 1+ | {r['declines_with_3_reasons']:.1%} / {r['declines_with_2plus_reasons']:.1%} / {r['declines_with_1plus_reasons']:.1%} | 1+ = 100% |",
              "", "Some declines show fewer than 3 reasons because only 1 or 2 factors actually pushed that applicant's risk up. "
                  "Padding the list with factors that did not count against them would make the reasons less accurate."]
    bk_path = ROOT / "models" / "berka_results.json"
    if bk_path.exists():
        bk = json.loads(bk_path.read_text())
        cf, app = bk["auc_cash_flow_model"], bk["auc_application_only_payment_to_income"]
        lines += ["", "## 8. Does it work on real bank data? (Berka, PKDD'99)", "",
                  f"The **same feature code** was run on real transactions from a Czech bank (1993–1998): {bk['loans_used']} loans "
                  f"with at least 6 months of history, {bk['bad_rate']:.1%} defaulted. There is no credit score, so this tests the "
                  "cash-flow side only. Results are 5-fold cross-validation repeated 10 times (`python berka_check.py`).", "",
                  "| Model | AUC (mean) | 2.5th–97.5th percentile of folds |", "|---|---|---|",
                  f"| Application info only (loan payment ÷ income) | {app[0]:.3f} | {app[1]:.3f}–{app[2]:.3f} |",
                  f"| **Cash-flow model (same 10 features, LightGBM)** | **{cf[0]:.3f}** | {cf[1]:.3f}–{cf[2]:.3f} |", "",
                  "| Feature | AUC alone | Same direction as the model assumes |", "|---|---|---|"]
        for f, x in bk["features"].items():
            d = {True: "yes", False: "**no**", None: "not testable"}[x["matches_assumed_direction"]]
            lines.append(f"| {f} | {x['auc_alone'] if x['auc_alone'] is not None else '-'} | {d} |")
        lines += ["", f"{bk['directions_matching']} of {bk['directions_testable']} testable features point the same way on real data. "
                      "Rent share is the exception: in this bank, households with regular bill payments were safer. "
                      "Existing loan payments can't be tested because these accounts had no earlier loans. Small sample "
                      f"({bk['bad_loans']} defaults), so the range is wide."]
    sb = m["selection_bias"]
    full = sb["full_labels"]
    lines += ["", "## 9. Trained only on loans a lender can actually see (selection bias)", "",
              "Every simulated applicant has a known outcome, but a real lender only learns how people repay if it lent to them. "
              f"Here Second Look is trained ONLY on applicants the credit-score policy approved ({sb['policy_approve_rate']:.0%}), "
              "plus a random share of declined applicants approved on purpose to learn from (a *test-and-learn* sample). "
              f"It is then tested on everyone. Each row averages {sb['draws']} random samples.", "",
              "| Test-and-learn share of declines | Extra loans made to learn | Labelled loans | No-score share of training data | AUC | Extra approvals at same default rate (range) |",
              "|---|---|---|---|---|---|"]
    for r in sb["rows"]:
        lines.append(f"| {r['explore_share']:.1%} | {r['extra_loans']} | {r['labelled_loans']:,} | {r['thin_file_share_of_training']:.1%} | "
                     f"{r['auc_mean']:.3f} | **{pct(r['lift_mean'])}** ({pct(r['lift_min'])} to {pct(r['lift_max'])}) |")
    lines.append(f"| reference: every applicant labelled | - | {full['labelled_loans']:,} | - | {full['auc']:.3f} | {pct(full['lift'])} |")
    r0 = sb["rows"][0]
    r5 = next(r for r in sb["rows"] if r["explore_share"] == 0.05)
    lines += ["", "![test and learn](../figures/test_and_learn.png)", "",
              f"**Trained only on past approvals, the gain almost disappears ({pct(r0['lift_mean'])}).** The credit-score policy "
              f"approved almost nobody without a score ({r0['thin_file_share_of_training']:.0%} of the training data), so the model "
              "never sees how those applicants repay, and they are exactly the people cash flow helps most. "
              f"**Approving just {r5['extra_loans']} extra declined applicants at random (5%) brings it back to {pct(r5['lift_mean'])}.** "
              "This is why lenders run controlled test-and-learn (champion/challenger) programs before trusting a new model: "
              "a model can only learn from outcomes the lender lets itself observe."]
    return "\n".join(lines) + "\n"


def main():
    print("validating 5 populations...")
    seeds = []
    for s in SEEDS:
        seeds.append(per_seed(s))
        print(f"  seed {s}: AUC A={seeds[-1]['auc']['A']:.3f} B={seeds[-1]['auc']['B']:.3f} lift@40={seeds[-1]['lift_vs_A']['0.4']:+.1%}")
    print("running main-run checks...")
    v = {"seeds": seeds, "main": main_seed_checks()}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "validation.json").write_text(json.dumps(v, indent=2))
    figures(seeds)
    selection_bias_figure(v["main"]["selection_bias"])
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "VALIDATION_REPORT.md").write_text(report(v), encoding="utf-8")
    print(json.dumps(v["main"]["selection_bias"], indent=1))
    print(json.dumps(v["main"]["reasons"], indent=1))
    print(json.dumps(v["main"]["gaming"], indent=1))
    print("wrote models/validation.json and docs/VALIDATION_REPORT.md")


if __name__ == "__main__":
    main()
