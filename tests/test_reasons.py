"""Tests for the core strength: decision reasons must be accurate, faithful and stable."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import FEATURE_NAMES, build_features  # noqa: E402
from generate_data import simulate  # noqa: E402
from reasons import GROUPS, LEVER_TEXT, TEMPLATES, Explainer, decision_levers, reference_profile  # noqa: E402
from train import fit_models, swap_set, time_split  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    applicants, tx = simulate(n=3000, seed=11)
    feats = build_features(applicants, tx)
    train, test = time_split(applicants, feats)
    model_a, model_b = fit_models(train)
    y = test["bad"].to_numpy()
    pa = model_a.predict_proba(test)
    pb = model_b.predict_proba(test[FEATURE_NAMES])[:, 1]
    s = swap_set(y, pa, pb)
    test = test.assign(approved_b=s["_approved_b"], pd_b=pb)
    ex = Explainer(model_b)
    return model_b, test, ex, ex.group_contributions(test)


def test_contributions_add_up_to_the_models_own_risk(setup):
    """The defining property of SHAP values: a shared starting point plus every push gives exactly the model's risk."""
    model, test, _, contrib = setup
    start = model.predict(test[FEATURE_NAMES].head(1), pred_contrib=True)[0, -1]
    risk = 1 / (1 + np.exp(-(contrib.sum(axis=1) + start)))
    assert np.allclose(risk, model.predict_proba(test[FEATURE_NAMES])[:, 1])


def test_every_reason_group_has_templates():
    for g in GROUPS:
        assert g in TEMPLATES and len(TEMPLATES[g]) == 2
        assert g in LEVER_TEXT


def test_declines_always_get_at_least_one_reason(setup):
    _, test, ex, _ = setup
    declined = test[~test.approved_b]
    reasons = ex.reasons(declined, np.zeros(len(declined), bool))
    assert all(len(r) >= 1 for r in reasons)
    assert np.mean([len(r) >= 2 for r in reasons]) >= 0.9


def test_reasons_point_the_right_way(setup):
    """Declines list only risk-raising factors; approvals only risk-lowering ones."""
    _, test, ex, contrib = setup
    for idx, row in test.head(300).iterrows():
        picks = ex.pick_groups(contrib.loc[idx], bool(row.approved_b))
        signs = contrib.loc[idx, picks]
        assert (signs < 0).all() if row.approved_b else (signs > 0).all()


def test_numbers_in_reasons_match_the_applicant(setup):
    """Every dollar amount or count in a reason must come from the applicant's own features."""
    _, test, ex, _ = setup
    sample = test.head(200)
    for (idx, row), text_list in zip(sample.iterrows(), ex.reasons(sample, sample.approved_b.to_numpy())):
        for text in text_list:
            if "overdraft fee" in text and not text.startswith("No"):
                n = int(re.search(r"(\d+) overdraft", text).group(1))
                assert n == int(row.overdraft_fees)
            if text.startswith("Credit score of") or text.startswith("Good credit score of"):
                assert int(re.search(r"(\d+)$", text).group(1)) == round(row.credit_score)
            if "of the last 6 months" in text and "Spending was more" in text:
                assert int(re.search(r"in (\d) of", text).group(1)) == int(row.months_expenses_over_income)


def test_reasons_are_faithful(setup):
    """Fixing the #1 decline reason must lower the risk (and beat fixing a random factor)."""
    model, test, ex, contrib = setup
    ref = reference_profile(test)
    declined = test[~test.approved_b].head(150)
    rng = np.random.default_rng(0)
    top_ok, rand_ok = [], []
    for idx, row in declined.iterrows():
        top = ex.pick_groups(contrib.loc[idx], False)[0]
        lev = decision_levers(model, row, [top, rng.choice(GROUPS)], ref)
        top_ok.append(lev[0]["risk_after"] < lev[0]["risk_before"])
        rand_ok.append(lev[1]["risk_after"] < lev[1]["risk_before"])
    assert np.mean(top_ok) >= 0.95
    assert np.mean(top_ok) > np.mean(rand_ok)


def test_decline_letter_has_required_parts():
    from reasons import decline_letter
    reasons = ["Credit score of 540", "3 overdraft fees in the last 6 months"]
    levers = [{"text": "rent at 30% of income", "risk_before": 0.3, "risk_after": 0.2},
              {"text": "a credit score of 680", "risk_before": 0.3, "risk_after": 0.35}]
    with_score = decline_letter(7, reasons, levers, uses_credit_score=True, date="January 1, 2027")
    no_score = decline_letter(7, reasons, levers, uses_credit_score=False, date="January 1, 2027")
    assert "SAMPLE - DEMO ONLY" in with_score and "(fictional)" in with_score
    for r in reasons:
        assert r in with_score                                   # every model reason is in the letter
    assert "Equal Credit Opportunity Act" in with_score          # ECOA notice
    assert "consumer reporting agency" in with_score             # FCRA notice when a score was used...
    assert "consumer reporting agency" not in no_score           # ...and not when it wasn't
    assert "Rent at 30% of income" in with_score                 # only levers that actually lower risk
    assert "credit score of 680" not in with_score


def test_reg_b_categories_use_official_checklist_wording():
    """Every reason maps to a Form C-1 checklist item, using 'Other, specify' when no item fits accurately."""
    from reasons import REG_B_CHECKLIST, reg_b_category
    for g in GROUPS:
        for thin in (True, False):
            assert reg_b_category(g, thin) in REG_B_CHECKLIST
    assert reg_b_category("credit_history", True) == "No credit file"
    assert reg_b_category("loan_payments_to_income", False) == "Excessive obligations in relation to income"
    assert reg_b_category("overdraft_fees", False) == "Other, specify"   # no accurate checklist item


def test_decline_letter_shows_checklist_category_and_specific_reason():
    from reasons import decline_letter
    letter = decline_letter(7, ["Existing loan payments take 14% of monthly income"],
                            categories=["Excessive obligations in relation to income"], date="January 1, 2027")
    assert "**Excessive obligations in relation to income:** Existing loan payments take 14% of monthly income" in letter


def test_no_reason_ever_shows_a_missing_number():
    """An approved applicant with no credit score used to read "Credit score of nan"."""
    import pandas as pd
    thin = pd.Series({f: 0.0 for f in FEATURE_NAMES} | {"credit_score": float("nan"), "thin_file": 1.0})
    for template in TEMPLATES["credit_history"]:
        assert "nan" not in template(thin)
        assert "no credit score" in template(thin).lower()
