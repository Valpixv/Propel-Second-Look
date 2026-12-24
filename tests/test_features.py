"""Tests for the feature pipeline. The most important one is the leakage test."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import FEATURE_NAMES, build_features  # noqa: E402
from generate_data import simulate  # noqa: E402


@pytest.fixture(scope="module")
def small_data():
    applicants, tx = simulate(n=200, seed=7)
    return applicants, tx


def test_no_leakage_from_after_application_date(small_data):
    """Adding or changing transactions ON or AFTER the application date must not change any feature."""
    applicants, tx = small_data
    before = build_features(applicants, tx)

    future = []
    for _, a in applicants.iterrows():
        for offset in (0, 1, 30, 150):  # day 0 = the application date itself
            future.append({"applicant_id": a.applicant_id,
                           "date": a.application_date + pd.Timedelta(days=offset),
                           "amount": -99999.0, "category": "BANK_FEES_OVERDRAFT"})
            future.append({"applicant_id": a.applicant_id,
                           "date": a.application_date + pd.Timedelta(days=offset),
                           "amount": 99999.0, "category": "INCOME_WAGES"})
    tx_poisoned = pd.concat([tx, pd.DataFrame(future)], ignore_index=True)
    after = build_features(applicants, tx_poisoned)

    pd.testing.assert_frame_equal(before, after)


def test_transactions_older_than_six_months_are_ignored(small_data):
    applicants, tx = small_data
    before = build_features(applicants, tx)
    old = pd.DataFrame({"applicant_id": applicants.applicant_id,
                        "date": applicants.application_date - pd.Timedelta(days=183),
                        "amount": -50000.0, "category": "RENT"})
    after = build_features(applicants, pd.concat([tx, old], ignore_index=True))
    pd.testing.assert_frame_equal(before, after)


def test_has_exactly_the_12_features(small_data):
    feats = build_features(*small_data)
    assert list(feats.columns) == ["applicant_id"] + FEATURE_NAMES
    assert len(FEATURE_NAMES) == 12


def test_feature_values_are_sensible(small_data):
    feats = build_features(*small_data)
    assert feats["months_expenses_over_income"].between(0, 6).all()
    assert feats["pct_days_negative"].between(0, 1).all()
    assert (feats["overdraft_fees"] >= 0).all()
    assert (feats["avg_monthly_income"] >= 0).all()
    assert np.isfinite(feats["rent_to_income"]).all()
