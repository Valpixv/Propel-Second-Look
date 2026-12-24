"""Tests for the test-and-learn helper: which applicants would a real lender have outcomes for?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import policy_sample  # noqa: E402

P = np.linspace(0.01, 0.99, 1000)  # policy risk scores, lowest = safest


def test_no_exploration_returns_exactly_the_approved_applicants():
    mask = policy_sample(P, 0.4, 0.0, np.random.default_rng(0))
    assert mask.sum() == 400
    assert mask[:400].all() and not mask[400:].any()   # the 40% lowest-risk, nobody else


def test_full_exploration_returns_everyone():
    assert policy_sample(P, 0.4, 1.0, np.random.default_rng(0)).all()


def test_exploration_adds_about_the_requested_share_of_declines_only():
    mask = policy_sample(P, 0.4, 0.10, np.random.default_rng(0))
    assert mask[:400].all()                              # approved applicants always kept
    added = mask[400:].sum()                              # 600 declined applicants
    assert 40 <= added <= 80                              # about 10% of 600 = 60
