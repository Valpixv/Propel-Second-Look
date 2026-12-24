"""Hand-checkable tests for the swap-set calculation behind the headline number."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import swap_set, what_if  # noqa: E402


def test_toy_example_by_hand():
    # 10 applicants; 1 = defaulted. Lower PD = safer.
    y = np.array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0])
    # Model A ranks applicants 0..9 in order, so approving 40% approves 0,1,2,3 -> 1 bad in 4 = 25%.
    pd_a = np.arange(10) / 10
    # Model B puts the defaulters last.
    pd_b = np.array([0.1, 0.1, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1])
    s = swap_set(y, pd_a, pd_b, base_rate=0.4)
    assert s["approval_rate_a"] == 0.4
    assert s["bad_rate_a"] == 0.25
    # B approves its 6 goods (0% bad), then a 7th and 8th person would be bad:
    # 7 approved -> 1/7 = 14% <= 25%, 8 approved -> 2/8 = 25% <= 25%, 9 -> 3/9 = 33% > 25%.
    assert s["approval_rate_b"] == 0.8
    assert abs(s["relative_lift"] - 1.0) < 1e-9          # 8 vs 4 approvals = +100%
    assert s["bad_rate_b"] <= s["bad_rate_a"] + 1e-12


def test_identical_models_give_zero_lift():
    """Two copies of the same (informative) model must show ~no lift.

    Note: with a model that has NO ranking power the default-rate curve is flat, so
    "the same default rate" is undefined for any matching rule; the metric is only
    meaningful for models that rank risk (AUC well above 0.5).
    """
    rng = np.random.default_rng(0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, 2000)
        p = y * 0.5 + rng.random(2000)  # informative: defaulters tend to score higher
        s = swap_set(y, p, p.copy())
        assert abs(s["relative_lift"]) < 0.05


def test_swap_table_adds_up():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    s = swap_set(y, rng.random(400), rng.random(400))
    assert sum(c["count"] for c in s["swap_table"].values()) == 400


def test_what_if_agrees_with_the_swap_set_and_never_lends_more_risk():
    rng = np.random.default_rng(3)
    y = (rng.random(1500) < 0.3).astype(int)
    pd_a, pd_b = y * 0.2 + rng.random(1500), y * 0.6 + rng.random(1500)  # B ranks risk better than A
    for w in what_if(y, pd_a, pd_b, rates=[0.2, 0.4, 0.7], n_boot=40):
        s = swap_set(y, pd_a, pd_b, w["today"])
        assert (w["approve"], w["bad_rate"], w["relative_lift"]) == (s["approval_rate_b"], s["bad_rate_a"], s["relative_lift"])
        assert w["bad_rate_same_approvals"] < w["bad_rate"]
        assert w["relative_lift_ci95"][0] <= w["relative_lift"] <= w["relative_lift_ci95"][1]
