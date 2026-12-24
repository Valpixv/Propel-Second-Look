"""Real-data adapter check (skipped unless the Berka files are in berka_raw/)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "berka_raw" / "trans.asc").exists(), reason="Berka files not downloaded")


def test_berka_adapter_uses_only_pre_loan_history():
    from berka_check import load_berka, to_project_format
    from features import build_features, observation_window
    loans, tx = load_berka()
    applicants, ptx = to_project_format(loans, tx)
    assert 550 <= len(applicants) <= 682 and 0.05 < applicants["bad"].mean() < 0.2
    window = observation_window(ptx, applicants)
    merged = window.merge(applicants[["applicant_id", "application_date"]], on="applicant_id")
    assert (merged["date"] < merged["application_date"]).all()      # nothing from on/after the loan date
    feats = build_features(applicants, ptx, earned_money_only=False)
    assert feats["min_balance"].notna().all() and (feats["overdraft_fees"] >= 0).all()
