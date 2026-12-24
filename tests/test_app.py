"""Smoke-test every page of the Streamlit app (skipped until the pipeline has produced its outputs)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ["models/results.json", "models/test_scored.parquet", "models/reasons.parquet",
          "models/model_b.joblib", "models/reference_profile.json", "data/applicants.parquet"]
pytestmark = pytest.mark.skipif(not all((ROOT / p).exists() for p in NEEDED),
                                reason="run the pipeline first (python run_all.py)")


def run(page, group=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    if group:
        at.selectbox[0].set_value(group).run()
    assert not at.exception, at.exception
    return at


def test_results_page():
    at = run("Results")
    assert any("Extra approvals at the same default rate" in m.value and "+62%" in m.value for m in at.markdown)


def test_results_follow_the_approval_control():
    """Moving the control changes the gain, and every setting shows the numbers train.py saved for it."""
    import json
    saved = {round(w["today"] * 100): w for w in json.loads((ROOT / "models" / "results.json").read_text())["what_if"]}
    at = run("Results")
    for today in (20, 35, 80):
        at.slider(key="today").set_value(today).run()
        assert not at.exception, at.exception
        page = " ".join(m.value for m in at.markdown)
        assert f"{saved[today]['relative_lift']:+.0%}" in page and f"{today}% to {saved[today]['approve']:.0%}" in page
        assert ("not certain" in page) == (saved[today]["relative_lift_ci95"][0] <= 0 or saved[today]["bad_rate_change_ci95"][1] >= 0)


def test_a_page_remembers_its_settings():
    at = run("Try it yourself")
    at.slider(key="try_overdraft_fees").set_value(17).run()
    at.sidebar.radio[0].set_value("Results").run()
    at.sidebar.radio[0].set_value("Try it yourself").run()
    assert at.slider(key="try_overdraft_fees").value == 17


def test_applicant_page_declined_shows_what_would_change():
    at = run("Applicant", "Declined by both")
    assert any("What would change this decision" in h.value for h in at.subheader)
    assert any("→" in md.value for md in at.markdown)


def test_applicant_page_swap_in():
    at = run("Applicant", "Declined by credit score, approved by Second Look")
    assert any("Why Second Look decided this" in h.value for h in at.subheader)


def test_declined_applicant_has_sample_letter():
    at = run("Applicant", "Declined by both")
    assert any("Sample decline letter" in e.label for e in at.expander)
    letter = " ".join(md.value for md in at.markdown)
    assert "SAMPLE - DEMO ONLY" in letter and "Equal Credit Opportunity Act" in letter


def second_look_says(at):
    """The decision printed on Second Look's own card (the credit score model has its own line)."""
    card = next(m.value for m in at.markdown if 'class="who">Second Look<' in m.value)
    return "Approve" if ">Approve<" in card else "Decline"


def test_try_it_yourself_updates_live():
    at = run("Try it yourself")
    for preset in ["Typical approved applicant", "Typical declined applicant", "No credit score, solid cash flow"]:
        at.selectbox[0].set_value(preset).run()
        assert not at.exception, at.exception
    # Typical approved applicant -> Second Look should approve; then make them overdraw a lot -> decline.
    at.selectbox[0].set_value("Typical approved applicant").run()
    assert second_look_says(at) == "Approve"
    for feature, value in [("overdraft_fees", 25), ("pct_days_negative", 0.6), ("avg_monthly_net_cash_flow", -800.0)]:
        at.slider(key=f"try_{feature}").set_value(value)
    at.run()
    assert not at.exception, at.exception
    assert second_look_says(at) == "Decline"
    assert "overdraft fees" in " ".join(m.value for m in at.markdown)


def test_underwriter_game_round():
    at = run("Be the underwriter")
    [b for b in at.button if "Approve" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert any("This applicant" in h.value for h in at.subheader)
    assert any("<dt>Rounds</dt><dd>1<" in m.value for m in at.markdown)
    [b for b in at.button if "Next applicant" in b.label][0].click().run()
    assert not at.exception, at.exception


def test_validation_page():
    if not (ROOT / "models" / "validation.json").exists():
        pytest.skip("run validate.py first")
    at = run("Validation")
    page = " ".join(m.value for m in at.markdown)
    assert "Typical gain in approvals" in page and "The main study found +62%" in page
