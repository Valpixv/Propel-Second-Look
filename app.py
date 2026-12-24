"""Second Look demo app: five pages over one trained model.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit.runtime.scriptrunner import add_script_run_ctx

import ui_theme as ui
from features import FEATURE_NAMES, daily_balance
from reasons import TEMPLATES, Explainer, decision_levers, decline_letter, money, pct, reg_b_category

ROOT = Path(__file__).parent
BLUE, GREY, GOOD, BAD = ui.BLUE, ui.GREY, ui.GOOD, ui.BAD

st.set_page_config(page_title="Second Look", page_icon=str(ROOT / "ui" / "favicon-96.png"), layout="wide", initial_sidebar_state="auto")
st.logo(str(ROOT / "ui" / "logo.svg"), icon_image=str(ROOT / "ui" / "favicon-96.png"), size="large")

# Large generated files are not stored in git. On a fresh clone or a cloud deploy, build them once.
NEEDED = ["data/applicants.parquet", "data/transactions.parquet", "data/features.parquet",
          "models/test_scored.parquet", "models/model_a.joblib", "models/model_b.joblib",
          "models/reasons.parquet", "models/reference_profile.json"]
BUILD_STEPS = ["generate_data.py", "features.py", "train.py", "reasons.py"]


def missing_artifacts(root: Path = ROOT) -> list[str]:
    return [f for f in NEEDED if not (root / f).exists()]


def ensure_artifacts():
    if not missing_artifacts():
        return
    with st.spinner("First start: building the synthetic data and models (about a minute)..."):
        for script in BUILD_STEPS:
            r = subprocess.run([sys.executable, script], cwd=ROOT, check=False, capture_output=True, text=True)
            if r.returncode != 0:
                st.error(f"Building the demo failed at `{script}`.")
                st.code(r.stderr[-2000:])
                st.stop()


ensure_artifacts()


@st.cache_data
def load():
    results = json.loads((ROOT / "models" / "results.json").read_text())
    scored = pd.read_parquet(ROOT / "models" / "test_scored.parquet")
    reasons = pd.read_parquet(ROOT / "models" / "reasons.parquet")[["applicant_id", "reasons", "reason_groups"]]
    scored = scored.merge(reasons, on="applicant_id")
    applicants = pd.read_parquet(ROOT / "data" / "applicants.parquet")
    return results, scored, applicants


@st.cache_data
def load_transactions():
    return pd.read_parquet(ROOT / "data" / "transactions.parquet")


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    """Both trained models. Unpacking them brings in LightGBM and scikit-learn, which takes seconds and the first page does
    not need, so `warm_up` starts it in the background. A page that needs them sooner waits for that same single load."""
    import joblib

    return {name: joblib.load(ROOT / "models" / f"model_{name}.joblib") for name in "ab"}


@st.cache_resource(show_spinner=False)
def warm_up() -> None:
    thread = threading.Thread(target=load_models, daemon=True)
    add_script_run_ctx(thread)
    thread.start()


@st.cache_resource(show_spinner=False)
def load_model():
    model_b = load_models()["b"]
    reference = json.loads((ROOT / "models" / "reference_profile.json").read_text())
    return model_b, Explainer(model_b), reference


def score_a(credit_score: float, thin_file: int) -> float:
    m = load_models()["a"]
    x = [[m["credit_score_median"] if pd.isna(credit_score) else credit_score, thin_file]]
    return float(m["pipeline"].predict_proba(x)[0, 1])


def explain_row(row: pd.DataFrame, approved: bool):
    """Reasons + 'what would change it' for a 1-row DataFrame of the 12 features."""
    model_b, explainer, reference = load_model()
    groups = explainer.pick_groups(explainer.group_contributions(row).iloc[0], approved)
    reasons = [TEMPLATES[g][1 if approved else 0](row.iloc[0]) for g in groups]
    levers = [] if approved else decision_levers(model_b, row.iloc[0], groups, reference)
    return reasons, levers, groups


def show_reasons(reasons):
    if reasons:
        ui.items(reasons)
    else:
        ui.text("No single factor stood out for this applicant.")


def show_levers(levers, cutoff):
    ui.table(["Change", "Risk", "Decision"],
             [[lev["text"][0].upper() + lev["text"][1:], f"{lev['risk_before']:.0%} → {lev['risk_after']:.0%}",
               ui.verdict(True, "Approve") if lev["risk_after"] <= cutoff else "Decline"] for lev in levers])


def show_letter(ref_id, reasons, levers, uses_score, key, groups=None, thin_file=False):
    categories = [reg_b_category(g, thin_file) for g in groups] if groups else None
    letter = decline_letter(ref_id, reasons, levers, uses_credit_score=uses_score, categories=categories)
    with st.expander("Sample decline letter"):
        st.markdown(letter.replace("$", "\\$"))
        st.download_button("Download letter", letter, file_name=f"decline_letter_{ref_id}.md", key=key)


def balance_line(daily) -> go.Scatter:
    return go.Scatter(x=daily.date, y=daily.balance, name="Balance", line=dict(color=BLUE, width=2),
                      fill="tozeroy", fillcolor="rgba(9,94,217,0.07)",
                      hovertemplate="%{x|%d %b}: $%{y:,.0f}<extra></extra>")


def bank_facts(r) -> list[tuple]:
    return [("Credit score", "None" if r.thin_file else f"{r.credit_score:.0f}"),
            ("Monthly income", money(r.avg_monthly_income)),
            ("Left over each month", money(r.avg_monthly_net_cash_flow)),
            ("Overdraft fees, 6 months", f"{r.overdraft_fees:.0f}"),
            ("Rent share", pct(r.rent_to_income))]


@st.cache_data
def load_validation():
    path = ROOT / "models" / "validation.json"
    return json.loads(path.read_text()) if path.exists() else None


def middle(values):
    return sorted(values)[len(values) // 2]


results, scored, applicants = load()
swap = results["swap_set"]
lo, hi = results["relative_lift_ci95"]

EARNERS = {"steady": "Steady earners", "hourly": "Hourly workers", "gig": "Gig workers", "struggling": "Struggling earners"}
PAGES = ["Results", "Applicant", "Try it yourself", "Be the underwriter", "Validation"]
ui.inject(PAGES)
KEEP = {"persist_state": "session"}  # a page remembers its settings while you visit the others
page = st.sidebar.radio("Page", PAGES, key="page", bind="query-params", label_visibility="collapsed")
ui.text("All applicants and bank activity are synthetic, which means invented by a program.", st.sidebar)

# =============================================================== Results
if page == "Results":
    ui.head("Results", "Second Look reads six months of bank activity as well as the credit score, so it can approve more people.")
    # Every setting was worked out in advance on the same test (train.py, what_if), so the page only looks them up.
    settings = {round(w["today"] * 100): w for w in results["what_if"]}
    with ui.panel("result"):
        ask, gain = st.columns([1, 1.38], gap="large", vertical_alignment="center")
        today = ui.slider("Applicants approved today, using the credit score", min(settings), max(settings), "today", lambda v: f"{v}%", ask,
                          value=40, step=5, format="%d%%", bind="query-params")
        w = settings[today]
        bad, same = w["bad_rate"], w["bad_rate_same_approvals"]
        lo, hi = w["relative_lift_ci95"]
        fall_lo, fall_hi = (x * 100 for x in w["bad_rate_change_ci95"])
        ui.headline(f"{w['relative_lift']:+.0%}", "Extra approvals at the same default rate", f"95% range of {lo:+.0%} to {hi:+.0%}", gain)
        ui.rule()

        curve = results["curve"]
        fig = go.Figure()
        for key, name, colour, dash in [("bad_rate_A", "Credit score only", GREY, "dash"), ("bad_rate_B", "Second Look", BLUE, "solid")]:
            fig.add_trace(go.Scatter(x=curve["approval_rate"], y=curve[key], name=name, line=dict(color=colour, width=2.5, dash=dash),
                                     hovertemplate="%{x:.0%} approved, %{y:.1%} default<extra>" + name + "</extra>"))
        for x, y in [([today / 100, w["approve"]], [bad, bad]), ([today / 100] * 2, [bad, same])]:
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=GREY, width=1.5, dash="dot"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[today / 100, w["approve"], today / 100], y=[bad, bad, same], mode="markers", hoverinfo="skip", cliponaxis=False,
                                 marker=dict(size=13, color=[GREY, BLUE, BLUE], line=dict(color="white", width=2))))
        for x, y, words, colour, shift, side in [(today / 100, bad, f"Today, {today}%", ui.MUTED, 20, "right"), (today / 100, same, f"{same:.1%} default rate", BLUE, -21, "center"),
                                                 (w["approve"], bad, f"{w['approve']:.0%} approved", BLUE, -21, "left" if w["approve"] < 0.8 else "center")]:
            fig.add_annotation(x=x, y=y, text=f"<b>{words}</b>", yshift=shift, xanchor=side, showarrow=False, font=dict(color=colour, size=13),
                               bgcolor="rgba(255,255,255,0.88)", borderpad=1)
        ui.legend("Default rate among approved", [("Credit score only", GREY, "dash"), ("Second Look", BLUE, "line")])
        ui.chart(ui.style(fig, 304, "Share of applicants approved", xaxis=dict(tickformat=".0%", range=[0, 1]), yaxis=dict(tickformat=".0%", range=[0, 0.24])), "curve")
        ui.rule()

        more, less = st.columns(2, gap="large")
        unsure = " It includes zero, so the gain is not certain here."
        ui.choice("Approve more people", f"<b>{today}% to {w['approve']:.0%}</b> approved, or {round((w['approve'] - w['today']) * 1000)} more people in every 1,000. "
                  f"The default rate stays at {bad:.1%}.", f"95% range for extra approvals, {lo:+.0%} to {hi:+.0%}.{unsure if lo <= 0 else ''}", more)
        ui.choice("Or take less risk", f"Default rate drops from <b>{bad:.1%} to {same:.1%}</b>. Approvals stay at {today}%.",
                  f"95% range for the change, {fall_lo:+.1f} to {fall_hi:+.1f} points.{unsure if fall_hi >= 0 else ''}".replace("-", "−"), less)

    v_ctx = load_validation()
    tougher = ""
    if v_ctx:
        a2 = middle([s_["lift_vs_A2_at_40"] for s_ in v_ctx["seeds"]])
        seen = next(r_ for r_ in v_ctx["main"]["selection_bias"]["rows"] if r_["explore_share"] == 0.05)
        tougher = (f"The study's main setting is 40%. There, the gain of {swap['relative_lift']:+.0%} falls to <b>{a2:+.0%}</b> against a model that uses both "
                   f"credit score and income, and to <b>{seen['lift_mean']:+.0%}</b> when it learns only from loans a real lender could have seen. ")
    notes = st.container(gap="xsmall")
    notes.subheader("How to read this result")
    ui.text(f"The test used {results['n_test']:,} synthetic applicants the model had never seen. {tougher}"
            "Synthetic data shows that the method works, not how it would do at a real lender, so none of these can be "
            "compared with a lender's own published figures.", notes, "answer")

    with st.expander("Ranking power and changes in decisions"):
        left, right = st.columns(2, gap="large")
        labels = {"approved_by_both": "Approved by both", "swap_in (B only)": "Only Second Look approves",
                  "swap_out (A only)": "Only the credit score approves", "declined_by_both": "Declined by both"}
        left.subheader("Whose decision changes")
        ui.table(["At the main setting, 40%", "People", "Defaulted"],
                 [[labels.get(k, k), f"{v['count']:,}", f"{v['bad_rate']:.1%}" if v["bad_rate"] is not None else "–"]
                  for k, v in swap["swap_table"].items()], left)
        ui.text("The people only the credit score approves default about twice as often as the ones Second Look adds.", left)
        auc = results["auc"]
        right.subheader("How well each one ranks risk")
        ui.table(["", "Credit score", "Second Look"],
                 [[n, f"{auc[k]['A']:.2f}", f"<b>{auc[k]['B']:.2f}</b>"]
                  for n, k in [("Everyone", "overall"), ("Has a credit score", "has_score"), ("No credit score", "thin_file")]], right)
        ui.text("This is AUC: 0.5 is a coin flip and 1.0 is perfect. With no credit score, the old way can only guess.", right)

# =============================================================== Applicant
elif page == "Applicant":
    ui.head("Applicant")
    groups = {
        "Declined by credit score, approved by Second Look": ~scored.approved_a & scored.approved_b,
        "Approved by credit score, declined by Second Look": scored.approved_a & ~scored.approved_b,
        "Approved by both": scored.approved_a & scored.approved_b,
        "Declined by both": ~scored.approved_a & ~scored.approved_b,
        "No credit score": scored.thin_file == 1,
    }
    g1, g2 = st.columns([3, 2], gap="medium")
    group = g1.selectbox("Show", list(groups), key="group", label_visibility="collapsed", **KEEP)
    subset = scored[groups[group]].sort_values("applicant_id")
    if subset.empty:
        st.info("No applicants in this group.")
        st.stop()
    app_id = g2.selectbox("Applicant", subset["applicant_id"].tolist(), key="applicant", format_func=lambda i: f"Applicant #{i}",
                          label_visibility="collapsed", **KEEP)
    r = scored.set_index("applicant_id").loc[app_id]
    a = applicants.set_index("applicant_id").loc[app_id]

    with ui.panel("decision"):
        c1, c2 = st.columns(2, gap="large")
        ui.decision(c1, "Credit score only", r.approved_a, r.pd_a)
        ui.decision(c2, "Second Look", r.approved_b, r.pd_b)

        ui.rule()
        st.subheader("Why Second Look decided this")
        show_reasons(json.loads(r.reasons))

    if not r.approved_b:
        _, levers, _ = explain_row(scored.set_index("applicant_id").loc[[app_id], FEATURE_NAMES], False)
        with ui.panel("levers"):
            st.subheader("What would change this decision")
            ui.text("Each row changes one thing to the level that is typical of approved applicants, then scores the person again.")
            show_levers(levers, swap["cutoff_b"])
        show_letter(app_id, json.loads(r.reasons), levers, not bool(r.thin_file), key=f"letter_{app_id}",
                    groups=json.loads(r.reason_groups), thin_file=bool(r.thin_file))

    daily = daily_balance(pd.Series({**a.to_dict(), "applicant_id": app_id}), load_transactions())
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.08)
    fig.add_trace(balance_line(daily), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=ui.INK, width=1), row=1, col=1)
    fig.add_trace(go.Bar(x=daily.date, y=daily.money_in, name="Money in", marker_color=GOOD, marker_line_width=0,
                         hovertemplate="%{x|%d %b}: $%{y:,.0f} in<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Bar(x=daily.date, y=-daily.money_out, customdata=daily.money_out, name="Money out", marker_color=GREY, marker_line_width=0,
                         hovertemplate="%{x|%d %b}: $%{customdata:,.0f} out<extra></extra>"), row=2, col=1)
    ui.style(fig, 400, barmode="relative")
    fig.update_layout(bargap=0)
    fig.update_yaxes(tickformat="$,.0f", nticks=5)
    with ui.panel("bank"):
        ui.facts(bank_facts(r), across=True)
        ui.legend("Last 6 months", [("Account balance", BLUE, "line"), ("Money in", GOOD, "band"), ("Money out", GREY, "band")])
        ui.chart(fig, "bank")
    ui.text(f"In the simulation this person {'defaulted' if r.bad else 'repaid'}. The model never sees that.")

# =============================================================== Validation
elif page == "Validation":
    ui.head("Validation", "Seven hard questions a reviewer would ask, each answered with a test.")
    v = load_validation()
    if v is None:
        st.warning("Run `python validate.py` first.")
        st.stop()
    seeds, m = v["seeds"], v["main"]
    l40 = sorted(s["lift_vs_A"]["0.4"] for s in seeds)
    l40_a2 = sorted(s["lift_vs_A2_at_40"] for s in seeds)
    r = m["reasons"]

    with ui.panel("summary"):
        ui.figures([
            ("Typical gain in approvals", f"+{middle(l40):.0%}",
             f"Middle of five separate studies. The main study found {swap['relative_lift']:+.0%}, and all five {l40[0]:+.0%} to {l40[-1]:+.0%}"),
            ("Against score plus income", f"+{middle(l40_a2):.0%}", f"Middle of the same five, which found {l40_a2[0]:+.0%} to {l40_a2[-1]:+.0%}"),
            ("Reasons that matter", f"{r['faithfulness_top_reason']:.0%}",
             f"Fixing the first reason lowers the risk. Fixing a random factor does so {r['faithfulness_random_factor_control']:.0%} of the time"),
            ("Reasons that stay the same", f"{r['stability_top3_jaccard_5_retrains']:.0%}", "Overlap in the top three after training the model five times")])

    with ui.panel("v1"):
        st.subheader("1. Is the headline a lucky number?")
        ui.text("No. The whole study was repeated on five separately invented populations, and Second Look won every time.", kind="answer")
        fig = go.Figure()
        for s in sorted(seeds, key=lambda s: s["seed"] == 42):
            main = s["seed"] == 42
            fig.add_trace(go.Scatter(x=[float(k) for k in s["lift_vs_A"]], y=list(s["lift_vs_A"].values()), mode="lines+markers",
                                     line=dict(color=BLUE if main else "#A9B4C2", width=2.5 if main else 1.5), marker=dict(size=7 if main else 5),
                                     hovertemplate="%{y:+.0%} more approvals<extra>" + ("Main study" if main else "Repeat") + "</extra>"))
        ui.legend("Extra approvals", [("Main study", BLUE, "line"), ("Four repeats", "#A9B4C2", "line")])
        ui.chart(ui.style(fig, 300, "Share the credit score approves", xaxis=dict(tickformat=".0%", dtick=0.1), yaxis=dict(tickformat=".0%", rangemode="tozero")), "v-lift")
        with st.expander("Numbers for each population"):
            ui.table(["Population", "Credit score", "Score plus income", "Bank activity only", "Second Look", "Extra approvals", "Against score plus income", "Drift"],
                     [[f"{s['seed']}{' (main)' if s['seed'] == 42 else ''}", *(f"{s['auc'][k]:.3f}" for k in ("A", "A2", "cash_flow_only", "B")),
                       f"{s['lift_vs_A']['0.4']:+.0%}", f"{s['lift_vs_A2_at_40']:+.0%}", f"{s['psi_B_train_vs_test']:.3f}"] for s in seeds])
            ui.text("The first four numbers are AUC: 0.5 is a coin flip, 1.0 is perfect. Drift (PSI) under 0.10 means the score "
                    "behaves the same in the training and test periods. Extra approvals are measured where the credit score approves 40%.")

    with ui.panel("v2"):
        st.subheader("2. Does it work on real bank data?")
        bk_path = ROOT / "models" / "berka_results.json"
        if bk_path.exists():
            bk = json.loads(bk_path.read_text())
            real, basic = bk["auc_cash_flow_model"], bk["auc_application_only_payment_to_income"]
            ui.text(f"Yes, on a small set. The same code ran on {bk['loans_used']} real loans from a Czech bank, made between 1993 and 1998. "
                    f"{bk['bad_rate']:.0%} of them defaulted.", kind="answer")
            ui.figures([("Ranking score from bank activity", f"{real[0]:.2f}", f"95% range, {real[1]:.2f} to {real[2]:.2f}"),
                        ("From the loan payment and income only", f"{basic[0]:.2f}", f"95% range, {basic[1]:.2f} to {basic[2]:.2f}"),
                        ("Signals pointing the expected way", f"{bk['directions_matching']} of {bk['directions_testable']}",
                         "Rent went the other way: households with regular bills were safer")], big=True)
            ui.text("Public Berka data set. It has no credit scores, so this tests only the bank activity side. The ranking score is AUC: 0.5 is a coin flip, 1.0 is perfect.")
        else:
            st.info("Run `python berka_check.py` after downloading the Berka files to see the real-data check.")

    left, right = st.columns(2, gap="medium")
    with ui.panel("v3", left):
        st.subheader("3. Can someone cheat it?")
        ui.text("Not by parking borrowed money in the account. Only money that was earned counts.", kind="answer")
        ui.table(["Declined people who get through", "No defence", "With defence"],
                 [[k, f"{x['no_defense']:.1%}", f"<b>{x['with_defense']:.1%}</b>"] for k, x in m["gaming"].items()])
        ui.text("The cost: a genuine transfer from savings is ignored too.")
    with ui.panel("v4", right):
        st.subheader("4. Does it hold up when things change?")
        ui.text("Yes. Its ranking score barely moves.", kind="answer")
        h = m["half_shocks"]
        ui.table(["Ranking score (AUC)", "Before", "After"],
                 [["A tenth of transactions missing", f"{m['full_data_auc']:.2f}", f"{m['missing_10pct_transactions_auc']:.2f}"],
                  ["Half as many surprise bills", f"{m['full_data_auc']:.2f}", f"{h['auc_B']:.2f}"],
                  *[[f"Never trained on {EARNERS[k].lower()}", f"{x['auc_trained_with']:.2f}", f"{x['auc_trained_without']:.2f}"]
                    for k, x in m["held_out_persona"].items()]])

    with ui.panel("v5"):
        st.subheader("5. Who gets approved?")
        ui.text("People with no credit score go from almost never approved to approved at a normal default rate. "
                "The one group approved less often, people who are struggling, defaults more than twice as often as everyone else.", kind="answer")
        rows = []
        for tab, names in [(m["fairness"]["thin_file"], {"0": "Has a credit score", "1": "No credit score"}), (m["fairness"]["persona"], EARNERS)]:
            for g, x in tab.items():
                rows.append([names.get(g, g), f"{x['approval_A']:.0%}", f"<b>{x['approval_B']:.0%}</b>",
                             f"{x['default_rate_approved_B']:.1%}" if x["default_rate_approved_B"] is not None else "–", f"{x['default_rate_all']:.1%}"])
        ui.table(["", "Credit score approves", "Second Look approves", "Default rate once approved", "Default rate of the whole group"], rows)

    left, right = st.columns(2, gap="medium")
    with ui.panel("v6", left):
        st.subheader("6. What if you only see past approvals?")
        ui.text("Then the gain almost disappears, because a lender only learns how someone repays by lending to them. "
                "Approving a small random share of declined people brings most of it back.", kind="answer")
        rows = m["selection_bias"]["rows"]
        x = [q["explore_share"] for q in rows]
        fig = go.Figure([
            go.Scatter(x=x + x[::-1], y=[q["lift_max"] for q in rows] + [q["lift_min"] for q in rows][::-1], fill="toself", mode="lines",
                       fillcolor="rgba(9,94,217,0.10)", line=dict(width=0), hoverinfo="skip"),
            go.Scatter(x=x, y=[q["lift_mean"] for q in rows], mode="lines+markers",
                       line=dict(color=BLUE, width=2.5), marker=dict(size=7), customdata=[q["extra_loans"] for q in rows],
                       hovertemplate="%{y:+.0%} more approvals<br>%{customdata} extra loans made<extra></extra>"),
            go.Scatter(x=[x[0], x[-1]], y=[m["selection_bias"]["full_labels"]["lift"]] * 2, mode="lines",
                       line=dict(color=GREY, width=1.5, dash="dash"), hovertemplate="%{y:+.0%}<extra>Every outcome known</extra>")])
        ui.legend("Extra approvals", [("Learning only from loans it made", BLUE, "line"), ("Range over 5 tries", "#CFDFF7", "band"), ("Every outcome known", GREY, "dash")])
        ui.chart(ui.style(fig, 300, "Share of declined people approved at random", xaxis=dict(tickformat=".0%"), yaxis=dict(tickformat=".0%")), "v-learn")
    with ui.panel("v7", right):
        st.subheader("7. Are the percentages honest?")
        cal = next(s for s in seeds if s["seed"] == 42)["calibration"]
        ui.text(f"Yes. When it says 20%, about 20% default. On average its percentages are {cal['B']['ece'] * 100:.1f} points away from what happened, "
                "and a perfect model would sit on the dotted line.", kind="answer")
        fig = go.Figure()
        top = max(cal["B"]["bins"]["actual"] + cal["B"]["bins"]["predicted"]) * 1.05
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color="#A9B4C2", width=1.5, dash="dot"), hoverinfo="skip"))
        for k, name, colour in [("A", "Credit score", GREY), ("B", "Second Look", BLUE)]:
            fig.add_trace(go.Scatter(x=cal[k]["bins"]["predicted"], y=cal[k]["bins"]["actual"], mode="markers+lines",
                                     line=dict(color=colour, width=2), marker=dict(size=6),
                                     hovertemplate="said %{x:.0%}, was %{y:.0%}<extra>" + name + "</extra>"))
        ui.legend("Default rate that happened", [("Credit score", GREY, "line"), ("Second Look", BLUE, "line"), ("Perfect", "#A9B4C2", "dots")])
        ui.chart(ui.style(fig, 300, "Default rate it predicted", xaxis=dict(tickformat=".0%"), yaxis=dict(tickformat=".0%")), "v-honest")

# =============================================================== Try it yourself
elif page == "Try it yourself":
    ui.head("Try it yourself", "Change the applicant's finances to see how each model decides.")
    model_b, explainer, reference = load_model()
    declined_typ = scored.loc[~scored.approved_b, FEATURE_NAMES].median().to_dict()
    swap_ins = scored[~scored.approved_a & scored.approved_b]
    presets = {
        "Typical approved applicant": reference,
        "Typical declined applicant": {**declined_typ, "thin_file": 0.0},
        "No credit score, solid cash flow": {**reference, "credit_score": float("nan"), "thin_file": 1.0},
        "Someone only Second Look approves": swap_ins.iloc[0][FEATURE_NAMES].to_dict(),
    }
    MAIN = [  # feature, label, min, max, step, how to print it
        ("avg_monthly_income", "Average monthly income", 500.0, 10000.0, 50.0, money),
        ("avg_monthly_net_cash_flow", "Money left over per month", -1500.0, 3000.0, 25.0, money),
        ("overdraft_fees", "Overdraft fees in 6 months", 0, 30, 1, str),
        ("pct_days_negative", "Share of days below $0", 0.0, 1.0, 0.01, pct),
        ("rent_to_income", "Rent as share of income", 0.0, 0.8, 0.01, pct),
    ]
    MORE = [
        ("months_expenses_over_income", "Months spending was above income", 0, 6, 1, "{} of 6".format),
        ("income_variability", "How much pay varies from one to the next", 0.0, 1.0, 0.01, pct),
        ("loan_payments_to_income", "Loan payments as share of income", 0.0, 0.4, 0.01, pct),
        ("min_balance", "Lowest balance", -5000.0, 20000.0, 50.0, money),
        ("avg_balance_before_payday", "Balance the day before payday", -3000.0, 25000.0, 50.0, money),
    ]
    SLIDERS = MAIN + MORE

    def apply_preset():
        p = presets[st.session_state["try_preset"]]
        for f, _, lo_, hi_, step, _ in SLIDERS:
            v = min(max(float(p[f]), lo_), hi_)
            st.session_state[f"try_{f}"] = int(round(v)) if isinstance(step, int) else round(v / step) * step
        has = not bool(p["thin_file"]) and not pd.isna(p["credit_score"])
        st.session_state["try_has_score"] = has
        st.session_state["try_credit_score"] = int(p["credit_score"]) if has else 640

    def slider(f, label, lo_, hi_, step, show):
        ui.slider(label, lo_, hi_, f"try_{f}", show, step=step, format={money: "$%,d", pct: "percent"}.get(show), **KEEP)

    if "try_avg_monthly_income" not in st.session_state:
        st.session_state["try_preset"] = "Typical declined applicant"
        apply_preset()

    left, right = st.columns([1, 1.27], gap="medium")
    with ui.panel("inputs", left):
        st.selectbox("Start from", list(presets), key="try_preset", on_change=apply_preset, **KEEP)
        has_score = st.toggle("Has a credit score", key="try_has_score", **KEEP)
        ui.slider("Credit score", 300, 850, "try_credit_score", lambda v: str(v) if has_score else "None", disabled=not has_score, **KEEP)
        for spec in MAIN:
            slider(*spec)
        with st.expander("Five more details"):
            for spec in MORE:
                slider(*spec)
    row = pd.DataFrame([{**{f: float(st.session_state[f"try_{f}"]) for f, *_ in SLIDERS},
                         "credit_score": float(st.session_state["try_credit_score"]) if has_score else float("nan"),
                         "thin_file": 0.0 if has_score else 1.0}])[FEATURE_NAMES]
    p_b = float(model_b.predict_proba(row)[0, 1])
    p_a = score_a(row["credit_score"].iloc[0], int(row["thin_file"].iloc[0]))
    # Everyone without a credit score gets the SAME model-A risk, which happens to sit exactly on
    # A's cutoff; only ~3% of that tied group fit under the 40% approval line, so a single
    # applicant exactly on the line counts as declined (strict <).
    ok_b, ok_a = p_b <= swap["cutoff_b"], p_a < swap["cutoff_a"] - 1e-12
    reasons, levers, groups = explain_row(row, ok_b)
    with right:
        with ui.panel("live"):
            ui.decision(st, "Second Look", ok_b, p_b)
            ui.text(f"Risk is {'within' if ok_b else 'above'} the {swap['cutoff_b']:.0%} approval limit.", kind="answer")
            ui.rule()
            st.subheader("Why")
            show_reasons(reasons)
            ui.rule()
            ui.facts([("Credit score only", f"{'Approve' if ok_a else 'Decline'}, {p_a:.0%} risk")])
        if not ok_b:
            with ui.panel("live-levers"):
                st.subheader("What would change it")
                ui.text("Each row changes one thing at a time.")
                show_levers(levers, swap["cutoff_b"])
            show_letter("TRY-IT", reasons, levers, has_score, key="letter_try", groups=groups, thin_file=not has_score)
        ui.text("Try this: start from a typical approved applicant, then switch off the credit score. "
                "The credit score model can only guess. Second Look still has the bank activity.")

# =============================================================== Be the underwriter
elif page == "Be the underwriter":
    ui.head("Be the underwriter", "Would you approve this $1,000 loan? Make your decision to see what happened.")
    ss = st.session_state
    if "game" not in ss:
        # A new order of applicants for every visitor. Half of them defaulted, so approving everyone can't win.
        rng = np.random.default_rng()
        half = 200
        order = np.concatenate([rng.permutation(scored.loc[scored.bad == b, "applicant_id"])[:half] for b in (0, 1)])
        ss.game = {"n": 0, "you": 0, "model_b": 0, "model_a": 0, "answer": None, "order": [int(i) for i in rng.permutation(order)]}
    g = ss.game

    def answer(choice: bool):
        person = scored.set_index("applicant_id").loc[g["order"][0]]
        repaid = not person.bad
        g["answer"] = choice
        g["n"] += 1
        g["you"] += int(choice == repaid)
        g["model_b"] += int(bool(person.approved_b) == repaid)
        g["model_a"] += int(bool(person.approved_a) == repaid)

    def next_applicant():
        g["order"].append(g["order"].pop(0))
        g["answer"] = None

    r = scored.set_index("applicant_id").loc[g["order"][0]]
    a = applicants.set_index("applicant_id").loc[g["order"][0]]
    daily = daily_balance(pd.Series({**a.to_dict(), "applicant_id": g["order"][0]}), load_transactions())
    fig = go.Figure(balance_line(daily))
    fig.add_hline(y=0, line=dict(color=ui.INK, width=1))
    ui.style(fig, 280, yaxis=dict(tickformat="$,.0f", nticks=5))
    with ui.panel("game"):
        ui.facts(bank_facts(r), across=True)
        ui.between("Account balance", "Last 6 months")
        ui.chart(fig, "game")
        if g["answer"] is None:
            ui.rule()
            note, b1, b2 = st.columns([3, 1, 1], vertical_alignment="center")
            ui.text("The loan counts as repaid if the first six monthly payments of $100 arrive. Half the applicants in this game defaulted.", note)
            b1.button("Approve", type="primary", icon=":material/check:", width="stretch", on_click=answer, args=(True,))
            b2.button("Decline", icon=":material/close:", width="stretch", on_click=answer, args=(False,))
    if g["answer"] is not None:
        repaid = not r.bad
        with ui.panel("outcome"):
            st.subheader("This applicant " + ("repaid the loan" if repaid else "defaulted"))
            ui.table(["", "Decision", "Result"],
                     [[name, "Approve" if call else "Decline", ui.verdict(call == repaid, "Right" if call == repaid else "Wrong")]
                      for name, call in [("You", g["answer"]), ("Second Look", bool(r.approved_b)), ("Credit score only", bool(r.approved_a))]], left=3)
            st.subheader("What Second Look saw")
            show_reasons(json.loads(r.reasons))
            ui.text("Even a good model is sometimes wrong. Some defaults come from events no bank record can show, like losing a job after the loan.")
            st.button("Next applicant", type="primary", on_click=next_applicant)

    if g["n"]:
        with ui.panel("score"):
            ui.figures([("Rounds", g["n"], "")] + [(name, f"{g[key]} of {g['n']}", "right") for name, key in
                                                   [("You", "you"), ("Second Look", "model_b"), ("Credit score only", "model_a")]])

ui.footer()
warm_up()
