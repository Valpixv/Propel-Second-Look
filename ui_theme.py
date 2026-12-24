"""How Second Look looks: one stylesheet, a few page parts and one chart style.

The style follows Apple's interface guidelines: quiet surfaces, one accent colour kept for actions, and
colour on data only where it means something. Streamlit's own widgets are restyled, never replaced, so the
keyboard, focus rings and screen readers keep working.
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

UI = Path(__file__).parent / "ui"

INK, MUTED, RULE, CANVAS = "#17202C", "#566477", "#E1E5EB", "#F7F8FA"
BLUE, GREY = "#095ED9", "#7A8797"
GOOD, BAD = "#107349", "#B12A32"
FONT = "Inter, 'Segoe UI', sans-serif"

PAGE_ICONS = {  # one path each, drawn on a 24 by 24 grid
    "Results": "M4 19V11M11 19V4M18 19V8",
    "Applicant": "M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21q0-7 8-7t8 7",
    "Try it yourself": "M3 6h6m4 0h8M3 17h10m4 0h4M9 3v6m8 5v6",
    "Be the underwriter": "M4 12l5 5L20 6",
    "Validation": "M4 4h16v16H4zM8 9h8M8 14h5",
}
TICK, CROSS = "M4 12l5 5L20 6", "M6 6l12 12M6 18 18 6"


def _icon(path: str) -> str:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="1.8" '
           f'stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def inject(pages: list[str]) -> None:
    icons = "\n".join(
        f'[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child({i}) [data-testid="stRadioOption"]::before'
        f'{{-webkit-mask-image:url("{_icon(PAGE_ICONS[p])}");mask-image:url("{_icon(PAGE_ICONS[p])}")}}'
        for i, p in enumerate(pages, start=1))
    st.markdown(f"<style>{(UI / 'style.css').read_text(encoding='utf-8')}\n{icons}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- page parts
def head(title: str, lead: str = "") -> None:
    st.markdown(f'<h1 class="title">{title}</h1>' + (f'<p class="lead">{lead}</p>' if lead else ""), unsafe_allow_html=True)


def between(title: str, note: str, where=st) -> None:
    """A heading on the left and a quiet note on the right."""
    where.markdown(f'<div class="between"><h3>{title}</h3><small>{note}</small></div>', unsafe_allow_html=True)


def rule(where=st) -> None:
    where.markdown('<hr class="rule">', unsafe_allow_html=True)


def headline(value: str, title: str, note: str, where=st) -> None:
    """The one big number on a page, with its meaning beside it."""
    where.markdown(f'<div class="headline"><strong>{value}</strong><div><b>{title}</b><small>{note}</small></div></div>', unsafe_allow_html=True)


def panel(key: str, where=st):
    return where.container(key=f"panel-{key}")


def text(body: str, where=st, kind: str = "note") -> None:
    """A paragraph of HTML. `kind` is note (small, grey) or answer (the sentence a reader came for)."""
    where.markdown(f'<p class="{kind}">{body}</p>', unsafe_allow_html=True)


def facts(rows: list[tuple], where=st, across: bool = False) -> None:
    """Label and value pairs: [(label, value, optional note)]. `across` lays them out side by side."""
    cells = "".join(f'<div><dt>{r[0]}</dt><dd>{r[1]}{f"<small>{r[2]}</small>" if len(r) > 2 and r[2] else ""}</dd></div>' for r in rows)
    where.markdown(f'<dl class="facts{" across" if across else ""}">{cells}</dl>', unsafe_allow_html=True)


def figures(cells: list[tuple], where=st, big: bool = False) -> None:
    """Numbers side by side, each under its label: [(label, value, note)]."""
    body = "".join(f'<div><dt>{label}</dt><dd>{value}<small>{note}</small></dd></div>' for label, value, note in cells)
    where.markdown(f'<dl class="figures{" big" if big else ""}">{body}</dl>', unsafe_allow_html=True)


def choice(title: str, body: str, note: str, where=st) -> None:
    """One of two ways to use the result."""
    where.markdown(f'<div class="choice"><h3>{title}</h3><p>{body}</p><small>{note}</small></div>', unsafe_allow_html=True)


def legend(caption: str, marks: list[tuple], where=st) -> None:
    """What the chart below measures, and what each mark is: [(name, colour, shape)], shape being line, dash, dots or band."""
    names = "".join(f'<span><i class="{shape}" style="--c:{colour}"></i>{name}</span>' for name, colour, shape in marks)
    where.markdown(f'<div class="key"><small>{caption}</small><div>{names}</div></div>', unsafe_allow_html=True)


def slider(label: str, low, high, key: str, show, where=st, **options):
    """A slider that prints its value beside the label. `show` turns the value into words."""
    value = st.session_state.get(key, options.get("value", low))
    got = where.slider(f"{label} :blue[{show(value)}]".replace("$", "\\$"), low, high, key=key, **options)
    if got != value:  # opened from a link that carries another value
        st.rerun()
    return got


def table(headers: list[str], rows: list[list], where=st, left: int = 1) -> None:
    """A plain table. The first `left` columns are words, the rest are numbers and line up on the right.
    On a phone, a table with three or four number columns puts each row's name on a line of its own."""
    numbers = len(headers) - left
    shape = ""
    if left == 1 and 3 <= numbers <= 4:
        wide = rows and " to " in str(rows[0][-1])  # a range needs more room than a number
        shape = f' stack" style="--cols:repeat({numbers - 1},minmax(0,1fr)) minmax(0,{1.8 if wide else 1}fr)'
    side = lambda i: "" if i < left else ' class="num"'
    top = "".join(f"<th{side(i)}>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td{side(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    where.markdown(f'<div class="scroll"><table class="plain{shape}"><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>',
                   unsafe_allow_html=True)


def items(lines: list[str], where=st) -> None:
    where.markdown('<ul class="items">' + "".join(f"<li>{x}</li>" for x in lines) + "</ul>", unsafe_allow_html=True)


def verdict(good: bool, words: str) -> str:
    """A tick or a cross with words, so the result never depends on colour alone."""
    return f'<span class="verdict {"good" if good else "bad"}"><svg viewBox="0 0 24 24"><path d="{TICK if good else CROSS}"/></svg>{words}</span>'


def decision(where, who: str, approved: bool, risk: float) -> None:
    where.markdown(f'<div class="decision"><span class="who">{html.escape(who)}</span>'
                   f'{verdict(approved, "Approve" if approved else "Decline")}'
                   f'<span class="risk">Predicted default risk <b>{risk:.0%}</b></span></div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="foot">Independent student project. Not affiliated with Propel Holdings. '
                'Every applicant is invented.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- charts
def style(fig: go.Figure, height: int, x: str = "", **axes) -> go.Figure:
    """The quiet look every chart shares. `legend` above the chart says what the marks and the vertical axis mean."""
    fig.update_layout(height=height, margin=dict(l=4, r=12, t=8, b=4), font=dict(family=FONT, color=MUTED, size=13),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=False, bargap=0.25,
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=RULE, font=dict(family=FONT, color=INK, size=13)))
    fig.update_xaxes(title=dict(text=x, font=dict(size=13)), showgrid=False, zeroline=False, linecolor=RULE, fixedrange=True, automargin=True)
    fig.update_yaxes(gridcolor=RULE, zeroline=False, fixedrange=True, automargin=True)
    fig.update_layout(**axes)
    return fig


def chart(fig: go.Figure, key: str, where=st) -> None:
    where.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})
