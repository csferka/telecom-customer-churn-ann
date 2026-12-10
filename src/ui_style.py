"""Minimal visual components shared (by copy) across the three course apps.

Each project keeps its own copy of this file so the apps stay independent,
while looking consistent: neutral background, white cards, subtle borders,
one accent colour, and clear status colours.
"""
from __future__ import annotations

import html

import streamlit as st

ACCENT = "#2563eb"
TONES = {
    "neutral": ("#374151", "#f3f4f6"),
    "accent": ("#1d4ed8", "#eff6ff"),
    "success": ("#15803d", "#f0fdf4"),
    "warning": ("#b45309", "#fffbeb"),
    "danger": ("#b91c1c", "#fef2f2"),
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1080px; }
#MainMenu, footer { visibility: hidden; }
h1, h2, h3 { letter-spacing: -0.01em; }
.app-header h1 { font-size: 1.9rem; font-weight: 700; margin: 0 0 .25rem 0; color: #111827; }
.app-header p  { color: #6b7280; margin: 0 0 1.4rem 0; font-size: 1rem; }
.section-label { font-size: .78rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
                 color: #6b7280; margin: .2rem 0 .6rem 0; }
.card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 1.1rem 1.25rem;
        margin-bottom: .9rem; }
.card .card-title { font-size: .8rem; color: #6b7280; margin-bottom: .3rem; font-weight: 500; }
.card .card-value { font-size: 1.6rem; font-weight: 700; line-height: 1.2; }
.card .card-sub   { font-size: .9rem; color: #4b5563; margin-top: .35rem; }
.badge { display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.bar-row { margin: .55rem 0; }
.bar-head { display: flex; justify-content: space-between; font-size: .88rem; color: #374151; margin-bottom: .25rem; }
.bar-track { background: #f3f4f6; border-radius: 999px; height: 10px; overflow: hidden; }
.bar-fill { height: 10px; border-radius: 999px; }
.note { font-size: .85rem; color: #6b7280; }
div[data-testid="stButton"] > button[kind="primary"] { border-radius: 10px; font-weight: 600; padding: .55rem 1.2rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, description: str) -> None:
    st.markdown(
        f'<div class="app-header"><h1>{html.escape(title)}</h1><p>{html.escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "neutral") -> str:
    fg, bg = TONES.get(tone, TONES["neutral"])
    return f'<span class="badge" style="color:{fg};background:{bg};">{html.escape(text)}</span>'


def result_card(title: str, value: str, subtitle: str = "", tone: str = "neutral", extra_html: str = "") -> None:
    fg, _ = TONES.get(tone, TONES["neutral"])
    sub = f'<div class="card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="card"><div class="card-title">{html.escape(title)}</div>'
        f'<div class="card-value" style="color:{fg};">{html.escape(value)}</div>{sub}{extra_html}</div>',
        unsafe_allow_html=True,
    )


def prob_bar_html(label: str, value: float, color: str = ACCENT) -> str:
    value = max(0.0, min(1.0, float(value)))
    return (
        f'<div class="bar-row"><div class="bar-head"><span>{html.escape(label)}</span>'
        f"<span><b>{value * 100:.1f}%</b></span></div>"
        f'<div class="bar-track"><div class="bar-fill" style="width:{value * 100:.2f}%;background:{color};"></div></div></div>'
    )


def prob_bars(items: list[tuple[str, float, str]]) -> None:
    """items: (label, probability, colour)"""
    st.markdown('<div class="card">' + "".join(prob_bar_html(*it) for it in items) + "</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)
