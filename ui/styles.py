"""FraudDex look and feel: one place for the theme and the small building blocks the pages use.

    styles.apply()                       once, in app.py
    styles.page_header(title, sub, ...)  title block at the top of a page
    styles.section("Train", "caption")   hairline section heading
    styles.choice("Model", options)      row of connected buttons instead of radio circles
    styles.kpi_row([(label, value, tip)])strip of metric cards
    styles.pill("Active", "ok")          status tag (returns HTML)
    styles.tile("rules", title, text)    card with a line icon
    styles.hero(title, sub, chips)       banner (login and Overview only)

Light and dark are handled by CSS alone, never by Python, so the Theme button in the app menu works at once.
  * .streamlit/config.toml  - the colours Streamlit paints itself (background, text, widgets, charts).  Restart after editing.
  * ACCENT / RAIL below     - the few extra colours used by the parts drawn here.  Takes effect on save.
Everything else here is mixed from the current text colour, so it follows whichever theme is on.
"""
import html
import re

import streamlit as st

# the brass accent: first value is for light, second for dark
RAIL_LIGHT = ("#111822", "#1B2535", "#263246")
RAIL_TEXT, RAIL_MUTED, RAIL_ACCENT = "#DFE5EE", "#95A1B2", "#C9A227"

_VARS = """
/* No light/dark switch anywhere: every colour below is mixed against currentColor, which Streamlit
   already flips with the theme.  A brass mixed with dark text reads on paper; the same brass mixed
   with light text reads on graphite.  So the Theme button just works, whatever Streamlit marks it with. */
:root {
  --fx-accent: color-mix(in srgb, #C08A2A 70%%, currentColor);
  --fx-accent-soft: color-mix(in srgb, #C08A2A 15%%, transparent);
  --fx-ok:   color-mix(in srgb, #54A880 66%%, currentColor);
  --fx-bad:  color-mix(in srgb, #CF564E 66%%, currentColor);
  --fx-warn: color-mix(in srgb, #C9A227 60%%, currentColor);
  --fx-info: color-mix(in srgb, #5C93CC 66%%, currentColor);
  --fx-line: color-mix(in srgb, currentColor 17%%, transparent);
  --fx-muted: color-mix(in srgb, currentColor 66%%, transparent);
  --fx-card: transparent;          /* panels are drawn with a hairline and a shadow, never a fill */
  --fx-shadow: 0 1px 2px rgba(0,0,0,.08);
  --fx-shadow-lg: 0 8px 24px rgba(0,0,0,.14);
  /* the left rail is graphite in both modes, the way analyst consoles usually are */
  --fx-rail: %(rl0)s; --fx-rail-raised: %(rl1)s; --fx-rail-line: %(rl2)s;
  --fx-rail-text: %(rt)s; --fx-rail-muted: %(rm)s; --fx-rail-accent: %(ra)s;
  --fx-sans: 'IBM Plex Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
  --fx-mono: 'IBM Plex Mono', 'Cascadia Mono', Consolas, monospace;
  --fx-step: 1.5rem;
}
""" % {"rl0": RAIL_LIGHT[0], "rl1": RAIL_LIGHT[1], "rl2": RAIL_LIGHT[2],
       "rt": RAIL_TEXT, "rm": RAIL_MUTED, "ra": RAIL_ACCENT}


def _css():
    return "<style>" + _VARS + _RULES + "</style>"


_RULES = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

/* ============================== TYPE ============================== */
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button {font-family: var(--fx-sans) !important; -webkit-font-smoothing: antialiased;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {letter-spacing: -0.014em;}
.stApp p, .stApp li {line-height: 1.62;}
[data-testid="stMetricValue"], .stApp code, .fx-num {font-family: var(--fx-mono) !important; font-variant-numeric: tabular-nums;}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {font-variant-numeric: tabular-nums;}
[data-testid="stMetricValue"] {letter-spacing: -0.02em; line-height: 1.1;}
[data-testid="stMetricLabel"] p {text-transform: uppercase; letter-spacing: .085em; font-size: .67rem !important;
  font-weight: 600; color: var(--fx-muted);}
[data-testid="stMetricDelta"] {font-size: .76rem;}
[data-testid="stCaptionContainer"] p {font-size: .81rem; color: var(--fx-muted); line-height: 1.5;}
.stApp a {text-underline-offset: 2px;}

/* ============================== FRAME ============================== */
/* the page background and text colour are left to config.toml, so the Theme button keeps working */
.block-container {max-width: 1340px; padding-bottom: 3.5rem; animation: fxIn .2s ease-out both;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], footer {display: none !important;}
hr {border-color: var(--fx-line) !important; margin: 1.1rem 0 !important;}
::-webkit-scrollbar {width: 10px; height: 10px;}
::-webkit-scrollbar-track {background: transparent;}
::-webkit-scrollbar-thumb {background: var(--fx-line); border-radius: 6px;}
::-webkit-scrollbar-thumb:hover {background: var(--fx-muted);}

/* ============================== PAGE HEADER ============================== */
.fx-head {display: flex; align-items: flex-end; justify-content: space-between; gap: 2rem; flex-wrap: wrap;
  padding-bottom: .85rem; margin: 0 0 1.4rem 0; border-bottom: 1px solid var(--fx-line);}
.fx-head-eyebrow {display: flex; align-items: center; gap: .45rem; text-transform: uppercase; letter-spacing: .15em;
  font-size: .64rem; font-weight: 600; color: var(--fx-accent); margin-bottom: .4rem;}
.fx-head-eyebrow::before {content: ""; width: 14px; height: 2px; background: var(--fx-accent); border-radius: 2px;}
.fx-head-title {font-size: 1.72rem; font-weight: 600; line-height: 1.15; letter-spacing: -0.022em;}
.fx-head-sub {margin-top: .42rem; font-size: .9rem; color: var(--fx-muted); line-height: 1.55; max-width: 62rem;}
.fx-head-meta {display: flex; gap: 1.7rem; padding-bottom: .25rem; flex-wrap: wrap;}
.fx-meta-k {text-transform: uppercase; letter-spacing: .09em; font-size: .6rem; font-weight: 600; color: var(--fx-muted);}
.fx-meta-v {font-family: var(--fx-mono); font-size: .86rem; font-weight: 500; margin-top: .18rem;}

/* ============================== SECTION HEADING ============================== */
.fx-sec {display: flex; align-items: center; gap: .85rem; margin: var(--fx-step) 0 .3rem 0;}
.fx-sec-t {display: flex; align-items: center; text-transform: uppercase; letter-spacing: .11em; font-size: .71rem;
  font-weight: 600; white-space: nowrap;}
.fx-sec-t::before {content: ""; width: 3px; height: .8rem; background: var(--fx-accent); margin-right: .6rem; border-radius: 2px;}
.fx-sec-line {flex: 1; height: 1px; background: var(--fx-line);}
.fx-sec-cap {font-size: .83rem; color: var(--fx-muted); margin: .35rem 0 .75rem 0; line-height: 1.5;}

/* ============================== SURFACES ============================== */
[data-testid="stMetric"] {background: var(--fx-card); border: 1px solid var(--fx-line); border-left: 2px solid var(--fx-accent);
  border-radius: 6px; padding: 12px 16px 13px; box-shadow: var(--fx-shadow);
  transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;}
[data-testid="stMetric"]:hover {border-color: var(--fx-accent); box-shadow: var(--fx-shadow-lg); transform: translateY(-1px);}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 8px;}
[data-testid="stForm"] {border-radius: 8px; padding: 1.2rem 1.4rem;}
[data-testid="stExpander"] details {border-radius: 6px;}
[data-testid="stExpander"] summary {font-weight: 500; font-size: .88rem;}
[data-testid="stAlert"] {border-radius: 6px; border-left-width: 3px; font-size: .88rem;}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {border-radius: 6px; overflow: hidden;}
[data-testid="stImage"] img {border-radius: 6px; border: 1px solid var(--fx-line);}
.stApp code {font-size: .84em; border-radius: 4px;}

/* ============================== INPUTS ============================== */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-testid="stNumberInputContainer"] {
  border-radius: 5px !important; transition: border-color .14s ease, box-shadow .14s ease;}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--fx-accent) !important; box-shadow: 0 0 0 2px var(--fx-accent-soft) !important;}
[data-testid="stWidgetLabel"] p {font-size: .78rem; font-weight: 500; color: var(--fx-muted);
  text-transform: uppercase; letter-spacing: .06em;}
[data-testid="stFileUploaderDropzone"] {border-radius: 6px; border-style: dashed;}

/* ============================== SEGMENTED CHOICES (no radio circles anywhere) ============================== */
[data-testid="stButtonGroup"] {gap: 0 !important;}
[data-testid="stButtonGroup"] button {font-size: .85rem !important; font-weight: 500 !important; min-height: 2.3rem;
  border: 1px solid var(--fx-line) !important; border-radius: 0 !important;
  margin: 0 -1px 0 0 !important; transition: background .14s ease, color .14s ease, border-color .14s ease;}
[data-testid="stButtonGroup"] button:first-child {border-radius: 5px 0 0 5px !important;}
[data-testid="stButtonGroup"] button:last-child {border-radius: 0 5px 5px 0 !important;}
[data-testid="stButtonGroup"] button:hover {background: var(--fx-accent-soft) !important; border-color: var(--fx-accent) !important;}
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"], [data-testid="stButtonGroup"] button[kind="pillsActive"] {
  background: var(--fx-accent-soft) !important; border-color: var(--fx-accent) !important;
  box-shadow: inset 0 -2px 0 var(--fx-accent); position: relative; z-index: 1;}
[data-testid="stButtonGroup"] button[aria-checked="true"] p, [data-testid="stButtonGroup"] button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p {color: var(--fx-accent) !important; font-weight: 600 !important;}
/* if any plain radio is left, it reads as chips rather than bare circles */
[data-testid="stRadio"] [role="radiogroup"] {gap: .45rem !important;}
[data-testid="stRadio"] [role="radiogroup"] > label {border: 1px solid var(--fx-line); border-radius: 5px;
  padding: .32rem .75rem !important; margin: 0 !important;}
[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {border-color: var(--fx-accent); background: var(--fx-accent-soft);}

/* ============================== BUTTONS AND TABS ============================== */
[data-testid^="stBaseButton"] {font-weight: 500; font-size: .86rem; min-height: 2.4rem;
  transition: border-color .14s ease, background .14s ease, opacity .14s ease, transform .1s ease;}
[data-testid^="stBaseButton"]:hover:not(:disabled) {border-color: var(--fx-accent) !important;}
[data-testid^="stBaseButton"]:active:not(:disabled) {transform: translateY(1px);}
[data-testid^="stBaseButton"]:disabled {opacity: .42;}
button[data-baseweb="tab"] {font-size: .86rem; font-weight: 500;}
[data-baseweb="tab-highlight"] {background-color: var(--fx-accent) !important; height: 2px !important;}
[data-testid="stProgress"] > div > div > div > div {background-image: linear-gradient(90deg,
  var(--fx-accent) 0%, color-mix(in srgb, var(--fx-accent) 35%, transparent) 50%, var(--fx-accent) 100%) !important;
  background-size: 200% 100%; animation: fxShimmer 1.8s linear infinite;}

/* ============================== LEFT RAIL (graphite in both modes) ============================== */
section[data-testid="stSidebar"] {background: var(--fx-rail) !important; border-right: 1px solid var(--fx-rail-line) !important;}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {background: transparent !important;}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] a, section[data-testid="stSidebar"] li, section[data-testid="stSidebar"] .fx-user-name {
  color: var(--fx-rail-text) !important;}
section[data-testid="stSidebar"] .fx-user-sub {color: var(--fx-rail-muted) !important;}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {fill: var(--fx-rail-muted);}
[data-testid="stSidebarHeader"] {padding-bottom: .35rem;}
[data-testid="stSidebarNav"] ul {gap: 1px;}
[data-testid="stSidebarNavLink"] {border-radius: 5px; border-left: 2px solid transparent; font-size: .88rem;
  padding-top: .36rem; padding-bottom: .36rem; transition: background .14s ease, border-color .14s ease, padding-left .14s ease;}
[data-testid="stSidebarNavLink"]:hover {background: rgba(255,255,255,.055) !important; padding-left: 1.05rem;}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: var(--fx-rail-raised) !important;
  border-left-color: var(--fx-rail-accent); font-weight: 600;}
[data-testid="stSidebarNavLink"][aria-current="page"] span {color: #FFFFFF !important;}
[data-testid="stSidebarNavLink"] span[data-testid="stIconMaterial"] {font-size: 1.05rem; color: var(--fx-rail-muted) !important;}
[data-testid="stSidebarNavLink"][aria-current="page"] span[data-testid="stIconMaterial"] {color: var(--fx-rail-accent) !important;}
[data-testid="stNavSectionHeader"] {text-transform: uppercase; letter-spacing: .14em; font-size: .61rem !important;
  font-weight: 600 !important; color: var(--fx-rail-muted) !important; margin-top: 1.15rem;}
section[data-testid="stSidebar"] hr {margin: .9rem 0 !important; border-color: var(--fx-rail-line) !important;}
section[data-testid="stSidebar"] [data-testid^="stBaseButton"] {background: transparent !important;
  border: 1px solid var(--fx-rail-line) !important; width: 100%;}
section[data-testid="stSidebar"] [data-testid^="stBaseButton"]:hover {border-color: var(--fx-rail-accent) !important;
  background: rgba(255,255,255,.04) !important;}

/* ============================== BANNER (login, Overview) ============================== */
.fx-hero {position: relative; overflow: hidden; border-radius: 10px; padding: 26px 30px; margin: 0 0 1.5rem 0;
  background: linear-gradient(135deg, #0F1620 0%, #1B2838 55%, #141D28 100%); color: #EEF2F7;
  border: 1px solid var(--fx-rail-line); border-left: 3px solid var(--fx-rail-accent);}
.fx-hero::after {content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .55;
  background-image: linear-gradient(rgba(255,255,255,.04) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.04) 1px, transparent 1px);
  background-size: 26px 26px; mask-image: radial-gradient(circle at 86% 6%, #000, transparent 60%);}
.fx-hero-title {font-size: 1.7rem; font-weight: 600; letter-spacing: -0.022em; line-height: 1.15; color: #FFFFFF; position: relative;}
.fx-hero-sub {margin-top: .55rem; font-size: .93rem; line-height: 1.6; color: rgba(238,242,247,.8); max-width: 56rem; position: relative;}
.fx-chip {display: inline-block; padding: 2px 10px; border-radius: 3px; font-size: .71rem; font-weight: 500; margin: 14px 7px 0 0;
  letter-spacing: .045em; background: rgba(201,162,39,.13); color: #DBBB6B; border: 1px solid rgba(201,162,39,.38); position: relative;}

/* ============================== ICON TILES ============================== */
.fx-tile {height: 100%; background: var(--fx-card); border: 1px solid var(--fx-line); border-radius: 8px;
    padding: 16px 18px; box-shadow: var(--fx-shadow); transition: border-color .16s ease, box-shadow .16s ease, transform .16s ease;}
.fx-tile:hover {border-color: var(--fx-accent); box-shadow: var(--fx-shadow-lg); transform: translateY(-2px);}
.fx-tile:hover .fx-ico {background: var(--fx-accent); border-color: var(--fx-accent);}
.fx-tile:hover .fx-ico svg {stroke: #FFFFFF;}
.fx-ico {width: 34px; height: 34px; border-radius: 6px; display: flex; align-items: center; justify-content: center;
  margin-bottom: 11px; background: var(--fx-accent-soft); border: 1px solid var(--fx-line); transition: background .16s ease, border-color .16s ease;}
.fx-ico svg {width: 18px; height: 18px; stroke: var(--fx-accent); fill: none; stroke-width: 1.7;
  stroke-linecap: round; stroke-linejoin: round; transition: stroke .16s ease;}
.fx-tile-title {font-weight: 600; font-size: .94rem; margin-bottom: .3rem;}
.fx-tile-text {font-size: .85rem; line-height: 1.55; color: var(--fx-muted);}

/* ============================== STATUS PILLS ============================== */
.fx-badge {display: inline-flex; align-items: center; gap: .4rem; padding: 2px 9px; border-radius: 3px;
  font-size: .71rem; font-weight: 500; letter-spacing: .03em; border: 1px solid currentColor; white-space: nowrap;}
.fx-badge::before {content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; flex: none;}
.fx-ok {color: var(--fx-ok); background: color-mix(in srgb, var(--fx-ok) 12%, transparent);}
.fx-bad {color: var(--fx-bad); background: color-mix(in srgb, var(--fx-bad) 12%, transparent);}
.fx-warn, .fx-admin {color: var(--fx-accent); background: var(--fx-accent-soft);}
.fx-info, .fx-analyst {color: var(--fx-info); background: color-mix(in srgb, var(--fx-info) 12%, transparent);}
.fx-idle {color: var(--fx-muted); background: var(--fx-card);}
.fx-live::before {animation: fxPulse 1.4s ease-in-out infinite;}
section[data-testid="stSidebar"] .fx-badge.fx-admin {color: var(--fx-rail-accent) !important; background: rgba(201,162,39,.14);}
section[data-testid="stSidebar"] .fx-badge.fx-analyst {color: #7FB3D5 !important; background: rgba(127,179,213,.14);}

/* ============================== RAIL USER CARD ============================== */
.fx-user {display: flex; align-items: center; gap: 11px; padding: 2px 0 9px 0;}
.fx-avatar {width: 34px; height: 34px; border-radius: 6px; display: flex; align-items: center; justify-content: center; flex: none;
  background: rgba(201,162,39,.14); border: 1px solid rgba(201,162,39,.4); color: var(--fx-rail-accent) !important;
  font-family: var(--fx-mono); font-weight: 600; font-size: .82rem;}
.fx-user-name {font-weight: 600; font-size: .9rem; line-height: 1.2;}
.fx-user-sub {font-family: var(--fx-mono); font-size: .72rem;}

/* ============================== MOTION (off when the system asks for less) ============================== */
@keyframes fxIn {from {opacity: 0; transform: translateY(6px);} to {opacity: 1; transform: none;}}
@keyframes fxShimmer {from {background-position: 0 0;} to {background-position: 200% 0;}}
@keyframes fxPulse {0%, 100% {opacity: 1;} 50% {opacity: .22;}}
@media (prefers-reduced-motion: reduce) {*, *::before, *::after {animation: none !important; transition: none !important;}}
"""


ICONS = {  # 24x24 outline paths used by tile()
    "rules": '<path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/>',
    "models": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "analyst": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="m16 11 2 2 4-4"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m7 15 4-5 3 3 5-7"/>',
    "users": '<path d="M17 21v-2a4 4 0 0 0-3-3.87"/><path d="M3 21v-2a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "alert": '<path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
}


def apply():
    st.markdown(_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------- page furniture
def page_header(title, subtitle=None, eyebrow=None, meta=None):
    """Title block.  meta is a list of (label, value) shown on the right, e.g. model name and date."""
    eb = f'<div class="fx-head-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    sub = f'<div class="fx-head-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    items = "".join(f'<div><div class="fx-meta-k">{html.escape(str(k))}</div>'
                    f'<div class="fx-meta-v">{html.escape(str(v))}</div></div>' for k, v in (meta or []))
    right = f'<div class="fx-head-meta">{items}</div>' if items else ""
    st.markdown(f'<div class="fx-head"><div>{eb}<div class="fx-head-title">{html.escape(title)}</div>{sub}</div>{right}</div>',
                unsafe_allow_html=True)


def section(title, caption=None):
    """Hairline section heading that breaks a long page into steps."""
    st.markdown(f'<div class="fx-sec"><div class="fx-sec-t">{html.escape(title)}</div><div class="fx-sec-line"></div></div>',
                unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="fx-sec-cap">{html.escape(caption)}</div>', unsafe_allow_html=True)


def choice(label, options, format_func=str, key=None, help=None, default=None, label_visibility="visible"):
    """A row of connected buttons in place of radio circles.  One option is always selected."""
    opts = list(options)
    key = key or "fxseg_" + re.sub(r"\W+", "_", label.lower())
    shadow = "_fx_" + key
    if st.session_state.get(key, "unset") is None:      # the viewer clicked the active button and cleared it
        del st.session_state[key]                       # safe here: the widget is not built yet this run
    current = st.session_state.get(shadow)
    if current not in opts:
        current = default if default in opts else opts[0]
    picked = st.segmented_control(label, opts, format_func=format_func, key=key, help=help,
                                  default=current, label_visibility=label_visibility)
    if picked is None:
        picked = current
    st.session_state[shadow] = picked
    return picked


def kpi_row(items):
    """items: list of (label, value) or (label, value, help).  One metric card per item."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value, tip = (list(item) + [None])[:3]
        col.metric(label, value, help=tip)


def pill(text, kind="idle"):
    """kind: ok, bad, warn, info, idle, admin, analyst, and 'live' for a pulsing dot."""
    cls = " ".join("fx-" + k for k in kind.split())
    return f'<span class="fx-badge {cls}">{html.escape(text)}</span>'


badge = pill            # older name kept so existing pages keep working


def role_badge(role, label):
    return pill(label, role)


def tile(icon, title, text):
    st.markdown(f'<div class="fx-tile"><div class="fx-ico"><svg viewBox="0 0 24 24">{ICONS.get(icon, ICONS["shield"])}</svg></div>'
                f'<div class="fx-tile-title">{html.escape(title)}</div><div class="fx-tile-text">{html.escape(text)}</div></div>',
                unsafe_allow_html=True)


def hero(title, subtitle, chips=()):
    chips_html = "".join(f'<span class="fx-chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(f'<div class="fx-hero"><div class="fx-hero-title">{html.escape(title)}</div>'
                f'<div class="fx-hero-sub">{html.escape(subtitle)}</div>{chips_html}</div>', unsafe_allow_html=True)


def user_card(name, username, role, role_label):
    initials = "".join(p[0] for p in name.split()[:2]).upper() or username[:1].upper()
    return (f'<div class="fx-user"><div class="fx-avatar">{html.escape(initials)}</div><div>'
            f'<div class="fx-user-name">{html.escape(name)}</div>'
            f'<div class="fx-user-sub">@{html.escape(username)}</div></div></div>' + role_badge(role, role_label))


def disclaimer():
    st.divider()
    st.caption("FraudDex is decision support: an analyst still reviews every flagged case. "
               "Do not enter real patient data unless you have permission and safeguards in place.")