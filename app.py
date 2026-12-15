import html
import json
import re
from pathlib import Path

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.baseline import classify_vader_sentiment, extract_noun_aspects
from src.database import clear_history, init_db, load_history_df, save_analysis
from src.mapper import CATEGORIES, map_term_to_category

ROOT_DIR = Path(__file__).resolve().parent
LOGO_PATH = ROOT_DIR / "assets/logo.svg"
REPORT_PATH = ROOT_DIR / "data/processed/evaluation_report.json"
SAMPLE_CSV_PATH = ROOT_DIR / "data/sample_reviews.csv"

st.set_page_config(
    page_title="Dinealyze — Every Dining Experience, Analyzed",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palette: #191615 (espresso), #3D3634 (mahogany), #4D0E12 (bordeaux), #F5EFC6 (cream), #A5BCD6 (powder blue)
COLORS = {
    "bg": "#191615",
    "surface": "#231F1E",
    "subtle": "#2C2725",
    "border": "#3D3634",
    "bordeaux": "#4D0E12",
    "bordeaux_bar": "#8C2229",
    "cream": "#F5EFC6",
    "blue": "#A5BCD6",
    "ink": "#F5EFC6",
    "muted": "#B8AFA9",
}

SENTIMENT_COLORS = {
    "Positive": COLORS["blue"],
    "Neutral": COLORS["cream"],
    "Negative": COLORS["bordeaux_bar"],
}

SAMPLE_REVIEWS = [
    ("Mixed service & dish", "The pasta was delicious, but the waiter was rude and the table was dirty."),
    ("Implicit complaints", "Too expensive and way too slow, though the atmosphere was cozy."),
    ("Local dishes & portions", "I ordered bakmi and klepon, both were amazing and the portions were huge!"),
    ("Slang & cleanliness", "The w8er was friendly, ambynce was cozy, and the restroom was spotless."),
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F5EFC6;
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: #191615;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 100%;
    padding-top: 3.4rem;
    padding-left: 3rem;
    padding-right: 3rem;
    padding-bottom: 4rem;
}

/* Header */
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1px solid #3D3634;
    padding-bottom: 1.1rem;
    margin-bottom: 0;
    gap: 1rem;
    flex-wrap: wrap;
}
.top-left {
    display: flex;
    flex-direction: column;
    gap: 0.22rem;
}
.brand-row {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.brand-logo {
    width: 52px;
    height: 52px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    margin-top: 2px;
}
.brand-name {
    font-size: 2.45rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.035em;
    color: #F5EFC6;
    line-height: 1.05 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.i-svg {
    display: inline-block;
    vertical-align: baseline;
    margin: 0 0.5px;
}
.brand-sub {
    font-size: 1.12rem;
    font-style: italic;
    color: #B8AFA9;
    padding-left: 0.1rem;
}
.nav-count-anchor {
    position: relative;
    height: 0;
    overflow: visible;
    z-index: 5;
}
.top-count {
    position: absolute;
    right: 0;
    top: 0.4rem;
    font-size: 0.92rem;
    font-weight: 500;
    color: #F5EFC6;
    background: #231F1E;
    border: 1px solid #3D3634;
    padding: 0.36rem 0.95rem;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Clean Underline Tabs (Streamlit 1.68 React Aria tabs) */
[data-testid="stTabs"] {
    margin-top: -1rem !important;
}
[role="tablist"] {
    gap: 3rem !important;
    border-bottom: 1px solid #3D3634 !important;
    margin-bottom: 1.15rem !important;
}
[data-testid="stTab"] {
    padding: 1.2rem 0 !important;
    height: auto !important;
    color: #B8AFA9 !important;
    background: transparent !important;
}
[data-testid="stTab"] p {
    font-size: 1.25rem !important;
    font-weight: 500 !important;
    line-height: 1.3 !important;
    color: #B8AFA9 !important;
    transition: color 0.15s ease;
}
[data-testid="stTab"]:hover p {
    color: #F5EFC6 !important;
}
[data-testid="stTab"][aria-selected="true"] p,
[data-testid="stTab"][aria-selected="true"]:hover p {
    color: #A5BCD6 !important;
    font-weight: 600 !important;
}

/* Section Titles */
.sec-title {
    font-size: 1.22rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #F5EFC6;
    margin: 0 0 0.4rem 0;
}
.sec-desc {
    font-size: 1rem;
    color: #B8AFA9;
    margin-bottom: 1.05rem;
}

/* Annotated Review Surface */
.review-box {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    padding: 1.45rem 1.6rem;
    margin: 1rem 0;
}
.review-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.9rem;
    font-size: 0.94rem;
    color: #B8AFA9;
}
.review-text {
    font-size: 1.28rem;
    line-height: 1.85;
    color: #F5EFC6;
}
.hl {
    padding: 0.1rem 0.34rem;
    border-radius: 4px;
    font-weight: 500;
}
.hl-positive { background: rgba(165, 188, 214, 0.18); border-bottom: 2px solid #A5BCD6; color: #F5EFC6; }
.hl-neutral  { background: rgba(245, 239, 198, 0.14); border-bottom: 2px solid #F5EFC6; color: #F5EFC6; }
.hl-negative { background: #4D0E12; border-bottom: 2px solid #C95B62; color: #F5EFC6; }
.hl-cat {
    font-size: 0.8rem;
    font-weight: 500;
    color: #B8AFA9;
    margin-left: 0.32rem;
}
.implicit-row {
    margin-top: 0.95rem;
    padding-top: 0.8rem;
    border-top: 1px solid #3D3634;
    font-size: 0.96rem;
    color: #B8AFA9;
}

/* Status Dot + Label */
.status-label {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.96rem;
    font-weight: 500;
    color: #F5EFC6;
}
.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.dot-positive { background: #A5BCD6; }
.dot-neutral  { background: #F5EFC6; }
.dot-negative { background: #C95B62; }
.dot-mixed    { background: #E0B462; }

/* Minimal Table */
.ledger {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    overflow: hidden;
    margin-bottom: 1.25rem;
}
.ledger-row {
    display: grid;
    grid-template-columns: 1.5fr 1fr 0.95fr 1.1fr;
    align-items: center;
    padding: 0.82rem 1.2rem;
    border-bottom: 1px solid #312B2A;
    font-size: 1rem;
    gap: 0.75rem;
    color: #F5EFC6;
}
.ledger-row:last-child { border-bottom: none; }
.ledger-head {
    background: #2C2725;
    font-size: 0.88rem;
    font-weight: 500;
    color: #B8AFA9;
}
.conf-cell {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    color: #B8AFA9;
    font-size: 0.92rem;
    font-variant-numeric: tabular-nums;
}
.conf-bar-bg {
    flex: 1;
    height: 5px;
    background: #3D3634;
    border-radius: 3px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    background: #A5BCD6;
}

/* Grouped Batch Results Table (merged Review & Overall cells) */
.batch-table-wrap {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    overflow-x: auto;
    margin-bottom: 1.15rem;
}
.batch-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0 !important;
    font-size: 0.96rem;
    color: #F5EFC6;
}
.batch-table th {
    background: #2C2725;
    color: #B8AFA9;
    font-size: 0.86rem;
    font-weight: 500;
    text-align: left;
    padding: 0.78rem 1rem;
    border: none !important;
    border-bottom: 1px solid #3D3634 !important;
    white-space: nowrap;
}
.batch-table td {
    padding: 0.75rem 1rem;
    border: none !important;
    border-bottom: 1px solid #2F2928 !important;
    vertical-align: middle;
}
.batch-table tr.group-end td {
    border-bottom: 1px solid #443C39 !important;
}
.batch-table td.merged-cell {
    vertical-align: top;
    border-bottom: 1px solid #443C39 !important;
    border-right: 1px solid #312B2A !important;
    line-height: 1.5;
}
.batch-table tr.last-group-end td,
.batch-table td.last-merged {
    border-bottom: none !important;
}

/* Clean Hairline KPI Row */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    margin: 0.4rem 0 1.3rem 0;
    overflow: visible;
}
.kpi-cell {
    padding: 1.1rem 1.3rem;
    border-right: 1px solid #3D3634;
}
.kpi-cell:last-child { border-right: none; }
.kpi-lbl {
    display: flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.9rem;
    color: #B8AFA9;
    margin-bottom: 0.35rem;
}

/* Subtle inline ? tooltip */
.info-tip {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    border: 1px solid #5C5350;
    color: #B8AFA9;
    font-size: 0.68rem;
    font-weight: 600;
    line-height: 1;
    cursor: help;
    flex-shrink: 0;
    transition: border-color 0.15s ease, color 0.15s ease;
}
.info-tip:hover {
    border-color: #A5BCD6;
    color: #F5EFC6;
}
.info-tip .tip-box {
    visibility: hidden;
    opacity: 0;
    pointer-events: none;
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%);
    width: 240px;
    padding: 0.55rem 0.7rem;
    background: #191615;
    border: 1px solid #4A423F;
    border-radius: 6px;
    color: #F5EFC6;
    font-size: 0.8rem;
    font-weight: 400;
    line-height: 1.42;
    text-align: left;
    white-space: normal;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    z-index: 999;
    transition: opacity 0.15s ease;
}
.info-tip.tip-left .tip-box {
    left: 0;
    transform: none;
}
.info-tip.tip-right .tip-box {
    left: auto;
    right: 0;
    transform: none;
}
.info-tip.tip-wide .tip-box {
    width: 300px;
}
.info-tip:hover .tip-box {
    visibility: visible;
    opacity: 1;
}
.kpi-val {
    font-size: 1.95rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #F5EFC6;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-size: 0.86rem;
    color: #A5BCD6;
    margin-top: 0.3rem;
}

/* 7-Category Minimal Strip */
.cat-strip {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 0.6rem;
    margin-bottom: 1.45rem;
}
.cat-cell {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    padding: 0.85rem 0.9rem;
}
.cat-name {
    font-size: 0.88rem;
    color: #B8AFA9;
    margin-bottom: 0.25rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cat-num {
    font-size: 1.45rem;
    font-weight: 600;
    color: #F5EFC6;
    font-variant-numeric: tabular-nums;
}
.cat-cnt {
    font-size: 0.82rem;
    color: #968D87;
}

/* Plotly Chart Card Frame */
[data-testid="stPlotlyChart"] {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    padding: 0.45rem 0.65rem;
    overflow: hidden;
}

/* Recent History Preview on Analyzer */
.recent-strip {
    margin-top: 1.75rem;
    padding-top: 1.3rem;
    border-top: 1px solid #3D3634;
}
.recent-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
    margin-top: 0.6rem;
}
.recent-card {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    padding: 1rem 1.15rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.65rem;
}
.recent-quote {
    font-size: 0.98rem;
    color: #F5EFC6;
    line-height: 1.55;
}
.recent-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.86rem;
    color: #B8AFA9;
}

/* Case Study Row */
.case-box {
    background: #231F1E;
    border: 1px solid #3D3634;
    border-radius: 8px;
    padding: 1.1rem 1.35rem;
    margin-bottom: 0.85rem;
}
.case-text {
    font-size: 1.1rem;
    font-weight: 500;
    color: #F5EFC6;
    margin-bottom: 0.7rem;
}
.case-cols {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    font-size: 0.94rem;
    color: #D8CEB8;
    border-top: 1px solid #3D3634;
    padding-top: 0.7rem;
}
.case-lbl {
    font-size: 0.84rem;
    color: #968D87;
    margin-bottom: 0.2rem;
}

/* Crisp Inputs, Checkboxes & Buttons */
.stCheckbox p {
    font-size: 0.98rem !important;
}
.stButton > button {
    border-radius: 6px;
    font-size: 0.98rem !important;
    font-weight: 500;
    padding: 0.52rem 1rem;
    border: 1px solid #3D3634;
    background: #231F1E;
    color: #F5EFC6;
    box-shadow: none !important;
}
.stButton > button p {
    font-size: 0.98rem !important;
}
.stButton > button:hover {
    border-color: #A5BCD6;
    background: #2C2725;
    color: #F5EFC6;
}
.stButton > button[kind="primary"] {
    background: #6E181E;
    color: #F5EFC6 !important;
    border: 1px solid #8F262E;
    font-weight: 600;
}
.stButton > button[kind="primary"] p {
    color: #F5EFC6 !important;
    font-size: 0.98rem !important;
}
.stButton > button[kind="primary"]:hover {
    background: #821D24;
    color: #FFFFFF !important;
    border-color: #A6323B;
}
.stButton > button[kind="primary"]:hover p {
    color: #FFFFFF !important;
}
.stTextArea textarea {
    border-radius: 8px !important;
    background: #231F1E !important;
    border: 1px solid #3D3634 !important;
    color: #F5EFC6 !important;
    font-size: 1.08rem !important;
    line-height: 1.6 !important;
}
.stTextArea textarea::placeholder {
    font-style: italic !important;
    color: #968D87 !important;
}
.stTextArea textarea:focus {
    border-color: #A5BCD6 !important;
    box-shadow: none !important;
}

/* Vertically & horizontally center modal pop-up */
div[data-baseweb="modal"] > div {
    align-items: center !important;
    justify-content: center !important;
}
div[data-baseweb="modal"] div[role="dialog"] {
    margin: 0 auto !important;
    border-radius: 10px !important;
    border: 1px solid #3D3634 !important;
    background: #231F1E !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #191615 !important;
    border: 1px dashed #4E4542 !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #6E181E !important;
    color: #F5EFC6 !important;
    border: 1px solid #8F262E !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #821D24 !important;
    color: #FFFFFF !important;
    border-color: #A6323B !important;
}

@media (max-width: 960px) {
    .block-container { padding-left: 1.5rem; padding-right: 1.5rem; }
    .kpi-row { grid-template-columns: repeat(2, 1fr); }
    .cat-strip { grid-template-columns: repeat(3, 1fr); }
    .recent-grid, .case-cols { grid-template-columns: 1fr; }
    .top-count { position: static; margin-top: 0.35rem; }
}
@media (max-width: 640px) {
    .ledger-row { grid-template-columns: 1.3fr 1fr 0.9fr; }
    .conf-cell { display: none; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models...")
def load_proposed_pipeline():
    from src.predict import analyze_review
    return analyze_review


@st.cache_resource(show_spinner="Loading NLTK baseline...")
def load_baseline_sia():
    checks = [
        (["tokenizers/punkt_tab"], "punkt_tab"),
        (["taggers/averaged_perceptron_tagger_eng"], "averaged_perceptron_tagger_eng"),
        (["sentiment/vader_lexicon.zip", "sentiment/vader_lexicon"], "vader_lexicon"),
    ]
    for paths, pkg in checks:
        found = False
        for p in paths:
            try:
                nltk.data.find(p)
                found = True
                break
            except LookupError:
                pass
        if not found:
            nltk.download(pkg, quiet=True)
    return SentimentIntensityAnalyzer()


def analyze_baseline(text: str) -> dict:
    sia = load_baseline_sia()
    clean = text.strip()
    if not clean:
        return {"text": text, "aspects": [], "overall_sentiment": "neutral"}

    terms = extract_noun_aspects(clean)
    polarity = classify_vader_sentiment(clean, sia)
    aspects = [
        {
            "term": t,
            "category": map_term_to_category(t, doc=None, use_semantic=False),
            "polarity": polarity,
            "confidence": 1.0,
        }
        for t in terms
    ]
    return {"text": clean, "aspects": aspects, "overall_sentiment": polarity}


def build_highlighted_review_html(text: str, aspects: list[dict]) -> tuple[str, list[dict]]:
    explicit_map = {}
    implicit_aspects = []

    for asp in aspects:
        term = asp["term"]
        if re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
            explicit_map[term.lower()] = asp
        else:
            implicit_aspects.append(asp)

    if not explicit_map:
        return html.escape(text), implicit_aspects

    sorted_terms = sorted(explicit_map.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted_terms) + r")\b", flags=re.IGNORECASE)

    parts = []
    last_idx = 0
    for match in pattern.finditer(text):
        parts.append(html.escape(text[last_idx:match.start()]))
        matched_text = match.group(0)
        asp = explicit_map[matched_text.lower()]
        pol = asp["polarity"]
        cat = html.escape(asp["category"])
        parts.append(
            f'<span class="hl hl-{pol}">{html.escape(matched_text)}'
            f'<span class="hl-cat">{cat}</span></span>'
        )
        last_idx = match.end()

    parts.append(html.escape(text[last_idx:]))
    return "".join(parts), implicit_aspects


def render_analysis_result(result: dict, title: str = "Annotated review") -> None:
    overall = result["overall_sentiment"]
    aspects = result["aspects"]
    highlighted_html, implicit_aspects = build_highlighted_review_html(result["text"], aspects)

    implicit_html = ""
    if implicit_aspects:
        tags = " &nbsp; ".join(
            f'<span class="hl hl-{a["polarity"]}">{html.escape(a["term"])}'
            f'<span class="hl-cat">{html.escape(a["category"])}</span></span>'
            for a in implicit_aspects
        )
        implicit_html = f'<div class="implicit-row">Implicit aspects:&nbsp;&nbsp;{tags}</div>'

    st.markdown(
        f"""
        <div class="review-box">
            <div class="review-meta">
                <span>{html.escape(title)}</span>
                <span class="status-label"><span class="dot dot-{overall}"></span>Overall {overall}</span>
            </div>
            <div class="review-text">{highlighted_html}</div>
            {implicit_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not aspects:
        st.info("No restaurant aspects detected. Try mentioning a dish, service, price, or ambiance.")
        return

    rows_html = [
        '<div class="ledger-row ledger-head">'
        '<div>Aspect</div><div>Category</div><div>Sentiment</div><div>Confidence</div>'
        '</div>'
    ]
    for asp in aspects:
        pol = asp["polarity"]
        conf_pct = round(float(asp.get("confidence", 1.0)) * 100, 1)
        rows_html.append(
            f'<div class="ledger-row">'
            f'<div style="font-weight:500;">{html.escape(asp["term"])}</div>'
            f'<div style="color:#B8AFA9;">{html.escape(asp["category"])}</div>'
            f'<div><span class="status-label"><span class="dot dot-{pol}"></span>{pol.capitalize()}</span></div>'
            f'<div class="conf-cell">'
            f'  <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{conf_pct}%;"></div></div>'
            f'  <span>{conf_pct:.0f}%</span>'
            f'</div>'
            f'</div>'
        )
    st.markdown(f'<div class="ledger">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def render_batch_grouped_table(out_df: pd.DataFrame) -> None:
    if out_df.empty:
        st.info("No restaurant aspects were detected in the uploaded CSV.")
        return

    group_col = "_review_idx" if "_review_idx" in out_df.columns else "Review"
    groups = list(out_df.groupby(group_col, sort=False))
    total_groups = len(groups)
    body_rows = []
    for g_idx, (_, grp) in enumerate(groups):
        span = len(grp)
        is_last_group = g_idx == total_groups - 1
        for pos, (_, row) in enumerate(grp.iterrows()):
            is_last_in_group = pos == span - 1
            if is_last_in_group and is_last_group:
                tr_cls = ' class="last-group-end"'
            elif is_last_in_group:
                tr_cls = ' class="group-end"'
            else:
                tr_cls = ""
            overall_raw = str(row["Overall"])
            overall_key = overall_raw.lower()
            sent_raw = str(row["Sentiment"])
            sent_key = sent_raw.lower()
            conf_str = str(row["Confidence"])
            try:
                conf_num = float(conf_str.replace("%", "").strip())
            except ValueError:
                conf_num = 100.0

            merged_tds = ""
            if pos == 0:
                m_cls = "merged-cell last-merged" if is_last_group else "merged-cell"
                merged_tds = (
                    f'<td class="{m_cls}" rowspan="{span}" style="max-width:420px;">{html.escape(str(row["Review"]))}</td>'
                    f'<td class="{m_cls}" rowspan="{span}" style="white-space:nowrap;">'
                    f'  <span class="status-label"><span class="dot dot-{overall_key}"></span>{html.escape(overall_raw)}</span>'
                    f'</td>'
                )

            body_rows.append(
                f'<tr{tr_cls}>'
                f'{merged_tds}'
                f'<td style="font-weight:500;">{html.escape(str(row["Aspect"]))}</td>'
                f'<td style="color:#B8AFA9;white-space:nowrap;">{html.escape(str(row["Category"]))}</td>'
                f'<td style="white-space:nowrap;"><span class="status-label"><span class="dot dot-{sent_key}"></span>{html.escape(sent_raw)}</span></td>'
                f'<td style="min-width:130px;">'
                f'  <div class="conf-cell">'
                f'    <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{conf_num:.1f}%;"></div></div>'
                f'    <span>{html.escape(conf_str)}</span>'
                f'  </div>'
                f'</td>'
                f'</tr>'
            )

    table_html = (
        '<div class="batch-table-wrap">'
        '<table class="batch-table">'
        '<thead><tr>'
        '<th>Review</th><th>Overall</th><th>Aspect</th><th>Category</th><th>Sentiment</th><th>Confidence</th>'
        '</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        '</table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["ink"], size=13.5),
        height=height,
        margin=dict(l=18, r=18, t=30, b=22),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    return fig


def compute_category_scores(aspects_df: pd.DataFrame) -> dict[str, tuple[float | None, int]]:
    core_df = aspects_df[aspects_df["category"].isin(CATEGORIES)]
    stats = {}
    for cat in CATEGORIES:
        sub = core_df[core_df["category"] == cat]
        if len(sub) == 0:
            stats[cat] = (None, 0)
        else:
            pts = sub["polarity"].map({"positive": 100.0, "neutral": 50.0, "negative": 0.0})
            stats[cat] = (round(float(pts.mean()), 1), len(sub))
    return stats


def build_radar_chart(aspects_df: pd.DataFrame) -> go.Figure:
    stats = compute_category_scores(aspects_df)
    scores = [stats[c][0] if stats[c][0] is not None else 0.0 for c in CATEGORIES]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=scores + [scores[0]],
            theta=CATEGORIES + [CATEGORIES[0]],
            fill="toself",
            fillcolor="rgba(165, 188, 214, 0.22)",
            line=dict(color=COLORS["blue"], width=2.1),
            marker=dict(color=COLORS["cream"], line=dict(color=COLORS["bordeaux"], width=1.4), size=6),
            hovertemplate="%{theta}: %{r:.1f} / 100<extra></extra>",
        )
    )
    fig = style_plotly(fig, height=415)
    fig.update_layout(
        margin=dict(l=54, r=54, t=46, b=58),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=COLORS["border"], linecolor=COLORS["border"], tickfont=dict(size=11, color=COLORS["muted"])),
            angularaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"], tickfont=dict(size=13, color=COLORS["ink"])),
        ),
        showlegend=False,
    )
    return fig


def build_category_stacked_bar(aspects_df: pd.DataFrame) -> go.Figure:
    core_df = aspects_df[aspects_df["category"].isin(CATEGORIES)].copy()
    core_df["Sentiment"] = core_df["polarity"].str.capitalize()
    counts = core_df.groupby(["category", "Sentiment"]).size().reset_index(name="count")
    fig = px.bar(
        counts,
        x="category",
        y="count",
        color="Sentiment",
        category_orders={"category": CATEGORIES, "Sentiment": ["Positive", "Neutral", "Negative"]},
        color_discrete_map=SENTIMENT_COLORS,
        barmode="stack",
        labels={"category": "", "count": "Mentions", "Sentiment": ""},
    )
    fig.update_xaxes(showgrid=False, tickfont=dict(color=COLORS["ink"]))
    fig.update_yaxes(gridcolor=COLORS["border"], zeroline=False, tickfont=dict(color=COLORS["muted"]))
    return style_plotly(fig, height=415)


def build_timeline_stacked_bar(aspects_df: pd.DataFrame) -> go.Figure:
    df = aspects_df.copy()
    df["period"] = pd.to_datetime(df["saved_at"]).dt.strftime("%b %d, %H:00")
    df["Sentiment"] = df["polarity"].str.capitalize()
    counts = df.groupby(["period", "Sentiment"]).size().reset_index(name="count")
    fig = px.bar(
        counts,
        x="period",
        y="count",
        color="Sentiment",
        category_orders={"Sentiment": ["Positive", "Neutral", "Negative"]},
        color_discrete_map=SENTIMENT_COLORS,
        barmode="stack",
        labels={"period": "", "count": "Mentions", "Sentiment": ""},
    )
    fig.update_xaxes(showgrid=False, tickfont=dict(color=COLORS["ink"]))
    fig.update_yaxes(gridcolor=COLORS["border"], zeroline=False, tickfont=dict(color=COLORS["muted"]))
    return style_plotly(fig, height=300)


def build_confusion_heatmap(cm: dict) -> go.Figure:
    labels = ["Negative", "Neutral", "Positive"]
    keys = ["negative", "neutral", "positive"]
    z = [[cm[g][p] for p in keys] for g in keys]
    max_val = max(max(row) for row in z) or 1

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#2C2725"], [0.35, "#4D0E12"], [1.0, "#A5BCD6"]],
            showscale=False,
            hovertemplate="Gold: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    annotations = []
    for i, y_lbl in enumerate(labels):
        for j, x_lbl in enumerate(labels):
            val = z[i][j]
            txt_color = "#191615" if val > max_val * 0.55 else "#F5EFC6"
            annotations.append(
                dict(
                    x=x_lbl,
                    y=y_lbl,
                    text=str(val),
                    showarrow=False,
                    font=dict(family="Inter, sans-serif", size=15, color=txt_color),
                )
            )
    fig = style_plotly(fig, height=360)
    fig.update_layout(annotations=annotations, margin=dict(l=20, r=20, t=24, b=28))
    fig.update_xaxes(title="Predicted", side="bottom", tickfont=dict(color=COLORS["ink"]))
    fig.update_yaxes(title="Gold", autorange="reversed", tickfont=dict(color=COLORS["ink"]))
    return fig


# Initialize SQLite database
init_db()
reviews_df_init, aspects_df_init = load_history_df()

logo_svg = LOGO_PATH.read_text(encoding="utf-8") if LOGO_PATH.exists() else ""

# Top Header
st.markdown(
    f"""
    <div class="top-bar">
        <div class="top-left">
            <div class="brand-row">
                <div class="brand-logo">{logo_svg.replace('width="64" height="64"', 'width="52" height="52"')}</div>
                <div class="brand-name">D<svg class="i-svg" width="10.5" height="30" viewBox="0 0 10 29" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="4.2" r="3.4" fill="#A5BCD6"/><rect x="2.2" y="10.8" width="5.6" height="18.2" rx="0.6" fill="#F5EFC6"/></svg>nealyze</div>
            </div>
            <div class="brand-sub">Every dining experience, analyzed.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_count_slot = st.empty()

def render_nav_count(review_count: int, aspect_count: int):
    nav_count_slot.markdown(
        f'<div class="nav-count-anchor"><div class="top-count">{review_count} reviews &nbsp;·&nbsp; {aspect_count} aspects saved</div></div>',
        unsafe_allow_html=True,
    )

# Initial render on page load
render_nav_count(len(reviews_df_init), len(aspects_df_init))

tab_analyzer, tab_analytics, tab_benchmark = st.tabs(
    ["Review analyzer", "Analytics", "Benchmark"]
)


@st.dialog("Batch CSV upload", width="large", position="center")
def open_batch_csv_dialog(default_save: bool) -> None:
    d_left, d_right = st.columns([2.6, 1.1], vertical_alignment="center")
    with d_left:
        st.markdown(
            '<div class="sec-desc" style="margin-bottom:0;">Drop a CSV file containing restaurant reviews to analyze every row in one pass.</div>',
            unsafe_allow_html=True,
        )
    with d_right:
        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                "Download sample CSV",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="sample_reviews.csv",
                mime="text/csv",
                width="stretch",
            )
    st.write("")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.caption(f"Showing 5 of {len(df_in)} rows from {uploaded.name}")
        st.dataframe(df_in.head(5), width="stretch", hide_index=True)

        default_col = next(
            (c for c in df_in.columns if c.lower() in {"review", "text", "reviews", "comment", "content"}),
            df_in.columns[0],
        )
        c_sel, c_chk = st.columns([2, 1], vertical_alignment="bottom")
        with c_sel:
            text_col = st.selectbox("Review column", df_in.columns, index=list(df_in.columns).index(default_col))
        with c_chk:
            save_batch = st.checkbox("Save to SQLite", value=default_save, key="dialog_save_csv")

        if st.button("Run batch analysis", type="primary", width="stretch"):
            analyze_review = load_proposed_pipeline()
            progress = st.progress(0)
            out_rows = []
            texts = df_in[text_col].dropna().astype(str).tolist()

            for idx, txt in enumerate(texts):
                res = analyze_review(txt)
                if save_batch:
                    save_analysis(res, source="csv")
                for asp in res["aspects"]:
                    out_rows.append(
                        {
                            "_review_idx": idx,
                            "Review": txt,
                            "Overall": res["overall_sentiment"].capitalize(),
                            "Aspect": asp["term"],
                            "Category": asp["category"],
                            "Sentiment": asp["polarity"].capitalize(),
                            "Confidence": f"{asp['confidence'] * 100:.1f}%",
                        }
                    )
                progress.progress((idx + 1) / max(len(texts), 1))

            st.session_state["last_batch_result"] = {
                "filename": uploaded.name,
                "review_count": len(texts),
                "df": pd.DataFrame(out_rows),
            }
            st.rerun()


# ---------------- TAB 1: REVIEW ANALYZER (SINGLE + BATCH CSV) ----------------
with tab_analyzer:
    col_main, col_side = st.columns([2.85, 1.05], gap="large")

    with col_side:
        st.markdown('<div class="sec-title">Sample Reviews</div>', unsafe_allow_html=True)
        for idx, (label, sample_text) in enumerate(SAMPLE_REVIEWS):
            if st.button(label, key=f"sample_{idx}", width="stretch"):
                st.session_state["single_review_text"] = sample_text

    with col_main:
        st.markdown('<div class="sec-title">Review text</div>', unsafe_allow_html=True)
        review_text = st.text_area(
            "Review text",
            key="single_review_text",
            height=163,
            label_visibility="collapsed",
            placeholder="Enter or paste a restaurant review here...",
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            run_single = st.button("Analyze review", type="primary", width="stretch")
        with btn_col2:
            upload_clicked = st.button("Upload CSV", width="stretch")

        compare_baseline = st.checkbox(
            "Compare with NLTK + VADER",
            value=False,
            help=(
                "NLTK pulls out nouns as aspects, and VADER scores the whole sentence using a fixed word list.  \n"
                "Turn this on to compare that simple baseline against the main model."
            ),  
        )
        save_to_db = st.checkbox(
            "Save review analytics", 
            value=True,
            help="Turn this on to save your review analytics and revisit it on the Analytics tab."
            )

        if upload_clicked:
            open_batch_csv_dialog(save_to_db)

    if run_single:
        st.session_state.pop("last_batch_result", None)
        if not review_text.strip():
            st.warning("Enter a review first.")
        else:
            analyze_review = load_proposed_pipeline()
            result = analyze_review(review_text)

            st.session_state["last_single_result"] = {
                "result": result,
                "baseline": analyze_baseline(review_text) if compare_baseline else None,
            }

            if save_to_db:
                save_analysis(result, source="single")
                st.rerun()

    batch_res = st.session_state.get("last_batch_result")
    single_res = st.session_state.get("last_single_result")

    if batch_res is not None:
        st.markdown('<div style="margin-top:1.75rem;border-top:1px solid #3D3634;padding-top:1.35rem;"></div>', unsafe_allow_html=True)
        out_df = batch_res["df"]
        pos_n = int((out_df["Sentiment"] == "Positive").sum()) if not out_df.empty else 0
        neg_n = int((out_df["Sentiment"] == "Negative").sum()) if not out_df.empty else 0

        b_head, b_clear = st.columns([4, 0.9])
        with b_head:
            st.markdown(f'<div class="sec-title">Batch results ({html.escape(batch_res["filename"])})</div>', unsafe_allow_html=True)
        with b_clear:
            if st.button("Clear results", width="stretch"):
                st.session_state.pop("last_batch_result", None)
                st.rerun()

        st.markdown(
            f"""
            <div class="kpi-row">
                <div class="kpi-cell"><div class="kpi-lbl">Reviews processed</div><div class="kpi-val">{batch_res["review_count"]}</div></div>
                <div class="kpi-cell"><div class="kpi-lbl">Aspects extracted</div><div class="kpi-val">{len(out_df)}</div></div>
                <div class="kpi-cell"><div class="kpi-lbl">Positive</div><div class="kpi-val" style="color:#A5BCD6;">{pos_n}</div></div>
                <div class="kpi-cell"><div class="kpi-lbl">Negative</div><div class="kpi-val" style="color:#C95B62;">{neg_n}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_batch_grouped_table(out_df)

        if not out_df.empty:
            export_df = out_df.drop(columns=["_review_idx"], errors="ignore")
            st.download_button(
                "Download CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="dinealyze_batch_results.csv",
                mime="text/csv",
            )
    elif single_res is not None:
        if single_res["baseline"] is not None:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                render_analysis_result(single_res["result"], title="BERT BIO + DeBERTa-v3")
            with c2:
                render_analysis_result(single_res["baseline"], title="Baseline (NLTK + VADER)")
        else:
            render_analysis_result(single_res["result"])

# ---------------- TAB 2: ANALYTICS ----------------
with tab_analytics:
    reviews_df, aspects_df = load_history_df()

    h1, h2, h3 = st.columns([3.4, 0.95, 0.85])
    with h1:
        st.markdown('<div class="sec-title">Saved review analytics</div>', unsafe_allow_html=True)
    with h2:
        if st.button("Reload sample data", width="stretch"):
            analyze_review = load_proposed_pipeline()
            for _, sample_text in SAMPLE_REVIEWS:
                save_analysis(analyze_review(sample_text), source="sample")
            st.rerun()
    with h3:
        if st.button("Clear history", width="stretch"):
            clear_history()
            st.rerun()

    if reviews_df.empty or aspects_df.empty:
        st.info("No saved data yet. Analyze a review, upload a CSV, or click Load sample data.")
    else:
        pos_rate = (aspects_df["polarity"] == "positive").mean() * 100
        cat_stats = compute_category_scores(aspects_df)
        rated = {k: v[0] for k, v in cat_stats.items() if v[0] is not None}
        top_cat = max(rated, key=rated.get) if rated else "—"
        low_cat = min(rated, key=rated.get) if rated else "—"

        st.markdown(
            f"""
            <div class="kpi-row">
                <div class="kpi-cell"><div class="kpi-lbl">Saved reviews</div><div class="kpi-val">{len(reviews_df)}</div></div>
                <div class="kpi-cell"><div class="kpi-lbl">Extracted aspects</div><div class="kpi-val">{len(aspects_df)}</div></div>
                <div class="kpi-cell"><div class="kpi-lbl">Positive share</div><div class="kpi-val">{pos_rate:.1f}%</div></div>
                <div class="kpi-cell">
                    <div class="kpi-lbl">Strongest &amp; weakest</div>
                    <div class="kpi-val" style="font-size:1.22rem;padding-top:0.4rem;">
                        <span style="color:#A5BCD6;">▲ {html.escape(top_cat)}</span>
                        &nbsp;·&nbsp;
                        <span style="color:#C95B62;">▼ {html.escape(low_cat)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        strip_html = []
        for cat in CATEGORIES:
            score, cnt = cat_stats[cat]
            val_str = f"{score:.0f}" if score is not None else "—"
            strip_html.append(
                f'<div class="cat-cell">'
                f'  <div class="cat-name">{html.escape(cat)}</div>'
                f'  <div class="cat-num">{val_str}</div>'
                f'  <div class="cat-cnt">{cnt} mention{"s" if cnt != 1 else ""}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="cat-strip">{"".join(strip_html)}</div>', unsafe_allow_html=True)

        c_radar, c_bar = st.columns(2, gap="large")
        with c_radar:
            st.markdown('<div class="sec-title">Aspect score radar (0–100)</div>', unsafe_allow_html=True)
            st.plotly_chart(build_radar_chart(aspects_df), width="stretch")
        with c_bar:
            st.markdown('<div class="sec-title">Sentiment by category</div>', unsafe_allow_html=True)
            st.plotly_chart(build_category_stacked_bar(aspects_df), width="stretch")

        st.markdown('<div class="sec-title" style="margin-top:0.9rem;">Historical sentiment</div>', unsafe_allow_html=True)
        st.plotly_chart(build_timeline_stacked_bar(aspects_df), width="stretch")

        with st.expander("Saved reviews table"):
            st.dataframe(reviews_df, width="stretch", hide_index=True)

# ---------------- TAB 3: BENCHMARK ----------------
with tab_benchmark:
    if not REPORT_PATH.exists():
        st.warning("Run `python -m src.evaluate` first to generate `evaluation_report.json`.")
    else:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        b, p = report["baseline"], report["proposed"]

        ext_gain = (p["extraction"]["f1"] - b["extraction"]["f1"]) * 100
        e2e_gain = (p["end_to_end"]["f1"] - b["end_to_end"]["f1"]) * 100

        st.markdown('<div class="sec-title">SemEval-2014 Task 4 test set</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="kpi-row">
                <div class="kpi-cell">
                    <div class="kpi-lbl">
                        Extraction F1
                        <span class="info-tip tip-left">?<span class="tip-box">Balances precision and recall for finding the right aspect words in a review.</span></span>
                    </div>
                    <div class="kpi-val">{p["extraction"]["f1"]:.4f}</div>
                    <div class="kpi-sub">+{ext_gain:.1f} pts vs baseline</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-lbl">
                        End-to-end ABSA F1
                        <span class="info-tip">?<span class="tip-box">Scores how often the model finds the right aspect and gets its sentiment right together.</span></span>
                    </div>
                    <div class="kpi-val">{p["end_to_end"]["f1"]:.4f}</div>
                    <div class="kpi-sub">+{e2e_gain:.1f} pts vs baseline</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-lbl">
                        Negative F1
                        <span class="info-tip">?<span class="tip-box">How well the full pipeline catches negative aspects without too many misses or false alarms.</span></span>
                    </div>
                    <div class="kpi-val">{p["per_class"]["negative"]["f1"]:.4f}</div>
                    <div class="kpi-sub">Baseline {b["per_class"]["negative"]["f1"]:.4f}</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-lbl">
                        Positive F1
                        <span class="info-tip tip-right">?<span class="tip-box">How well the full pipeline catches positive aspects without too many misses or false alarms.</span></span>
                    </div>
                    <div class="kpi-val">{p["per_class"]["positive"]["f1"]:.4f}</div>
                    <div class="kpi-sub">Baseline {b["per_class"]["positive"]["f1"]:.4f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        proposed_name = "BERT BIO + DeBERTa-v3"
        baseline_name = "NLTK + VADER"
        rows = [
            {
                "Metric": "Ext. Precision",
                "Description": "Share of extracted words that are real review aspects.",
                baseline_name: b["extraction"]["precision"],
                proposed_name: p["extraction"]["precision"],
            },
            {
                "Metric": "Ext. Recall",
                "Description": "Share of all real review aspects that the model found.",
                baseline_name: b["extraction"]["recall"],
                proposed_name: p["extraction"]["recall"],
            },
            {
                "Metric": "Ext. F1",
                "Description": "Balance between extraction precision and recall.",
                baseline_name: b["extraction"]["f1"],
                proposed_name: p["extraction"]["f1"],
            },
            {
                "Metric": "ABSA Precision",
                "Description": "Share of predicted aspect and sentiment pairs that are right.",
                baseline_name: b["end_to_end"]["precision"],
                proposed_name: p["end_to_end"]["precision"],
            },
            {
                "Metric": "ABSA Recall",
                "Description": "Share of all true aspect and sentiment pairs that the model got right.",
                baseline_name: b["end_to_end"]["recall"],
                proposed_name: p["end_to_end"]["recall"],
            },
            {
                "Metric": "ABSA F1",
                "Description": "Overall score for getting both the aspect and its sentiment right.",
                baseline_name: b["end_to_end"]["f1"],
                proposed_name: p["end_to_end"]["f1"],
            },
        ]
        bench_df = pd.DataFrame(rows)
        melted = bench_df.melt(
            id_vars=["Metric", "Description"],
            value_vars=[baseline_name, proposed_name],
            var_name="Model",
            value_name="Score",
        )

        col_b1, col_b2 = st.columns([1.45, 1], gap="large")
        with col_b1:
            st.markdown(
                f"""
                <div class="sec-title" style="display:flex;align-items:center;gap:0.45rem;">
                    <span>{baseline_name}  vs.  {proposed_name}</span>
                    <span class="info-tip tip-wide">?<span class="tip-box">Ext. scores only find the aspect, meanwhile ABSA scores find the aspect and its sentiment together.</span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig_bench = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                range_y=[0, 1],
                custom_data=["Description"],
                color_discrete_map={baseline_name: COLORS["border"], proposed_name: COLORS["blue"]},
                labels={"Metric": "", "Score": "Score", "Model": ""},
            )
            fig_bench.update_traces(
                hovertemplate="<b>%{x}</b> (%{fullData.name})<br>Score: %{y:.4f}<br>%{customdata[0]}<extra></extra>"
            )
            fig_bench.update_xaxes(showgrid=False, tickfont=dict(color=COLORS["ink"]))
            fig_bench.update_yaxes(gridcolor=COLORS["border"], zeroline=False, tickfont=dict(color=COLORS["muted"]))
            st.plotly_chart(style_plotly(fig_bench, height=360), width="stretch")

        with col_b2:
            st.markdown('<div class="sec-title">Confusion matrix</div>', unsafe_allow_html=True)
            st.plotly_chart(build_confusion_heatmap(p["confusion_matrix"]), width="stretch")

        st.markdown('<div class="sec-title" style="margin-top:0.9rem;">Mixed-sentiment examples</div>', unsafe_allow_html=True)
        for w in report.get("qualitative_wins", []):
            gold_str = ", ".join(f"{a['term']} ({a['polarity']})" for a in w["gold"])
            base_str = ", ".join(f"{a['term']} ({a['polarity']})" for a in w["baseline_predicted"])
            prop_str = ", ".join(f"{a['term']} ({a['polarity']})" for a in w["proposed_predicted"])
            st.markdown(
                f"""
                <div class="case-box">
                    <div class="case-text">{html.escape(w['text'])}</div>
                    <div class="case-cols">
                        <div><div class="case-lbl">Gold (human-labeled answer)</div>{html.escape(gold_str)}</div>
                        <div><div class="case-lbl">Baseline (NLTK + VADER)</div>{html.escape(base_str)}</div>
                        <div><div class="case-lbl">Proposed (BERT BIO + DeBERTa-v3)</div><span style="color:#A5BCD6;font-weight:500;">{html.escape(prop_str)}</span></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
