"""AI Resume Analyzer & Job Recommendation System (Pro) — Responsive Streamlit Dashboard."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ai_coach import extract_text_from_scanned_pdf_with_gemini, run_ai_coach
from src.analyzer import ResumeAnalysis, analyze_resume, load_skill_taxonomy
from src.config import APP_TITLE, APP_VERSION, GEMINI_MODEL, get_gemini_api_key
from src.local_coach import run_local_coach
from src.matcher import (
    JDComparison,
    JobMatch,
    compare_with_job_description,
    load_jobs,
    recommend_jobs,
)
from src.parser import ParsedResume, extract_text_from_bytes, parse_resume_text
from src.report import (
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 3rem !important;
    max-width: 1380px !important;
}
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #0b1120 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-top: 0.5rem;
}
.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 48%, #0c4a6e 100%);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 20px;
    box-shadow: 0 18px 40px -20px rgba(15, 23, 42, 0.85);
}
.hero-title {
    margin: 0 0 6px 0;
    font-size: clamp(1.45rem, 2.5vw, 2.05rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.2;
}
.hero-sub {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.94rem;
    line-height: 1.5;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.24);
    color: #e2e8f0;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.hero-pill.accent {
    background: rgba(99, 102, 241, 0.22);
    border-color: rgba(129, 140, 248, 0.45);
    color: #e0e7ff;
}
.hero-pill.green {
    background: rgba(16, 185, 129, 0.16);
    border-color: rgba(52, 211, 153, 0.4);
    color: #6ee7b7;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 20px;
}
.kpi-card {
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.9));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
    transition: transform 0.16s ease, border-color 0.16s ease;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.45);
}
.kpi-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 6px;
}
.glass-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 16px;
}
.card-heading {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 12px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 6px;
}
.chip {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(129, 140, 248, 0.36);
    color: #e0e7ff;
}
.chip.ok {
    background: rgba(16, 185, 129, 0.16);
    border-color: rgba(52, 211, 153, 0.38);
    color: #6ee7b7;
}
.chip.miss {
    background: rgba(239, 68, 68, 0.14);
    border-color: rgba(248, 113, 113, 0.36);
    color: #fca5a5;
}
.chip.warn {
    background: rgba(245, 158, 11, 0.15);
    border-color: rgba(251, 191, 36, 0.38);
    color: #fde68a;
}
.chip.neutral {
    background: rgba(148, 163, 184, 0.14);
    border-color: rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
}
.cat-item { margin-bottom: 14px; }
.cat-top { display: flex; justify-content: space-between; font-size: 0.88rem; margin-bottom: 5px; color: #e2e8f0; }
.cat-track { width: 100%; height: 9px; background: #1e293b; border-radius: 999px; overflow: hidden; }
.cat-fill { height: 100%; border-radius: 999px; }
.cat-note { font-size: 0.79rem; color: #94a3b8; margin-top: 4px; }
.audit-row {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 12px 14px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 9px;
}
.status-badge {
    min-width: 56px;
    text-align: center;
    padding: 3px 8px;
    border-radius: 8px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.04em;
}
.status-PASS { background: rgba(16, 185, 129, 0.2); color: #34d399; }
.status-WARN { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
.status-FAIL { background: rgba(239, 68, 68, 0.2); color: #f87171; }
.tip-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-left: 4px solid #6366f1;
    border-radius: 12px;
    padding: 15px 18px;
    margin-bottom: 12px;
}
.tip-card.High { border-left-color: #ef4444; }
.tip-card.Medium { border-left-color: #f59e0b; }
.tip-card.Low { border-left-color: #38bdf8; }
.tip-head { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-weight: 700; color: #f8fafc; margin-bottom: 6px; }
.tip-ex {
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 10px;
    background: rgba(2, 6, 23, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 0.84rem;
    line-height: 1.5;
}
.job-card {
    background: linear-gradient(180deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    transition: border-color 0.16s ease, transform 0.16s ease;
}
.job-card:hover { border-color: rgba(99, 102, 241, 0.5); transform: translateY(-1px); }
.job-top { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; }
.job-title { font-size: 1.08rem; font-weight: 700; color: #f8fafc; margin: 0; }
.job-meta { font-size: 0.84rem; color: #94a3b8; margin-top: 4px; }
.match-pill { padding: 6px 14px; border-radius: 999px; font-weight: 800; font-size: 0.95rem; white-space: nowrap; }
.match-high { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.35); }
.match-mid  { background: rgba(99, 102, 241, 0.2);  color: #a5b4fc; border: 1px solid rgba(129, 140, 248, 0.35); }
.match-low  { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.35); }
.feature-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 16px; }
.feature-box { background: rgba(17, 24, 39, 0.85); border: 1px solid rgba(148, 163, 184, 0.15); border-radius: 16px; padding: 20px; }
.feature-box h4 { margin: 0 0 8px 0; color: #f8fafc; font-size: 0.98rem; }
.feature-box p { margin: 0; color: #94a3b8; font-size: 0.86rem; line-height: 1.5; }
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(15, 23, 42, 0.7);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    overflow-x: auto;
}
.stTabs [data-baseweb="tab"] { border-radius: 10px !important; padding: 8px 16px !important; font-weight: 600 !important; font-size: 0.88rem !important; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #4f46e5, #6366f1) !important; color: #ffffff !important; }
@media (max-width: 1024px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .feature-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
    .kpi-grid { grid-template-columns: 1fr; }
    .feature-grid { grid-template-columns: 1fr; }
    .hero-banner { padding: 20px; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DATA_DIR = Path(__file__).resolve().parent / "data"


@st.cache_data(show_spinner=False)
def get_taxonomy() -> Dict[str, Dict[str, List[str]]]:
    return load_skill_taxonomy(DATA_DIR / "skills.json")


@st.cache_data(show_spinner=False)
def get_jobs_data() -> List[Dict[str, Any]]:
    return load_jobs(DATA_DIR / "jobs.json")


@st.cache_data(show_spinner=False)
def get_sample_resumes() -> Dict[str, str]:
    with open(DATA_DIR / "sample_resumes.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cached_extract_upload(file_bytes: bytes, filename: str, use_gemini_ocr: bool) -> Tuple[str, str, Optional[int], Optional[str], bool]:
    text, file_type, page_count, warning = extract_text_from_bytes(file_bytes, filename)
    used_vision_ocr = False
    if file_type == "pdf" and len(text.strip()) < 50:
        if use_gemini_ocr:
            try:
                ocr_text = extract_text_from_scanned_pdf_with_gemini(file_bytes)
                if len(ocr_text.strip()) >= 40:
                    text = ocr_text
                    warning = None
                    used_vision_ocr = True
            except Exception as exc:
                warning = f"Scanned PDF detected; Gemini Vision OCR failed ({exc})."
        else:
            warning = (
                "Scanned (image-only) PDF detected with no selectable text. "
                "Add GEMINI_API_KEY in src/config.py for automatic AI OCR, export a text-based PDF/DOCX, "
                "or switch to 'Paste Resume Text'."
            )
    return text, file_type, page_count, warning, used_vision_ocr


@st.cache_data(show_spinner=False)
def cached_run_pipeline(
    resume_text: str,
    filename: str,
    file_type: str,
    page_count: Optional[int],
    extraction_warning: Optional[str],
) -> Tuple[ParsedResume, ResumeAnalysis, List[JobMatch]]:
    taxonomy = get_taxonomy()
    jobs = get_jobs_data()
    parsed = parse_resume_text(
        resume_text,
        filename=filename,
        file_type=file_type,
        page_count=page_count,
        extraction_warning=extraction_warning,
    )
    analysis = analyze_resume(parsed, taxonomy)
    all_matches = recommend_jobs(
        parsed.raw_text,
        analysis.all_skills,
        parsed.estimated_years_experience,
        jobs=jobs,
        top_n=len(jobs),
    )
    return parsed, analysis, all_matches


@st.cache_data(show_spinner=False)
def cached_jd_compare(resume_text: str, resume_skills: Tuple[str, ...], jd_text: str) -> JDComparison:
    return compare_with_job_description(resume_text, list(resume_skills), jd_text)


@st.cache_data(show_spinner=False)
def cached_ai_coach(
    mode: str,
    resume_hash: str,
    resume_text: str,
    ats_score: int,
    target_role: str,
    missing_skills: Tuple[str, ...],
    custom_note: str,
) -> Tuple[str, str]:
    api_key = get_gemini_api_key()
    return run_ai_coach(
        provider="Gemini",
        api_key=api_key,
        mode=mode,
        resume_text=resume_text,
        ats_score=ats_score,
        target_role=target_role,
        missing_skills=list(missing_skills),
        custom_note=custom_note,
        model=GEMINI_MODEL,
    )


def build_ats_gauge(score: int, grade: str) -> go.Figure:
    bar_color = "#10b981" if score >= 80 else "#6366f1" if score >= 65 else "#f59e0b" if score >= 50 else "#ef4444"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": f"ATS Compatibility · Grade <b>{grade}</b>", "font": {"size": 15, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": "#0f172a",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.14)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.14)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.16)"},
                ],
                "threshold": {"line": {"color": "#38bdf8", "width": 3}, "thickness": 0.75, "value": 80},
            },
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=270, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def build_radar_chart(analysis: ResumeAnalysis) -> go.Figure:
    labels = [c.name for c in analysis.category_scores]
    values = [c.score for c in analysis.category_scores]
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.25)",
            line=dict(color="#818cf8", width=2.5),
            marker=dict(size=6, color="#38bdf8"),
            hovertemplate="%{theta}: <b>%{r}/100</b><extra></extra>",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.5)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.18)", tickfont=dict(color="#94a3b8", size=10)),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.18)", tickfont=dict(color="#e2e8f0", size=11)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=285,
        margin=dict(l=45, r=45, t=25, b=20),
    )
    return fig


def build_skill_bar_chart(skills_by_cat: Dict[str, List[str]]) -> go.Figure:
    cats = list(skills_by_cat.keys())
    counts = [len(v) for v in skills_by_cat.values()]
    df = pd.DataFrame({"Category": cats, "Skills": counts}).sort_values("Skills", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["Skills"],
            y=df["Category"],
            orientation="h",
            marker=dict(color=df["Skills"], colorscale=[[0, "#38bdf8"], [0.5, "#6366f1"], [1, "#10b981"]], line=dict(width=0)),
            text=df["Skills"],
            textposition="outside",
            textfont=dict(color="#e2e8f0"),
            hovertemplate="<b>%{y}</b>: %{x} skills<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(240, len(cats) * 38 + 60),
        margin=dict(l=10, r=30, t=10, b=10),
        xaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.12)", tickfont=dict(color="#94a3b8")),
        yaxis=dict(tickfont=dict(color="#e2e8f0", size=12)),
    )
    return fig


def build_jobs_bar_chart(matches: List[JobMatch]) -> go.Figure:
    top = matches[:10][::-1]
    labels = [f"{m.job['title']} ({m.job['company']})" for m in top]
    scores = [m.match_score for m in top]
    colors = ["#10b981" if s >= 75 else "#6366f1" if s >= 55 else "#f59e0b" for s in scores]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{s}%" for s in scores],
            textposition="outside",
            textfont=dict(color="#f8fafc"),
            hovertemplate="<b>%{y}</b><br>Overall Match: %{x}%<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(280, len(top) * 36 + 50),
        margin=dict(l=10, r=42, t=10, b=10),
        xaxis=dict(range=[0, 108], showgrid=True, gridcolor="rgba(148,163,184,0.12)", tickfont=dict(color="#94a3b8")),
        yaxis=dict(tickfont=dict(color="#e2e8f0", size=11.5)),
    )
    return fig


jobs_catalog = get_jobs_data()
samples_catalog = get_sample_resumes()
gemini_key_configured = bool(get_gemini_api_key())

with st.sidebar:
    st.markdown("## 🎯 Resume Analyzer")
    st.caption(f"Version {APP_VERSION} · Fast Hybrid NLP + GenAI")
    st.divider()

    st.markdown("### 1. Resume Input")
    input_mode = st.radio(
        "Choose input source",
        ["Upload Resume File", "Try Sample Resume", "Paste Resume Text"],
        label_visibility="collapsed",
    )

    resume_text = ""
    resume_filename = "resume.txt"
    resume_file_type = "txt"
    resume_page_count: Optional[int] = None
    resume_warning: Optional[str] = None
    used_vision_ocr = False

    if input_mode == "Upload Resume File":
        uploaded = st.file_uploader(
            "Upload PDF, DOCX, or TXT",
            type=["pdf", "docx", "txt", "md"],
            help="Supports PDF/DOCX/TXT plus scanned image PDFs when Gemini key is set in src/config.py.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            with st.spinner("Reading resume..."):
                resume_text, resume_file_type, resume_page_count, resume_warning, used_vision_ocr = cached_extract_upload(
                    raw_bytes, uploaded.name, gemini_key_configured
                )
            resume_filename = uploaded.name
            if resume_text:
                if used_vision_ocr:
                    st.success(f"Loaded `{uploaded.name}` via Gemini Vision OCR")
                else:
                    st.success(f"Loaded `{uploaded.name}` ({len(resume_text.split())} words)")
            elif resume_warning:
                st.error(resume_warning)

    elif input_mode == "Try Sample Resume":
        chosen_sample = st.selectbox("Pick a built-in profile", list(samples_catalog.keys()))
        resume_text = samples_catalog[chosen_sample]
        resume_filename = f"{chosen_sample.lower().replace(' ', '_')}.txt"
        resume_file_type = "txt"
        st.success(f"Sample loaded ({len(resume_text.split())} words)")

    else:
        pasted = st.text_area(
            "Paste full resume text",
            height=210,
            placeholder="Paste your resume text here for instant ATS scoring and job matching...",
        )
        if pasted.strip():
            resume_text = pasted.strip()
            resume_filename = "pasted_resume.txt"
            resume_file_type = "txt"

    st.divider()
    st.markdown("### 2. Job Filters")
    all_domains = sorted({j["domain"] for j in jobs_catalog})
    all_levels = sorted({j["level"] for j in jobs_catalog})
    all_modes = sorted({j["work_mode"] for j in jobs_catalog})

    selected_domains = st.multiselect("Domain", all_domains, default=all_domains)
    selected_levels = st.multiselect("Experience Level", all_levels, default=all_levels)
    selected_modes = st.multiselect("Work Mode", all_modes, default=all_modes)
    min_match_filter = st.slider("Minimum Match %", 0, 90, 20, step=5)

    st.divider()
    engine_status = f"Gemini Cloud Active (`{GEMINI_MODEL}`)" if gemini_key_configured else "100% Offline NLP Engine Active"
    st.caption(f"⚡ **AI Engine:** {engine_status}")
    if not gemini_key_configured:
        st.caption("Tip: Add `GEMINI_API_KEY` in `src/config.py` (or `.env`) to enable Gemini Vision OCR & Cloud AI Coach.")


ai_badge = (
    f'<span class="hero-pill green">✨ Gemini Vision & Coach Ready ({html.escape(GEMINI_MODEL)})</span>'
    if gemini_key_configured
    else '<span class="hero-pill green">⚡ 100% Offline Fast Engine</span>'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <h1 class="hero-title">🎯 {html.escape(APP_TITLE)}</h1>
            <p class="hero-sub">
                Instant 6-dimension ATS scoring, 14-point formatting audit, hybrid TF-IDF + skill-gap job matching,
                custom JD comparison, and actionable XYZ bullet rewrites.
            </p>
            <div class="hero-badges">
                {ai_badge}
                <span class="hero-pill accent">📊 6-Dimension ATS Scoring</span>
                <span class="hero-pill">💼 {len(jobs_catalog)} Curated Tech Roles</span>
                <span class="hero-pill">📄 HTML / MD / JSON Export</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not resume_text.strip():
    st.info("👈 Upload a resume (**PDF, Scanned PDF, DOCX, TXT**), paste your resume text, or choose **Try Sample Resume** in the sidebar to see instant results.")
    st.markdown(
        """
        <div class="feature-grid">
            <div class="feature-box">
                <h4>⚡ Instant ATS Score & Radar</h4>
                <p>Evaluates Contact & Links, Section Completeness, Skills, Quantified Impact, Action Verbs, and Formatting in milliseconds.</p>
            </div>
            <div class="feature-box">
                <h4>💼 Hybrid Job Recommendations</h4>
                <p>Combines 62% weighted skill overlap, 26% TF-IDF cosine similarity, and 12% experience fit across 24 industry roles.</p>
            </div>
            <div class="feature-box">
                <h4>🤖 Gemini + Offline AI Coach</h4>
                <p>Generates recruiter critiques, Google XYZ bullet rewrites, tailored cover letters, and interview prep — plus automatic scanned PDF OCR.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


parsed, analysis, all_matches = cached_run_pipeline(
    resume_text=resume_text,
    filename=resume_filename,
    file_type=resume_file_type,
    page_count=resume_page_count,
    extraction_warning=resume_warning,
)

filtered_matches = [
    m
    for m in all_matches
    if (not selected_domains or m.job["domain"] in selected_domains)
    and (not selected_levels or m.job["level"] in selected_levels)
    and (not selected_modes or m.job["work_mode"] in selected_modes)
    and m.match_score >= min_match_filter
]
best_match = all_matches[0] if all_matches else None

score_hex = (
    "#10b981" if analysis.overall_score >= 80
    else "#6366f1" if analysis.overall_score >= 65
    else "#f59e0b" if analysis.overall_score >= 50
    else "#ef4444"
)
top_domain = best_match.job["domain"] if best_match else "General"
best_role_str = f"{best_match.match_score}%" if best_match else "—"
best_role_sub = f"{best_match.job['title']} · {best_match.job['company']}" if best_match else "No roles matched"

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Overall ATS Score</div>
            <div class="kpi-value" style="color:{score_hex};">{analysis.overall_score}<span style="font-size:1rem;color:#94a3b8;">/100</span></div>
            <div class="kpi-sub">Grade <strong>{html.escape(analysis.grade)}</strong> · {html.escape(parsed.candidate_name)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Skills Extracted</div>
            <div class="kpi-value">{analysis.total_skills_found}</div>
            <div class="kpi-sub">Across {len(analysis.skills_by_category)} categories · Top: {html.escape(top_domain)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Best Role Match</div>
            <div class="kpi-value" style="color:#34d399;">{best_role_str}</div>
            <div class="kpi-sub">{html.escape(best_role_sub)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Quantified Impact</div>
            <div class="kpi-value">{analysis.metrics_count}<span style="font-size:1rem;color:#94a3b8;">/{max(analysis.bullet_count, 1)}</span></div>
            <div class="kpi-sub">{parsed.word_count} words · {parsed.estimated_years_experience:g} yrs est. exp.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

jd_result: Optional[JDComparison] = None

tab_overview, tab_skills, tab_audit, tab_jobs, tab_jd, tab_coach = st.tabs(
    [
        "📊 Overview & ATS",
        "🧠 Skills & Keywords",
        "🔍 Audit & Rewrites",
        f"💼 Job Matches ({len(filtered_matches)})",
        "🎯 Custom JD Matcher",
        "🤖 AI Coach & Export",
    ]
)

with tab_overview:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")
    with col_left:
        st.plotly_chart(build_ats_gauge(analysis.overall_score, analysis.grade), use_container_width=True)
        st.plotly_chart(build_radar_chart(analysis), use_container_width=True)

    with col_right:
        bars_html = []
        for cat in analysis.category_scores:
            c_col = "#10b981" if cat.score >= 80 else "#6366f1" if cat.score >= 60 else "#f59e0b" if cat.score >= 45 else "#ef4444"
            bars_html.append(
                f'<div class="cat-item"><div class="cat-top">'
                f'<span><strong>{html.escape(cat.name)}</strong> <span style="color:#64748b;">({cat.weight}% weight)</span></span>'
                f'<strong style="color:{c_col};">{cat.score}/100</strong></div>'
                f'<div class="cat-track"><div class="cat-fill" style="width:{cat.score}%;background:{c_col};"></div></div>'
                f'<div class="cat-note">{html.escape(cat.summary)}</div></div>'
            )
        st.markdown(
            f'<div class="glass-card"><div class="card-heading">6-Dimension Score Breakdown</div>{"".join(bars_html)}</div>',
            unsafe_allow_html=True,
        )

        contact_badges = [
            ("Email", parsed.email),
            ("Phone", parsed.phone),
            ("LinkedIn", parsed.linkedin),
            ("GitHub", parsed.github),
            ("Portfolio", parsed.portfolio_url),
        ]
        badge_html = []
        for label, val in contact_badges:
            if val:
                badge_html.append(f'<span class="chip ok">✓ {label}: {html.escape(val)}</span>')
            elif label != "Portfolio":
                badge_html.append(f'<span class="chip miss">✕ {label}: Missing</span>')
        edu_text = ", ".join(parsed.education_levels) if parsed.education_levels else "Not detected"
        secs_text = ", ".join(s.title() for s in parsed.sections_found.keys()) or "None detected"

        st.markdown(
            f'<div class="glass-card"><div class="card-heading">Parsed Candidate Profile</div>'
            f'<div class="chip-wrap">{"".join(badge_html)}</div>'
            f'<div style="margin-top:12px;font-size:0.86rem;color:#cbd5e1;">'
            f'<strong>Education:</strong> {html.escape(edu_text)} &nbsp;·&nbsp; '
            f'<strong>Sections Found:</strong> {html.escape(secs_text)}</div></div>',
            unsafe_allow_html=True,
        )

    s_col, f_col = st.columns(2, gap="large")
    passed_checks = [c for c in analysis.formatting_checks if c.status == "PASS"]
    high_tips = [t for t in analysis.tips if t.priority == "High"] or analysis.tips[:4]
    with s_col:
        items = "".join(
            f"<li style='margin-bottom:6px;'><strong>{html.escape(c.title)}:</strong> {html.escape(c.detail)}</li>"
            for c in passed_checks[:5]
        )
        st.markdown(
            f'<div class="glass-card"><div class="card-heading">✅ Top Resume Strengths ({len(passed_checks)} Passed Checks)</div>'
            f'<ul style="margin:0;padding-left:18px;color:#cbd5e1;font-size:0.88rem;">{items or "<li>Baseline text parsed cleanly.</li>"}</ul></div>',
            unsafe_allow_html=True,
        )
    with f_col:
        items = "".join(
            f"<li style='margin-bottom:6px;'><strong>[{html.escape(t.priority)}] {html.escape(t.title)}:</strong> {html.escape(t.recommendation)}</li>"
            for t in high_tips[:5]
        )
        st.markdown(
            f'<div class="glass-card"><div class="card-heading">🚀 Highest-Impact Next Fixes</div>'
            f'<ul style="margin:0;padding-left:18px;color:#cbd5e1;font-size:0.88rem;">{items or "<li>Strong ATS readiness — focus on tailoring to each JD!</li>"}</ul></div>',
            unsafe_allow_html=True,
        )

with tab_skills:
    if analysis.skills_by_category:
        sk_left, sk_right = st.columns([1.05, 1.15], gap="large")
        with sk_left:
            st.markdown("#### Skills by Domain Category")
            st.plotly_chart(build_skill_bar_chart(analysis.skills_by_category), use_container_width=True)
            if analysis.top_keywords:
                st.markdown("#### Top Resume Keywords")
                kw_chips = "".join(
                    f'<span class="chip neutral">{html.escape(k)} <strong style="margin-left:5px;color:#a5b4fc;">×{cnt}</strong></span>'
                    for k, cnt in analysis.top_keywords[:16]
                )
                st.markdown(f'<div class="glass-card"><div class="chip-wrap">{kw_chips}</div></div>', unsafe_allow_html=True)

        with sk_right:
            st.markdown("#### Extracted Standardized Skills")
            blocks = []
            for cat_name, skills in analysis.skills_by_category.items():
                chips = "".join(f'<span class="chip">{html.escape(s)}</span>' for s in skills)
                blocks.append(
                    f'<div class="glass-card" style="padding:14px 18px;margin-bottom:11px;">'
                    f'<div style="font-size:0.82rem;text-transform:uppercase;letter-spacing:0.05em;color:#a5b4fc;font-weight:700;margin-bottom:6px;">'
                    f'{html.escape(cat_name)} ({len(skills)})</div><div class="chip-wrap">{chips}</div></div>'
                )
            st.markdown("".join(blocks), unsafe_allow_html=True)

            gap_freq: Dict[str, int] = {}
            for m in all_matches[:6]:
                for sk in m.missing_required:
                    gap_freq[sk] = gap_freq.get(sk, 0) + 1
            if gap_freq:
                top_gaps = sorted(gap_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
                gap_chips = "".join(f'<span class="chip miss">+ {html.escape(sk)} ({cnt} top roles)</span>' for sk, cnt in top_gaps)
                st.markdown(
                    f'<div class="glass-card"><div class="card-heading">🎯 High-Value Skill Gaps (Across Top 6 Roles)</div>'
                    f'<div class="chip-wrap">{gap_chips}</div></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.warning("No standardized technical or soft skills were detected. Add a clear `TECHNICAL SKILLS` section listing your tools, languages, and frameworks.")

with tab_audit:
    pass_n = sum(1 for c in analysis.formatting_checks if c.status == "PASS")
    warn_n = sum(1 for c in analysis.formatting_checks if c.status == "WARN")
    fail_n = sum(1 for c in analysis.formatting_checks if c.status == "FAIL")

    f1, f2 = st.columns([1.05, 1.15], gap="large")
    with f1:
        st.markdown(f"#### 14-Point ATS Formatting Audit &nbsp; (`{pass_n}` Pass · `{warn_n}` Warn · `{fail_n}` Fail)")
        audit_filter = st.radio(
            "Filter checks",
            ["All", "FAIL", "WARN", "PASS"],
            horizontal=True,
            label_visibility="collapsed",
        )
        shown_checks = [c for c in analysis.formatting_checks if audit_filter == "All" or c.status == audit_filter]
        rows = []
        for chk in shown_checks:
            rows.append(
                f'<div class="audit-row"><span class="status-badge status-{chk.status}">{chk.status}</span>'
                f'<div><div style="font-weight:700;color:#f8fafc;font-size:0.9rem;">{html.escape(chk.title)} '
                f'<span style="color:#64748b;font-weight:500;font-size:0.78rem;">· {html.escape(chk.category)}</span></div>'
                f'<div style="color:#cbd5e1;font-size:0.83rem;margin-top:2px;">{html.escape(chk.detail)}</div></div></div>'
            )
        st.markdown("".join(rows) or "<p style='color:#94a3b8;'>No checks match this filter.</p>", unsafe_allow_html=True)

    with f2:
        st.markdown(f"#### Prioritized Actionable Improvements ({len(analysis.tips)})")
        if analysis.tips:
            tip_blocks = []
            for tip in analysis.tips:
                prio_cls = "miss" if tip.priority == "High" else "warn" if tip.priority == "Medium" else "ok"
                ex_html = ""
                if tip.example_before and tip.example_after:
                    ex_html = (
                        f'<div class="tip-ex">'
                        f'<div style="color:#fca5a5;"><strong>Before:</strong> {html.escape(tip.example_before)}</div>'
                        f'<div style="color:#6ee7b7;margin-top:4px;"><strong>After:</strong> {html.escape(tip.example_after)}</div></div>'
                    )
                tip_blocks.append(
                    f'<div class="tip-card {tip.priority}"><div class="tip-head">'
                    f'<span class="chip {prio_cls}" style="padding:2px 9px;font-size:0.72rem;">{html.escape(tip.priority)}</span>'
                    f'<span>{html.escape(tip.title)}</span>'
                    f'<span style="color:#64748b;font-size:0.78rem;font-weight:500;">· {html.escape(tip.category)}</span></div>'
                    f'<div style="color:#cbd5e1;font-size:0.86rem;">{html.escape(tip.recommendation)}</div>{ex_html}</div>'
                )
            st.markdown("".join(tip_blocks), unsafe_allow_html=True)
        else:
            st.success("Outstanding — zero critical formatting or phrasing issues detected!")

    with st.expander("📄 Inspect Extracted Raw Resume Text"):
        st.code(parsed.raw_text, language="text")

with tab_jobs:
    if not filtered_matches:
        st.warning("No jobs match the current sidebar filters. Lower the Minimum Match % slider or select more domains/levels.")
    else:
        st.markdown("#### Top Matching Roles (Hybrid: 62% Skill Overlap + 26% TF-IDF Similarity + 12% Experience Fit)")
        st.plotly_chart(build_jobs_bar_chart(filtered_matches), use_container_width=True)

        for rank, m in enumerate(filtered_matches, 1):
            j = m.job
            m_cls = "match-high" if m.match_score >= 75 else "match-mid" if m.match_score >= 55 else "match-low"
            req_ok = "".join(f'<span class="chip ok">✓ {html.escape(s)}</span>' for s in m.matched_required)
            req_miss = "".join(f'<span class="chip miss">+ {html.escape(s)}</span>' for s in m.missing_required)
            pref_ok = "".join(f'<span class="chip">{html.escape(s)}</span>' for s in m.matched_preferred)
            st.markdown(
                f'<div class="job-card"><div class="job-top"><div>'
                f'<div class="job-title">#{rank} &nbsp;{html.escape(j["title"])} · <span style="color:#818cf8;">{html.escape(j["company"])}</span></div>'
                f'<div class="job-meta">📍 {html.escape(j["location"])} &nbsp;·&nbsp; 🏢 {html.escape(j["domain"])} &nbsp;·&nbsp; '
                f'🎓 {html.escape(j["level"])} ({j.get("min_years", 0)}+ yrs) &nbsp;·&nbsp; 💰 {html.escape(j.get("salary_range", "Competitive"))}</div></div>'
                f'<span class="match-pill {m_cls}">{m.match_score}% Match</span></div>'
                f'<p style="color:#cbd5e1;font-size:0.87rem;margin:10px 0 12px 0;">{html.escape(j["description"])}</p>'
                f'<div style="display:flex;flex-wrap:wrap;gap:14px;font-size:0.81rem;color:#94a3b8;margin-bottom:10px;">'
                f'<span><strong>Skill Score:</strong> {m.skill_score}%</span>'
                f'<span><strong>TF-IDF Similarity:</strong> {m.tfidf_score}%</span>'
                f'<span><strong>Experience Fit:</strong> {html.escape(m.experience_fit)}</span></div>'
                f'<div class="chip-wrap">{req_ok}{req_miss}{pref_ok}</div></div>',
                unsafe_allow_html=True,
            )

with tab_jd:
    st.markdown("#### Compare Your Resume Against Any Target Job Description")
    jd_input = st.text_area(
        "Paste Job Description",
        height=180,
        placeholder="Paste a real job posting here (requirements, responsibilities, tech stack)...",
    )
    if jd_input.strip():
        jd_result = cached_jd_compare(parsed.raw_text, tuple(analysis.all_skills), jd_input.strip())
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall JD Match", f"{jd_result.overall_match}%")
        c2.metric("Skill Alignment", f"{jd_result.skill_match}%")
        c3.metric("TF-IDF Text Similarity", f"{jd_result.tfidf_similarity}%")

        jl, jr = st.columns(2, gap="large")
        with jl:
            ok_chips = "".join(f'<span class="chip ok">✓ {html.escape(s)}</span>' for s in jd_result.matched_skills)
            kw_chips = "".join(f'<span class="chip neutral">{html.escape(k)}</span>' for k in jd_result.matched_keywords[:12])
            st.markdown(
                f'<div class="glass-card"><div class="card-heading">✅ Matched Skills ({len(jd_result.matched_skills)})</div>'
                f'<div class="chip-wrap">{ok_chips or "<span style=color:#94a3b8>No taxonomy skills matched yet.</span>"}</div>'
                f'<div style="margin-top:14px;font-size:0.82rem;color:#94a3b8;font-weight:700;">MATCHED KEYWORDS</div>'
                f'<div class="chip-wrap">{kw_chips or "<span style=color:#94a3b8>None</span>"}</div></div>',
                unsafe_allow_html=True,
            )
        with jr:
            miss_chips = "".join(f'<span class="chip miss">+ {html.escape(s)}</span>' for s in jd_result.missing_skills)
            mkw_chips = "".join(f'<span class="chip warn">{html.escape(k)}</span>' for k in jd_result.missing_keywords[:12])
            st.markdown(
                f'<div class="glass-card"><div class="card-heading">⚠️ Missing Skills ({len(jd_result.missing_skills)})</div>'
                f'<div class="chip-wrap">{miss_chips or "<span class=chip ok>All detected JD skills covered!</span>"}</div>'
                f'<div style="margin-top:14px;font-size:0.82rem;color:#94a3b8;font-weight:700;">MISSING JD KEYWORDS</div>'
                f'<div class="chip-wrap">{mkw_chips or "<span style=color:#94a3b8>None</span>"}</div></div>',
                unsafe_allow_html=True,
            )
        if jd_result.tailoring_tips:
            st.markdown("#### Tailoring Action Plan")
            for tip in jd_result.tailoring_tips:
                st.markdown(f"- {tip}")

with tab_coach:
    st.markdown("#### AI Career Coach & Multi-Format Report Exports")
    role_options = [f"{m.job['title']} — {m.job['company']}" for m in all_matches[:10]]
    col_a, col_b = st.columns([1.15, 1.0], gap="medium")
    with col_a:
        coach_mode = st.selectbox(
            "Coaching Mode",
            [
                "Deep ATS Critique & Action Plan",
                "Rewrite Weak Bullets (XYZ Format)",
                "Tailored Cover Letter",
                "Interview Prep Kit",
            ],
        )
    with col_b:
        selected_role = st.selectbox("Target Role Context", role_options if role_options else ["Data Analyst / Data Scientist"])

    custom_note = st.text_input(
        "Optional Focus Note",
        placeholder="e.g., Applying for a Data Analytics internship, emphasize Python & Power BI projects",
    )

    matched_job_obj = next(
        (m for m in all_matches if f"{m.job['title']} — {m.job['company']}" == selected_role),
        best_match,
    )
    missing_for_coach = matched_job_obj.missing_required if matched_job_obj else []
    matched_for_coach = matched_job_obj.matched_required if matched_job_obj else analysis.all_skills[:6]

    engine_choices = ["Gemini AI Coach (Cloud)", "Offline Fast Coach (Instant)"] if gemini_key_configured else ["Offline Fast Coach (Instant)"]
    chosen_engine = st.radio("Engine", engine_choices, horizontal=True)

    if st.button("✨ Generate Detailed Coaching Output", type="primary", use_container_width=True):
        if chosen_engine.startswith("Gemini"):
            resume_hash = hashlib.sha256(parsed.raw_text.encode("utf-8")).hexdigest()[:16]
            with st.spinner(f"Running Gemini ({GEMINI_MODEL})..."):
                try:
                    output_md, used_model = cached_ai_coach(
                        mode=coach_mode,
                        resume_hash=resume_hash,
                        resume_text=parsed.raw_text,
                        ats_score=analysis.overall_score,
                        target_role=selected_role,
                        missing_skills=tuple(missing_for_coach),
                        custom_note=custom_note,
                    )
                    st.caption(f"Generated with `{used_model}`")
                    st.markdown(output_md)
                except Exception as exc:
                    st.error(f"Gemini request failed: {exc}")
                    st.info("Showing Instant Offline Career Coach fallback below:")
                    st.markdown(
                        run_local_coach(
                            mode=coach_mode,
                            parsed=parsed,
                            analysis=analysis,
                            target_role=selected_role,
                            missing_skills=missing_for_coach,
                            matched_skills=matched_for_coach,
                            custom_note=custom_note,
                        )
                    )
        else:
            st.markdown(
                run_local_coach(
                    mode=coach_mode,
                    parsed=parsed,
                    analysis=analysis,
                    target_role=selected_role,
                    missing_skills=missing_for_coach,
                    matched_skills=matched_for_coach,
                    custom_note=custom_note,
                )
            )

    st.divider()
    st.markdown("#### 📥 Download Complete Analysis Reports")
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in parsed.candidate_name.lower()).strip("_") or "candidate"

    html_rep = generate_html_report(parsed, analysis, all_matches, jd_result)
    md_rep = generate_markdown_report(parsed, analysis, all_matches, jd_result)
    json_rep = generate_json_report(parsed, analysis, all_matches, jd_result)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "🌐 Styled HTML Report (Print-to-PDF)",
            data=html_rep.encode("utf-8"),
            file_name=f"resume_report_{safe_slug}.html",
            mime="text/html",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "📝 Markdown Report (.md)",
            data=md_rep.encode("utf-8"),
            file_name=f"resume_report_{safe_slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "🧩 Structured JSON (.json)",
            data=json_rep.encode("utf-8"),
            file_name=f"resume_report_{safe_slug}.json",
            mime="application/json",
            use_container_width=True,
        )
