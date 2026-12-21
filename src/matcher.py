"""Hybrid job recommendation and custom JD comparison engine using TF-IDF + skill overlap."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.analyzer import STOPWORDS, extract_skills, load_skill_taxonomy


@dataclass
class JobMatch:
    job: Dict[str, Any]
    match_score: int
    skill_score: int
    tfidf_score: int
    experience_fit: str
    matched_required: List[str]
    missing_required: List[str]
    matched_preferred: List[str]
    missing_preferred: List[str]


@dataclass
class JDComparison:
    overall_match: int
    skill_match: int
    tfidf_similarity: int
    matched_skills: List[str]
    missing_skills: List[str]
    matched_keywords: List[str]
    missing_keywords: List[str]
    tailoring_tips: List[str]


def load_jobs(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "jobs.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _job_to_document(job: Dict[str, Any]) -> str:
    req = " ".join(job.get("required_skills", []))
    pref = " ".join(job.get("preferred_skills", []))
    # Lightly repeat title & required skills to reflect hiring priority
    return f"{job['title']} {job['title']} {job['domain']} {req} {req} {pref} {job['description']}"


def _experience_fit(candidate_years: float, min_years: float) -> Tuple[str, float]:
    if candidate_years >= min_years:
        if candidate_years >= min_years + 3 and min_years == 0:
            return "Above Level", 0.85
        return "Strong Fit", 1.0
    gap = min_years - candidate_years
    if gap <= 1.2:
        return "Stretch Fit", 0.78
    return "Under-experienced", 0.55


def recommend_jobs(
    resume_text: str,
    resume_skills: List[str],
    candidate_years: float = 0.0,
    jobs: Optional[List[Dict[str, Any]]] = None,
    domains: Optional[List[str]] = None,
    levels: Optional[List[str]] = None,
    work_modes: Optional[List[str]] = None,
    top_n: int = 15,
) -> List[JobMatch]:
    """Rank jobs using hybrid required/preferred skill overlap, TF-IDF similarity, and experience fit."""
    if jobs is None:
        jobs = load_jobs()

    filtered = [
        j
        for j in jobs
        if (not domains or j["domain"] in domains)
        and (not levels or j["level"] in levels)
        and (not work_modes or j["work_mode"] in work_modes)
    ]
    if not filtered:
        return []

    resume_skill_set: Set[str] = {s.lower() for s in resume_skills}

    docs = [resume_text] + [_job_to_document(j) for j in filtered]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9+#][a-zA-Z0-9+#.\-]*\b",
    )
    tfidf_matrix = vectorizer.fit_transform(docs)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    matches: List[JobMatch] = []
    for job, sim in zip(filtered, similarities):
        req_skills = job.get("required_skills", [])
        pref_skills = job.get("preferred_skills", [])

        matched_req = [s for s in req_skills if s.lower() in resume_skill_set]
        missing_req = [s for s in req_skills if s.lower() not in resume_skill_set]
        matched_pref = [s for s in pref_skills if s.lower() in resume_skill_set]
        missing_pref = [s for s in pref_skills if s.lower() not in resume_skill_set]

        req_ratio = len(matched_req) / len(req_skills) if req_skills else 1.0
        pref_ratio = len(matched_pref) / len(pref_skills) if pref_skills else 1.0
        skill_score_float = (0.75 * req_ratio + 0.25 * pref_ratio) * 100

        # Scale raw TF-IDF cosine similarity (typically 0.05–0.45 for resume vs short JD) to intuitive 0–100
        tfidf_score_float = min(100.0, (float(sim) / 0.42) * 100.0)

        fit_label, fit_factor = _experience_fit(candidate_years, float(job.get("min_years", 0)))

        combined = 0.62 * skill_score_float + 0.26 * tfidf_score_float + 0.12 * (fit_factor * 100.0)
        matches.append(
            JobMatch(
                job=job,
                match_score=int(round(max(0.0, min(100.0, combined)))),
                skill_score=int(round(skill_score_float)),
                tfidf_score=int(round(tfidf_score_float)),
                experience_fit=fit_label,
                matched_required=matched_req,
                missing_required=missing_req,
                matched_preferred=matched_pref,
                missing_preferred=missing_pref,
            )
        )

    matches.sort(key=lambda m: (m.match_score, m.skill_score, m.tfidf_score), reverse=True)
    return matches[:top_n]


def _extract_meaningful_terms(text: str, limit: int = 30) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]{2,}", text.lower())
    freq: Dict[str, int] = {}
    for raw in tokens:
        tok = raw.strip(".-")
        if len(tok) <= 2 or tok in STOPWORDS:
            continue
        freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:limit]]


def compare_with_job_description(
    resume_text: str,
    resume_skills: List[str],
    jd_text: str,
) -> JDComparison:
    """Compare a resume against a pasted target job description."""
    taxonomy = load_skill_taxonomy()
    _, jd_skills = extract_skills(jd_text, taxonomy)

    resume_skill_set = {s.lower() for s in resume_skills}
    matched_skills = [s for s in jd_skills if s.lower() in resume_skill_set]
    missing_skills = [s for s in jd_skills if s.lower() not in resume_skill_set]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9+#][a-zA-Z0-9+#.\-]*\b",
    )
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    raw_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    tfidf_pct = int(round(min(100.0, (raw_sim / 0.45) * 100.0)))

    skill_pct = int(round((len(matched_skills) / len(jd_skills)) * 100)) if jd_skills else tfidf_pct
    overall = int(round(0.60 * skill_pct + 0.40 * tfidf_pct)) if jd_skills else tfidf_pct

    jd_terms = _extract_meaningful_terms(jd_text, limit=32)
    resume_terms = set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]{2,}", resume_text.lower()))
    matched_kw = [t for t in jd_terms if t in resume_terms][:18]
    missing_kw = [t for t in jd_terms if t not in resume_terms][:18]

    tips: List[str] = []
    if missing_skills:
        tips.append(
            f"Add truthful evidence for missing target skills: **{', '.join(missing_skills[:6])}** (in Skills, Experience, or Projects)."
        )
    if missing_kw:
        tips.append(
            f"Mirror key JD terminology naturally in your Summary & bullets: **{', '.join(missing_kw[:6])}**."
        )
    if overall >= 75:
        tips.append("Strong alignment! Tailor your top 2 experience bullets to echo the JD's exact primary outcomes before applying.")
    elif overall >= 50:
        tips.append("Solid baseline match. Reorder your Skills section so matched JD keywords appear first and highlight one closely related project.")
    else:
        tips.append("Low keyword overlap. Consider bridging the biggest missing skills through a focused portfolio project or certification before applying.")

    return JDComparison(
        overall_match=max(0, min(100, overall)),
        skill_match=skill_pct,
        tfidf_similarity=tfidf_pct,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        matched_keywords=matched_kw,
        missing_keywords=missing_kw,
        tailoring_tips=tips,
    )
