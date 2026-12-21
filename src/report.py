"""Exportable Markdown and JSON report generators."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from typing import List, Optional

from src.analyzer import ResumeAnalysis
from src.matcher import JDComparison, JobMatch
from src.parser import ParsedResume


def generate_markdown_report(
    parsed: ParsedResume,
    analysis: ResumeAnalysis,
    matches: List[JobMatch],
    jd_comparison: Optional[JDComparison] = None,
) -> str:
    """Create a clean, comprehensive Markdown resume analysis report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# AI Resume Analysis Report — {parsed.candidate_name}",
        f"*Generated on {timestamp} | File: `{parsed.filename}`*",
        "",
        "## Executive Summary",
        f"- **Overall ATS Score:** **{analysis.overall_score} / 100** (Grade: **{analysis.grade}**)",
        f"- **Word Count:** {parsed.word_count} words",
        f"- **Estimated Experience:** {parsed.estimated_years_experience:g} years",
        f"- **Education Detected:** {', '.join(parsed.education_levels) if parsed.education_levels else 'Not detected'}",
        f"- **Total Skills Extracted:** {analysis.total_skills_found}",
        f"- **Quantified Bullets:** {analysis.metrics_count} / {max(analysis.bullet_count, 1)} bullet lines",
        "",
        "## ATS Score Breakdown",
        "| Category | Score | Weight | Notes |",
        "|---|---:|---:|---|",
    ]
    for cat in analysis.category_scores:
        lines.append(f"| {cat.name} | {cat.score}/100 | {cat.weight}% | {cat.summary} |")

    lines.extend(["", "## Contact Information"])
    lines.append(f"- Email: {parsed.email or 'Missing'}")
    lines.append(f"- Phone: {parsed.phone or 'Missing'}")
    lines.append(f"- LinkedIn: {parsed.linkedin or 'Missing'}")
    lines.append(f"- GitHub: {parsed.github or 'Missing'}")
    if parsed.portfolio_url:
        lines.append(f"- Portfolio: {parsed.portfolio_url}")

    lines.extend(["", "## Extracted Skills"])
    if analysis.skills_by_category:
        for cat_name, skills in analysis.skills_by_category.items():
            lines.append(f"- **{cat_name}:** {', '.join(skills)}")
    else:
        lines.append("- No standardized technical or soft skills matched.")

    lines.extend(["", "## Formatting & ATS Checks"])
    for chk in analysis.formatting_checks:
        badge = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}.get(chk.status, chk.status)
        lines.append(f"- {badge} **{chk.title}:** {chk.detail}")

    lines.extend(["", "## Prioritized Actionable Tips"])
    if analysis.tips:
        for idx, tip in enumerate(analysis.tips, 1):
            lines.append(f"### {idx}. [{tip.priority}] {tip.title} ({tip.category})")
            lines.append(f"{tip.recommendation}")
            if tip.example_before and tip.example_after:
                lines.append(f"- *Before:* {tip.example_before}")
                lines.append(f"- *After:* {tip.example_after}")
            lines.append("")
    else:
        lines.append("Great job — no critical issues detected!")

    lines.extend(["## Top Recommended Jobs"])
    lines.append("| Rank | Role | Company | Match % | Skills Score | TF-IDF | Missing Required |")
    lines.append("|---:|---|---|---:|---:|---:|---|")
    for rank, m in enumerate(matches[:10], 1):
        missing = ", ".join(m.missing_required[:4]) if m.missing_required else "None"
        lines.append(
            f"| {rank} | {m.job['title']} | {m.job['company']} | **{m.match_score}%** | "
            f"{m.skill_score}% | {m.tfidf_score}% | {missing} |"
        )

    if jd_comparison:
        lines.extend(
            [
                "",
                "## Custom Job Description Comparison",
                f"- **Overall JD Match:** **{jd_comparison.overall_match}%**",
                f"- **Skill Match:** {jd_comparison.skill_match}%",
                f"- **Text Similarity (TF-IDF):** {jd_comparison.tfidf_similarity}%",
                f"- **Matched Skills:** {', '.join(jd_comparison.matched_skills) or 'None'}",
                f"- **Missing Skills:** {', '.join(jd_comparison.missing_skills) or 'None'}",
                f"- **Top Missing Keywords:** {', '.join(jd_comparison.missing_keywords[:12]) or 'None'}",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def generate_json_report(
    parsed: ParsedResume,
    analysis: ResumeAnalysis,
    matches: List[JobMatch],
    jd_comparison: Optional[JDComparison] = None,
) -> str:
    """Serialize analysis results to structured JSON."""
    payload = {
        "generated_at": datetime.now().isoformat(),
        "resume": {
            "filename": parsed.filename,
            "file_type": parsed.file_type,
            "word_count": parsed.word_count,
            "page_count": parsed.page_count,
            "candidate_name": parsed.candidate_name,
            "email": parsed.email,
            "phone": parsed.phone,
            "linkedin": parsed.linkedin,
            "github": parsed.github,
            "portfolio_url": parsed.portfolio_url,
            "education_levels": parsed.education_levels,
            "estimated_years_experience": parsed.estimated_years_experience,
            "sections_found": list(parsed.sections_found.keys()),
        },
        "ats_analysis": {
            "overall_score": analysis.overall_score,
            "grade": analysis.grade,
            "total_skills_found": analysis.total_skills_found,
            "skills_by_category": analysis.skills_by_category,
            "bullet_count": analysis.bullet_count,
            "metrics_count": analysis.metrics_count,
            "action_verb_count": analysis.action_verb_count,
            "weak_phrases_found": analysis.weak_phrases_found,
            "first_person_count": analysis.first_person_count,
            "category_scores": [asdict(c) for c in analysis.category_scores],
            "formatting_checks": [asdict(c) for c in analysis.formatting_checks],
            "tips": [asdict(t) for t in analysis.tips],
        },
        "job_recommendations": [
            {
                "id": m.job["id"],
                "title": m.job["title"],
                "company": m.job["company"],
                "domain": m.job["domain"],
                "level": m.job["level"],
                "work_mode": m.job["work_mode"],
                "match_score": m.match_score,
                "skill_score": m.skill_score,
                "tfidf_score": m.tfidf_score,
                "experience_fit": m.experience_fit,
                "matched_required": m.matched_required,
                "missing_required": m.missing_required,
                "matched_preferred": m.matched_preferred,
                "missing_preferred": m.missing_preferred,
            }
            for m in matches
        ],
    }
    if jd_comparison:
        payload["custom_jd_comparison"] = asdict(jd_comparison)
    return json.dumps(payload, indent=2)


def generate_html_report(
    parsed: ParsedResume,
    analysis: ResumeAnalysis,
    matches: List[JobMatch],
    jd_comparison: Optional[JDComparison] = None,
) -> str:
    """Create a polished, responsive standalone HTML report ready for browser viewing or Print-to-PDF."""
    import html as _html

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    score_color = (
        "#10b981" if analysis.overall_score >= 80
        else "#f59e0b" if analysis.overall_score >= 60
        else "#ef4444"
    )

    cat_rows = []
    for cat in analysis.category_scores:
        bar_c = "#10b981" if cat.score >= 80 else "#6366f1" if cat.score >= 60 else "#f59e0b"
        cat_rows.append(
            f'<div class="cat-row">'
            f'<div class="cat-head"><span>{_html.escape(cat.name)} <small>({cat.weight}% weight)</small></span>'
            f'<strong>{cat.score}/100</strong></div>'
            f'<div class="bar-bg"><div class="bar-fill" style="width:{cat.score}%;background:{bar_c};"></div></div>'
            f'<p class="muted">{_html.escape(cat.summary)}</p></div>'
        )

    skill_blocks = []
    for cat_name, skills in analysis.skills_by_category.items():
        chips = "".join(f'<span class="chip">{_html.escape(s)}</span>' for s in skills)
        skill_blocks.append(f'<div class="skill-group"><h4>{_html.escape(cat_name)}</h4><div>{chips}</div></div>')

    job_rows = []
    for idx, m in enumerate(matches[:8], 1):
        missing = ", ".join(m.missing_required[:4]) if m.missing_required else "All required matched"
        job_rows.append(
            f'<tr><td>#{idx}</td>'
            f'<td><strong>{_html.escape(m.job["title"])}</strong><br><small>{_html.escape(m.job["company"])} · {_html.escape(m.job["location"])}</small></td>'
            f'<td><span class="badge">{m.match_score}%</span></td>'
            f'<td>{m.skill_score}%</td><td>{m.tfidf_score}%</td>'
            f'<td>{_html.escape(missing)}</td></tr>'
        )

    tip_cards = []
    for tip in analysis.tips[:8]:
        prio_cls = tip.priority.lower()
        ex_html = ""
        if tip.example_before and tip.example_after:
            ex_html = (
                f'<div class="ex-box"><div><strong>Before:</strong> {_html.escape(tip.example_before)}</div>'
                f'<div><strong>After:</strong> {_html.escape(tip.example_after)}</div></div>'
            )
        tip_cards.append(
            f'<div class="tip-card {prio_cls}">'
            f'<div class="tip-title"><span class="prio {prio_cls}">{_html.escape(tip.priority)}</span> {_html.escape(tip.title)}</div>'
            f'<p>{_html.escape(tip.recommendation)}</p>{ex_html}</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ATS Resume Report — {_html.escape(parsed.candidate_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 32px 20px; line-height: 1.55; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #1e1b4b, #0f172a 55%, #0c4a6e); border: 1px solid rgba(148,163,184,0.2); border-radius: 18px; padding: 28px 32px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 20px; }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 26px; color: #fff; }}
  .score-ring {{ text-align: center; background: rgba(15,23,42,0.75); border: 2px solid {score_color}; border-radius: 16px; padding: 14px 24px; min-width: 130px; }}
  .score-val {{ font-size: 36px; font-weight: 800; color: {score_color}; line-height: 1; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: #111827; border: 1px solid #1f2937; border-radius: 14px; padding: 16px; }}
  .kpi small {{ color: #94a3b8; text-transform: uppercase; letter-spacing: .05em; font-size: 11px; }}
  .kpi div {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 16px; padding: 22px 24px; margin-bottom: 20px; }}
  h2 {{ margin-top: 0; font-size: 18px; color: #f8fafc; border-bottom: 1px solid #1f2937; padding-bottom: 10px; }}
  .cat-row {{ margin-bottom: 14px; }}
  .cat-head {{ display: flex; justify-content: space-between; margin-bottom: 6px; font-size: 14px; }}
  .bar-bg {{ height: 9px; background: #1e293b; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .muted {{ color: #94a3b8; font-size: 13px; margin: 5px 0 0 0; }}
  .skill-group {{ margin-bottom: 12px; }}
  .skill-group h4 {{ margin: 0 0 6px 0; font-size: 13px; color: #a5b4fc; text-transform: uppercase; letter-spacing: .04em; }}
  .chip {{ display: inline-block; background: rgba(99,102,241,0.16); border: 1px solid rgba(99,102,241,0.35); color: #e0e7ff; padding: 4px 10px; border-radius: 999px; font-size: 12px; margin: 3px 5px 3px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #1f2937; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .badge {{ background: rgba(16,185,129,0.18); color: #34d399; padding: 3px 9px; border-radius: 999px; font-weight: 700; }}
  .tip-card {{ background: #0f172a; border-left: 4px solid #6366f1; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }}
  .tip-card.high {{ border-left-color: #ef4444; }}
  .tip-card.medium {{ border-left-color: #f59e0b; }}
  .tip-title {{ font-weight: 700; margin-bottom: 6px; }}
  .prio {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; margin-right: 6px; text-transform: uppercase; }}
  .prio.high {{ background: rgba(239,68,68,0.2); color: #fca5a5; }}
  .prio.medium {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
  .prio.low {{ background: rgba(56,189,248,0.2); color: #7dd3fc; }}
  .ex-box {{ background: #111827; padding: 10px 12px; border-radius: 8px; font-size: 12.5px; color: #cbd5e1; margin-top: 8px; }}
  @media print {{ body {{ background: #fff; color: #0f172a; }} .card, .kpi, .tip-card {{ background: #fff; border-color: #cbd5e1; }} .hero {{ background: #1e293b; color: #fff; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <div>
      <h1>AI Resume Analysis Report — {_html.escape(parsed.candidate_name)}</h1>
      <div class="muted">File: {_html.escape(parsed.filename)} · Generated: {timestamp}</div>
      <div class="muted">{_html.escape(parsed.email or 'Email missing')} · {_html.escape(parsed.phone or 'Phone missing')}</div>
    </div>
    <div class="score-ring">
      <div class="score-val">{analysis.overall_score}</div>
      <div class="muted">ATS Score · Grade <strong>{_html.escape(analysis.grade)}</strong></div>
    </div>
  </div>
  <div class="grid">
    <div class="kpi"><small>Skills Extracted</small><div>{analysis.total_skills_found}</div></div>
    <div class="kpi"><small>Estimated Experience</small><div>{parsed.estimated_years_experience:g} yrs</div></div>
    <div class="kpi"><small>Quantified Bullets</small><div>{analysis.metrics_count} / {max(analysis.bullet_count, 1)}</div></div>
    <div class="kpi"><small>Word Count</small><div>{parsed.word_count}</div></div>
  </div>
  <div class="card"><h2>6-Dimension ATS Breakdown</h2>{"".join(cat_rows)}</div>
  <div class="card"><h2>Extracted Skill Taxonomy</h2>{"".join(skill_blocks) or "<p class='muted'>No standardized skills detected.</p>"}</div>
  <div class="card"><h2>Top Recommended Roles</h2><table><thead><tr><th>#</th><th>Role & Company</th><th>Match</th><th>Skills</th><th>TF-IDF</th><th>Missing Required</th></tr></thead><tbody>{"".join(job_rows)}</tbody></table></div>
  <div class="card"><h2>Prioritized Actionable Improvements</h2>{"".join(tip_cards) or "<p class='muted'>No critical issues detected.</p>"}</div>
</div>
</body>
</html>"""
