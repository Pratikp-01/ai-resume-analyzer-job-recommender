"""Local NLP Resume Analyzer: skill extraction, ATS score breakdown, formatting checks & actionable tips."""

from __future__ import annotations

from functools import lru_cache
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.parser import ParsedResume


ACTION_VERBS: Set[str] = {
    "accelerated", "achieved", "architected", "automated", "built", "championed",
    "collaborated", "consolidated", "constructed", "created", "cut", "delivered",
    "deployed", "designed", "developed", "devised", "diagnosed", "drove",
    "eliminated", "enabled", "engineered", "enhanced", "established", "evaluated",
    "executed", "expanded", "expedited", "facilitated", "forecasted", "formulated",
    "generated", "implemented", "improved", "increased", "initiated", "innovated",
    "integrated", "introduced", "launched", "led", "lifted", "managed", "mentored",
    "migrated", "modeled", "modernized", "monitored", "negotiated", "optimized",
    "orchestrated", "overhauled", "partnered", "piloted", "pioneered", "planned",
    "presented", "produced", "programmed", "published", "re-architected", "reduced",
    "refactored", "redesigned", "remediated", "resolved", "revamped", "scaled",
    "shipped", "simplified", "spearheaded", "standardized", "streamlined",
    "strengthened", "supervised", "trained", "transformed", "tuned", "unified",
    "upgraded", "validated", "visualized",
}

WEAK_PHRASES: List[str] = [
    "responsible for",
    "worked on",
    "helped with",
    "assisted in",
    "hardworking",
    "hard working",
    "team player",
    "quick learner",
    "fast learner",
    "self-starter",
    "self starter",
    "go-getter",
    "detail oriented",
    "detail-oriented",
    "references available",
    "looking for a challenging",
    "reputed company",
    "dynamic individual",
    "synergy",
    "think outside the box",
    "duties included",
    "tasked with",
    "involved in",
]

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "into", "using", "used", "use", "across", "over",
    "more", "than", "their", "your", "our", "will", "would", "can", "could",
    "should", "been", "being", "about", "also", "such", "other", "all", "any",
    "but", "not", "who", "what", "when", "where", "which", "while", "during",
    "after", "before", "between", "under", "through", "including", "within",
    "like", "some", "make", "made", "very", "just", "most", "many", "much",
    "well", "new", "work", "working", "team", "company", "role", "job",
    "resume", "curriculum", "vitae", "year", "years", "month", "months",
    "present", "current", "jan", "feb", "mar", "apr", "may", "jun", "jul",
    "aug", "sep", "oct", "nov", "dec", "india", "usa", "email", "phone",
}


@dataclass
class CategoryScore:
    name: str
    score: int
    weight: int
    summary: str


@dataclass
class FormattingCheck:
    title: str
    status: str  # PASS | WARN | FAIL
    detail: str
    category: str


@dataclass
class ActionableTip:
    priority: str  # High | Medium | Low
    category: str
    title: str
    recommendation: str
    example_before: Optional[str] = None
    example_after: Optional[str] = None


@dataclass
class ResumeAnalysis:
    overall_score: int
    grade: str
    category_scores: List[CategoryScore]
    formatting_checks: List[FormattingCheck]
    tips: List[ActionableTip]
    skills_by_category: Dict[str, List[str]]
    all_skills: List[str]
    total_skills_found: int
    bullet_count: int
    metrics_count: int
    quantified_bullets: List[str]
    action_verb_count: int
    action_verbs_found: List[str]
    weak_phrases_found: List[str]
    first_person_count: int
    top_keywords: List[Tuple[str, int]] = field(default_factory=list)
    non_standard_headers: List[str] = field(default_factory=list)
    avg_bullet_words: float = 0.0
    date_format_issues: bool = False


@lru_cache(maxsize=4)
def _load_skill_taxonomy_cached(path_str: str) -> Dict[str, Dict[str, List[str]]]:
    with open(path_str, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_skill_taxonomy(path: Optional[Path] = None) -> Dict[str, Dict[str, List[str]]]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "skills.json"
    return _load_skill_taxonomy_cached(str(path))


_RE_SKILL_R = re.compile(r"(?:^|[,;|(/\s])R(?:[,;|)/\s.]|$)")
_RE_SKILL_GO_1 = re.compile(r"\b(?:Golang|Go\s+lang(?:uage)?)\b", re.IGNORECASE)
_RE_SKILL_GO_2 = re.compile(r"(?:[,;|/:\n]\s*)Go(?:\s*[,;|/)\n])")
_RE_SKILL_PY = re.compile(r"\.py\b", re.IGNORECASE)


@lru_cache(maxsize=2048)
def _compile_skill_pattern(alias: str) -> re.Pattern[str]:
    """Compile a boundary-safe regex for short/symbol-heavy skills like C++, C#, R, Go."""
    escaped = re.escape(alias.lower())
    # Lookbehind/lookahead avoids matching inside normal words while handling +, #, ., /
    return re.compile(rf"(?<![a-zA-Z0-9]){escaped}(?![a-zA-Z0-9+#])", re.IGNORECASE)


def extract_skills(
    text: str,
    taxonomy: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> Tuple[Dict[str, List[str]], List[str]]:
    """Extract canonical skills grouped by category from free text."""
    if taxonomy is None:
        taxonomy = load_skill_taxonomy()

    skills_by_category: Dict[str, List[str]] = {}
    all_skills: List[str] = []

    for category, skill_map in taxonomy.items():
        found_in_cat: List[str] = []
        for canonical, aliases in skill_map.items():
            matched = False
            for alias in aliases:
                # Extra guard for single-letter skills like "R" or "C"
                if alias.lower() == "r":
                    if _RE_SKILL_R.search(text):
                        matched = True
                        break
                    continue
                if alias.lower() == "go":
                    if _RE_SKILL_GO_1.search(text) or _RE_SKILL_GO_2.search(text):
                        matched = True
                        break
                    continue
                if alias.lower() == "py":
                    if _RE_SKILL_PY.search(text):
                        matched = True
                        break
                    continue
                if _compile_skill_pattern(alias).search(text):
                    matched = True
                    break
            if matched:
                found_in_cat.append(canonical)
                all_skills.append(canonical)
        if found_in_cat:
            skills_by_category[category] = found_in_cat

    return skills_by_category, all_skills


def _extract_bullets(text: str) -> List[str]:
    bullets: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^(?:[-•*▪◦▸‣–—]|\d+\.)\s+\S+", stripped):
            cleaned = re.sub(r"^(?:[-•*▪◦▸‣–—]|\d+\.)\s+", "", stripped).strip()
            bullets.append(cleaned)
    return bullets


def _score_to_grade(score: int) -> str:
    if score >= 90:
        return "A+"
    if score >= 82:
        return "A"
    if score >= 74:
        return "B+"
    if score >= 65:
        return "B"
    if score >= 55:
        return "C"
    if score >= 45:
        return "D"
    return "Needs Overhaul"


def _extract_top_keywords(text: str, limit: int = 18) -> List[Tuple[str, int]]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]{2,}", text.lower())
    filtered = [t.strip(".-") for t in tokens if t.strip(".-") not in STOPWORDS and len(t.strip(".-")) > 2]
    return Counter(filtered).most_common(limit)


def analyze_resume(
    parsed: ParsedResume,
    taxonomy: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> ResumeAnalysis:
    """Run complete local NLP & ATS evaluation on a parsed resume."""
    text = parsed.raw_text
    text_lower = text.lower()
    skills_by_cat, all_skills = extract_skills(text, taxonomy)
    bullets = _extract_bullets(text)

    # Check experience-section lines when no bullet symbols are used
    exp_lines = [
        ln.strip()
        for ln in parsed.sections_found.get("experience", "").splitlines()
        if len(ln.strip().split()) >= 5
    ]

    # Quantified metrics detection (percentages, currency, multipliers, counts+units)
    metric_pattern = re.compile(
        r"(?:\b\d+(?:\.\d+)?%|\$\s?\d+(?:[.,]\d+)?\s?[kKmMbB]?|\b₹\s?\d+(?:[.,]\d+)?\s?[lLkKcCrR]?|"
        r"\b\d+(?:\.\d+)?x\b|\b\d+\+?\s*(?:users|customers|clients|records|requests|reports|hours|hrs|"
        r"minutes|mins|days|weeks|engineers|analysts|developers|defects|bugs|components|pipelines|"
        r"models|sessions|tickets|projects|sprints|tables|apis|services|percent)\b)",
        re.IGNORECASE,
    )
    candidate_lines = bullets if bullets else exp_lines
    quantified_bullets = [ln for ln in candidate_lines if metric_pattern.search(ln)]
    metrics_count = len(quantified_bullets)

    # Action verbs check
    action_verbs_found_set: Set[str] = set()
    bullets_starting_with_verb = 0
    for ln in candidate_lines:
        first_word = re.sub(r"[^a-zA-Z\-]", "", ln.split()[0]).lower() if ln.split() else ""
        if first_word in ACTION_VERBS:
            bullets_starting_with_verb += 1
            action_verbs_found_set.add(first_word)
    for w in re.findall(r"\b[a-zA-Z\-]+\b", text_lower):
        if w in ACTION_VERBS:
            action_verbs_found_set.add(w)
    action_verbs_found = sorted(action_verbs_found_set)

    # Weak phrases & first-person pronouns
    weak_phrases_found = [p for p in WEAK_PHRASES if re.search(rf"\b{re.escape(p)}\b", text_lower)]
    first_person_matches = re.findall(r"\b(?:I|my|me|myself|mine)\b", text)
    # Avoid flagging common Roman numeral suffixes like "Level I" or "Part I"
    roman_i_count = len(re.findall(r"\b(?:phase|part|level|tier|grade|section|version|vol)\s+I\b", text, re.IGNORECASE))
    first_person_count = max(0, len(first_person_matches) - roman_i_count)

    avg_bullet_words = (
        round(sum(len(b.split()) for b in bullets) / len(bullets), 1) if bullets else 0.0
    )

    # Non-standard section headers
    non_standard_headers = [
        h
        for h in parsed.section_headers_raw
        if any(bad in h.lower() for bad in ("stuff", "things i know", "my info", "bio"))
    ]

    # Date consistency check
    has_month_year = bool(
        re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+20\d{2}\b", text, re.IGNORECASE)
    )
    has_numeric_date = bool(re.search(r"\b(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}\b", text))
    date_format_issues = has_month_year and has_numeric_date

    # Check weird symbols / table pipes
    pipe_count = text.count("|")
    weird_chars = len(re.findall(r"[■□◆◇★☆✓✔✕✖►◄→←↑↓]", text))

    # --- 1. Contact & Links (weight 10) ---
    contact_score = 0
    if parsed.email:
        contact_score += 35
    if parsed.phone:
        contact_score += 25
    if parsed.linkedin:
        contact_score += 20
    if parsed.github or parsed.portfolio_url:
        contact_score += 20
    contact_summary = f"{sum(bool(x) for x in [parsed.email, parsed.phone, parsed.linkedin, parsed.github or parsed.portfolio_url])}/4 key contact fields present"

    # --- 2. Section Completeness (weight 18) ---
    core_sections = {
        "summary": 15,
        "experience": 30,
        "education": 20,
        "skills": 25,
        "projects": 10,
    }
    section_score = sum(pts for sec, pts in core_sections.items() if sec in parsed.sections_found)
    if "certifications" in parsed.sections_found or "achievements" in parsed.sections_found:
        section_score = min(100, section_score + 8)
    if "hobbies" in parsed.sections_found and "certifications" not in parsed.sections_found:
        section_score = max(0, section_score - 5)
    found_core = [s.title() for s in core_sections if s in parsed.sections_found]
    section_summary = f"{len(found_core)}/5 core sections found ({', '.join(found_core) or 'none'})"

    # --- 3. Skills & Keyword Coverage (weight 25) ---
    n_skills = len(all_skills)
    n_cats = len(skills_by_cat)
    if n_skills >= 16:
        skills_score = 96
    elif n_skills >= 12:
        skills_score = 88
    elif n_skills >= 8:
        skills_score = 74
    elif n_skills >= 5:
        skills_score = 55
    elif n_skills >= 2:
        skills_score = 35
    else:
        skills_score = 15
    if n_cats >= 4:
        skills_score = min(100, skills_score + 4)
    skills_summary = f"{n_skills} skills detected across {n_cats} domain categories"

    # --- 4. Experience & Quantified Impact (weight 22) ---
    impact_score = 20
    if "experience" in parsed.sections_found or "projects" in parsed.sections_found:
        impact_score += 20
    if metrics_count >= 6:
        impact_score += 55
    elif metrics_count >= 4:
        impact_score += 45
    elif metrics_count >= 2:
        impact_score += 30
    elif metrics_count == 1:
        impact_score += 15
    if parsed.estimated_years_experience >= 1:
        impact_score += 5
    impact_score = min(100, impact_score)
    impact_summary = f"{metrics_count} quantified achievements detected ({parsed.estimated_years_experience:g} yrs est. exp.)"

    # --- 5. Action Verbs & Writing Quality (weight 12) ---
    writing_score = 35
    verb_ratio = (bullets_starting_with_verb / len(candidate_lines)) if candidate_lines else 0.0
    writing_score += int(min(40, verb_ratio * 45))
    writing_score += int(min(25, len(action_verbs_found) * 2.5))
    writing_score -= min(30, len(weak_phrases_found) * 8)
    writing_score -= min(25, first_person_count * 5)
    writing_score = max(0, min(100, writing_score))
    writing_summary = (
        f"{len(action_verbs_found)} strong verbs, {len(weak_phrases_found)} weak phrases, "
        f"{first_person_count} first-person pronouns"
    )

    # --- 6. Formatting & ATS Readability (weight 13) ---
    format_score = 100
    if parsed.word_count < 180:
        format_score -= 30
    elif parsed.word_count < 300:
        format_score -= 12
    elif parsed.word_count > 1100:
        format_score -= 18
    elif parsed.word_count > 900:
        format_score -= 8
    if len(bullets) == 0:
        format_score -= 22
    elif len(bullets) < 4:
        format_score -= 10
    if non_standard_headers:
        format_score -= 15
    if date_format_issues:
        format_score -= 8
    if weird_chars > 3:
        format_score -= 12
    if avg_bullet_words > 36:
        format_score -= 10
    if parsed.extraction_warning:
        format_score -= 25
    format_score = max(0, min(100, format_score))
    format_summary = f"{parsed.word_count} words, {len(bullets)} bullet points, avg {avg_bullet_words:g} words/bullet"

    category_scores = [
        CategoryScore("Contact & Links", contact_score, 10, contact_summary),
        CategoryScore("Section Completeness", section_score, 18, section_summary),
        CategoryScore("Skills & Keywords", skills_score, 25, skills_summary),
        CategoryScore("Experience & Impact", impact_score, 22, impact_summary),
        CategoryScore("Action Verbs & Tone", writing_score, 12, writing_summary),
        CategoryScore("Formatting & Readability", format_score, 13, format_summary),
    ]

    overall = round(sum(c.score * c.weight for c in category_scores) / 100)
    overall = max(0, min(100, overall))

    # --- Detailed Formatting & ATS Checks ---
    checks: List[FormattingCheck] = []

    if parsed.extraction_warning:
        checks.append(FormattingCheck("PDF Text Extractability", "FAIL", parsed.extraction_warning, "Parsing"))
    else:
        checks.append(
            FormattingCheck(
                "File Text Extractability",
                "PASS",
                f"Clean selectable text extracted from `.{parsed.file_type}` ({parsed.word_count} words).",
                "Parsing",
            )
        )

    if 300 <= parsed.word_count <= 900:
        checks.append(
            FormattingCheck(
                "Resume Length",
                "PASS",
                f"Ideal length ({parsed.word_count} words, ~1–2 pages) for ATS & recruiters.",
                "Formatting",
            )
        )
    elif 180 <= parsed.word_count < 300 or 900 < parsed.word_count <= 1100:
        checks.append(
            FormattingCheck(
                "Resume Length",
                "WARN",
                f"{parsed.word_count} words. Optimal target is 350–850 words (1 page for early career, up to 2 for senior).",
                "Formatting",
            )
        )
    else:
        checks.append(
            FormattingCheck(
                "Resume Length",
                "FAIL",
                f"{parsed.word_count} words is outside the ATS sweet spot (350–850 words).",
                "Formatting",
            )
        )

    if parsed.email and parsed.phone:
        checks.append(
            FormattingCheck("Core Contact Info", "PASS", f"Found email ({parsed.email}) and phone ({parsed.phone}).", "Contact")
        )
    elif parsed.email or parsed.phone:
        missing = "phone number" if not parsed.phone else "email address"
        checks.append(FormattingCheck("Core Contact Info", "WARN", f"Missing {missing} in resume header.", "Contact"))
    else:
        checks.append(FormattingCheck("Core Contact Info", "FAIL", "Both email and phone number are missing.", "Contact"))

    if parsed.linkedin or parsed.github:
        links = [x for x in ["LinkedIn" if parsed.linkedin else None, "GitHub" if parsed.github else None] if x]
        checks.append(FormattingCheck("Professional Links", "PASS", f"Detected: {', '.join(links)}.", "Contact"))
    else:
        checks.append(
            FormattingCheck("Professional Links", "WARN", "Add LinkedIn and/or GitHub URLs to strengthen credibility.", "Contact")
        )

    missing_core = [s.title() for s in ("summary", "experience", "education", "skills") if s not in parsed.sections_found]
    if not missing_core:
        checks.append(
            FormattingCheck("Essential Section Headers", "PASS", "All core ATS sections (Summary, Experience, Education, Skills) detected.", "Structure")
        )
    else:
        status = "WARN" if len(missing_core) == 1 else "FAIL"
        checks.append(
            FormattingCheck(
                "Essential Section Headers",
                status,
                f"Missing standard section header(s): {', '.join(missing_core)}.",
                "Structure",
            )
        )

    if non_standard_headers:
        checks.append(
            FormattingCheck(
                "Standard Header Naming",
                "FAIL",
                f"Non-standard header(s) detected: {', '.join(non_standard_headers)}. ATS parsers look for 'Skills', 'Experience', 'Education'.",
                "Structure",
            )
        )
    else:
        checks.append(
            FormattingCheck("Standard Header Naming", "PASS", "Uses clean, ATS-recognizable section labels.", "Structure")
        )

    if len(bullets) >= 5:
        checks.append(FormattingCheck("Bullet Point Structure", "PASS", f"Uses {len(bullets)} structured bullet points for scannability.", "Formatting"))
    elif len(bullets) >= 2:
        checks.append(FormattingCheck("Bullet Point Structure", "WARN", f"Only {len(bullets)} bullet points detected; use bullets for each role/project.", "Formatting"))
    else:
        checks.append(FormattingCheck("Bullet Point Structure", "FAIL", "No standard bullet points (`-`, `•`, `*`) detected — dense paragraphs hurt ATS & human readability.", "Formatting"))

    if avg_bullet_words == 0 or avg_bullet_words <= 28:
        checks.append(
            FormattingCheck(
                "Bullet Conciseness",
                "PASS",
                f"Average bullet length is {avg_bullet_words:g} words (concise and scannable)." if bullets else "Add concise 12–25 word bullets.",
                "Formatting",
            )
        )
    else:
        checks.append(
            FormattingCheck(
                "Bullet Conciseness",
                "WARN",
                f"Average bullet is {avg_bullet_words:g} words. Aim for 12–25 words per bullet for quick recruiter scanning.",
                "Formatting",
            )
        )

    if metrics_count >= 4:
        checks.append(FormattingCheck("Quantified Achievements", "PASS", f"Strong impact evidence: {metrics_count} quantified bullets found.", "Impact"))
    elif metrics_count >= 1:
        checks.append(FormattingCheck("Quantified Achievements", "WARN", f"Only {metrics_count} quantified metric(s) found. Target 4–8 metrics (%, $, time saved, scale).", "Impact"))
    else:
        checks.append(FormattingCheck("Quantified Achievements", "FAIL", "No numbers/percentages detected in experience bullets. Quantify results to boost interview callbacks.", "Impact"))

    if first_person_count == 0:
        checks.append(FormattingCheck("Third-Person Resume Voice", "PASS", "No first-person pronouns ('I', 'my', 'me') detected.", "Writing"))
    else:
        checks.append(FormattingCheck("Third-Person Resume Voice", "WARN", f"Found {first_person_count} first-person pronoun(s) ('I', 'my', 'me'). Start bullets directly with action verbs.", "Writing"))

    if not weak_phrases_found:
        checks.append(FormattingCheck("Buzzwords & Weak Phrasing", "PASS", "No cliché or passive filler phrases detected.", "Writing"))
    else:
        checks.append(
            FormattingCheck(
                "Buzzwords & Weak Phrasing",
                "WARN",
                f"Found passive/cliché phrase(s): {', '.join(weak_phrases_found[:6])}.",
                "Writing",
            )
        )

    if date_format_issues:
        checks.append(FormattingCheck("Date Formatting Consistency", "WARN", "Mixed date formats detected (e.g., 'Jan 2023' and '01/2023'). Stick to one consistent format.", "Formatting"))
    else:
        checks.append(FormattingCheck("Date Formatting Consistency", "PASS", "Consistent date style across resume entries.", "Formatting"))

    if weird_chars > 3:
        checks.append(FormattingCheck("ATS-Safe Characters", "WARN", f"Found {weird_chars} decorative Unicode symbols that can confuse legacy ATS parsers.", "Formatting"))
    elif pipe_count > 16:
        checks.append(FormattingCheck("ATS-Safe Characters", "WARN", "High number of `|` separators detected — ensure you are not exporting complex multi-column tables.", "Formatting"))
    else:
        checks.append(FormattingCheck("ATS-Safe Characters", "PASS", "Clean character set with low risk of ATS parsing corruption.", "Formatting"))

    if "hobbies" in parsed.sections_found:
        checks.append(FormattingCheck("Relevant Content Focus", "WARN", "Consider replacing 'Hobbies' with 'Certifications', 'Projects', or 'Achievements' to save space.", "Structure"))

    # --- Prioritized Actionable Tips ---
    tips: List[ActionableTip] = []

    if not parsed.email or not parsed.phone:
        tips.append(
            ActionableTip(
                "High",
                "Contact & Links",
                "Complete your contact header",
                "Ensure your email, phone number, city/region, LinkedIn URL, and GitHub/portfolio appear as plain text in the main body (not inside a document header image).",
                "Rahul Verma",
                "Rahul Verma | rahul.verma@email.com | +91 98XXX XXXXX | linkedin.com/in/rahulverma | github.com/rahulverma",
            )
        )

    if non_standard_headers:
        tips.append(
            ActionableTip(
                "High",
                "Structure",
                "Replace creative headers with standard ATS labels",
                f"Rename {', '.join(non_standard_headers)} to standard names like 'Technical Skills' or 'Professional Experience' so ATS parsers map your data correctly.",
                "Stuff I Know",
                "TECHNICAL SKILLS",
            )
        )

    if missing_core:
        tips.append(
            ActionableTip(
                "High",
                "Structure",
                "Add missing core resume sections",
                f"Include clear section headers for: {', '.join(missing_core)}. A short 2–3 line Professional Summary with role keywords boosts ATS relevance.",
            )
        )

    if metrics_count < 3:
        tips.append(
            ActionableTip(
                "High",
                "Experience & Impact",
                "Quantify your accomplishments with the XYZ formula",
                "Use Google's XYZ pattern: 'Accomplished [X] as measured by [Y], by doing [Z]'. Add percentages, latency reductions, revenue impact, or user counts.",
                "I was responsible for helping with website updates.",
                "Streamlined 12+ landing page updates using HTML/CSS and automated checks, cutting publish turnaround time by 35%.",
            )
        )

    if len(bullets) < 3:
        tips.append(
            ActionableTip(
                "High",
                "Formatting",
                "Convert paragraphs into scannable bullet points",
                "Use standard hyphen (`-`) or round bullet (`•`) markers under each role and project. Keep each bullet to 1–2 lines (12–25 words).",
            )
        )

    if n_skills < 8:
        tips.append(
            ActionableTip(
                "High",
                "Skills & Keywords",
                "Expand your Technical Skills section with targeted keywords",
                f"Only {n_skills} standardized skills were detected. Group specific tools, languages, frameworks, and cloud services so recruiters and ATS filters find exact matches.",
                "python, basic sql, ms office",
                "Languages: Python, SQL, JavaScript | Data: Pandas, Excel, Power BI | Tools: Git, REST APIs, Docker",
            )
        )

    if first_person_count > 0:
        tips.append(
            ActionableTip(
                "Medium",
                "Writing Quality",
                "Remove first-person pronouns ('I', 'my', 'me')",
                f"Detected {first_person_count} first-person pronoun(s). Professional resumes imply the subject and lead directly with strong past-tense action verbs.",
                "I worked on making some Excel sheets for sales.",
                "Built automated Excel sales trackers with pivot tables and XLOOKUP, saving 6 hours of manual reporting weekly.",
            )
        )

    if weak_phrases_found:
        tips.append(
            ActionableTip(
                "Medium",
                "Writing Quality",
                "Replace passive or cliché filler phrases",
                f"Swap out {', '.join(weak_phrases_found[:5])} with concrete evidence of skills, technologies, and measurable outcomes.",
                "Hardworking team player and quick learner looking for a challenging job.",
                "Software graduate proficient in Python, SQL, and React with 2 deployed web projects and strong Agile collaboration.",
            )
        )

    if not parsed.linkedin or not parsed.github:
        tips.append(
            ActionableTip(
                "Medium",
                "Contact & Links",
                "Include LinkedIn and GitHub / Portfolio links",
                "Recruiters frequently click through to verify live projects, code quality, and endorsements.",
            )
        )

    if "hobbies" in parsed.sections_found:
        tips.append(
            ActionableTip(
                "Low",
                "Structure",
                "Swap 'Hobbies' for high-value proof",
                "Replace generic hobbies with Certifications (e.g., IBM SkillsBuild, AWS, Google), Hackathons, Open-Source contributions, or Leadership roles.",
            )
        )

    if parsed.word_count < 300:
        tips.append(
            ActionableTip(
                "Medium",
                "Formatting",
                "Add more technical depth & project context",
                f"At {parsed.word_count} words, your resume may appear thin. Expand your Projects section with architecture, tech stack, problem solved, and measurable results.",
            )
        )
    elif parsed.word_count > 950:
        tips.append(
            ActionableTip(
                "Low",
                "Formatting",
                "Trim older or redundant bullets for focus",
                f"At {parsed.word_count} words, tighten older entries and keep the sharpest, most role-relevant achievements near the top.",
            )
        )

    if date_format_issues:
        tips.append(
            ActionableTip(
                "Low",
                "Formatting",
                "Standardize date formatting",
                "Choose one format everywhere (recommended: `MMM YYYY – MMM YYYY`, e.g., `Jan 2023 – Present`) for clean ATS timeline parsing.",
            )
        )

    if avg_bullet_words > 32:
        tips.append(
            ActionableTip(
                "Low",
                "Formatting",
                "Shorten overly long bullets",
                f"Your average bullet is {avg_bullet_words:g} words. Split multi-clause bullets into crisp single-outcome statements under 25 words.",
            )
        )

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    tips.sort(key=lambda t: priority_rank.get(t.priority, 3))

    return ResumeAnalysis(
        overall_score=overall,
        grade=_score_to_grade(overall),
        category_scores=category_scores,
        formatting_checks=checks,
        tips=tips,
        skills_by_category=skills_by_cat,
        all_skills=all_skills,
        total_skills_found=n_skills,
        bullet_count=len(bullets),
        metrics_count=metrics_count,
        quantified_bullets=quantified_bullets,
        action_verb_count=len(action_verbs_found),
        action_verbs_found=action_verbs_found,
        weak_phrases_found=weak_phrases_found,
        first_person_count=first_person_count,
        top_keywords=_extract_top_keywords(text),
        non_standard_headers=non_standard_headers,
        avg_bullet_words=avg_bullet_words,
        date_format_issues=date_format_issues,
    )
