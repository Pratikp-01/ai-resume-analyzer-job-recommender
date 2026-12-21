"""100% offline rule-based + NLP career coach (no API key or internet required)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from src.analyzer import ACTION_VERBS, ResumeAnalysis, WEAK_PHRASES
from src.parser import ParsedResume


SKILL_STUDY_TIPS: Dict[str, str] = {
    "Docker": "Containerize one existing project with a multi-stage `Dockerfile` and push it to GitHub.",
    "Kubernetes": "Deploy a 2-service app locally using `kind` or `minikube` with Deployment, Service, and HPA manifests.",
    "AWS": "Practice S3, Lambda, EC2, and IAM by hosting a small API or static dashboard on the free tier.",
    "Azure": "Deploy a web app or Function on Azure and document the CI/CD pipeline via GitHub Actions.",
    "GCP": "Build a demo service on Cloud Run and connect it to BigQuery or Cloud Storage.",
    "IBM Cloud": "Explore IBM SkillsBuild labs on OpenShift, Watson Assistant, or watsonx.ai prompt workflows.",
    "Terraform": "Write a minimal Terraform module to provision a VPC, storage bucket, and compute instance.",
    "CI/CD": "Add a GitHub Actions workflow that runs lint, unit tests, and Docker build on every pull request.",
    "SQL": "Master JOINs, CTEs, window functions (`ROW_NUMBER`, `LAG`, `RANK`), and query indexing on sample datasets.",
    "PostgreSQL": "Design a normalized schema with foreign keys, indexes, and EXPLAIN ANALYZE optimization notes.",
    "FastAPI": "Wrap a Python model or script in a FastAPI REST service with Pydantic validation and Swagger docs.",
    "REST APIs": "Design versioned CRUD endpoints with proper status codes, pagination, auth, and OpenAPI docs.",
    "PyTorch": "Train and evaluate a compact classification/NLP model with a reproducible training loop and saved checkpoint.",
    "TensorFlow": "Build a Keras model pipeline with callbacks, validation metrics, and TensorBoard logging.",
    "Deep Learning": "Implement one end-to-end neural network project comparing baseline vs. regularized performance.",
    "LLMs & GenAI": "Build a grounded Q&A prototype with prompt evaluation tests, guardrails, and structured JSON output.",
    "RAG": "Combine document chunking, embeddings, FAISS/Chroma retrieval, and citation grounding on a custom PDF set.",
    "LangChain": "Orchestrate a small multi-step retrieval chain with evaluation cases and latency logging.",
    "Transformers": "Fine-tune or evaluate a pretrained Hugging Face model on a public classification or NER benchmark.",
    "MLOps": "Track experiments with MLflow, version data/models, and add drift/latency monitoring checks.",
    "Apache Spark": "Build a PySpark ETL notebook aggregating a multi-million-row CSV/Parquet dataset.",
    "Airflow": "Create a scheduled DAG with retries, task dependencies, and data-quality assertions.",
    "Tableau": "Publish an interactive KPI dashboard on Tableau Public highlighting trends and executive takeaways.",
    "Power BI": "Build a star-schema report with DAX measures and clear drill-through storytelling.",
    "React": "Ship a responsive multi-view app using hooks, state management, reusable components, and API integration.",
    "TypeScript": "Migrate a JavaScript module to strict TypeScript with typed API contracts and DTO interfaces.",
    "Next.js": "Build an SSR/SSG dashboard with App Router, server actions, and Lighthouse > 90.",
    "Node.js": "Create a modular Express/Fastify REST API with JWT auth, validation, and integration tests.",
    "Git": "Maintain clean feature branches, meaningful commits, pull request descriptions, and a strong README.",
    "Unit Testing": "Add `pytest` or `Jest` suites covering happy paths, edge cases, and regression fixes (>80% coverage).",
    "Data Visualization": "Replace raw tables with purposeful charts (annotated trends, baselines, and callouts).",
    "Statistics": "Demonstrate A/B testing, confidence intervals, p-values, and regression assumptions on real data.",
    "Problem Solving": "Document your debugging method, trade-offs, and root-cause analysis in project case studies.",
    "Communication": "Summarize technical projects in 2 sentences: business problem, approach, and measurable result.",
}

TECH_INTERVIEW_QUESTIONS: Dict[str, str] = {
    "Python": "How do you profile and optimize a slow Python data-processing pipeline (generators, vectorization, concurrency)?",
    "SQL": "Explain the difference between `WHERE` and `HAVING`, and give an example where a window function beats a self-join.",
    "Machine Learning": "How do you prevent data leakage during feature engineering, cross-validation, and hyperparameter tuning?",
    "Deep Learning": "When your neural network overfits small training data, what regularization steps do you try first and why?",
    "NLP": "Compare TF-IDF cosine similarity vs. dense embeddings for semantic matching — when is each preferable?",
    "LLMs & GenAI": "How would you evaluate hallucination rate, latency, and cost in a production LLM application?",
    "RAG": "How do chunk size, overlap, metadata filters, and reranking affect RAG retrieval quality?",
    "PyTorch": "Walk through a training loop in PyTorch — why do we call `optimizer.zero_grad()` and `model.eval()`?",
    "Docker": "How do you shrink a Docker image size and avoid leaking secrets inside image layers?",
    "Kubernetes": "What happens step-by-step when a Pod fails its readiness probe vs. its liveness probe?",
    "AWS": "How would you design a least-privilege IAM setup for an application reading from S3 and writing logs?",
    "React": "What causes unnecessary re-renders in React, and how do you diagnose and fix them cleanly?",
    "TypeScript": "Explain the difference between `type`, `interface`, and `unknown` vs. `any` in TypeScript.",
    "Node.js": "How does the Node.js event loop handle async I/O vs. CPU-bound work, and how do you avoid blocking it?",
    "FastAPI": "How does FastAPI leverage Pydantic and async endpoints, and when should a route be `def` instead of `async def`?",
    "PostgreSQL": "How would you diagnose a slow PostgreSQL query using `EXPLAIN ANALYZE` and choose the right index?",
    "Power BI": "Explain the difference between calculated columns and DAX measures in terms of storage and filter context.",
    "Tableau": "When would you use an Extract instead of a Live connection, and how do LOD expressions help?",
    "Git": "Compare `git merge` and `git rebase` — when should you avoid rebasing?",
    "CI/CD": "What automated quality gates would you put in a CI/CD pipeline before deploying to production?",
    "Statistics": "How do you choose sample size and avoid peeking bias when running an A/B test?",
    "REST APIs": "How do you design idempotent API endpoints, pagination, and consistent error payloads?",
    "Spring Boot": "How does dependency injection work in Spring Boot, and how do you structure layered services for testability?",
    "Cybersecurity": "Walk through how you would triage a suspicious login spike detected in SIEM logs.",
    "Automation Testing": "How do you reduce flaky end-to-end tests in Playwright or Selenium suites?",
    "Figma": "How do you hand off reusable design tokens and edge-case states cleanly to frontend engineers?",
    "Product Management": "How do you prioritize between fixing technical debt, reducing churn, and launching a requested enterprise feature?",
}

WEAK_START_MAP: List[Tuple[str, str]] = [
    ("i was responsible for helping with", "Streamlined"),
    ("i was responsible for", "Owned and delivered"),
    ("responsible for", "Managed"),
    ("i worked on making", "Built"),
    ("i worked on", "Developed"),
    ("worked on", "Implemented"),
    ("helped with", "Supported and executed"),
    ("assisted senior developer in", "Collaborated with senior engineers to"),
    ("assisted in", "Contributed to"),
    ("i attended", "Participated in"),
    ("made a simple", "Developed a"),
    ("made a", "Built a"),
    ("did ", "Executed "),
]


def _extract_candidate_sentences(text: str) -> List[str]:
    """Pull realistic experience/project bullet candidates from resume text."""
    results: List[str] = []
    for raw in text.splitlines():
        line = re.sub(r"^(?:[-•*▪◦▸‣–—]|\d+\.)\s+", "", raw.strip()).strip()
        if len(line.split()) < 5:
            continue
        # Skip likely headers, contact lines, or plain skill label rows
        if "@" in line or "linkedin.com" in line.lower() or "github.com" in line.lower():
            continue
        if line.isupper() or re.match(r"^(languages|skills|tools|frontend|backend|data|ml\s*&\s*ai)\s*:", line, re.I):
            continue
        if line.count("|") >= 2:
            continue
        results.append(line)
    return results


def _weakness_score(line: str) -> Tuple[int, List[str]]:
    lower = line.lower()
    reasons: List[str] = []
    score = 0

    for phrase in WEAK_PHRASES:
        if phrase in lower:
            score += 3
            reasons.append(f"contains passive/cliché phrase `{phrase}`")
            break
    if re.search(r"\b(?:I|my|me|myself)\b", line):
        score += 3
        reasons.append("uses first-person pronoun (`I`/`my`/`me`)")
    if not re.search(r"\d+%|\$\s?\d+|₹\s?\d+|\b\d+\+?\b", line):
        score += 2
        reasons.append("missing quantified metric/outcome")
    first_word = re.sub(r"[^a-zA-Z\-]", "", line.split()[0]).lower() if line.split() else ""
    if first_word not in ACTION_VERBS:
        score += 2
        reasons.append("does not start with a strong action verb")
    if re.search(r"\b(some|small|simple|stuff|things|a lot)\b", lower):
        score += 2
        reasons.append("uses vague filler words")
    return score, reasons


def _rewrite_sentence_xyz(line: str, target_role: str) -> str:
    cleaned = line.strip().rstrip(".")
    lower = cleaned.lower()

    rewritten = cleaned
    replaced = False
    for prefix, strong_verb in WEAK_START_MAP:
        if lower.startswith(prefix):
            tail = cleaned[len(prefix) :].strip()
            rewritten = f"{strong_verb} {tail}"
            replaced = True
            break

    if not replaced:
        # Remove leading first-person pronoun
        rewritten = re.sub(r"^(?:I\s+)", "", rewritten)
        # Swap vague qualifiers
        rewritten = re.sub(r"\bsome\s+", "", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bsimple\s+", "responsive ", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\bsmall\s+", "targeted ", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\ba lot about\s+", "hands-on practices in ", rewritten, flags=re.IGNORECASE)
        first_word = re.sub(r"[^a-zA-Z\-]", "", rewritten.split()[0]).lower() if rewritten.split() else ""
        if first_word not in ACTION_VERBS:
            rewritten = f"Delivered {rewritten[0].lower() + rewritten[1:]}" if len(rewritten) > 1 else rewritten

    rewritten = re.sub(r"\s+", " ", rewritten).strip()
    rewritten = rewritten[0].upper() + rewritten[1:] if rewritten else rewritten

    has_metric = bool(re.search(r"\d+%|\$\s?\d+|₹\s?\d+|\b\d+\s*(?:users|hours|records|requests|defects|reports|weeks|days|x)\b", rewritten, re.I))
    if not has_metric:
        if re.search(r"excel|sheet|report|dashboard", rewritten, re.I):
            rewritten += ", saving [X] hours/week and improving reporting accuracy by [Y%]"
        elif re.search(r"bug|defect|test|fix", rewritten, re.I):
            rewritten += ", resolving [X+] issues and lowering regression defects by [Y%]"
        elif re.search(r"website|page|portal|frontend|ui|html|css|react", rewritten, re.I):
            rewritten += ", serving [X+] users and improving page load/task speed by [Y%]"
        elif re.search(r"model|ml|ai|nlp|rag|data|sql|pipeline", rewritten, re.I):
            rewritten += ", improving [accuracy/latency] by [X%] across [Y+] records"
        else:
            rewritten += ", achieving [X% measurable improvement] relevant to " + (target_role or "the target team")

    return rewritten + "."


def _build_improved_summary(
    parsed: ParsedResume,
    analysis: ResumeAnalysis,
    target_role: str,
) -> str:
    years_str = (
        f"with {parsed.estimated_years_experience:g}+ years of experience"
        if parsed.estimated_years_experience >= 1
        else "with hands-on academic and project experience"
    )
    top_skills = analysis.all_skills[:6]
    skills_str = ", ".join(top_skills) if top_skills else "modern software and data technologies"
    edu_str = parsed.education_levels[0] if parsed.education_levels else "relevant technical background"
    role_label = target_role or "Software / Data Professional"

    if analysis.quantified_bullets:
        impact_clause = "Proven track record delivering measurable outcomes through clean engineering, analytics, and cross-functional collaboration."
    else:
        impact_clause = "Focused on translating business requirements into reliable, measurable technical solutions (add 1 real metric here, e.g., 'improving turnaround by [X%]')."

    return (
        f"> **{role_label}** {years_str} and a {edu_str} foundation. "
        f"Proficient in **{skills_str}**. {impact_clause}"
    )


def _split_role_and_company(target_role: str) -> Tuple[str, str]:
    if " — " in target_role:
        role, company = target_role.split(" — ", 1)
        return role.strip(), company.strip()
    if " at " in target_role:
        role, company = target_role.split(" at ", 1)
        return role.strip(), company.strip()
    return target_role.strip() or "this role", "your organization"


def run_local_coach(
    mode: str,
    parsed: ParsedResume,
    analysis: ResumeAnalysis,
    target_role: str = "",
    missing_skills: Optional[List[str]] = None,
    matched_skills: Optional[List[str]] = None,
    custom_note: str = "",
) -> str:
    """Generate rich, tailored career coaching completely offline with no API key."""
    missing = missing_skills or []
    matched = matched_skills or analysis.all_skills[:6]
    role_name, company_name = _split_role_and_company(target_role)
    note_line = f"\n> **Your Focus Note:** {custom_note}\n" if custom_note.strip() else ""

    if mode == "Deep ATS Critique & Action Plan":
        strengths: List[str] = []
        if analysis.total_skills_found >= 10:
            strengths.append(f"Strong technical keyword breadth (**{analysis.total_skills_found} standardized skills** across {len(analysis.skills_by_category)} domains).")
        if analysis.metrics_count >= 3:
            strengths.append(f"Good evidence of impact (**{analysis.metrics_count} quantified achievements** detected).")
        if parsed.email and parsed.phone and (parsed.linkedin or parsed.github):
            strengths.append("Complete, ATS-friendly contact header with verifiable profile links.")
        if analysis.action_verb_count >= 6:
            strengths.append(f"Confident writing style featuring **{analysis.action_verb_count} strong action verbs**.")
        if "experience" in parsed.sections_found and "education" in parsed.sections_found and "skills" in parsed.sections_found:
            strengths.append("Clear core resume hierarchy (Experience, Education, and Skills are all parsable).")
        while len(strengths) < 3:
            strengths.append("Clean readable plain-text foundation that can be rapidly upgraded for ATS screening.")

        fixes = [
            f"**[{t.priority}] {t.title}:** {t.recommendation}"
            for t in analysis.tips[:5]
        ]
        if not fixes:
            fixes.append("Tailor the top 2 experience bullets and Skills ordering directly to each target job description.")

        impression = (
            f"At **{analysis.overall_score}/100 ({analysis.grade})**, this resume reads as "
            + (
                "recruiter-ready with strong scannability, solid skills density, and credible impact."
                if analysis.overall_score >= 80
                else "a solid baseline that needs targeted keyword alignment and stronger quantified proof to stand out."
                if analysis.overall_score >= 60
                else "an early draft that is likely getting filtered down by ATS parsers due to missing structure, weak phrasing, or unquantified bullets."
            )
            + f" For **{role_name}** at **{company_name}**, prioritizing the fixes below will deliver the fastest interview-callback lift."
        )

        roadmap_lines = []
        for s in missing[:6]:
            tip = SKILL_STUDY_TIPS.get(s, f"Build a small, well-documented mini-project demonstrating **{s}** and add it to GitHub & your Projects section.")
            roadmap_lines.append(f"- **{s}:** {tip}")
        if not roadmap_lines:
            roadmap_lines.append("- No major skill gaps detected against the selected target role — focus on depth, system design trade-offs, and quantified impact!")

        return "\n".join(
            [
                f"### Offline ATS Critique & Action Plan — {role_name}",
                note_line,
                "#### 1. Recruiter First Impression",
                impression,
                "",
                "#### 2. Top 3 Strengths",
                *[f"- {s}" for s in strengths[:3]],
                "",
                "#### 3. Top 5 Highest-Impact Fixes",
                *[f"{i}. {fx}" for i, fx in enumerate(fixes, 1)],
                "",
                "#### 4. Suggested Professional Summary (Copy-Ready)",
                _build_improved_summary(parsed, analysis, role_name),
                "",
                "#### 5. Skill-Gap Roadmap",
                *roadmap_lines,
                "",
                "*Generated 100% locally using deterministic NLP analysis — zero API key or external data sharing.*",
            ]
        )

    if mode == "Rewrite Weak Bullets (XYZ Format)":
        sentences = _extract_candidate_sentences(parsed.raw_text)
        scored = [(s, *_weakness_score(s)) for s in sentences]
        scored.sort(key=lambda item: item[1], reverse=True)
        selected = [item for item in scored if item[1] > 0][:5]
        if not selected:
            selected = scored[:4]

        blocks: List[str] = [
            f"### Offline XYZ Bullet Rewriter — {role_name}",
            "Using Google's **XYZ formula**: *Accomplished [X] as measured by [Y], by doing [Z].* "
            "Replace `[X]` / `[Y%]` placeholders with your real numbers so every claim stays honest.",
            note_line,
        ]
        if not selected:
            blocks.append("No experience or project lines were detected. Add bullet points under **Experience** or **Projects** to rewrite them.")
        else:
            for idx, (orig, _, reasons) in enumerate(selected, 1):
                after = _rewrite_sentence_xyz(orig, role_name)
                reason_txt = "; ".join(reasons) if reasons else "good baseline — tighten with a concrete metric"
                blocks.extend(
                    [
                        f"#### Bullet {idx}",
                        f"- **Why flag it:** {reason_txt}",
                        f"- **Before:** {orig}",
                        f"- **After (XYZ draft):** {after}",
                        "",
                    ]
                )
        blocks.append("*Generated 100% locally — swap bracketed placeholders with your exact metrics before sending.*")
        return "\n".join(blocks)

    if mode == "Tailored Cover Letter":
        top_matched = ", ".join(matched[:5]) if matched else ", ".join(analysis.all_skills[:5]) or "software and analytical skills"
        best_proof = (
            analysis.quantified_bullets[0]
            if analysis.quantified_bullets
            else "delivering hands-on technical projects from initial requirements through testing and presentation"
        )
        years_phrase = (
            f"over {parsed.estimated_years_experience:g} years of experience"
            if parsed.estimated_years_experience >= 1
            else "strong foundational project and academic experience"
        )
        edu_phrase = f"holding a {parsed.education_levels[0]} background" if parsed.education_levels else "bringing strong practical training"
        gap_sentence = (
            f"While I am actively deepening my hands-on depth in {missing[0]}"
            + (f" and {missing[1]}" if len(missing) > 1 else "")
            + ", my track record shows I ramp quickly on adjacent tools and focus on measurable outcomes."
            if missing
            else "My background aligns closely with the core technical expectations of this position."
        )
        focus_sentence = f" In particular, {custom_note.strip().rstrip('.')}." if custom_note.strip() else ""
        contact_line = " | ".join(x for x in [parsed.email, parsed.phone, parsed.linkedin] if x)

        return "\n".join(
            [
                f"### Draft Cover Letter — {role_name} at {company_name}",
                "",
                "Dear Hiring Team,",
                "",
                f"I am excited to apply for the **{role_name}** role at **{company_name}**. "
                f"With {years_phrase} and {edu_phrase}, I specialize in **{top_matched}** — turning complex technical challenges into clear, reliable results.{focus_sentence}",
                "",
                f"One highlight that reflects how I work: {best_proof.rstrip('.')}. "
                "I bring clean execution habits, thoughtful documentation, and strong collaboration with both technical peers and stakeholders.",
                "",
                f"{gap_sentence} I would welcome the opportunity to contribute to **{company_name}** and discuss how my projects and problem-solving approach can support your team's goals.",
                "",
                "Thank you for your time and consideration.",
                "",
                "Best regards,  ",
                f"**{parsed.candidate_name}**  ",
                f"{contact_line}" if contact_line else "",
                "",
                "*Generated 100% locally — personalize the opening hook with one company-specific detail before submitting.*",
            ]
        ).strip()

    # Interview Prep Kit
    tech_qs: List[str] = []
    for sk in matched + analysis.all_skills:
        q = TECH_INTERVIEW_QUESTIONS.get(sk)
        if q and f"**{sk}:** {q}" not in tech_qs:
            tech_qs.append(f"**{sk}:** {q}")
        if len(tech_qs) >= 5:
            break
    while len(tech_qs) < 5:
        tech_qs.append(
            f"**Project Deep-Dive ({role_name}):** Walk through the architecture, biggest bottleneck, and trade-offs of your favorite project."
        )

    gap_qs: List[str] = []
    for sk in missing[:2]:
        tip = SKILL_STUDY_TIPS.get(sk, f"Share an adjacent tool you know well and explain how you'd get productive with {sk} in your first 30 days.")
        gap_qs.append(
            f"- **Skill Gap — {sk}:** *\"You have limited production experience listed with {sk}. How would you ramp up quickly?\"*\n"
            f"  - **Response angle:** Acknowledge honestly, connect to your closest skill, and reference a concrete step: {tip}"
        )
    if not gap_qs:
        gap_qs.append(
            "- **Stretch Question:** *\"Which area of this role do you expect to learn the most in during your first 90 days?\"*\n"
            "  - **Response angle:** Pick one high-leverage area (e.g., scale, observability, or domain context) and outline a structured 30-60-90 learning plan."
        )

    return "\n".join(
        [
            f"### Offline Interview Prep Kit — {role_name}",
            note_line,
            "#### 1. 5 Likely Technical / Domain Questions",
            *[f"{i}. {q}" for i, q in enumerate(tech_qs, 1)],
            "",
            "#### 2. 3 Behavioral Questions (STAR Format)",
            "1. **Impact & Ownership:** *\"Tell me about a time you improved a slow, manual, or broken process.\"* "
            "→ **Angle:** Quantify the before/after metric and explain why your approach worked.",
            "2. **Debugging & Ambiguity:** *\"Describe a difficult bug or uncertain requirement you faced and how you resolved it.\"* "
            "→ **Angle:** Highlight systematic root-cause analysis, communication, and follow-up prevention.",
            "3. **Collaboration & Trade-offs:** *\"Share a time you disagreed with a teammate or stakeholder on a technical choice.\"* "
            "→ **Angle:** Show how you evaluated evidence, stayed objective, and aligned on the best outcome.",
            "",
            "#### 3. Skill-Gap Questions & How to Answer",
            *gap_qs,
            "",
            "*Generated 100% locally — zero API key required.*",
        ]
    )
