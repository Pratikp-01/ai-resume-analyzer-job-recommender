"""Automated tests for the AI Resume Analyzer and Job Recommendation System."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer import analyze_resume, extract_skills, load_skill_taxonomy
from src.local_coach import run_local_coach
from src.matcher import compare_with_job_description, load_jobs, recommend_jobs
from src.parser import extract_text_from_bytes, parse_resume_text
from src.report import generate_json_report, generate_markdown_report


class TestResumePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(ROOT / "data" / "sample_resumes.json", "r", encoding="utf-8") as f:
            cls.samples = json.load(f)
        cls.taxonomy = load_skill_taxonomy()
        cls.jobs = load_jobs()

    def test_strong_vs_weak_ats_scores(self) -> None:
        strong_parsed = parse_resume_text(self.samples["Senior Data Scientist (Strong ATS)"])
        weak_parsed = parse_resume_text(self.samples["Entry-Level Resume (Needs ATS Polish)"])

        strong = analyze_resume(strong_parsed, self.taxonomy)
        weak = analyze_resume(weak_parsed, self.taxonomy)

        self.assertGreater(strong.overall_score, 78, f"Expected strong score > 78, got {strong.overall_score}")
        self.assertLess(weak.overall_score, 55, f"Expected weak score < 55, got {weak.overall_score}")
        self.assertGreater(strong.overall_score, weak.overall_score + 25)
        self.assertGreater(len(weak.tips), 3)
        self.assertIn("Stuff I Know", weak.non_standard_headers)
        self.assertGreater(weak.first_person_count, 0)
        self.assertTrue(len(weak.weak_phrases_found) > 0)

    def test_skill_extraction_no_false_positives(self) -> None:
        text = "Experienced manager focused on great customer growth, career development, and good communication."
        _, skills = extract_skills(text, self.taxonomy)
        self.assertNotIn("Go", skills)
        self.assertNotIn("R", skills)
        self.assertNotIn("C", skills)
        self.assertIn("Communication", skills)

    def test_skill_extraction_symbols_and_aliases(self) -> None:
        text = "Tech Stack: Python, C++, C#, k8s, sklearn, NodeJS, ReactJS, Postgres, Golang, R, PyTorch."
        _, skills = extract_skills(text, self.taxonomy)
        for expected in ["Python", "C++", "C#", "Kubernetes", "Scikit-learn", "Node.js", "React", "PostgreSQL", "Go", "R", "PyTorch"]:
            self.assertIn(expected, skills, f"Expected skill '{expected}' in {skills}")

    def test_job_recommendations_relevance(self) -> None:
        ds_parsed = parse_resume_text(self.samples["Senior Data Scientist (Strong ATS)"])
        ds_analysis = analyze_resume(ds_parsed, self.taxonomy)
        ds_matches = recommend_jobs(ds_parsed.raw_text, ds_analysis.all_skills, ds_parsed.estimated_years_experience, self.jobs)
        top_ds_domains = [m.job["domain"] for m in ds_matches[:3]]
        self.assertTrue(all(d == "Data & AI" for d in top_ds_domains), f"Unexpected top domains: {top_ds_domains}")

        fs_parsed = parse_resume_text(self.samples["Full Stack Developer (Mid-Level)"])
        fs_analysis = analyze_resume(fs_parsed, self.taxonomy)
        fs_matches = recommend_jobs(fs_parsed.raw_text, fs_analysis.all_skills, fs_parsed.estimated_years_experience, self.jobs)
        top_fs_titles = [m.job["title"] for m in fs_matches[:2]]
        self.assertTrue(
            any("Full Stack" in t for t in top_fs_titles),
            f"Expected a Full Stack role in top 2, got {top_fs_titles}",
        )

    def test_custom_jd_comparison(self) -> None:
        ds_parsed = parse_resume_text(self.samples["Senior Data Scientist (Strong ATS)"])
        ds_analysis = analyze_resume(ds_parsed, self.taxonomy)
        jd = "Hiring Data Scientist with Python, SQL, Machine Learning, PyTorch, Kubernetes, and Terraform."
        comp = compare_with_job_description(ds_parsed.raw_text, ds_analysis.all_skills, jd)
        self.assertIn("Python", comp.matched_skills)
        self.assertIn("Kubernetes", comp.missing_skills)
        self.assertIn("Terraform", comp.missing_skills)
        self.assertGreater(comp.overall_match, 40)

    def test_reports_and_txt_extraction(self) -> None:
        raw = self.samples["Full Stack Developer (Mid-Level)"].encode("utf-8")
        text, ext, _, _ = extract_text_from_bytes(raw, "maya.txt")
        self.assertEqual(ext, "txt")
        parsed = parse_resume_text(text, filename="maya.txt")
        analysis = analyze_resume(parsed, self.taxonomy)
        matches = recommend_jobs(parsed.raw_text, analysis.all_skills, parsed.estimated_years_experience, self.jobs)
        md = generate_markdown_report(parsed, analysis, matches)
        js = generate_json_report(parsed, analysis, matches)
        self.assertIn("ATS Score Breakdown", md)
        data = json.loads(js)
        self.assertEqual(data["ats_analysis"]["overall_score"], analysis.overall_score)
        self.assertTrue(len(data["job_recommendations"]) > 0)

    def test_docx_extraction_roundtrip(self) -> None:
        import io
        import docx

        doc = docx.Document()
        doc.add_paragraph("Jane Doe")
        doc.add_paragraph("jane.doe@example.com | +1 555 234 5678")
        doc.add_paragraph("Skills")
        doc.add_paragraph("Python, FastAPI, Docker, SQL")
        buf = io.BytesIO()
        doc.save(buf)

        text, ext, _, warning = extract_text_from_bytes(buf.getvalue(), "jane.docx")
        self.assertEqual(ext, "docx")
        self.assertIsNone(warning)
        self.assertIn("Jane Doe", text)
        self.assertIn("FastAPI", text)

    def test_offline_local_coach_all_modes(self) -> None:
        parsed = parse_resume_text(self.samples["Entry-Level Resume (Needs ATS Polish)"])
        analysis = analyze_resume(parsed, self.taxonomy)
        modes = [
            "Deep ATS Critique & Action Plan",
            "Rewrite Weak Bullets (XYZ Format)",
            "Tailored Cover Letter",
            "Interview Prep Kit",
        ]
        for mode in modes:
            out = run_local_coach(
                mode=mode,
                parsed=parsed,
                analysis=analysis,
                target_role="Graduate Software Engineer — LaunchPad Digital",
                missing_skills=["Git", "Problem Solving"],
                matched_skills=["Python", "SQL"],
            )
            self.assertTrue(len(out) > 150, f"Output too short for mode: {mode}")
            self.assertIn("locally", out.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
