"""Gemini AI Coach & Scanned-PDF Vision OCR powered by gemini-3.5-flash-lite."""

from __future__ import annotations

import base64
import os
from typing import List, Optional, Tuple

import requests

from src.config import GEMINI_MODEL, get_gemini_api_key


def get_env_api_key(provider: str = "Gemini") -> str:
    """Lookup configured API key from code config or environment variables."""
    if provider == "Gemini":
        return get_gemini_api_key()
    if provider == "OpenAI":
        return os.getenv("OPENAI_API_KEY", "").strip()
    return ""


def _call_gemini(
    prompt: str,
    api_key: str,
    model: str = GEMINI_MODEL,
    pdf_bytes: Optional[bytes] = None,
    max_tokens: int = 1600,
) -> str:
    """Call Gemini via google-genai SDK when installed, falling back cleanly to REST."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        if pdf_bytes:
            contents = [
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                prompt,
            ]
        else:
            contents = prompt

        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.35,
                max_output_tokens=max_tokens,
            ),
        )
        text = (resp.text or "").strip()
        if text:
            return text
    except ImportError:
        pass
    except Exception as sdk_exc:
        raise RuntimeError(f"Gemini API error: {sdk_exc}") from sdk_exc

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts = []
    if pdf_bytes:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "application/pdf",
                    "data": base64.b64encode(pdf_bytes).decode("ascii"),
                }
            }
        )
    parts.append({"text": prompt})
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": max_tokens},
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=45)
    if resp.status_code != 200:
        try:
            detail = resp.json().get("error", {}).get("message", resp.text[:300])
        except Exception:
            detail = resp.text[:300]
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {detail}")

    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates.")
    out_parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in out_parts).strip()


def extract_text_from_scanned_pdf_with_gemini(
    pdf_bytes: bytes,
    api_key: Optional[str] = None,
    model: str = GEMINI_MODEL,
) -> str:
    """Use Gemini multimodal vision to transcribe an image-only scanned PDF resume."""
    key = (api_key or get_gemini_api_key()).strip()
    if not key:
        raise ValueError("Gemini API key is not configured in src/config.py or .env.")

    ocr_prompt = (
        "Transcribe ALL text from this resume PDF accurately and cleanly in plain text. "
        "Preserve section headings (EDUCATION, EXPERIENCE, SKILLS, PROJECTS, CERTIFICATIONS, etc.), "
        "bullet points (start each bullet with '- '), email, phone, LinkedIn, GitHub, and dates verbatim. "
        "Return ONLY the extracted resume text with no extra commentary or markdown fences."
    )
    return _call_gemini(
        prompt=ocr_prompt,
        api_key=key,
        model=model,
        pdf_bytes=pdf_bytes,
        max_tokens=2200,
    )


def run_ai_coach(
    provider: str,
    api_key: str,
    mode: str,
    resume_text: str,
    ats_score: int,
    target_role: str = "",
    missing_skills: Optional[List[str]] = None,
    custom_note: str = "",
    model: Optional[str] = None,
) -> Tuple[str, str]:
    """Invoke Gemini for tailored, structured ATS coaching and career guidance."""
    key = (api_key or get_gemini_api_key()).strip()
    if not key:
        raise ValueError(
            "Gemini API key not configured. Add GEMINI_API_KEY in src/config.py or .env."
        )

    missing_str = ", ".join(missing_skills[:10]) if missing_skills else "None specified"
    role_str = target_role or "the candidate's best-fit technical role"
    snippet = resume_text[:7000]
    note_str = custom_note or "None"

    if mode == "Deep ATS Critique & Action Plan":
        prompt = (
            f"You are a senior technical recruiter and ATS specialist.\n"
            f"Evaluate this resume (local ATS score: {ats_score}/100) targeting **{role_str}**.\n\n"
            f"Return clean Markdown with these exact sections:\n"
            f"### 1. Recruiter 10-Second Impression\n"
            f"2-3 candid, constructive sentences.\n\n"
            f"### 2. Top 3 Competitive Strengths\n"
            f"Concrete bullets backed by evidence from the resume.\n\n"
            f"### 3. Top 5 High-Impact Fixes (Prioritized)\n"
            f"Specific edits tied directly to lines and sections in this resume.\n\n"
            f"### 4. Upgraded 3-Line Professional Summary\n"
            f"Ready to paste, using ONLY facts present in the resume.\n\n"
            f"### 5. 30-Day Skill-Gap Roadmap\n"
            f"Actionable plan for: {missing_str}\n\n"
            f"Additional context: {note_str}\n\n"
            f"RESUME:\n---\n{snippet}\n---"
        )
    elif mode == "Rewrite Weak Bullets (XYZ Format)":
        prompt = (
            f"Identify the 5 weakest or most generic resume bullets/lines below and rewrite each "
            f"using strong action verbs and Google's XYZ impact formula "
            f"(`Accomplished [X] as measured by [Y], by doing [Z]`).\n"
            f"Use `[X%]` or `[N]` placeholders wherever exact numbers are missing so nothing is fabricated.\n\n"
            f"Format each rewrite cleanly as:\n"
            f"- **Original:** ...\n"
            f"- **Upgraded (XYZ):** ...\n"
            f"- **Why it works:** ...\n\n"
            f"Target role: **{role_str}**\n"
            f"Additional note: {note_str}\n\n"
            f"RESUME:\n---\n{snippet}\n---"
        )
    elif mode == "Tailored Cover Letter":
        prompt = (
            f"Write a concise, natural, high-impact cover letter (220-270 words) tailored for **{role_str}** "
            f"grounded strictly in this resume.\n"
            f"Avoid generic cliches. Highlight 2-3 concrete strengths and show readiness to grow in: {missing_str}.\n\n"
            f"Additional note: {note_str}\n\n"
            f"RESUME:\n---\n{snippet}\n---"
        )
    else:
        prompt = (
            f"Create a focused Interview Prep Kit for **{role_str}** based on this resume.\n\n"
            f"Include:\n"
            f"### 1. 5 Likely Technical & Project Deep-Dive Questions\n"
            f"Directly tied to the candidate's listed skills/projects, with a brief 'What interviewers look for' note under each.\n\n"
            f"### 2. 3 Behavioral Questions (STAR Angles)\n"
            f"With concrete talking-point starters from the resume.\n\n"
            f"### 3. 2 Skill-Gap Questions\n"
            f"Probing: {missing_str} — with honest, confident framing tips.\n\n"
            f"RESUME:\n---\n{snippet}\n---"
        )

    chosen_model = model or GEMINI_MODEL
    return _call_gemini(prompt=prompt, api_key=key, model=chosen_model), chosen_model
