"""Application configuration — add your Gemini API key in code or via .env (never shown in UI)."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

# ==============================================================================
# ADD YOUR GEMINI API KEY HERE (kept in code, never exposed in the UI)
# Tip: Clear this or move it to .env before pushing to a public GitHub repo.
# ==============================================================================
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()

# Fast multimodal Gemini model (supports text + scanned image-only PDFs)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

APP_TITLE: str = "AI Resume Analyzer & Job Recommendation System"
APP_VERSION: str = "2.0 Pro"


def get_gemini_api_key() -> str:
    """Return configured Gemini API key (empty string if placeholder or unset)."""
    key = (GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")).strip()
    if key in {"", "YOUR_GEMINI_API_KEY_HERE", "your_gemini_api_key_here"}:
        return ""
    return key
