"""Resume parsing and structured metadata extraction (PDF, DOCX, TXT/MD)."""

from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple


SECTION_ALIASES: Dict[str, List[str]] = {
    "summary": [
        "summary",
        "professional summary",
        "executive summary",
        "profile",
        "about me",
        "career summary",
        "objective",
        "career objective",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "internship",
        "internships",
    ],
    "education": [
        "education",
        "academic background",
        "academics",
        "qualifications",
        "educational qualifications",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "competencies",
        "key skills",
        "technologies",
        "tech stack",
        "tools & technologies",
        "tools and technologies",
        "technical arsenal",
        "core strengths",
        "core strengths & edge",
        "core skills",
    ],
    "projects": [
        "projects",
        "personal projects",
        "academic projects",
        "key projects",
        "selected projects",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "licenses",
        "courses",
        "training",
    ],
    "achievements": [
        "achievements",
        "awards",
        "honors",
        "accomplishments",
        "publications",
    ],
    "hobbies": [
        "hobbies",
        "interests",
        "hobbies & interests",
        "extracurricular",
        "extracurricular activities",
    ],
}

DEGREE_PATTERNS = [
    r"\b(ph\.?d\.?|doctorate)\b",
    r"\b(m\.?tech|m\.?s\.?|m\.?sc\.?|m\.?e\.?|mba|mca|master(?:'s)?)\b",
    r"\b(b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc\.?|bca|bba|bachelor(?:'s)?)\b",
    r"\b(diploma|associate(?:'s)?)\b",
]


@dataclass
class ParsedResume:
    raw_text: str
    filename: str = "resume.txt"
    file_type: str = "txt"
    page_count: Optional[int] = None
    word_count: int = 0
    char_count: int = 0
    line_count: int = 0
    candidate_name: str = "Candidate"
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    portfolio_url: Optional[str] = None
    sections_found: Dict[str, str] = field(default_factory=dict)
    section_headers_raw: List[str] = field(default_factory=list)
    education_levels: List[str] = field(default_factory=list)
    estimated_years_experience: float = 0.0
    extraction_warning: Optional[str] = None


def extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, Optional[int], Optional[str]]:
    """Extract text from PDF bytes using available PDF libraries."""
    # 1. pypdf
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        warning = None if text else "PDF appears to be image-based or scanned (no selectable text detected)."
        return text, len(reader.pages), warning
    except ImportError:
        pass
    except Exception as exc:
        last_err = f"pypdf failed: {exc}"
    else:
        last_err = None

    # 2. pdfplumber
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
            text = "\n".join(pages).strip()
            warning = None if text else "PDF appears to be image-based or scanned (no selectable text detected)."
            return text, len(pdf.pages), warning
    except ImportError:
        pass
    except Exception as exc:
        last_err = f"pdfplumber failed: {exc}"

    # 3. PyPDF2
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        warning = None if text else "PDF appears to be image-based or scanned (no selectable text detected)."
        return text, len(reader.pages), warning
    except ImportError:
        pass
    except Exception as exc:
        last_err = f"PyPDF2 failed: {exc}"

    # 4. PyMuPDF (fitz)
    try:
        import fitz

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages = [page.get_text("text") or "" for page in doc]
        text = "\n".join(pages).strip()
        warning = None if text else "PDF appears to be image-based or scanned (no selectable text detected)."
        return text, len(doc), warning
    except ImportError:
        pass
    except Exception as exc:
        last_err = f"PyMuPDF failed: {exc}"

    detail = f" ({last_err})" if last_err else ""
    raise RuntimeError(
        f"No PDF parser library available{detail}. Install `pypdf` via `pip install pypdf`."
    )


def extract_text_from_docx(file_bytes: bytes) -> Tuple[str, Optional[str]]:
    """Extract text from DOCX bytes with python-docx or stdlib XML fallback."""
    try:
        import docx

        document = docx.Document(io.BytesIO(file_bytes))
        lines: List[str] = []
        for para in document.paragraphs:
            if para.text.strip():
                lines.append(para.text)
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines).strip(), None
    except ImportError:
        pass
    except Exception:
        pass

    # Stdlib XML fallback (handles basic DOCX files with zero extra packages)
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            xml_content = zf.read("word/document.xml")
        root = ET.fromstring(xml_content)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs: List[str] = []
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            if texts:
                paragraphs.append("".join(texts))
        return "\n".join(paragraphs).strip(), None
    except Exception as exc:
        raise RuntimeError(f"Unable to parse DOCX file: {exc}") from exc


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> Tuple[str, str, Optional[int], Optional[str]]:
    """Dispatch extraction by file extension."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "txt"
    if ext == "pdf":
        text, pages, warning = extract_text_from_pdf(file_bytes)
        return text, ext, pages, warning
    if ext == "docx":
        text, warning = extract_text_from_docx(file_bytes)
        return text, ext, None, warning
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="replace")
    return text.strip(), ext, None, None


def _normalize_header(line: str) -> str:
    cleaned = re.sub(r"[:\-–—|_•*#]+", " ", line).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _detect_sections(text: str) -> Tuple[Dict[str, str], List[str]]:
    """Identify standard resume sections and collect raw header labels."""
    lines = text.splitlines()
    alias_to_canonical: Dict[str, str] = {}
    for canonical, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            alias_to_canonical[alias] = canonical

    sections: Dict[str, List[str]] = {}
    raw_headers: List[str] = []
    current_section: Optional[str] = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        norm = _normalize_header(stripped)
        if len(norm.split()) <= 5 and norm in alias_to_canonical:
            current_section = alias_to_canonical[norm]
            raw_headers.append(stripped)
            sections.setdefault(current_section, [])
            continue
        # Detect non-standard header-like lines for feedback (e.g. "STUFF I KNOW")
        if (
            len(stripped.split()) <= 4
            and stripped == stripped.title()
            and any(k in norm for k in ("stuff", "things i know", "about", "my info", "bio"))
        ):
            raw_headers.append(stripped)
        if current_section:
            sections[current_section].append(stripped)

    return {k: "\n".join(v) for k, v in sections.items()}, raw_headers


def _extract_contact_info(text: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    email_match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    email = email_match.group(0) if email_match else None

    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3,5}\)?[\s\-.]?)\d{3,5}[\s\-.]?\d{3,4}",
        text,
    )
    phone = None
    if phone_match:
        digits = re.sub(r"\D", "", phone_match.group(0))
        if 10 <= len(digits) <= 13:
            phone = phone_match.group(0).strip()

    linkedin_match = re.search(
        r"(?:https?://)?(?:www\.)?linkedin\.com/in/[a-zA-Z0-9\-_%]+", text, re.IGNORECASE
    )
    linkedin = linkedin_match.group(0) if linkedin_match else None

    github_match = re.search(
        r"(?:https?://)?(?:www\.)?github\.com/[a-zA-Z0-9\-_]+", text, re.IGNORECASE
    )
    github = github_match.group(0) if github_match else None

    portfolio = None
    for m in re.finditer(r"https?://[^\s|,)>\]]+", text, re.IGNORECASE):
        url = m.group(0)
        if "linkedin.com" not in url.lower() and "github.com" not in url.lower():
            portfolio = url
            break

    return email, phone, linkedin, github, portfolio


def _guess_name(text: str, email: Optional[str]) -> str:
    for line in text.splitlines()[:6]:
        cleaned = line.strip()
        if not cleaned or "@" in cleaned or "http" in cleaned.lower():
            continue
        if any(char.isdigit() for char in cleaned):
            continue
        words = cleaned.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.\-']+$", w) for w in words):
            return cleaned
    if email:
        prefix = email.split("@")[0].replace(".", " ").replace("_", " ").replace("-", " ")
        return prefix.title()
    return "Candidate"


def _estimate_experience_years(text: str) -> float:
    """Estimate years of experience from explicit mentions and date ranges."""
    current_year = datetime.now().year
    explicit_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp)?",
        text,
        re.IGNORECASE,
    )
    explicit_years = [float(m) for m in explicit_matches if 0 < float(m) <= 40]
    if explicit_years:
        return round(max(explicit_years), 1)

    # Fallback: parse year ranges inside experience section if present
    sections, _ = _detect_sections(text)
    exp_text = sections.get("experience", "")
    if not exp_text:
        return 0.0

    ranges = re.findall(
        r"\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(present|current|now|20\d{2}|19\d{2})\b",
        exp_text,
        re.IGNORECASE,
    )
    spans: List[Tuple[int, int]] = []
    for start_s, end_s in ranges:
        start_y = int(start_s)
        end_y = current_year if end_s.lower() in {"present", "current", "now"} else int(end_s)
        if 1980 <= start_y <= end_y <= current_year + 1:
            spans.append((start_y, end_y))

    if not spans:
        return 0.0

    # Merge overlapping intervals
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    total = sum(e - s for s, e in merged)
    return float(max(total, 0))


def _extract_education_levels(text: str) -> List[str]:
    found: List[str] = []
    label_map = ["PhD / Doctorate", "Master's", "Bachelor's", "Diploma / Associate"]
    for pattern, label in zip(DEGREE_PATTERNS, label_map):
        if re.search(pattern, text, re.IGNORECASE):
            found.append(label)
    return found


def parse_resume_text(
    text: str,
    filename: str = "resume.txt",
    file_type: str = "txt",
    page_count: Optional[int] = None,
    extraction_warning: Optional[str] = None,
) -> ParsedResume:
    """Build a structured ParsedResume object from extracted text."""
    cleaned_text = re.sub(r"\r\n?", "\n", text).strip()
    lines = [ln for ln in cleaned_text.splitlines() if ln.strip()]
    words = re.findall(r"\S+", cleaned_text)

    email, phone, linkedin, github, portfolio = _extract_contact_info(cleaned_text)
    sections_found, raw_headers = _detect_sections(cleaned_text)
    candidate_name = _guess_name(cleaned_text, email)
    education_levels = _extract_education_levels(cleaned_text)
    years_exp = _estimate_experience_years(cleaned_text)

    return ParsedResume(
        raw_text=cleaned_text,
        filename=filename,
        file_type=file_type,
        page_count=page_count,
        word_count=len(words),
        char_count=len(cleaned_text),
        line_count=len(lines),
        candidate_name=candidate_name,
        email=email,
        phone=phone,
        linkedin=linkedin,
        github=github,
        portfolio_url=portfolio,
        sections_found=sections_found,
        section_headers_raw=raw_headers,
        education_levels=education_levels,
        estimated_years_experience=years_exp,
        extraction_warning=extraction_warning,
    )
