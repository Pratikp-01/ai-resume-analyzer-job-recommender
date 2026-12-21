# AI Resume Analyzer & Job Recommendation System (Pro)

A fast, responsive **Streamlit + GenAI** application that parses resumes (**PDF, Scanned PDF, DOCX, TXT/MD**), computes a transparent **6-dimension ATS score**, audits 14 formatting and readability criteria, recommends matching jobs using **hybrid TF-IDF + skill overlap**, compares resumes against any **custom Job Description**, and delivers **Gemini (`gemini-3.5-flash-lite`) + Offline AI Career Coaching**.

## Quick Start (Windows PowerShell)

1. **(Optional) Add your Gemini API key in code:** open `src/config.py` and set `GEMINI_API_KEY = "YOUR_KEY"` (or put it in `.env`).
2. **Run the app:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Or double-click `run.bat` on Windows.

3. **Run unit tests:**
```powershell
python -m unittest discover -s tests -v
```
