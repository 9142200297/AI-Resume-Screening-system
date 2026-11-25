"""
matching.py - all resume-screening logic (no Streamlit code in this file).

Pipeline:
  1. Extract text from each PDF with pypdf
  2. Convert the job description + resumes to TF-IDF vectors
  3. Score each resume with cosine similarity against the job description
  4. Find which job-related skills are matched / missing

The score is TEXT SIMILARITY only. It is not a hiring probability.
"""
from __future__ import annotations

import re
from io import BytesIO
from typing import Callable, Optional

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# If a PDF yields fewer characters than this, we treat it as a scanned/image PDF.
MIN_TEXT_CHARS = 80

# Editable from the Settings page. Add your own skills here too.
DEFAULT_SKILLS = [
    "Python", "Java", "C++", "C#", "JavaScript", "TypeScript", "SQL", "MySQL",
    "PostgreSQL", "MongoDB", "HTML", "CSS", "React", "Node.js", "Django",
    "Flask", "FastAPI", "Streamlit", "Machine Learning", "Deep Learning",
    "NLP", "Computer Vision", "TensorFlow", "PyTorch", "Keras", "scikit-learn",
    "pandas", "NumPy", "Matplotlib", "Data Analysis", "Data Visualization",
    "Power BI", "Tableau", "Excel", "Statistics", "Git", "GitHub", "Docker",
    "Kubernetes", "AWS", "Azure", "GCP", "Linux", "REST API", "OpenCV",
    "Data Structures", "Algorithms", "OOP", "Android", "Flutter", "Spring Boot",
]


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, Optional[str]]:
    """Return (text, problem). `problem` is None when extraction worked."""
    try:
        reader = PdfReader(BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception:
                unlocked = 0
            if not unlocked:
                return "", "PDF is password-protected and cannot be read."
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception:
        return "", "File could not be read. It may be corrupted or not a real PDF."

    text = "\n".join(pages).strip()
    if len(text) < MIN_TEXT_CHARS:
        return "", "No readable text found. This looks like a scanned/image PDF that needs OCR."
    return text, None


def clean_text(text: str) -> str:
    """Light cleaning: lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def find_skills(text: str, skills: list[str]) -> list[str]:
    """Return the skills (from `skills`) that appear in `text` as whole words."""
    lowered = text.lower()
    found = []
    for skill in skills:
        parts = [re.escape(p) for p in skill.lower().split()]
        pattern = r"(?<![a-z0-9+#])" + r"\s+".join(parts) + r"(?![a-z0-9+#])"
        if re.search(pattern, lowered):
            found.append(skill)
    return found


def screen_resumes(
    job_description: str,
    files: dict[str, bytes],
    skills: list[str],
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[list[dict], list[dict]]:
    """
    Screen resumes against a job description.

    files: {file_name: pdf_bytes}
    Returns (results, problems)
      results  - list of dicts sorted by score (highest first)
      problems - list of dicts for files that could not be screened
    """
    problems: list[dict] = []
    valid: list[dict] = []
    total = len(files)

    # Step 1: read every PDF
    for index, (file_name, file_bytes) in enumerate(files.items(), start=1):
        candidate_id = f"Candidate {index:02d}"
        if progress_callback:
            progress_callback(index, total, file_name)
        text, problem = extract_text_from_pdf(file_bytes)
        if problem:
            problems.append({"id": candidate_id, "file": file_name, "reason": problem})
        else:
            valid.append({"id": candidate_id, "file": file_name, "text": text})

    if not valid:
        return [], problems

    # Step 2: TF-IDF (row 0 = job description, rows 1.. = resumes)
    documents = [clean_text(job_description)] + [clean_text(v["text"]) for v in valid]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vectorizer.fit_transform(documents)
    except ValueError:
        raise ValueError(
            "The job description and resumes contain no usable words. "
            "Please enter a more detailed job description."
        )

    # Step 3: cosine similarity between the job description and each resume
    scores = cosine_similarity(tfidf[0:1], tfidf[1:]).ravel()

    # Step 4: skills + top shared keywords (explains the score)
    terms = vectorizer.get_feature_names_out()
    jd_vector = tfidf[0]
    jd_skills = find_skills(job_description, skills)

    results = []
    for i, item in enumerate(valid):
        matched = find_skills(item["text"], jd_skills)
        missing = [s for s in jd_skills if s not in matched]

        overlap = jd_vector.multiply(tfidf[i + 1]).toarray().ravel()
        top_idx = overlap.argsort()[::-1][:5]
        top_terms = [str(terms[j]) for j in top_idx if overlap[j] > 0]

        results.append({
            "id": item["id"],
            "file": item["file"],
            "score": round(float(scores[i]) * 100, 2),  # percentage
            "matched": matched,
            "missing": missing,
            "top_terms": top_terms,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results, problems