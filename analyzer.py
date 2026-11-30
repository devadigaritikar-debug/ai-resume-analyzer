import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_DB = [
    "python", "java", "c", "c++", "javascript", "typescript", "sql", "nosql",
    "html", "css", "react", "node.js", "flask", "fastapi", "django",
    "machine learning", "deep learning", "nlp", "data structures", "algorithms",
    "scikit-learn", "tensorflow", "pytorch", "pandas", "numpy",
    "git", "docker", "kubernetes", "aws", "azure", "gcp", "linux", "rest apis"
]

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_skills(text: str) -> list:
    cleaned = clean_text(text)
    found_skills = []
    for skill in SKILL_DB:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, cleaned):
            found_skills.append(skill)
    return sorted(list(set(found_skills)))

def summarize_resume(resume_text: str) -> str:
    lines = [line.strip() for line in resume_text.split("\n") if line.strip()]
    return " ".join(lines[:3])

def analyze_multiple_resumes(resumes: dict, jd_text: str) -> list:
    names = list(resumes.keys())
    texts = [resumes[name] for name in names]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([jd_text] + texts)
    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]

    scores = cosine_similarity(resume_vectors, jd_vector).flatten()
    jd_skills = extract_skills(jd_text)

    results = []
    for i, name in enumerate(names):
        resume_text = texts[i]
        similarity_score = round(float(scores[i]) * 100, 2)
        resume_skills = extract_skills(resume_text)

        matched_skills = sorted(list(set(resume_skills) & set(jd_skills)))
        missing_skills = sorted(list(set(jd_skills) - set(resume_skills)))

        suggestions = []
        if missing_skills:
            suggestions.append(
                f"Add projects or coursework demonstrating: {', '.join(missing_skills)}."
            )
        if similarity_score < 50:
            suggestions.append(
                "Tailor resume wording to include more domain-specific keywords from the job description."
            )
        else:
            suggestions.append(
                "Strong keyword alignment. Quantify project impact with metrics (e.g., accuracy %, latency, users)."
            )

        results.append({
            "candidate": name,
            "match_score_percent": similarity_score,
            "resume_summary": summarize_resume(resume_text),
            "extracted_skills": {
                "resume_skills": resume_skills,
                "job_description_skills": jd_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
            },
            "improvement_suggestions": suggestions,
        })

    results.sort(key=lambda x: x["match_score_percent"], reverse=True)
    return results

