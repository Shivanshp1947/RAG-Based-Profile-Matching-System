import json
import re
from collections import defaultdict

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

DB_DIR = "vector_db"

def load_db():
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(persist_directory=DB_DIR, embedding_function=embedding)

# -----------------------------
# KEYWORD EXTRACTION
# -----------------------------
def extract_keywords(text):
    keywords = [
        "python", "java", "ml", "ai", "react",
        "node", "sql", "spring", "django"
    ]
    return [k for k in keywords if k in text.lower()]

# -----------------------------
# EXPERIENCE EXTRACTION
# -----------------------------
def extract_experience(text):
    match = re.search(r'experience years\s*[:\-]?\s*(\d+)', text.lower())
    if match:
        return int(match.group(1))

    match = re.search(r'(\d+)\+?\s*(years|yrs)', text.lower())
    return int(match.group(1)) if match else 0

# -----------------------------
# CLEAN NAME
# -----------------------------
def extract_name(text):
    lines = text.split("\n")

    # Priority 1: Name: field
    for line in lines:
        if "name:" in line.lower():
            return line.split(":")[-1].strip()

    # Priority 2: First clean line (skip headers)
    for line in lines:
        clean = line.strip()
        if (
            len(clean) > 3 and len(clean) < 40 and
            "skills" not in clean.lower() and
            "experience" not in clean.lower() and
            "education" not in clean.lower()
        ):
            return clean

    return "Unknown Candidate"

# -----------------------------
# MAIN MATCH FUNCTION
# -----------------------------
def match_candidates(job_description, top_k=10):
    db = load_db()

    results = db.similarity_search_with_score(job_description, k=top_k)

    jd_keywords = extract_keywords(job_description)
    required_exp = extract_experience(job_description)

    grouped = defaultdict(list)

    for doc, distance in results:
        source = doc.metadata.get("source")
        grouped[source].append((doc, distance))

    final_results = []

    for source, docs in grouped.items():
        best_doc, best_distance = docs[0]

        content = best_doc.page_content
        meta = best_doc.metadata

        name = meta.get("name")
        if not name or name == "Unknown":
            name = extract_name(content)

        skills_str = meta.get("skills", "")
        skills = [s.strip().lower() for s in skills_str.split(",") if s]

        keyword_matches = [k for k in jd_keywords if k in content.lower()]

        candidate_exp = int(meta.get("experience_years", 0))

        # ✅ Must-have filtering
        if required_exp and candidate_exp < required_exp:
            continue

        # -----------------------------
        # SCORING
        # -----------------------------
        semantic_score = max(0, 100 - best_distance * 100)

        skill_overlap = len(set(jd_keywords) & set(skills))
        skill_score = skill_overlap * 20

        exp_score = min(candidate_exp * 5, 20)

        final_score = int(min(100, semantic_score + skill_score + exp_score))

        # -----------------------------
        # SECTION-AWARE REASONING
        # -----------------------------
        reasoning_parts = []

        if keyword_matches:
            reasoning_parts.append(f"Skills matched: {keyword_matches}")

        if candidate_exp:
            reasoning_parts.append(f"{candidate_exp} years experience")

        reasoning_parts.append("High semantic similarity")

        reasoning = f"Strong match due to {', '.join(reasoning_parts)}."

        final_results.append({
            "candidate_name": name,
            "resume_path": source,
            "match_score": final_score,
            "matched_skills": keyword_matches,
            "relevant_excerpts": [content[:200]],
            "reasoning": reasoning
        })

    final_results = sorted(final_results, key=lambda x: x["match_score"], reverse=True)

    return final_results[:5]

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    jd = input("Enter Job Description:\n")

    results = match_candidates(jd)

    output = {
        "job_description": jd,
        "top_matches": results
    }

    print(json.dumps(output, indent=4))