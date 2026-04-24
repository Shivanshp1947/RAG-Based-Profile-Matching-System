# 🔍 RAG Based Profile Matching System

## 📌 Overview

This project implements a **Retrieval-Augmented Generation (RAG) based profile matching system** that intelligently matches candidate resumes with job descriptions using **semantic search + hybrid keyword filtering**.

The system processes resumes, generates embeddings, stores them in a vector database, and retrieves the most relevant candidates with scoring and reasoning.

---

## 🎯 Objectives

* Implement **document chunking & embedding**
* Build a **vector database (ChromaDB)**
* Perform **semantic search**
* Apply **hybrid search (semantic + keyword)**
* Rank candidates with **scoring & reasoning**

---

## 🏗️ Project Structure

```
├── data/
│   ├── resumes/              # 30+ resume files (included)
│   ├── job_descriptions/     # 5+ job descriptions (included)
│
├── notebook.ipynb            # Experimentation & metrics
├── resume_rag.py             # RAG pipeline (Part A)
├── job_matcher.py            # Matching engine (Part B)
├── requirements.txt
├── .gitignore
└── README.md
```

> ⚠️ Note: `vector_db/`, `rag_env/`, and cache files are excluded via `.gitignore` to keep the repository clean and lightweight.

---

## ⚙️ Tech Stack

* Python 3.11
* LangChain
* ChromaDB (Vector Database)
* HuggingFace Embeddings (`all-MiniLM-L6-v2`)
* Sentence Transformers

---

## 🚀 Features

### ✅ Part A: RAG Pipeline

* Load resumes from file system
* Intelligent document chunking (section-aware)
* Generate embeddings
* Store embeddings in ChromaDB
* Extract metadata:

  * Name
  * Skills
  * Experience Years
  * Education

---

### ✅ Part B: Job Matching Engine

* Accept job description input
* Convert JD → embedding
* Retrieve Top-K similar resumes
* Hybrid search:

  * Semantic similarity
  * Keyword-based skill matching
* Ranking (0–100 scoring system)
* Explainable reasoning
* Experience-based filtering

---

## 🧠 Approach

### 1. Document Processing

* Resumes are chunked while preserving structure
* Metadata extracted from **full resume (not chunks)** → improves accuracy

### 2. Embedding & Storage

* Used `all-MiniLM-L6-v2` for semantic embeddings
* Stored in ChromaDB

### 3. Retrieval

* Top-K similar chunks retrieved using cosine similarity

### 4. Hybrid Matching

* Semantic similarity + keyword matching
* Skill overlap boosts ranking

### 5. Ranking Formula

```
Final Score = Semantic Score + Skill Match Score + Experience Bonus
```

---

## 📊 Performance Metrics

| Metric   | Value              |
| -------- | ------------------ |
| Accuracy | **0.8**            |
| Latency  | **~5.5 sec/query** |

---

## 📥 Installation

```bash
git clone <your-repo-link>
cd RAG-Profile-Matching
```

### Create Virtual Environment

```bash
python -m venv rag_env
rag_env\Scripts\activate   # Windows
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Step 1: Build Vector Database

```bash
python resume_rag.py
```

> This step generates embeddings and creates `vector_db/` locally (ignored in Git).

---

### Step 2: Run Job Matcher

```bash
python job_matcher.py
```

Example Input:

```
Java developer with SQL experience
```

---

## 📌 Sample Output

```json
{
  "job_description": "Java developer with SQL experience",
  "top_matches": [
    {
      "candidate_name": "Amit Sharma",
      "resume_path": "data/resumes/Resume3.txt",
      "match_score": 75,
      "matched_skills": ["java", "sql"],
      "relevant_excerpts": ["Worked on Spring Boot and MySQL..."],
      "reasoning": "Strong match due to skills matched: ['java','sql'], 4 years experience, high semantic similarity."
    }
  ]
}
```

---

## 📓 Notebook (Analysis)

The Jupyter Notebook includes:

* Vector DB creation
* Query testing
* Latency measurement
* Accuracy evaluation

---

## ⚠️ Important Notes

* Metadata is extracted at **document level**, not chunk level
* Hybrid search significantly improves ranking quality
* `vector_db/` is auto-generated and excluded via `.gitignore`
* Virtual environment (`rag_env/`) is also excluded

---

## 👨‍💻 Author

**Shivansh Pandey**

---

## ⭐ Conclusion

This project demonstrates how **RAG + semantic search + metadata filtering** can outperform traditional keyword-based systems in candidate-job matching.

---
