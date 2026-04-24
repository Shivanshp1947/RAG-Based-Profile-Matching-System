import os
import re
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# CONFIG
# -----------------------------
RESUME_FOLDER = "data/resumes"
DB_DIR = "vector_db"

# -----------------------------
# LOAD DOCUMENTS
# -----------------------------
def load_documents(folder_path):
    documents = []

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        if file.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file.endswith(".txt"):
            loader = TextLoader(file_path)
        else:
            continue

        docs = loader.load()

        for d in docs:
            d.metadata["source"] = file_path

        documents.extend(docs)

    return documents

# -----------------------------
# CHUNK DOCUMENTS
# -----------------------------
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_documents(documents)

# -----------------------------
# METADATA EXTRACTION
# -----------------------------
def extract_metadata(text):
    metadata = {}

    lines = text.split("\n")

    # name extraction
    name = "Unknown"
    for line in lines[:10]:
        if "name:" in line.lower():
            name = line.split(":")[-1].strip()
            break
    if name == "Unknown":
        for line in lines[:5]:
            if len(line.strip()) > 3 and len(line.strip()) < 40:
                name = line.strip()
                break

    metadata["name"] = name

    # Skills extraction
    skills_list = [
        "Python", "Java", "JavaScript", "ML", "AI",
        "React", "Node", "SQL", "Spring", "Django",
        "Flask", "MongoDB", "MySQL"
    ]

    detected_skills = [s for s in skills_list if s.lower() in text.lower()]
    metadata["skills"] = ", ".join(detected_skills) if detected_skills else "Unknown"

    # experience extraction
    exp_match = re.search(r'(experience years\s*[:\-]?\s*(\d+))', text.lower())
    if exp_match:
        metadata["experience_years"] = int(exp_match.group(2))
    else:
        exp_match = re.search(r'(\d+)\+?\s*(years|yrs)', text.lower())
        metadata["experience_years"] = int(exp_match.group(1)) if exp_match else 0

    return metadata

# -----------------------------
# CREATE VECTOR DB
# -----------------------------
def create_vector_db(chunks):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    processed_chunks = []

    # GROUP chunks by resume file
    resume_map = {}

    for chunk in chunks:
        source = chunk.metadata.get("source")

        if source not in resume_map:
            resume_map[source] = ""

        resume_map[source] += "\n" + chunk.page_content

    # Extract metadata ON FULL RESUME
    resume_metadata = {}

    for source, full_text in resume_map.items():
        resume_metadata[source] = extract_metadata(full_text)

    # Attach SAME metadata to all chunks of that resume
    for chunk in chunks:
        source = chunk.metadata.get("source")

        meta = resume_metadata[source]

        chunk.metadata.update(meta)

        processed_chunks.append(chunk)

    vectordb = Chroma.from_documents(
        documents=processed_chunks,
        embedding=embedding,
        persist_directory=DB_DIR
    )

    vectordb.persist()
    print("✅ Vector DB created successfully!")

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    print("Loading resumes...")
    docs = load_documents(RESUME_FOLDER)

    print("Chunking...")
    chunks = chunk_documents(docs)

    print("Creating DB...")
    create_vector_db(chunks)