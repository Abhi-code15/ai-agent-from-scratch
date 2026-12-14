"""
rag.py
------
Module 16: Dedicated RAG Engine (Retrieval-Augmented Generation).

Handles knowledge base loading, section chunking (\n\n), 768-D embeddings,
persistent disk storage (vector_store.json), and top-k cosine similarity search.
"""

import json
import os
import sys
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

# Allow importing shared utilities from code/Foundation without duplicating helper code
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FOUNDATION_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Foundation")
if FOUNDATION_DIR not in sys.path:
    sys.path.append(FOUNDATION_DIR)

from utilities.utilities import log

# 1. Environment & Client Setup
load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
KB_FOLDER = os.getenv("KB_FOLDER", "code/RAG/knowledge_base")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE", "code/RAG/knowledge_base/vector_store.json")

# Fallback to script-relative paths if launched directly from inside code/RAG/
if not os.path.exists(KB_FOLDER):
    KB_FOLDER = os.path.join(SCRIPT_DIR, "knowledge_base")
if not os.path.exists(os.path.dirname(VECTOR_STORE_FILE)):
    VECTOR_STORE_FILE = os.path.join(SCRIPT_DIR, "knowledge_base", "vector_store.json")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# 2. Embedding & Cosine Similarity Helpers
def get_embedding(text: str) -> list:
    """Get the embedding vector of a text string using the active embedding model."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """Get the cosine similarity between two embedding vectors."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)

    len_a = np.linalg.norm(a)
    len_b = np.linalg.norm(b)
    if len_a == 0 or len_b == 0:
        return 0.0

    dot_prod = np.dot(a, b)
    return float(dot_prod / (len_a * len_b))


# 3. Document Loading & Section-Level Chunking
def load_documents(folder: str = KB_FOLDER) -> list:
    """Reads all .txt files from the knowledge base folder using UTF-8 encoding."""
    documents = []
    if not os.path.exists(folder):
        return documents

    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(folder, name)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source": name,
                "text": f.read(),
            })
    return documents


def chunk_document(document: dict) -> list:
    """Splits one document into section chunks separated by double newlines (\\n\\n)."""
    chunks = []
    chunk_id = 0

    for part in document["text"].split("\n\n"):
        clean_part = part.strip()
        if clean_part:
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": clean_part,
            })
            chunk_id += 1

    return chunks


def create_chunks() -> list:
    """Loads all documents and extends one master list with every document's chunks."""
    documents = load_documents(KB_FOLDER)
    chunks = []
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks


def add_embeddings(chunks: list) -> list:
    """Generates and attaches one embedding vector per chunk."""
    for chunk in chunks:
        chunk["vector"] = get_embedding(chunk["text"])
    return chunks


# 4. Persistent Vector Store Save, Load & Boot Loader
def save_vector_store(chunks: list, file_path: str = VECTOR_STORE_FILE) -> None:
    """Saves chunks (source, chunk_id, text, vector) to disk as formatted JSON."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


def load_vector_store(file_path: str = VECTOR_STORE_FILE) -> list:
    """Loads previously saved chunks and vectors directly from disk."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_chunks() -> list:
    """Loads chunks from disk if present, otherwise builds, embeds, and saves them."""
    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store()
        log(f"Loaded {len(chunks)} chunks from {VECTOR_STORE_FILE}")
        return chunks

    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)
    log(f"Created and embedded {len(chunks)} chunks and saved to {VECTOR_STORE_FILE}")
    return chunks


# Preload chunks once when module is imported
CHUNKS = load_chunks()


# 5. Public Search Interface (Called by tools.py)
def search(query: str, top_k: int = 2) -> list:
    """Searches preloaded chunks and returns top-k matches sorted by cosine similarity."""
    query_vector = get_embedding(query)
    results = []

    for chunk in CHUNKS:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": score,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"]),
        })

    results.sort(key=lambda record: record["score"], reverse=True)
    return results[:top_k]
