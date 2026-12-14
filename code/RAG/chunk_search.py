"""
chunk_search.py
---------------
Module 15: Fixing Naive RAG with Section Chunking & Persistent Local Vector Store.

Upgrades doc_search.py by:
1. Splitting each document into logical section chunks (one section = one chunk) using '\\n\\n'.
2. Embedding each focused chunk individually with source + chunk_id metadata.
3. Saving generated chunks & vectors to vector_store.json so subsequent restarts load instantly.
"""

import json
import os
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

# 1. Environment & Client Setup
load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
KB_FOLDER = os.getenv("KB_FOLDER", "code/RAG/knowledge_base")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE", "code/RAG/knowledge_base/vector_store.json")

# Fallback to script-relative paths if launched directly from inside code/RAG/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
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
        print(f"Warning: Knowledge base folder '{folder}' not found.")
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


# 4. Persistent Vector Store Save & Load
def save_vector_store(chunks: list, file_path: str = VECTOR_STORE_FILE) -> None:
    """Saves chunks (source, chunk_id, text, vector) to disk as formatted JSON."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


def load_vector_store(file_path: str = VECTOR_STORE_FILE) -> list:
    """Loads previously saved chunks and vectors directly from disk."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# 5. Semantic Chunk Search
def search(query: str, chunks: list, top_k: int = 3) -> list:
    """Searches the top-k matching chunks for a given user query."""
    query_vector = get_embedding(query)
    results = []

    for chunk in chunks:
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


def test(user_query: str, chunks: list, top_k: int = 3) -> None:
    """Runs chunk search for a user query and prints scores, source, chunk_id, and text."""
    print(f"\nUser Query = \"{user_query}\"")
    results = search(user_query, chunks, top_k=top_k)
    for record in results:
        print(f"  {record['score']:.2f} - {record['source']} #{record['chunk_id']} ({record['size']} characters)")
        print(f"    -> {record['text']}\n")


if __name__ == "__main__":
    chunks = []

    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} chunks from vector store file: {VECTOR_STORE_FILE}")
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Created and embedded {len(chunks)} chunks and saved to vector store file: {VECTOR_STORE_FILE}")

    test("What are the benefits of maternity leaves?", chunks, top_k=3)
