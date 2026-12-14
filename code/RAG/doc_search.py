"""
doc_search.py
-------------
Module 14: Building a Knowledge Base & Document-Level Semantic Search (Naive RAG).

Intentionally embeds ONE vector per full document (without chunking) so we can
see why naive document-level RAG works on small files, and observe the 4 major
limitations that make chunking, caching, and relevance thresholds essential.
"""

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

# Fallback to script-relative folder if launched directly from inside code/RAG/
if not os.path.exists(KB_FOLDER):
    KB_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")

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


# 3. Document Loading & Whole-Document Embedding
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


def add_embeddings(documents: list) -> list:
    """Generates and attaches one full-document embedding vector per document."""
    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["vector"] = vector
    return documents


# 4. Semantic Document Search
def search(query: str, documents: list, top_k: int = 3) -> list:
    """Searches the top-k matching documents for a given user query."""
    query_vector = get_embedding(query)
    results = []

    for doc in documents:
        score = cosine_similarity(query_vector, doc["vector"])
        results.append({
            "score": score,
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"]),
        })

    # Sort descending by similarity score
    results.sort(key=lambda record: record["score"], reverse=True)
    return results[:top_k]


def test(user_query: str, documents: list, top_k: int = 3) -> None:
    """Runs search for a user query and prints top-k scores, source filenames, and sizes."""
    print(f"\nUser Query = \"{user_query}\"")
    results = search(user_query, documents, top_k=top_k)
    for record in results:
        print(f"  {record['score']:.2f} - {record['source']} ({record['size']} characters)")


if __name__ == "__main__":
    documents = load_documents()
    documents = add_embeddings(documents)
    print(f"We have embedded {len(documents)} documents.")

    # Query 1: Valid company policy question
    test("How many days I will get for maternity leave ?", documents, top_k=3)

    # Query 2: Completely irrelevant out-of-domain query (exposes Problem #4)
    test("Who is my best friend in my office?", documents, top_k=3)
