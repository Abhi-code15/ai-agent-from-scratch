"""
chroma_simple.py
----------------
Module 17: Introduction to Vector Databases using ChromaDB.

Demonstrates three stages:
  1. In-memory ChromaDB with default built-in embeddings and L2 distance.
  2. In-memory ChromaDB with custom Ollama embeddings (nomic-embed-text) and Cosine space (HNSW).
  3. Persistent ChromaDB on disk (PersistentClient + get_or_create_collection + incremental upsert).
"""

import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI

# 1. Environment & Client Setup
load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHROMA_DB_PATH = os.path.join(SCRIPT_DIR, "chromadb_storage")

openai_client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# Sample knowledge chunks used across all three demos
CHUNK_IDS = ["c0", "c1", "c2", "c3"]
CHUNKS = [
    "Users can reset their password via Settings -> Security.",
    "Deployments to production are allowed only on Tuesdays.",
    "Annual leave policy grants 20 paid days per year.",
    "Database backups run automatically at 2 AM UTC.",
]
QUERY = "When is production deployment allowed?"


def get_embedding(text: str) -> list[float]:
    """Generate a vector embedding for a text string using the configured embedding model."""
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def demo_1_chroma_default() -> None:
    """Stage 1: In-memory ChromaDB using its built-in embedding model and default L2 distance."""
    print("\n" + "=" * 65)
    print("STAGE 1: In-Memory ChromaDB (Default Embeddings + L2 Distance)")
    print("=" * 65)

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="my_collection")

    collection.add(
        ids=CHUNK_IDS,
        documents=CHUNKS,
    )

    results = collection.query(
        query_texts=[QUERY],
        n_results=1,
    )

    print(f"Query          : {QUERY}")
    print(f"Best Match ID  : {results['ids'][0][0]}")
    print(f"Best Document  : {results['documents'][0][0]}")
    print(f"L2 Distance    : {results['distances'][0][0]:.4f}  (lower = closer)")


def demo_2_chroma_custom_embeddings() -> None:
    """Stage 2: In-memory ChromaDB with custom Ollama embeddings and HNSW Cosine space."""
    print("\n" + "=" * 65)
    print(f"STAGE 2: In-Memory ChromaDB (Custom '{EMBED_MODEL}' + Cosine)")
    print("=" * 65)

    chunk_embeddings = [get_embedding(chunk) for chunk in CHUNKS]
    print(f"Generated {len(chunk_embeddings)} embeddings (dimension: {len(chunk_embeddings[0])})")

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(
        name="my_collection_cosine",
        configuration={"hnsw": {"space": "cosine"}},
    )

    collection.add(
        ids=CHUNK_IDS,
        documents=CHUNKS,
        embeddings=chunk_embeddings,
    )

    query_embedding = get_embedding(QUERY)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
    )

    distance = results["distances"][0][0]
    similarity = 1.0 - distance

    print(f"Query            : {QUERY}")
    print(f"Best Match ID    : {results['ids'][0][0]}")
    print(f"Best Document    : {results['documents'][0][0]}")
    print(f"Cosine Distance  : {distance:.4f}  (lower = closer)")
    print(f"Cosine Similarity: {similarity:.4f}  (1 - distance)")


def demo_3_chroma_persistent() -> None:
    """Stage 3: Disk-persisted ChromaDB using PersistentClient and incremental upsert."""
    print("\n" + "=" * 65)
    print("STAGE 3: Persistent ChromaDB (Disk Storage + Incremental Upsert)")
    print("=" * 65)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = chroma_client.get_or_create_collection(
        name="my_persistent_collection",
        configuration={"hnsw": {"space": "cosine"}},
    )

    existing_count = collection.count()
    print(f"Storage Path     : {CHROMA_DB_PATH}")
    print(f"Records on Start : {existing_count}")

    # Upsert inserts new records and updates existing ones by ID without duplicates
    chunk_embeddings = [get_embedding(chunk) for chunk in CHUNKS]
    collection.upsert(
        ids=CHUNK_IDS,
        documents=CHUNKS,
        embeddings=chunk_embeddings,
    )

    query_embedding = get_embedding(QUERY)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
    )
    distance = results["distances"][0][0]

    print(f"Records After Add: {collection.count()}")
    print(f"Query            : {QUERY}")
    print(f"Best Match ID    : {results['ids'][0][0]}")
    print(f"Best Document    : {results['documents'][0][0]}")
    print(f"Cosine Similarity: {1.0 - distance:.4f} (distance={distance:.4f})")

    # Incremental single-record update (no full DB rebuild needed)
    updated_c1 = "Deployments to production are allowed only on Tuesdays (Tech Lead approval required)."
    collection.upsert(
        ids=["c1"],
        documents=[updated_c1],
        embeddings=[get_embedding(updated_c1)],
    )

    updated_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
    )
    updated_distance = updated_results["distances"][0][0]

    print("\n-- After Incremental Upsert of 1 Chunk ('c1') --")
    print(f"Records Total    : {collection.count()}  (no duplicate created)")
    print(f"Updated Match    : {updated_results['documents'][0][0]}")
    print(f"Cosine Similarity: {1.0 - updated_distance:.4f} (distance={updated_distance:.4f})")


if __name__ == "__main__":
    demo_1_chroma_default()
    demo_2_chroma_custom_embeddings()
    demo_3_chroma_persistent()
