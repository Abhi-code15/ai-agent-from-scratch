"""
semantic_search_test.py
-----------------------
Module 13: Measuring Semantic Similarity Using Cosine Similarity & NumPy.

Demonstrates:
1. Converting sentences into 768-dimensional embedding vectors via get_embedding().
2. Calculating Cosine Similarity using numpy.dot() and numpy.linalg.norm().
3. Proving that semantically related sentences score close to 1.0 while unrelated ones score low.
"""

import os
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

# 1. Load environment configuration
load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


def get_embedding(text: str) -> list:
    """Fetches a single embedding vector for the given text string."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """Computes cosine similarity = (A . B) / (||A|| * ||B||) between two vectors."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)

    len_a = np.linalg.norm(a)
    len_b = np.linalg.norm(b)

    if len_a == 0 or len_b == 0:
        return 0.0

    dot_prod = np.dot(a, b)
    return float(dot_prod / (len_a * len_b))


if __name__ == "__main__":
    # 2. Define related vs. unrelated sentences
    text1 = "Python is a programming language"
    text2 = "Python is used to write AI related code snippets"
    text3 = "I love eating apples every morning"

    # 3. Generate embeddings for all three sentences
    emb1 = get_embedding(text1)
    emb2 = get_embedding(text2)
    emb3 = get_embedding(text3)

    # 4. Compare directional similarity
    sim_1_2 = cosine_similarity(emb1, emb2)
    sim_1_3 = cosine_similarity(emb1, emb3)

    print(f"Text 1: \"{text1}\"")
    print(f"Text 2: \"{text2}\"")
    print(f"Text 3: \"{text3}\"\n")
    print(f"Similarity (Text 1 vs Text 2 - Related)   : {sim_1_2:.2f}")
    print(f"Similarity (Text 1 vs Text 3 - Unrelated) : {sim_1_3:.2f}")
