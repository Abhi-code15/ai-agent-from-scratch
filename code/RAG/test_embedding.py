"""
test_embedding.py
-----------------
Module 13: Generating Text Embeddings Locally via Ollama (OpenAI-Compatible API).

Demonstrates:
1. Calling client.embeddings.create() with single or multiple input strings.
2. Inspecting the returned embedding vector dimensions (768 for nomic-embed-text).
3. Slicing the first 5 floating-point numbers to inspect vector structure cleanly.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load environment variables from root .env
load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# 2. Initialize OpenAI-compatible client pointing to local Ollama server
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# 3. Pass multiple strings at once (one embedding vector returned per input string)
texts = [
    "I am a good person",
    "Python is a good language",
    "He is a good coder",
]

response = client.embeddings.create(
    model=EMBED_MODEL,
    input=texts,
)

# 4. Inspect each embedding's dimension count and sample values
for idx, item in enumerate(response.data):
    vector = item.embedding
    print(f"Embedding #{idx} ('{texts[idx]}'):")
    print(f"  - Vector Dimensions : {len(vector)}")
    print(f"  - First 5 Values    : {vector[:5]}\n")
