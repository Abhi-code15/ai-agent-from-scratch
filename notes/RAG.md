<div align="center">

# 📚 Advanced AI Engineering Journal: RAG & Knowledge Agents
### *Retrieval-Augmented Generation, Vector Embeddings & Semantic Search*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Chat Model](https://img.shields.io/badge/Chat_Model-Qwen_2.5_1.5B-FF6F00?style=for-the-badge&logo=ai&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-1.5B)
[![Embedding](https://img.shields.io/badge/Embedding_Model-Nomic_Embed_Text_(768D)-7C4DFF?style=for-the-badge&logo=matrix&logoColor=white)](https://ollama.com/library/nomic-embed-text)
[![Track](https://img.shields.io/badge/Track-RAG_%26_Vector_Search-00C853?style=for-the-badge)](#)

---

*This journal documents the second stage of our AI Engineering journey starting from **Module 13**, covering Retrieval-Augmented Generation (RAG), high-dimensional vector embeddings, pooling, cosine similarity, and semantic search.*

*For foundational agent architecture (Modules 1–12: Chat Loop, Memory, System Prompts, Function Calling, Chained Loops, Refactoring, Debug Logging & Streaming), refer to [foundation.md](foundation.md).*

</div>

<br />

---

## 🗺️ Curriculum Progression Roadmap

```text
┌──────────────────────────────────────────────────────────┐
│  STAGE 1: FOUNDATION (Modules 1–12)                      │  ✅ COMPLETED
│  - Local LLM Setup & OpenAI-Compatible REST Protocol     │  Notes: notes/foundation.md
│  - Conversational Memory & Context Accumulation          │  Code:  code/Foundation/
│  - System Prompt Personas (The RCTEF Framework)          │
│  - Function Calling & JSON Schema Mapping                │
│  - Chained Agent Loops (Bounded Multi-Step Reasoning)    │
│  - Modular Refactoring & ANSI Colored Debug Logging      │
│  - Real-Time Token Streaming & Safe Interrupts (SIGINT)  │
└──────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────┐
│  STAGE 2: RAG & KNOWLEDGE AGENTS (Module 13 Onwards)     │  🚀 ACTIVE TRACK
│  - Why RAG? (Private Knowledge vs. Re-training)          │  ✅ Module 13 (Current)
│  - Semantic Search, Embeddings & Pooling (nomic-embed)   │  ✅ Module 13 (Current)
│  - Cosine Similarity & Vector Math (NumPy)               │  ✅ Module 13 (Current)
│  - Building a Knowledge Base & Chunking Strategies       │  ⏳ Module 14+
│  - Local Vector Stores & Vector Databases                │  ⏳ Module 15+
│  - Agentic RAG Integration & Source Citations            │  ⏳ Module 16+
└──────────────────────────────────────────────────────────┘
```

---

## 🚀 [Phase 9] - Start Building RAG: Embeddings, Pooling & Cosine Similarity

<div align="center">

[![Module](https://img.shields.io/badge/Module-13-E53935?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-COMPLETED-00C853?style=for-the-badge)](#)
[![Topic](https://img.shields.io/badge/Topic-RAG_Embeddings_%26_Semantic_Search-1E88E5?style=for-the-badge)](#)
[![Embeddings](https://img.shields.io/badge/Embeddings-Nomic_768D-7C4DFF?style=for-the-badge)](#)
[![Math](https://img.shields.io/badge/Algorithm-Cosine_Similarity-00B0FF?style=for-the-badge)](#)

</div>

> **Milestone Focus:** Module 13 — *RAG Fundamentals, Vector Embeddings, Pooling & Semantic Search*  
> **Status:** `COMPLETED`  
> **Prerequisites:** [Foundation Track (Modules 1–12)](foundation.md)  
> **Code Location:** [`code/RAG/`](../code/RAG/) ([`test_embedding.py`](../code/RAG/test_embedding.py), [`semantic_search_test.py`](../code/RAG/semantic_search_test.py))  
> **Hardware Profile:** Intel Core i3 (CPU Inference, Local Ollama, 0 API Cost)  
> **Active Models:** `qwen2.5:1.5b` (Chat Model) + `nomic-embed-text:latest` (Embedding Model, 768 dimensions)

---

### 1. 🎯 Learning Objectives & Context

- **Recap up to Module 12:** Our assistant already has a chat loop, conversational memory, system prompts, chained tool calling (agent loop), debug logs, and real-time response streaming.
- **Why We Need RAG:** Understand why standalone LLMs only know what was in their training data and connected tools—and why they fail or **hallucinate** on private company documents (like leave policies or medical policies).
- **Why Retraining Fails:** Learn why retraining a model like `qwen3:4b` or `qwen2.5:1.5b` on internal documents is too slow, expensive, and impractical whenever policies change.
- **Semantic Search vs. Exact Word Matching:** See why searching for exact keywords fails when users ask with different words (*"leaves"*, *"days off"*, *"vacation"*, *"holiday allowance"*), and how **Vector Embeddings** solve this by capturing meaning.
- **Embedding Models & Pooling:** Download `nomic-embed-text:latest` locally via Ollama, inspect its naming convention, call the OpenAI-compatible `client.embeddings.create()` API, and understand how **Pooling** merges token vectors into one final 768-number sentence vector.
- **Cosine Similarity & NumPy:** Compare vectors mathematically by measuring the angle between them using `numpy.dot()` and `numpy.linalg.norm()`.
- **The Same-Model Golden Rule:** Understand why your knowledge base and user queries **must** always use the exact same embedding model.

---

### 2. 🧠 The Feynman Intuition (Explain Like I'm 12)

> [!NOTE]
> **Analogy 1: The Closed-Book Exam vs. The Open-Book Exam 📖**
> 
> Imagine a super-smart student sitting in a closed room taking an exam:
> - **Standalone LLM (Closed-Book Exam):** The student can only remember what they studied months ago (training data) plus a calculator on their desk (tools). Now you ask: *"How many sick leaves does my company allow?"* Since they have never seen your private company handbook, they either say *"I don't know"* or guess confidently (**hallucinate**)!
> - **Retraining (Brain Surgery):** To teach the student your company rules, you put them back in school for weeks at huge cost. And next week when HR updates one policy, you have to do it all over again!
> - **RAG — Retrieval-Augmented Generation (Open-Book Exam):** Instead of retraining, you hand the student your company binder. When a question comes in, a helper flips to the exact page about sick leave, highlights it, and hands it to the student along with the question. Now the student writes a fast, 100% accurate answer!

---

> [!NOTE]
> **Analogy 2: Meaning GPS Coordinates & Arrow Angles 🧭**
> 
> Computers cannot read feelings or synonyms like `"sick leave"` vs `"day off"`. Instead, an **Embedding Model** turns every word or sentence into a **GPS coordinate list** (a vector of numbers) in a meaning map:
> - `"car"` and `"automobile"` land in almost the exact same neighborhood on the map.
> - `"banana"` lands far away in the fruit neighborhood.
> 
> To measure whether two sentences have the same meaning, we draw arrows from `(0, 0)` to each coordinate and check the **angle between the arrows**:
> - Pointing in the **same direction** (small angle $\approx 0^\circ$) $\rightarrow$ **Same meaning!**
> - Pointing **perpendicular** ($90^\circ$) $\rightarrow$ **Completely unrelated!**

---

### 3. 🗺️ Visual Architecture & Execution Flow

#### A. Why We Need RAG & How RAG Works
![Without RAG vs With RAG Architecture](images/rag_comparison.jpg)

#### B. How Text Becomes a Vector (Tokenization $\rightarrow$ Pooling $\rightarrow$ Semantic Map)
![Embeddings, Pooling & Semantic Vector Space](images/embeddings_pooling.jpg)

#### C. Cosine Similarity Geometry (Measuring Angle, Not Length)
![Cosine Similarity Geometry & Formula](images/cosine_similarity.jpg)

#### D. End-to-End Semantic Retrieval Loop (Mermaid Pipeline)
```mermaid
flowchart LR
    subgraph Offline ["📦 Knowledge Base Preparation"]
        KB["🏢 Company Knowledge Base<br/>(Tech Doc, RCA, Leave Policy,<br/>Medical Policy, Hiring Process)"] --> EM1["🧠 Same Embedding Model<br/>(nomic-embed-text)"]
        EM1 --> VecDB["🔢 Stored Document Vectors<br/>(768 Numbers Each)"]
    end

    subgraph Runtime ["⚡ Live User Query Flow"]
        U["👤 User Query:<br/>'How many sick leaves are allowed?'"] --> EM2["🧠 Same Embedding Model<br/>(nomic-embed-text)"]
        EM2 --> QV["🔢 Query Vector<br/>[0.02, -0.11, ...]"]
        QV --> Cos["📐 Cosine Similarity Match<br/>dot(A, B) / (||A|| * ||B||)"]
        VecDB --> Cos
        Cos --> TopCtx["📄 Best Matching Context<br/>(Leave Policy Document)"]
        U --> Prompt["📝 Augmented Prompt<br/>(Query + Relevant Context)"]
        TopCtx --> Prompt
        Prompt --> LLM["🤖 Chat LLM<br/>(qwen2.5:1.5b)"]
        LLM --> Ans["💬 Accurate Grounded Answer"]
    end
```

---

### 4. 🔍 Step-by-Step Concept Breakdown (In Lecture Order)

#### A. Recap: Where Our AI Agent Stands (Module 12)
Before starting RAG, our AI agent already has 7 core capabilities built from scratch in [foundation.md](foundation.md):
1. **Chat Loop** (`while True` continuous CLI interaction)
2. **Memory** (persistent conversation via `messages` history list)
3. **System Prompt** (controls assistant role and behavior)
4. **Tool Calling** (model requests external Python functions)
5. **Chained Tool Calling / Agent Loop** (bounded multi-step `for step in range(MAX_STEPS)` loop)
6. **Debug Mode** (clean ANSI-colored internal step logs)
7. **LLM Response Streaming** (real-time word-by-word printing + safe `Ctrl+C` interrupts)

> [!TIP]
> **3 Core Concepts Before Coding RAG:**  
> 1. **Embeddings** (turning text into meaning numbers)  
> 2. **Vector DB** (storing and searching those numbers fast)  
> 3. **RAG** (finding relevant context and injecting it into the LLM prompt)

---

#### B. Why Do We Even Need RAG?
Right now, our AI agent knows information from **only two sources**:
1. **Training Knowledge:** Everything the LLM learned before release.
2. **Tools:** Real-time functions we gave it (like current time or city weather).

Suppose you want to build an AI assistant for **your own company**. Every company has private internal information:
- Leave policies, medical policies, HR guides, Root Cause Analysis (RCA) docs, technical architecture docs, hiring process docs.

What happens if a user asks: *"What is the leave policy of my organization?"*
- **Option 1 — Ask the LLM directly:** The LLM has never seen your private docs. It either says *"I don't know"* or **hallucinates** a fake policy with high confidence!
- **Option 2 — Retrain the model (`qwen3:4b`):** Retraining a language model on company documents is **slow**, **costly**, and painful to maintain every time a rule changes.
- **Option 3 — Fix it with RAG (Retrieval-Augmented Generation):** Keep the model untouched! Instead:
  1. **Retrieve** the relevant sections from your private **Knowledge Base**.
  2. **Augment** (add) that context into the prompt alongside the user's query.
  3. **Generate** a grounded response using the knowledge you just gave it.

---

#### C. Relevant Context: Why Exact Word Search Fails (Semantic Search)
Imagine your Knowledge Base has 5 folders:
`Tech Doc` | `RCA Doc` | `Leave Policy Doc` | `Medical Policy Doc` | `Hiring Process Doc`

Now suppose a user asks:
> *"How many sick leaves are allowed in my org?"*

Why can't we just search the files using exact `Ctrl+F` string matching?
Because users write the **same meaning** using **different words**:
- `"How many sick leaves are allowed?"`
- `"How many days off are available?"`
- `"What is our vacation / holiday allowance?"`

If the company document uses the word `"days off"` instead of `"leaves"`, exact keyword matching finds **zero results**!
We need **Semantic Search**—a search that understands **meaning**, not just spelling.

---

#### D. How Embeddings Capture Meaning
When text enters an embedding pipeline, it flows through four stages:

$$\text{Text} \longrightarrow \text{Token} \longrightarrow \text{Token ID} \longrightarrow \text{Embedding Vector (List of Numbers)}$$

Because embedding models are trained so that **similar words get similar number lists**, semantically related words sit right next to each other:

```python
car        = [ 0.82,  0.10, -0.35,  0.61,  0.05, -0.22,  0.47,  0.09, ...]
automobile = [ 0.79,  0.14, -0.31,  0.58,  0.02, -0.25,  0.51,  0.06, ...]  # Very close to 'car'!
banana     = [-0.12,  0.71,  0.44, -0.08,  0.66,  0.31, -0.20,  0.52, ...]  # Completely different!
```

> [!NOTE]
> **Do humans hand-pick what each column number means?**  
> No! You cannot point to index `0` and say *"index 0 means has wheels"*. The model automatically learns hundreds of hidden dimensions during training so that words with similar meanings share similar patterns. Best of all: **we do not create these vectors manually—the Embedding Model generates them for us!**

---

#### E. Chat Model vs. Embedding Model & Naming Convention

Just like we use a chat model for talking, we download a specialized **Embedding Model** (`nomic-embed-text:latest`) in Ollama:

| Feature | Chat Model (`qwen2.5:1.5b` / `qwen3:4b`) | Embedding Model (`nomic-embed-text:latest`) |
| :--- | :--- | :--- |
| **Primary Job** | Generates human-like text replies | Generates numeric vectors (lists of floats) |
| **What it Represents** | Language generation & reasoning | Semantic **meaning** in math space |
| **Main Use Case** | Chatting, answering, tool calling | Searching & matching similarity |
| **Output Shape** | Words / sentences / tool JSON | Fixed-length vector (**768 dimensions**) |

##### Decoding Model Names:
- **Chat Model (`qwen3:4b`):** `[Model Family: qwen]` + `[Generation: 3]` : `[Parameter Count: 4b]`
- **Embedding Model (`nomic-embed-text:latest`):**
  `[Provider/Family: nomic]` - `[Task/Type: embed]` - `[Architecture/Base: text]` : `[Version: latest]`  
  *(Optional dimension size is usually **768** by default; note that image-based embedding models also exist!)*

##### Downloading & Checking Locally:
```bash
ollama pull nomic-embed-text
ollama list
```
Output shows both models ready offline:
- `nomic-embed-text:latest` (**274 MB**)
- `qwen2.5:1.5b` (**986 MB**)

---

#### F. Calling the Embedding API & What "Pooling" Means
Remember how we called our chat model?
- **Chat Models:** `client.chat.completions.create(model=..., messages=..., tools=..., stream=...)`
- **Embedding Models:** `client.embeddings.create(model=EMBED_MODEL, input=...)`

Ollama follows the **exact same OpenAI SDK API pattern**! You can pass either:
- A single string: `input="I am a good person"` $\rightarrow$ returns 1 vector in `response.data[0].embedding`.
- A list of strings: `input=["I am a good boy", "He is a coder"]` $\rightarrow$ returns **one vector per input** (`response.data[0].embedding`, `response.data[1].embedding`).

##### 🔍 What is Pooling?
When you send `"I am a good person"`, the model breaks the sentence into tokens (`"I"`, `"am"`, `"a"`, `"good"`, `"person"`), assigns each a Token ID, and looks up a vector for every single token.
**Pooling** is the process of **combining all those individual token vectors into ONE final vector** that represents the meaning of the entire sentence!

---

#### G. How Do We Compare Two Vectors? (Cosine Similarity)
Suppose we have two vectors in 2D space to keep things visual:
- $[1, 0]$ has length $\sqrt{1^2 + 0^2} = 1$ (points **right**)
- $[2, 0]$ has length $\sqrt{2^2 + 0^2} = 2$ (also points **right**, twice as long)
- $[1, 1]$ has length $\sqrt{1^2 + 1^2} = \sqrt{2}$ (points **45° diagonally**)
- $[0, 1]$ has length $\sqrt{0^2 + 1^2} = 1$ (points **straight up**, perpendicular $90^\circ$)

Notice $[1, 0]$ and $[2, 0]$ have different lengths, **but they point in the exact same direction**!  
**Cosine Similarity** ignores length and measures the **angle between two vector arrows**:

$$\text{Cosine Similarity} = \frac{A \cdot B}{\|A\|\|B\|}$$

Testing $[1, 0]$ and $[2, 0]$:
$$\frac{(1 \times 2) + (0 \times 0)}{1 \times 2} = \frac{2}{2} = \mathbf{1.0} \quad (\text{Identical direction = Similar!})$$

| Cosine Score | Geometric Angle | Meaning in RAG Search |
| :--- | :--- | :--- |
| **Close to `1.0`** | Small angle ($\approx 0^\circ$) | **Highly Similar** — vectors point in the same direction. |
| **Around `0.0`** | Perpendicular ($90^\circ$) | **Unrelated** — dot product of perpendicular vectors is `0`. |
| **Negative (`< 0`)** | Opposite ($180^\circ$) | **Opposite meaning** (rare in text embeddings). |

> [!WARNING]
> **Score Thresholds Vary by Model:**  
> What counts as a "good" score (e.g. `> 0.65` vs `> 0.75`) depends on which embedding model you use. Always test your own model on real examples first!

---

#### H. Fast Vector Math with NumPy & Our Ultimate RAG Goal
Calculating dot products and lengths manually with loops is tedious. Python's **NumPy** (*Numerical Python*, introduced in 2005) solves massive vector math in two lines:
- **Dot Product:** `np.dot(A, B)`
- **Vector Length (Magnitude / Norm):** `np.linalg.norm(A)` and `np.linalg.norm(B)`

> [!IMPORTANT]
> **The Inviolable Same-Model Rule:**  
> If you embed your company **Knowledge Base** using `Model 1` (`nomic-embed-text`), you **must** also embed every **User Query** using `Model 1`!  
> If you later switch your query model to `Model 2` (for example, OpenAI or another Ollama embedder), all your old Knowledge Base vectors become **useless**, and you must re-embed the entire Knowledge Base from scratch using `Model 2`.

---

### 5. 💻 Code Walkthrough & Line-by-Line Anatomy

#### Part A: Generating & Inspecting Embeddings — [`code/RAG/test_embedding.py`](../code/RAG/test_embedding.py)

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:11434/v1")
API_KEY = os.getenv("API_KEY", "dummy_key")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

texts = [
    "I am a good person",
    "Python is a good language",
    "He is a good coder",
]

response = client.embeddings.create(
    model=EMBED_MODEL,
    input=texts,
)

for idx, item in enumerate(response.data):
    vector = item.embedding
    print(f"Embedding #{idx} ('{texts[idx]}'):")
    print(f"  - Vector Dimensions : {len(vector)}")
    print(f"  - First 5 Values    : {vector[:5]}\n")
```

#### 🔍 Line-by-Line Anatomy:
- **`EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")`:** Reads the active embedding model from `.env` cleanly instead of hardcoding model names inside scripts.
- **`input=texts`:** Passing a Python `list` of 3 strings generates 3 independent 768-D vectors in a single API call (`response.data[0]`, `response.data[1]`, `response.data[2]`).
- **`vector[:5]`:** Prints only the first 5 floating-point numbers so the terminal stays readable instead of flooding the screen with 768 floats.

---

#### Part B: Cosine Similarity & Semantic Search — [`code/RAG/semantic_search_test.py`](../code/RAG/semantic_search_test.py)

```python
import numpy as np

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
```

#### 🔍 Line-by-Line Anatomy:
- **`np.array(..., dtype=np.float32)`:** Converts Python float lists into fast contiguous NumPy numeric arrays.
- **`np.linalg.norm(a)`:** Computes Euclidean vector length (`linalg` = Linear Algebra, `norm` = vector magnitude $\|A\|$).
- **`if len_a == 0 or len_b == 0:`:** Defensive guard preventing division-by-zero crashes if an empty string ever produces a zero vector.
- **`f"{sim_1_2:.2f}"`:** Formats the floating-point similarity score cleanly to 2 decimal places (`0.70` vs `0.33`).

---

### 6. 🧩 Before vs. After Code Evolution Matrix

| Capability | Phase 8 (Module 12: Foundation) | Phase 9 (Module 13: RAG Foundations) | Engineering Breakthrough |
| :--- | :--- | :--- | :--- |
| **Knowledge Sources** | Public training memory + external API tools | Prepared for private internal documents | Bridges the gap between public LLMs and private data. |
| **Active Models** | Chat model only (`qwen2.5:1.5b`) | Chat model + `nomic-embed-text` (768-D) | Separates text *generation* from semantic *representation*. |
| **Text Matching** | Exact strings / literal function names | Numeric semantic vectors via **Pooling** | Recognizes synonyms (`leave` $\leftrightarrow$ `days off`) by meaning. |
| **Dependencies** | `openai`, `python-dotenv`, `requests` | Added `numpy==2.5.5` | Enables fast vectorized dot-product & norm math. |
| **Similarity Measurement** | None | Cosine Similarity via `np.dot` & `np.linalg.norm` | Scores directional similarity cleanly (`0.70` vs `0.33`). |

---

### 7. 🏆 The 3 Golden Takeaways

1. **RAG Beats Retraining for Private Data:** Never retrain an entire LLM just to teach it company policies. Retrieve relevant facts dynamically from a Knowledge Base and inject them into the prompt.
2. **Cosine Similarity Compares Meaning via Angles:** Embeddings turn text into directional arrows. Two sentences about the same topic point in the same direction (score close to `1.0`), even if they use completely different words.
3. **Never Mix Embedding Models:** Your Knowledge Base and your User Queries must **always** share the exact same embedding model (`nomic-embed-text`). Changing models requires re-embedding your entire dataset.

---

### 8. ⚠️ Common Traps & Real-World Gotchas

1. **The Model Mismatch Trap:**  
   - *Problem:* Embedding your documents with `nomic-embed-text`, then switching `.env` to another embedding model for queries without updating stored vectors.  
   - *Underlying Cause:* Different models map meanings to incompatible coordinate spaces and even different vector lengths (e.g., 768 vs. 1024).  
   - *Defensive Fix:* Always tie your stored vector files to the `EMBED_MODEL` that created them, and re-embed all docs whenever `EMBED_MODEL` changes.

2. **Exact-Match String Search Trap:**  
   - *Problem:* Searching company handbooks with `if "sick leave" in doc_text` returns nothing when the user types *"days off"* or *"holiday allowance"*.  
   - *Underlying Cause:* Literal substring checks ignore semantic meaning.  
   - *Defensive Fix:* Convert both docs and queries into embeddings and rank with Cosine Similarity.

3. **Missing Zero-Norm Safety Check:**  
   - *Problem:* Empty or corrupted text returns a zero vector, causing `ZeroDivisionError` or `NaN` inside `dot_prod / (len_a * len_b)`.  
   - *Defensive Fix:* Check `if len_a == 0 or len_b == 0: return 0.0` before dividing.

---

### 9. 🎓 Technical Interview Flashcards

**Q1: Why choose RAG instead of fine-tuning / retraining an LLM for company policy Q&A?**  
> **Answer:** Retraining an LLM is computationally expensive, slow, and poorly suited for frequently changing facts like HR or leave policies—plus models can still hallucinate facts memorized in weights. RAG keeps the LLM weights frozen and injects fresh, verified passages from an external Knowledge Base directly into the prompt at query time, making answers accurate, updatable in seconds, and far cheaper.

**Q2: What is "Pooling" in the context of text embeddings?**  
> **Answer:** When an input sentence is processed, it is split into multiple tokens, each mapped to a Token ID and an individual token vector. **Pooling** is the step that aggregates all those separate token vectors into a single fixed-length vector (such as 768 floats) representing the holistic meaning of the full sentence.

**Q3: Why do RAG pipelines use Cosine Similarity instead of plain Euclidean distance?**  
> **Answer:** Cosine Similarity measures the **angle** between vectors rather than their raw length. A short query like *"sick leave days"* and a detailed paragraph explaining the sick leave policy have different vector magnitudes due to text length, but because they share semantic meaning, they point in almost the same direction—giving a high cosine similarity close to `1.0`.

---

### 10. 🧪 Live Verification & Test Matrix

Tested locally on **Intel Core i3** running Ollama `nomic-embed-text:latest` (274 MB) with `numpy==2.5.5`:

| Script / Test Case | Input Tested | Observed Output | Status |
| :--- | :--- | :--- | :---: |
| [`code/RAG/test_embedding.py`](../code/RAG/test_embedding.py) | 3 strings (`"I am a good person"`, `"Python is a good language"`, `"He is a good coder"`) | Returned 3 independent vectors, each with **768 dimensions**; printed clean 5-element slices per vector. | ✅ **PASS** |
| [`code/RAG/semantic_search_test.py`](../code/RAG/semantic_search_test.py) *(Related)* | `"Python is a programming language"` vs.<br>`"Python is used to write AI related code snippets"` | **Cosine Similarity = `0.70`** (High semantic alignment) | ✅ **PASS** |
| [`code/RAG/semantic_search_test.py`](../code/RAG/semantic_search_test.py) *(Unrelated)* | `"Python is a programming language"` vs.<br>`"I love eating apples every morning"` | **Cosine Similarity = `0.33`** (Low unrelated score) | ✅ **PASS** |

---
