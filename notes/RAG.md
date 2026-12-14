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


---

## 🚀 [Phase 10] - Building the Knowledge Base & Exposing Unchunked RAG Limitations

<div align="center">

[![Module](https://img.shields.io/badge/Module-14-E53935?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-COMPLETED-00C853?style=for-the-badge)](#)
[![Topic](https://img.shields.io/badge/Topic-Knowledge_Base_%26_Document_Search-1E88E5?style=for-the-badge)](#)
[![Model](https://img.shields.io/badge/Embedding-Nomic_768D-7C4DFF?style=for-the-badge)](#)
[![Experiment](https://img.shields.io/badge/Design-Naive_RAG_Baseline-FF6F00?style=for-the-badge)](#)

</div>

> **Milestone Focus:** Module 14 — *Building a Corporate Knowledge Base, Document-Level Semantic Search & Why Chunking Is Needed*  
> **Status:** `COMPLETED`  
> **Prerequisites:** [Module 13: RAG Embeddings, Pooling & Semantic Search](#phase-9---start-building-rag-embeddings-pooling--cosine-similarity)  
> **Code Location:** [`code/RAG/doc_search.py`](../code/RAG/doc_search.py) & [`code/RAG/knowledge_base/`](../code/RAG/knowledge_base/)  
> **Hardware Profile:** Intel Core i3 (CPU Inference, Local Ollama, 0 API Cost)  

---

### 1. 🎯 Learning Objectives & Context

- **RAG Big Picture:** Review the complete retrieval flow: user query $\rightarrow$ query embedding $\rightarrow$ match against knowledge base embeddings $\rightarrow$ attach matching context to prompt $\rightarrow$ LLM answers accurately.
- **Why Build Without Chunking First?** Intentionally build a **naive (unchunked)** RAG pipeline (`1 full document = 1 embedding vector`) first so you *feel* why chunking is mandatory instead of just memorizing the rule.
- **Build a Real Knowledge Base (`KB_FOLDER`):** Create 7 internal company policy text files (`leave_policy.txt`, `medical_policy.txt`, `hiring_process.txt`, `hr_docs.txt`, `rca_docs.txt`, `tech_docs.txt`, `travel_expense.txt`) and configure `KB_FOLDER` in `.env`.
- **Safe Cross-OS File Ingestion:** Master `os.listdir()`, `sorted()`, `os.path.join()`, `with open(...)`, and why `encoding="utf-8"` is critical on Windows vs. Linux/macOS.
- **Document Search & Ranking:** Build `load_documents()`, `add_embeddings()`, `search()` (using custom `lambda` descending sort + `results[:top_k]`), and `test()`.
- **Diagnose the 4 Limitations of Unchunked RAG:** Expose Blurry Vectors, Slow Startup Re-Loading, Context Window Overload, and the False-Positive Top-$K$ Trap.

---

### 2. 🗺️ Visual Architecture & The 4 Flaws

#### A. Document-Level RAG Pipeline (`doc_search.py`)
![Module 14 Document Search Pipeline](images/doc_search_pipeline.jpg)

#### B. Execution Flow (Naive Search Loop)
```mermaid
flowchart LR
    KB["📂 knowledge_base/<br/>(7 .txt Policy Files)"] --> L["📖 load_documents()<br/>(sorted + encoding='utf-8')"]
    L --> E["🧠 add_embeddings()<br/>(1 Full File = 1 768-D Vector)"]
    Q["👤 User Query:<br/>'How many days for maternity leave?'"] --> QE["🔢 Query Vector (768-D)"]
    E --> S["📐 search(top_k=3)<br/>Cosine Similarity + Lambda Sort"]
    QE --> S
    S --> R["📊 Ranked Matches:<br/>1. leave_policy.txt (0.69)<br/>2. medical_policy.txt (0.54)<br/>3. travel_expense.txt (0.52)"]
```

---

### 3. 🔍 Step-by-Step Concept Breakdown (In Lecture Order)

#### A. Recap & Why We Skip Chunking First
In [Module 13](#phase-9---start-building-rag-embeddings-pooling--cosine-similarity), we mastered embeddings, cosine similarity, and semantic search. Now we build our **Knowledge Base (KB)**.

Normally, production RAG splits each file into small **chunks** ($C_1, C_2, C_3$) and embeds every chunk. However, in this module we deliberately embed **the entire file as ONE single vector** (`D1 -> 1 vector`, `D2 -> 1 vector`, ...). Why? Because seeing the exact bugs this causes makes the reason for chunking unforgettable!

> [!TIP]
> **💡 Bonus Tips — Whole-Document RAG:**
> - **Quick Summary:** We intentionally create a simple baseline where each `.txt` file gets a single 768-D vector so we can test semantic ranking and watch where whole-file RAG breaks down.
> - **Intuition (Hinglish):** *Seedha shortcut rattne ke bajaye pehle bina chunking ke RAG bana ke dekho — jab khud problem dikhegi (poora book bhejna vs 2 line bhejna), tab chunking kyun zaroori hai woh humesha ke liye dimaag mein baith jayega!*
> - **Real-World Example:** Like storing only **one** summary tag for an entire 500-page employee handbook instead of indexing each chapter separately.

---

#### B. Creating the Company Knowledge Base (`KB_FOLDER`)
We create a folder [`code/RAG/knowledge_base/`](../code/RAG/knowledge_base/) containing **7 corporate documents** for a sample company (*Zorvex Technologies*):

| File Name | Contents Covered |
| :--- | :--- |
| `hiring_process.txt` | 5 interview stages, 5-day offer timeline, referral bonus, background verification |
| `hr_docs.txt` | Working hours, 3-day hybrid model, probation notice period, appraisal cycle |
| `leave_policy.txt` | Casual leave (12 days), earned leave, sick leave (10 days), maternity (26 weeks) & paternity leave |
| `medical_policy.txt` | 500,000 INR group insurance, dependents, cashless hospitals, maternity delivery cover |
| `rca_docs.txt` | P0/P1 outage severity, 48-hour blameless postmortem, escalation paths |
| `tech_docs.txt` | Tue–Thu deployment windows, PR peer reviews, API versioning, secret hygiene |
| `travel_expense.txt` | 14-day flight rule, hotel caps (6,000 / 4,000 INR), 1,200 INR daily meal per diem |

We save the folder location in `.env`:
```env
KB_FOLDER="code/RAG/knowledge_base"
```

---

#### C. Loading Documents & Why `encoding="utf-8"` Matters (`load_documents`)
We read every `.txt` file into a Python list of dictionaries:

```python
[
    {
        "source": "leave_policy.txt",
        "text": "Leave Policy - Casual Leave\nEvery employee at Zorvex...\n\nLeave Policy - Earned Leave..."
    },
    ...
]
```

Notice `\n` marks a normal line break (title to paragraph) and `\n\n` marks a blank line between sections.

##### Crucial Python Engineering Details:
1. **`sorted(os.listdir(folder))`:** Lists all filenames inside `KB_FOLDER` in deterministic alphabetical order.
2. **`if not name.endswith(".txt"): continue`:** Safety filter so non-text files are skipped.
3. **`os.path.join(folder, name)`:** Safely joins directory and filename across Windows (`\`) and Linux/macOS (`/`).
4. **`with open(path, "r", encoding="utf-8") as f:`:**
   - **`with`:** Guarantees the file is automatically closed when reading finishes (even if an error happens).
   - **`"r"`:** Opens the file in read-only mode.
   - **`encoding="utf-8"`:** Computers store files as raw bytes (`0101...`), not letters. Without specifying `"utf-8"` as the standard translation rulebook, symbols like `₹` can decode differently on Windows vs. Linux and crash with `UnicodeDecodeError`.

> [!TIP]
> **💡 Bonus Tips — `encoding="utf-8"` & `with open`:**
> - **Quick Summary:** Always wrap file reads in `with open(..., "r", encoding="utf-8")` so resources auto-close and special symbols never break across operating systems.
> - **Intuition (Hinglish):** *Computer ko ABCD samajh nahi aata, usko sirf 0 aur 1 (bytes) dikhte hain. `encoding="utf-8"` ek universal dictionary/rulebook hai jo Windows, Mac aur Linux sabko batata hai ki har byte ka matlab exact wahi character hai (jaise `₹` symbol).*
> - **Real-World Example:** Opening a CSV or HR document containing `₹50,000` or curly quotes on a Windows server without `utf-8` often throws a `UnicodeDecodeError: 'charmap' codec can't decode byte` crash in production.

---

#### D. Adding Embeddings & Searching (`add_embeddings` + `search`)
1. **`add_embeddings(documents)`:** Loops over each document dictionary, embeds the full `doc["text"]`, and attaches `doc["vector"]` (768 floats).
2. **`search(query, documents, top_k=3)`:**
   - Converts the user query into `query_vector`.
   - Calculates `cosine_similarity(query_vector, doc["vector"])` for every document.
   - Collects `{"score", "source", "text", "size"}` into `results`.
   - Sorts descending using a custom Python lambda key:
     ```python
     results.sort(key=lambda record: record["score"], reverse=True)
     return results[:top_k]
     ```

> [!TIP]
> **💡 Bonus Tips — Custom Lambda Sorting:**
> - **Quick Summary:** `results.sort()` doesn't know how to sort a list of dictionaries on its own; passing `key=lambda record: record["score"], reverse=True` sorts highest similarity first, and `results[:top_k]` slices the top matches.
> - **Intuition (Hinglish):** *`results` ek dictionary ki list hai — Python confuse ho jayega ki score se sort kare ya filename se! `lambda record: record["score"]` ek chhota inline rule hai jo bolta hai: "sirf `score` dekh ke bade se chhota (`reverse=True`) arrange kar do."*
> - **Real-World Example:** Sorting an e-commerce search result list of product dictionaries by `rating` or `price` descending, then taking the top 3 items (`[:3]`).

---

#### E. The 4 Fatal Limitations of Unchunked RAG

![4 Limitations of Unchunked RAG](images/unchunked_rag_limitations.jpg)

Testing [`code/RAG/doc_search.py`](../code/RAG/doc_search.py) worked nicely on tiny 14-line demo files, **but exposed 4 serious production flaws**:

1. **Problem 1 — One Embedding Per Document Is "Blurry":**
   - `leave_policy.txt` covers 5 unrelated topics (Casual, Earned, Sick, Maternity, Disciplinary action). Compressing a huge multi-topic file into **one single 768-D vector** blurs all those details together into a vague average.
   - *Fix:* Split documents into **chunks** (one topic/section per chunk).

2. **Problem 2 — Re-Loading & Re-Embedding on Every Restart Is Slow:**
   - Every time our agent restarts, `load_documents()` and `add_embeddings()` run again from scratch. With 7 small files this takes seconds; with 10,000 company PDFs it becomes unusable!
   - *Fix:* Compute embeddings once and save them locally to disk (JSON / Vector Store), loading straight from disk on future restarts.

3. **Problem 3 — Sending Too Much Text Overflows & Distracts the LLM:**
   - When the user only asked about **maternity leave** (2 lines in `leave_policy.txt`), whole-document retrieval passes the **entire file** into the prompt. Real enterprise docs are hundreds of pages long—exceeding the **context window limit**, slowing down inference, and distracting small models (`qwen2.5:1.5b` / `qwen3:4b`).
   - *Fix:* Send only the small, focused **chunks** that actually match the question.

4. **Problem 4 — The "Best Score" Always Exists (False-Positive Trap):**
   - Look what happened when we asked an irrelevant question: `"Who is my best friend in my office?"`
   - Even though **no document** mentions your best friend, `top_k=3` still forced 3 documents back (`hr_docs.txt` scored `0.49`)! If sent blindly to the LLM, the model gets confused or hallucinates.
   - *Fix:* Add a **minimum similarity threshold check**; if the top score is below the threshold, inform the user *"Nothing in the knowledge base relates to your query"* and do not inject noise into the LLM prompt.

> [!TIP]
> **💡 Bonus Tips — Why These 4 Flaws Matter:**
> - **Quick Summary:** Whole-document RAG gives blurry vectors, wastes startup time re-embedding, floods the LLM prompt with irrelevant text, and blindly returns "top matches" even for out-of-domain questions.
> - **Intuition (Hinglish):** *1) Poori kitaab ka ek vector = dhundhla photo; 2) Har baar shuru se embed karna = roz roz syllabus naye se likhna; 3) 2 line ke answer ke liye poori book LLM ko dena = model confuse & slow; 4) Agar question out-of-syllabus ho tab bhi Top-3 return karna = galat context bhejna!*
> - **Real-World Example:** On a customer support bot, asking *"Who won yesterday's cricket match?"* should trigger a fallback *"No company docs found"* instead of feeding the Refund Policy into the prompt just because it scored `0.41`!

---

### 4. 💻 Code Walkthrough & Line-by-Line Anatomy

Implementation: [`code/RAG/doc_search.py`](../code/RAG/doc_search.py)

```python
def load_documents(folder: str = KB_FOLDER) -> list:
    """Reads all .txt files from the knowledge base folder using UTF-8 encoding."""
    documents = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(folder, name)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({"source": name, "text": f.read()})
    return documents


def add_embeddings(documents: list) -> list:
    """Generates and attaches one full-document embedding vector per document."""
    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["vector"] = vector
    return documents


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
    results.sort(key=lambda record: record["score"], reverse=True)
    return results[:top_k]
```

#### 🔍 Key Code Highlights:
- **`doc["vector"] = vector`:** Enriches each document dictionary in-place so filename, raw text, and 768-D vector stay grouped cleanly together.
- **`len(doc["text"])`:** Tracks document character size so we can directly observe how much bloated text whole-file retrieval pulls in (`903 characters` vs. a ~180-char chunk later).
- **`test(user_query, documents, top_k=3)`:** Clean test runner printing `f"{record['score']:.2f} - {record['source']} ({record['size']} characters)"`.

---

### 5. 🧩 Before vs. After Code Evolution Matrix

| Feature / Pattern | Module 13 (`semantic_search_test.py`) | Module 14 (`doc_search.py`) | Next Target (Module 15: Chunking) |
| :--- | :--- | :--- | :--- |
| **Data Source** | 3 hardcoded Python strings | 7 external `.txt` files in `knowledge_base/` | Split documents into logical section chunks |
| **Granularity** | Single sentence per vector | 1 entire document = 1 vector (Blurry) | 1 focused section = 1 crisp vector |
| **Storage & Boot** | Ephemeral variables | Re-loaded & re-embedded every run | Saved to disk (`vector_store.json`) |
| **Ranking** | Printed 2 manual scores | Full loop + `lambda` descending sort + `[:top_k]` | Thresholded chunk ranking |

---

### 6. 🏆 The 3 Golden Takeaways

1. **Always Use `encoding="utf-8"` with `with open`:** Guarantees cross-platform consistency and prevents file descriptor leaks or symbol decoding crashes.
2. **Never Embed Huge Multi-Topic Files into One Vector:** Whole-document vectors blur specific details and overload LLM context limits; **chunking** is mandatory.
3. **Top-$K$ Needs a Relevance Threshold:** "Highest score" does not mean "relevant"—always guard against out-of-domain queries returning low-scoring garbage.

---

### 7. ⚠️ Common Traps & Real-World Gotchas

1. **The OS Character Encoding Crash (`UnicodeDecodeError`):**
   - *Problem:* `open(path, "r")` works on Linux/macOS but fails on Windows when reading `₹`, em-dashes, or curly quotes.
   - *Fix:* Always write `open(path, "r", encoding="utf-8")`.
2. **The Ollama Connection Refused Trap (`WinError 10061`):**
   - *Problem:* Calling `get_embedding()` fails with `APIConnectionError` if the local Ollama daemon isn't running.
   - *Fix:* Ensure `ollama serve` is active in the background before running RAG scripts.
3. **The Irrelevant Query Context Pollution Trap:**
   - *Problem:* Asking `"Who is my best friend in office?"` returns `hr_docs.txt` (`0.49`), tricking the LLM into answering off-topic nonsense.
   - *Fix:* Filter results below a minimum similarity threshold before passing context to the LLM.

---

### 8. 🎓 Technical Interview Questions (Click to Reveal)

**Q1: What are the key steps of a RAG pipeline from raw documents to final answer?**
<details>
<summary>Click to reveal answer</summary>

> 1. Load documents from the Knowledge Base and split them into **chunks**.
> 2. Convert each chunk into tokens $\rightarrow$ token IDs $\rightarrow$ **embedding vectors** (stored for search).
> 3. Embed the incoming **user query** using the **exact same embedding model**.
> 4. Compare vectors via **Cosine Similarity** (or a Vector DB index), filter/retrieve top relevant chunks, and inject them into the LLM prompt to synthesize a grounded answer.

</details>

**Q2: Why does embedding an entire large document into one vector hurt RAG accuracy?**
<details>
<summary>Click to reveal answer</summary>

> Because pooling hundreds of unrelated sections into a single 768-D vector averages their meanings together, creating a **blurry vector** with weak similarity to specific queries. Additionally, injecting a whole multi-page file floods the LLM's context window, slows inference, and distracts smaller models.

</details>

**Q3: Why is `top_k` retrieval dangerous on its own without a similarity score threshold?**
<details>
<summary>Click to reveal answer</summary>

> `results[:top_k]` mathematically guarantees returning $K$ documents even if the user asks an out-of-domain question (`0.49` similarity or lower). Passing unrelated documents into the prompt causes model confusion and hallucinations instead of a clean *"Information not found in knowledge base"* fallback.

</details>

**Q4: Why should you always pass `encoding="utf-8"` when opening `.txt` files in Python?**
<details>
<summary>Click to reveal answer</summary>

> Without an explicit encoding, Python relies on the operating system's default locale (e.g., `cp1252` on Windows vs. `utf-8` on Linux/macOS), causing `UnicodeDecodeError` or corrupted symbols when reading currency signs, emojis, or special punctuation.

</details>

---

### 9. 🧪 Live Verification & Test Matrix

Tested locally on **Intel Core i3** running Ollama `nomic-embed-text:latest` with `KB_FOLDER="code/RAG/knowledge_base"`:

| Test Case / Query | Observed Top-3 Output (`doc_search.py`) | Key Insight | Status |
| :--- | :--- | :--- | :---: |
| **KB Ingestion (`load_documents` + `add_embeddings`)** | `We have embedded 7 documents.` | Clean UTF-8 load across all 7 corporate files | ✅ **PASS** |
| **Query 1 (Valid Policy):**<br>`"How many days I will get for maternity leave ?"` | `0.69` — `leave_policy.txt` (`903 chars`)<br>`0.54` — `medical_policy.txt` (`775 chars`)<br>`0.52` — `travel_expense.txt` (`670 chars`) | Correctly ranked `leave_policy.txt` #1 and `medical_policy.txt` #2 | ✅ **PASS** |
| **Query 2 (Out-of-Domain):**<br>`"Who is my best friend in my office?"` | `0.49` — `hr_docs.txt` (`689 chars`)<br>`0.43` — `leave_policy.txt` (`903 chars`)<br>`0.42` — `hiring_process.txt` (`677 chars`) | Confirms **Problem #4**: Top-3 forces unrelated docs unless thresholded | ✅ **PASS** |

---


## 🚀 [Phase 11] - Fix Naive RAG: Section Chunking & Persistent Vector Store

<div align="center">

[![Module](https://img.shields.io/badge/Module-15-E53935?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-COMPLETED-00C853?style=for-the-badge)](#)
[![Topic](https://img.shields.io/badge/Topic-Chunking_%26_Vector_Store_Persistence-1E88E5?style=for-the-badge)](#)
[![Model](https://img.shields.io/badge/Embedding-Nomic_768D-7C4DFF?style=for-the-badge)](#)
[![Persistence](https://img.shields.io/badge/Storage-vector__store.json-FF6F00?style=for-the-badge)](#)

</div>

> **Milestone Focus:** Module 15 — *Document Chunking Strategies, Section Splitting (`\n\n`) & Saving Embeddings to Disk (`vector_store.json`)*  
> **Status:** `COMPLETED`  
> **Prerequisites:** [Module 14: Building the Knowledge Base & Unchunked RAG Limitations](#phase-10---building-the-knowledge-base--exposing-unchunked-rag-limitations)  
> **Code Location:** [`code/RAG/chunk_search.py`](../code/RAG/chunk_search.py) & [`code/RAG/knowledge_base/vector_store.json`](../code/RAG/knowledge_base/vector_store.json)  
> **Hardware Profile:** Intel Core i3 (CPU Inference, Local Ollama, 0 API Cost)  

---

### 1. 🎯 Learning Objectives & Context

- **Multi-Intent Queries & Why Chunking Is Mandatory:** See why a single question spanning two documents (*hospitalization leave days* + *reimbursed costs*) breaks naive document-level RAG whether `top_k=1` or `top_k=2`.
- **Chunk Definition & Sizing Guidelines:** Learn what makes a good chunk (*focused enough to match a query, complete enough to stand alone*) and industry sizing strategies (512–1024 tokens, recursive splitting, and chunk overlap).
- **Section-Level Chunking (`\n\n`):** Inspect how files store hidden newlines (`\n` and `\n\n`), build `chunk_document()` and `create_chunks()` using `chunks.extend(...)`, and attach `chunk_id` metadata alongside `source`, `text`, and `vector`.
- **Solve the Restart Bottleneck (`vector_store.json`):** Implement `save_vector_store()` (`json.dump(..., indent=4)`) and `load_vector_store()` (`json.load()`) controlled via `VECTOR_STORE_FILE` in `.env` so restarts load instantly from disk.
- **Analyze Remaining Production Limitations:** Understand vector store staleness, embedding model mismatch (`768-D` vs `1024-D` like `mxbai-embed-large`) with `"embed_model_used"` metadata fix, and batch embedding (`input=[...]` vs 1-by-1 HTTP calls).

---

### 2. 🗺️ Visual Architecture & Persistence Flow

#### A. Why Chunking Solves Multi-Intent Queries
![Why Chunking Solves Multi-Intent Queries](images/chunking_multi_intent.jpg)

#### B. Persistent Vector Store Lifecycle & Limitations
![Vector Store Persistence & Scaling Limits](images/vector_store_persistence.jpg)

#### C. Data Flow (`chunk_search.py`)
```mermaid
flowchart TD
    Start["🚀 Run chunk_search.py"] --> Check{"os.path.exists(VECTOR_STORE_FILE)?"}
    Check -- "YES (Warm Start)" --> Load["⚡ load_vector_store()<br/>json.load(f)"]
    Check -- "NO (Cold Start)" --> Docs["📂 load_documents(KB_FOLDER)"]
    Docs --> Split["✂️ create_chunks() -> chunk_document()<br/>Split on '\\n\\n' (1 Section = 1 Chunk)"]
    Split --> Embed["🧠 add_embeddings()<br/>768-D Vector per Chunk"]
    Embed --> Save["💾 save_vector_store()<br/>json.dump(..., indent=4)"]
    Load --> Search["📐 search(query, chunks, top_k=3)"]
    Save --> Search
```

---

### 3. 🔍 Step-by-Step Concept Breakdown (In Lecture Order)

#### A. Why Whole-Document RAG Fails Multi-Intent Queries
Suppose a user asks:
> *"How many days of leave can I take if I'm hospitalized, and what costs are covered?"*

This single prompt hides **two separate intents**:
1. **Leave days** $\rightarrow$ located inside `leave_policy.txt` (similarity `0.74` as a whole file).
2. **Hospital costs covered** $\rightarrow$ located inside `medical_policy.txt` (similarity `0.78` as a whole file).

Look at the dilemma without chunking:
- If `top_k = 1`: Only `medical_policy.txt` wins—the LLM never gets the leave rules!
- If `top_k = 2`: You send **both entire files**, stuffing thousands of extra irrelevant words into the prompt, exceeding context limits, and risking hallucinations.

**With Chunking:** We break both files into small chunks (`C0`, `C1`, `C2`, ...). Now `leave_policy.txt #C0` (`0.80`) and `medical_policy.txt #C1` (`0.79`) both win at the top, giving the LLM only the exact few lines it needs!

> [!TIP]
> **💡 Bonus Tips — Multi-Intent Queries & Chunking:**
> - **Quick Summary:** Chunking lets one user query pull the exact matching sections from multiple different files without overflowing the LLM prompt.
> - **Intuition (Hinglish):** *Agar user ne ek hi sawaal mein leave aur medical bill dono puch liya, toh poori-poori dono files bhejne par prompt bhar jayega! Chunking se har file ke sirf kaam ke 2–3 lines alag-alag files se pick ho jate hain — crisp, fast aur exact!*
> - **Real-World Example:** Asking a corporate bot *"What is my flight booking deadline and hotel reimbursement limit?"* pulls the `Flight Booking` chunk and `Hotel Accommodation` chunk cleanly instead of dumping entire travel manuals.

---

#### B. Chunk Definition, Sizing & Production Splitters

> **Chunk Definition:** *A small piece of a document—focused enough to match a query, and complete enough to be understood on its own.*

- **Is there a fixed standard size?** No—it depends on your data and retrieval goal.
- **Common rule of thumb:** **512 to 1024 tokens** (~**200 to 800 words**).
- **Production Splitters:** Real-world pipelines often use:
  1. **Recursive Splitting:** Try splitting by headings $\rightarrow$ paragraphs $\rightarrow$ sentences until each piece fits the size limit.
  2. **Overlapping Chunks:** Add a small overlapping tail between `C0` and `C1` so sentences or context aren't cut cleanly in half at boundaries.

---

#### C. Our Strategy: Section Splitting Using `\n\n`
Inspecting our `.txt` files reveals how lines are stored internally:
- Single `\n` separates a heading from its immediate paragraph line.
- Double `\n\n` (an empty line) separates one **complete policy section** from the next!

So we follow a clean strategy: **One Section = One Chunk**, splitting on `document["text"].split("\n\n")`:

##### Before (Whole-File Dictionary):
```python
{"source": "leave_policy.txt", "text": "Leave Policy - Casual Leave\n...\n\nLeave Policy - Earned Leave\n..."}
```

##### After (Granular Chunk Dictionary):
```python
{
    "source": "leave_policy.txt",
    "chunk_id": 3,
    "text": "Leave Policy - Maternity and Paternity Leave\nMaternity leave is 26 weeks of paid leave...",
    "vector": [0.0123, -0.0456, 0.0789, "... 768 floats total"]
}
```

> [!TIP]
> **💡 Bonus Tips — `.extend()` vs `.append()` in `create_chunks()`:**
> - **Quick Summary:** Because `chunk_document(doc)` returns a *list* of chunks for one file, use `chunks.extend(...)` (not `append`) so all file chunks merge into one flat master list.
> - **Intuition (Hinglish):** *`append()` poori list ko ek dabbe ki tarah andar daal dega (nested list ban jayegi!), jabki `extend()` har chunk ko nikaal ke seedha ek flat line mein lagata jata hai!*
> - **Real-World Example:** Merging daily shopping lists from 7 family members into one single flat grocery checklist instead of 7 separate folders.

---

#### D. Saving & Loading the Vector Store (`vector_store.json`)
Previously, every restart repeated: **Load KB $\rightarrow$ Chunk $\rightarrow$ Embed all chunks** again and again. Since our KB files haven't changed, that wastes time and compute.

We add `VECTOR_STORE_FILE="code/RAG/knowledge_base/vector_store.json"` in `.env`, plus two helpers:
1. **`save_vector_store(chunks)`:** Writes the chunk list to JSON with `json.dump(chunks, f, indent=4)` (`indent=4` formats the JSON cleanly across lines so humans can inspect it).
2. **`load_vector_store()`:** Reads the saved list back instantaneously via `json.load(f)`.

On boot:
- If `os.path.exists(VECTOR_STORE_FILE)` $\rightarrow$ load instantly from disk!
- Otherwise $\rightarrow$ chunk, embed, save to `vector_store.json`, and continue.

---

#### E. Remaining Limitations & Practical Fixes
Even with chunking and disk persistence, 3 important limitations remain:

1. **Stale Cache (`vector_store.json` becomes outdated):**
   - If someone edits a policy file in `knowledge_base/`, the saved `vector_store.json` still holds old vectors until rebuilt or refreshed.
2. **Embedding Model Mismatch (`768-D` vs `1024-D`):**
   - If `vector_store.json` was built with `nomic-embed-text` (**768 dimensions**) and later `.env` switches to `mxbai-embed-large` (**1024 dimensions**), query vectors and stored chunk vectors cannot be compared and will crash on dimension mismatch!
   - *Fix:* Store metadata like `{"embed_model_used": EMBED_MODEL}` inside the saved JSON and compare it against the active `EMBED_MODEL` before loading—raising a warning/rebuild if they differ.
3. **1-by-1 API Calls vs. Batch Embeddings:**
   - Currently `add_embeddings()` sends 1 HTTP API call per chunk (`~29–40` round-trips). Passing a **list of strings** in batches (e.g., 5, 10, or 15 at a time—OpenAI supports up to `2048` strings per request!) cuts 40 calls down to just **4 calls**, cutting HTTP overhead and speeding up ingestion drastically.

> [!TIP]
> **💡 Bonus Tips — Model Mismatch & Batching:**
> - **Quick Summary:** Always track which embedding model created your vector store, and pass chunks in batches (`input=[c1, c2, ..., c10]`) instead of individual HTTP calls.
> - **Intuition (Hinglish):** *1) Agar books ka index `Model A` se banaya aur search `Model B` se kiya toh coordinates hi alag duniya ke honge — crash pakka! 2) 40 baar ek-ek parcel courier bhejne se accha hai 10-10 ke 4 truck bhej do (`batch embedding`) — HTTP trips bachti hain aur speed badhti hai!*
> - **Real-World Example:** Saving `"embed_model_used": "nomic-embed-text"` in a header object inside `vector_store.json` prevents subtle production crashes when upgrading models months later.

---

### 4. 💻 Code Walkthrough & Line-by-Line Anatomy

Implementation: [`code/RAG/chunk_search.py`](../code/RAG/chunk_search.py)

```python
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


def save_vector_store(chunks: list, file_path: str = VECTOR_STORE_FILE) -> None:
    """Saves chunks (source, chunk_id, text, vector) to disk as formatted JSON."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


def load_vector_store(file_path: str = VECTOR_STORE_FILE) -> list:
    """Loads previously saved chunks and vectors directly from disk."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)
```

#### 🔍 Key Code Highlights:
- **`part.strip()` + `if clean_part:`:** Cleans leading/trailing spaces and skips empty blocks so no blank strings ever get sent to the embedding API.
- **`chunk_id += 1`:** Tracks the exact section index (`0, 1, 2...`) inside the source file for future source citations.
- **`json.dump(chunks, f, indent=4)` vs `json.load(f)`:** `dump` serializes Python dictionaries onto disk nicely formatted; `load` reads the JSON back directly into Python lists on warm startups.

---

### 5. 🧩 Before vs. After Code Evolution Matrix

| Feature / Pattern | Module 14 (`doc_search.py`) | Module 15 (`chunk_search.py`) | Improvement |
| :--- | :--- | :--- | :--- |
| **Granularity** | 1 full file = 1 blurry vector (`903 chars`) | 1 section (`\n\n`) = 1 crisp chunk (`~178 chars`) | Focused context, zero prompt flooding |
| **Metadata** | `{source, text, vector}` | `{source, chunk_id, text, vector}` | Enables pinpoint section citations |
| **Multi-Intent Queries** | Whole files compete; `top_k=1` misses 2nd file | Top chunks from multiple files fit together easily | Answers compound questions cleanly |
| **Startup Persistence** | Re-embeds all documents on every boot | Saves/loads `vector_store.json` from disk | Instant warm startup |

---

### 6. 🏆 The 3 Golden Takeaways

1. **Chunk = Focused + Self-Contained:** Break files at natural boundaries (like headings or `\n\n`) so every chunk matches specific questions and makes full sense alone.
2. **Persist Vectors to Disk Early:** Re-computing embeddings on every launch kills scalability; save chunks + vectors once and reuse them via `os.path.exists()`.
3. **Track Model Metadata & Batch Calls:** Guard saved vector stores against `EMBED_MODEL` changes and batch multiple strings per embedding request to cut HTTP latency.

---

### 7. ⚠️ Common Traps & Real-World Gotchas

1. **The Nested List Bug (`append` vs `extend`):**
   - *Problem:* Using `chunks.append(chunk_document(doc))` creates a list of lists, crashing `add_embeddings()`.
   - *Fix:* Always use `chunks.extend(chunk_document(doc))`.
2. **Forgetting `vector_store.json` Is Cached After Editing `.txt` Files:**
   - *Problem:* Editing `leave_policy.txt` shows zero effect during search because the script loads the old `vector_store.json`.
   - *Fix:* Delete `vector_store.json` after KB updates (until hash-based auto-invalidation or a Vector DB `upsert()` is added).
3. **Switching Embedding Models Without Re-Embedding:**
   - *Problem:* Querying a `768-D` store with a `1024-D` model raises a NumPy shape mismatch error.
   - *Fix:* Save `"embed_model_used"` in the vector store and rebuild whenever the model changes.

---

### 8. 🎓 Technical Interview Questions (Click to Reveal)

**Q1: Why is chunking better than increasing `top_k` on whole documents for multi-intent queries?**
<details>
<summary>Click to reveal answer</summary>

> Increasing `top_k` on unchunked documents forces multiple huge files into the LLM prompt, bringing in thousands of irrelevant lines that can exceed the context window, slow inference, and confuse the model. Chunking splits documents into focused ~150–800 word units so relevant pieces from multiple documents fit cleanly in a compact prompt.

</details>

**Q2: What is Recursive Chunking and Chunk Overlap, and when should you use them?**
<details>
<summary>Click to reveal answer</summary>

> **Recursive splitting** tries natural boundaries in priority order—headings $\rightarrow$ paragraphs $\rightarrow$ sentences—until each chunk fits within a target token limit. **Chunk overlap** duplicates a small slice of text between consecutive chunks so facts or sentences spanning a boundary aren't cut in half and lost.

</details>

**Q3: What happens if you change your embedding model after saving `vector_store.json`?**
<details>
<summary>Click to reveal answer</summary>

> Different embedding models produce incompatible latent spaces and often different vector dimensions (e.g., 768 vs. 1024). Comparing a query vector from Model B against stored vectors from Model A either crashes with a dimension mismatch or yields meaningless scores—you must re-embed the entire knowledge base with Model B.

</details>

**Q4: How can you dramatically speed up embedding generation for thousands of chunks?**
<details>
<summary>Click to reveal answer</summary>

> Instead of sending 1 HTTP request per chunk, send chunks in **batches** (`input=[chunk1, chunk2, ..., chunkN]`). For example, 40 chunks embedded in batches of 10 requires only 4 API calls instead of 40, sharply reducing network round-trip latency.

</details>

---

### 9. 🧪 Live Verification & Test Matrix

Tested locally on **Intel Core i3** running Ollama `nomic-embed-text:latest` with [`code/RAG/chunk_search.py`](../code/RAG/chunk_search.py):

| Test Scenario | Observed Execution Log | Top-3 Chunk Matches (`"What are the benefits of maternity leaves?"`) | Status |
| :--- | :--- | :--- | :---: |
| **Run 1 (Cold Start — No JSON)** | `Created and embedded 29 chunks and saved to vector store file: code/RAG/knowledge_base/vector_store.json` | **`0.70`** — `leave_policy.txt #3` (`178 chars`)<br>**`0.64`** — `medical_policy.txt #3` (`254 chars`)<br>**`0.58`** — `leave_policy.txt #1` (`185 chars`) | ✅ **PASS** |
| **Run 2 (Warm Start — Cached JSON)** | `Loaded 29 chunks from vector store file: code/RAG/knowledge_base/vector_store.json` | Instant startup without calling `get_embedding()` on KB chunks; identical top-3 scores | ✅ **PASS** |

---
---

## 🚀 [Phase 12] - Add RAG to Your AI Agent (Agentic RAG via Tool Calling)

<div align="center">

[![Module](https://img.shields.io/badge/Module-16-E53935?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-COMPLETED-00C853?style=for-the-badge)](#)
[![Topic](https://img.shields.io/badge/Topic-Agentic_RAG_%26_Tool_Calling-1E88E5?style=for-the-badge)](#)
[![Architecture](https://img.shields.io/badge/Pattern-Single_Responsibility_(SRP)-7C4DFF?style=for-the-badge)](#)
[![Models](https://img.shields.io/badge/Models-Qwen_2.5_1.5B_+_Nomic_768D-FF6F00?style=for-the-badge)](#)

</div>

> **Milestone Focus:** Module 16 — *Integrating RAG into the AI Agent via `search_knowledge_base()` Tool Calling (Agentic RAG)*  
> **Status:** `COMPLETED`  
> **Prerequisites:** [Module 15: Section Chunking & Persistent Vector Store](#phase-11---fix-naive-rag-section-chunking--persistent-vector-store)  
> **Code Location:** [`code/RAG/rag.py`](../code/RAG/rag.py), [`code/RAG/tools.py`](../code/RAG/tools.py), [`code/RAG/simple_ai_assistant.py`](../code/RAG/simple_ai_assistant.py), [`code/RAG/test_agent_rag.py`](../code/RAG/test_agent_rag.py)  
> **Hardware Profile:** Intel Core i3 (CPU Inference, Local Ollama, 0 API Cost)  

---

### 1. 🎯 Learning Objectives & Context

- **What Is Agentic RAG?** Understand the industry-standard way to connect RAG to an AI Agent: instead of blindly searching documents on every query, expose RAG as a callable tool (`search_knowledge_base`) and let the LLM autonomously decide when to use it!
- **Refactor `chunk_search.py` into `rag.py`:** Move chunk loading/caching into `load_chunks()` (preloaded once on import as `CHUNKS`) and simplify `search(query, top_k=2)` so tools only pass a query string.
- **Add `search_knowledge_base()` to `tools.py`:** Add the tool schema to `TOOLS`, map it in `FUNCTION_NAME_TO_FUNCTION_MAP`, log debug scores (`DEBUG=True`), and format top chunks into one clean string with `[source #chunk_id]` headers joined via `"\n\n".join(blocks)`.
- **Zero Changes to the Agent Loop (`simple_ai_assistant.py`):** Update only `SYSTEM_PROMPT` so the model knows about Zorvex Technologies and cites sources—the streaming & tool loop stays 100% untouched (**Single Responsibility Principle**).
- **Recognize the 5 Scaling Limitations:** Understand why small chat/embed models, stale JSON files, model changes, and $O(N)$ linear brute-force scanning lead directly to **Vector Databases** next.

---

### 2. 🗺️ Visual Architecture & Modular Design

#### A. How the AI Agent Calls RAG via Tool Calling
![Module 16 Agentic RAG Architecture](images/agentic_rag_architecture.jpg)

#### B. Clean SRP Separation & 5 Real-World Limits
![Clean SRP Architecture & 5 Limits](images/srp_rag_architecture.jpg)

#### C. Live Multi-Step Agentic Loop
```mermaid
sequenceDiagram
    participant U as 👤 User
    participant A as 🤖 AI Agent (simple_ai_assistant.py)
    participant L as 🧠 Chat LLM (qwen2.5:1.5b)
    participant T as 🔧 Tools (tools.py)
    participant R as 📚 RAG Engine (rag.py)

    U->>A: "What are the benefits of maternity leaves?"
    A->>L: Send messages + TOOLS schema
    L-->>A: tool_call: search_knowledge_base(query="maternity benefits policy")
    A->>T: run_tool(tool_call)
    T->>R: search(query, top_k=2)
    R-->>T: Top-2 Chunks (medical_policy.txt #3, leave_policy.txt #3)
    T-->>A: Formatted string joined by "\n\n"
    A->>L: Append role="tool" context & re-call LLM
    L-->>A: Streamed grounded response with policy facts!
    A-->>U: Prints answer cleanly
```

---

### 3. 🔍 Step-by-Step Concept Breakdown (In Lecture Order)

#### A. How Does the AI Agent Know When to Trigger RAG? (Agentic RAG)
Suppose a user asks *"Tell me a Python joke"* vs *"What is the weather in Pune?"* vs *"What is Zorvex's maternity leave policy?"*.

How does our code know **when** to hit the RAG pipeline?
We do **not** run semantic search manually on every single message! Instead:
1. We wrap RAG inside a tool named **`search_knowledge_base`**.
2. We send that tool's description to the LLM alongside `get_current_time`, `get_city_weather`, and `get_user_city`.
3. When the user asks a company question, the **LLM decides on its own** to request `search_knowledge_base(query=...)`.
4. Our AI agent executes the tool, pulls the top matching chunks from `rag.py`, and sends them back to the LLM to craft a grounded answer.

Because the LLM and Agent autonomously decide when to trigger retrieval without user intervention, this industry-standard pattern is called **Agentic RAG**.

> [!TIP]
> **💡 Bonus Tips — Agentic RAG:**
> - **Quick Summary:** Agentic RAG makes RAG a smart tool in the LLM's toolbox so retrieval runs *only* when private company knowledge is needed.
> - **Intuition (Hinglish):** *Har sawaal par poori library kholne ke bajaye LLM ko ek "Company Library Search" tool pakda do. Jab company ka sawaal aaye toh woh khud tool call karega; agar weather ya Python pooche toh weather tool ya apne dimaag se answer dega — isiko Agentic RAG bolte hain!*
> - **Real-World Example:** An employee Slack bot routes *"When is our next holiday?"* to `search_knowledge_base()`, *"Weather in Mumbai?"* to `get_city_weather()`, and *"Explain Python lists"* directly to its built-in knowledge.

---

#### B. Building [`code/RAG/rag.py`](../code/RAG/rag.py) from `chunk_search.py`
Almost every function (`get_embedding`, `cosine_similarity`, `load_documents`, `chunk_document`, `create_chunks`, `add_embeddings`, `save_vector_store`, `load_vector_store`) comes directly from `chunk_search.py`. We only make two clean upgrades:
1. **`load_chunks()`:** Wraps the `if os.path.exists(VECTOR_STORE_FILE)` check into one reusable function and stores the loaded list in `CHUNKS = load_chunks()` once on import.
2. **`search(query, top_k=2)`:** Removes `chunks` from the parameter list so callers like `tools.py` simply call `search(query, top_k=2)` without managing chunk storage details!

---

#### C. Adding `search_knowledge_base()` to [`code/RAG/tools.py`](../code/RAG/tools.py)
Inside `tools.py`, we import `from rag import search` and implement `search_knowledge_base(query)`:
1. Calls `results = search(query, top_k=2)` and logs the score, filename, and `#chunk_id` when `DEBUG=True`.
2. Builds a readable block for each chunk with a clear `[source #chunk_id]` header:
   ```python
   blocks = []
   for r in results:
       header = f"[{r['source']} #{r['chunk_id']}]"
       block = f"{header}\n{r['text']}"
       blocks.append(block)
   return "\n\n".join(blocks)
   ```
3. Adds `search_knowledge_base` to both `TOOLS` (JSON Schema telling the LLM what Zorvex documents exist inside the KB) and `FUNCTION_NAME_TO_FUNCTION_MAP`.

> [!TIP]
> **💡 Bonus Tips — Formatting Chunks with `"\n\n".join(blocks)`:**
> - **Quick Summary:** Labeling each chunk with `[leave_policy.txt #3]` and joining all chunks into one clean string via `"\n\n".join(blocks)` lets the LLM easily read multiple chunks and cite exact sources.
> - **Intuition (Hinglish):** *LLM ko raw Python dictionary bhejne ke bajaye har chunk ke upar `[file_name #chunk_id]` ka naam chipka ke `"\n\n".join()` se ek saaf text bana kar bhejo — model ek second mein samajh jayega kaunsi line kis file se aayi hai!*
> - **Real-World Example:** Like handing a manager two sticky notes clearly titled `[HR Policy #3]` and `[Medical Policy #3]` separated by a blank line so they can quote the exact policy number in an email.

---

#### D. Updating `SYSTEM_PROMPT` & Clean SRP Architecture
Look at [`code/RAG/simple_ai_assistant.py`](../code/RAG/simple_ai_assistant.py): **we did not change a single line of the agent loop or streaming logic!**
We only updated `SYSTEM_PROMPT` to define the assistant's company role (*Zorvex Technologies*), tell it when to call `search_knowledge_base`, and instruct it to cite sources like `(leave_policy.txt #3)`.

That is the power of the **Single Responsibility Principle (SRP)**:
- `rag.py` $\rightarrow$ Only handles chunking, embeddings, storage, and vector search.
- `tools.py` $\rightarrow$ Only handles tool schemas, formatting, and execution.
- `simple_ai_assistant.py` $\rightarrow$ Only handles conversation history, streaming, and the agent loop.

---

#### E. The 5 Real-World Limitations & Next Steps
1. **Small Chat Model (`1.5B` / `4B`) May Skip Tool Calls:** Compact models occasionally answer from memory or get confused by overly complex negative rules.
2. **Small Embedding Model May Pick Wrong Chunks:** Compact embedders can give slightly noisy cosine scores on short queries (more powerful cloud/local embedders + hybrid search fix this).
3. **Stale `vector_store.json`:** If someone updates a `.txt` policy file, `vector_store.json` stays outdated until deleted and rebuilt.
4. **Changing `EMBED_MODEL` Invalidates Vectors:** Stored chunks must be re-embedded whenever the embedding model changes.
5. **Linear Brute-Force Scan ($O(N)$) Is Slow at Scale:** Comparing a query against 29 chunks takes milliseconds, but against **millions of chunks**, linear scanning freezes the app! This motivates upgrading from raw JSON files to a **Vector Database (Vector DB)** next.

---

### 4. 💻 Code Walkthrough & Line-by-Line Anatomy

#### A. RAG Interface — [`code/RAG/rag.py`](../code/RAG/rag.py)
```python
CHUNKS = load_chunks()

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
```

#### B. Tool Wrapper — [`code/RAG/tools.py`](../code/RAG/tools.py)
```python
def search_knowledge_base(query: str) -> str:
    """Searches the Zorvex Technologies knowledge base and returns formatted context blocks."""
    log(f"Knowledge Base Search: '{query}'")
    results = search(query, top_k=2)

    for r in results:
        log(f"  {r['score']:.2f} - {r['source']} #{r['chunk_id']}")

    blocks = []
    for r in results:
        header = f"[{r['source']} #{r['chunk_id']}]"
        block = f"{header}\n{r['text']}"
        blocks.append(block)

    return "\n\n".join(blocks)
```

---

### 5. 🧩 Before vs. After Code Evolution Matrix

| Feature / Dimension | Module 15 (`chunk_search.py`) | Module 16 (`rag.py` + `tools.py` + Agent) | Architectural Improvement |
| :--- | :--- | :--- | :--- |
| **How Search Runs** | Manual hardcoded `test()` call | Autonomous LLM tool call (`search_knowledge_base`) | Agent decides dynamically when RAG is needed |
| **Modularity** | All logic inside one script | Split cleanly (`rag.py` $\leftarrow$ `tools.py` $\leftarrow$ `simple_ai_assistant.py`) | Single Responsibility Principle (zero loop edits!) |
| **Context Format** | Printed Python fields to console | Annotated `[source #chunk_id]` blocks joined via `"\n\n"` | Clean LLM readability + source citations |
| **Multi-Tool Coexistence** | Search only | Seamless routing across Weather, Time, City & Company KB | True all-in-one AI assistant |

---

### 6. 🏆 The 3 Golden Takeaways

1. **Expose RAG as a Tool (Agentic RAG):** Let the LLM choose when to call `search_knowledge_base` instead of hardcoding KB lookups on every message.
2. **Design for Zero-Loop Changes (SRP):** Keep retrieval inside `rag.py` and tool formatting inside `tools.py` so your core agent loop never breaks when adding new capabilities.
3. **Format Context with Provenance Headers:** Prefixing every chunk with `[filename #chunk_id]` helps the LLM combine facts across files and cite trustworthy sources.

---

### 7. ⚠️ Common Traps & Real-World Gotchas

1. **Small Model Premature Refusal Trap (Observed Live on `qwen2.5:1.5b`!):**
   - *Problem:* Adding strict negative prompt phrasing like *"Answer ONLY from returned text"* caused our 1.5B model to refuse on turn 1 **without calling `search_knowledge_base`**!
   - *Fix:* Keep `SYSTEM_PROMPT` positive and direct (*"Use search_knowledge_base whenever the user asks about company policies..."*), which triggered the tool cleanly across both streaming and non-streaming modes.
2. **Missing `from rag import search` Import in `tools.py`:**
   - *Problem:* Defining `search_knowledge_base` without importing `search` raises `NameError` at runtime inside `run_tool()`.
   - *Fix:* Explicitly import `from rag import search` at the top of `tools.py`.
3. **Rebuilding `vector_store.json` on Every Query (Performance Mistake):**
   - *Problem:* Calling `load_chunks()` inside `search()` re-parses disk JSON on every query.
   - *Fix:* Load `CHUNKS = load_chunks()` once at module import time.

---

### 8. 🎓 Technical Interview Questions (Click to Reveal)

**Q1: If you already have a working RAG search function, how do you integrate it cleanly into an AI Agent?**
<details>
<summary>Click to reveal answer</summary>

> Expose the RAG search function as a **callable tool** (e.g., `search_knowledge_base`) inside `TOOLS` with a clear JSON Schema description explaining when to use it. The LLM automatically emits a `tool_call` whenever a user asks private domain questions, and the agent loop returns the retrieved chunks back to the model as a `tool` message—a pattern called **Agentic RAG**.

</details>

**Q2: What is the difference between Traditional (Naive) RAG and Agentic RAG?**
<details>
<summary>Click to reveal answer</summary>

> Traditional RAG runs vector search blindly on *every* user message before sending the prompt to the LLM—even for casual chat like *"Hi"* or *"Explain Python"*. **Agentic RAG** makes retrieval a tool that the LLM chooses dynamically only when external knowledge is genuinely needed, alongside other APIs/tools.

</details>

**Q3: Why do we need a Vector Database when we already have `vector_store.json` working?**
<details>
<summary>Click to reveal answer</summary>

> Storing vectors in a JSON file requires scanning and calculating cosine similarity against **every single chunk** in RAM ($O(N)$ linear time), and rebuilding the whole file whenever documents change. A dedicated **Vector Database** (Chroma, Milvus, Qdrant, Pinecone) uses Approximate Nearest Neighbor indexes (like HNSW) for sub-millisecond search at millions-of-chunks scale plus incremental updates (`upsert`).

</details>

---

### 9. 🧪 Live Verification & Test Matrix

Tested locally on **Intel Core i3** running `qwen2.5:1.5b` + `nomic-embed-text:latest` via [`code/RAG/test_agent_rag.py`](../code/RAG/test_agent_rag.py):

| Test Scenario | Autonomous Tool Dispatch & Debug Logs | Final Grounded Assistant Output | Status |
| :--- | :--- | :--- | :---: |
| **Company Policy Query:**<br>`"What are the benefits of maternity leaves in Zorvex Technologies?"` | `🔧 search_knowledge_base({'query': 'maternity benefits policy'})`<br>`0.76 - medical_policy.txt #3`<br>`0.71 - leave_policy.txt #3` | Synthesized **both** `50,000 / 75,000` rupees medical coverage AND `26 weeks paid maternity leave` + `10 working days paternity leave` accurately! | ✅ **PASS** |
| **Weather Query (Existing Tool):**<br>`"What is the weather in Pune?"` | `🔧 get_city_weather({'city': 'Pune'})`<br>`↳ Pune: ✨ +21°C` | *"The current weather in Pune is 21°C with sunny conditions."* | ✅ **PASS** |

---
---

## 🚀 [Phase 13] - Vector Databases in AI Agents (ChromaDB & HNSW Indexing)

<div align="center">

[![Module](https://img.shields.io/badge/Module-17-E53935?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-COMPLETED-00C853?style=for-the-badge)](#)
[![Topic](https://img.shields.io/badge/Topic-Vector_Databases_%26_ChromaDB-1E88E5?style=for-the-badge)](#)
[![Index](https://img.shields.io/badge/Index-HNSW_(Cosine)-7C4DFF?style=for-the-badge)](#)
[![Storage](https://img.shields.io/badge/Persistence-SQLite_+_.bin_Index-FF6F00?style=for-the-badge)](#)

</div>

> **Milestone Focus:** Module 17 — *Replacing Brute-Force JSON Search with Production Vector Databases (FAISS, Chroma, Pinecone, Qdrant, Milvus) & ChromaDB Live Demo*  
> **Status:** `COMPLETED`  
> **Prerequisites:** [Module 16: Add RAG to Your AI Agent](#phase-12---add-rag-to-your-ai-agent-agentic-rag-via-tool-calling)  
> **Code Location:** [`code/RAG/chroma_simple.py`](../code/RAG/chroma_simple.py)  
> **Hardware Profile:** Intel Core i3 (CPU Inference, Local Ollama `nomic-embed-text:latest` + ChromaDB `1.5.9`, 0 API Cost)

---

### 1. 🎯 Learning Objectives & Context

- **Spot the Limits of `vector_store.json`:** Understand why our DIY JSON store works fine for 29 tiny chunks, yet breaks down in real applications due to slow $O(N)$ linear scans, manual sorting code, and full-file rebuilds on a single edit.
- **Survey the Vector DB Landscape:** Compare the 5 most popular industry Vector Databases—**FAISS**, **Chroma**, **Pinecone**, **Qdrant**, and **Milvus**—and learn when to pick each one.
- **Master ChromaDB in 3 Progressive Stages:**
  1. **In-Memory Default:** `chromadb.Client()`, `create_collection()`, `add()`, and `query()` using Chroma's built-in embedding model.
  2. **Custom Embeddings + Cosine HNSW:** Feed our own 768-D Ollama (`nomic-embed-text`) vectors and switch Chroma from default `l2` distance to `cosine`.
  3. **Disk Persistence + Incremental `upsert()`:** Switch to `PersistentClient(path=...)` and `get_or_create_collection()`, saving SQLite metadata + HNSW `.bin` files to disk and updating single chunks cleanly without rebuilding everything.

---

### 2. 🗺️ Visual Architecture & Storage Flow

#### A. DIY JSON Store vs. Professional Vector Databases
![DIY vector_store.json vs Professional Vector DB](images/vector_db_comparison.jpg)

#### B. ChromaDB Distance Metrics, HNSW Index & Disk Persistence
![ChromaDB Distance Metrics, HNSW Index and Disk Persistence](images/chromadb_hnsw_persistence.jpg)

#### C. How ChromaDB Fits Cleanly Into Our Agentic RAG Architecture
```mermaid
flowchart LR
    U["👤 User Query"] --> A["🤖 AI Agent"]
    A -->|"tool_call: search_knowledge_base"| T["🔧 tools.py"]
    T -->|"search(query)"| E["🧠 Ollama Embedding (nomic-embed-text)"]
    E -->|"768-D query vector"| C["🗄️ ChromaDB HNSW Index"]
    C -->|"Top-K Closest Chunks (O(log N))"| T
    T -->|"Grounded Context"| A
    A -->|"Final Cited Answer"| U
```

---

### 3. 🔍 Step-by-Step Concept Breakdown (In Lecture Order)

#### A. Why Our DIY `vector_store.json` Hits a Wall at Scale
In Modules 15 and 16, we saved chunks and embeddings inside a plain file: [`code/RAG/knowledge_base/vector_store.json`](../code/RAG/knowledge_base/vector_store.json). That taught us how RAG works under the hood—essentially, we built a **tiny toy vector database by hand**.

However, compare our DIY JSON file against a real Vector Database:

| Limitation in `vector_store.json` | How a Professional Vector Database Solves It |
| :--- | :--- |
| **1. Brute-Force Scan ($O(N)$):** Every query loops through *every* chunk vector one by one. Fast for 30 chunks, painfully slow for 10 million chunks. | **Fast Indexed Search ($O(\log N)$):** Builds an Approximate Nearest Neighbor (**ANN**) index (like HNSW) to jump straight to relevant vector neighborhoods in milliseconds. |
| **2. Manual Math & Sorting:** You had to write NumPy `cosine_similarity()`, loop through scores, and sort top-$k$ results yourself. | **Built-in Search & Filtering:** Similarity scoring, top-$k$ ranking, and metadata filtering work out of the box in one `.query()` call. |
| **3. Full Rebuild on 1 Edit:** Updating or adding a single paragraph in one file forces your script to re-read and re-embed *everything* cleanly from scratch. | **Incremental `upsert()`:** Insert new chunks or overwrite changed chunk IDs on disk without touching or re-embedding unchanged documents. |

> [!TIP]
> **💡 Bonus Tips — Vector Databases vs. JSON Files:**
> - **Quick Summary:** A Vector Database stores vectors **and** maintains a smart search index on top of them so queries stay fast and single-record updates stay effortless.
> - **Intuition (Hinglish):** *`vector_store.json` ek bina page-number wali diary jaisa hai — kuch bhi dhoondhne ke liye page 1 se end tak sab padhna padta hai. Vector DB ek proper library catalog aur index jaisa hai — seedha sahi shelf par pahuncha deta hai!*
> - **Real-World Example:** If an e-commerce store has 5 million product descriptions and changes the price of 1 laptop, updating 1 ID via `upsert()` takes milliseconds instead of spending hours re-embedding all 5 million products.

---

#### B. 5 Popular Vector Databases in the Industry

| Vector Database | Created By / Type | Best Known For | Setup Difficulty |
| :--- | :--- | :--- | :--- |
| **FAISS** *(Facebook AI Similarity Search)* | Meta / Open-Source Library | Ultra-fast C++/GPU vector similarity search in RAM or local disk | Medium (raw index management) |
| **Chroma** | Open-Source Python-First DB | Clean developer API, local persistence (SQLite + HNSW), zero cloud setup | **Very Easy (Used Here!)** |
| **Pinecone** | Managed Cloud SaaS | Fully hosted, serverless auto-scaling, zero infrastructure maintenance | Easy (requires API key & cloud account) |
| **Qdrant** | Open-Source (Rust) | High-speed filtering + payloads, available local, Docker, or Cloud | Easy–Medium |
| **Milvus** | Open-Source Distributed DB | Enterprise-scale distributed clusters handling billions of vectors | Higher (cluster/Docker setup) |

---

#### C. Stage 1: Your First ChromaDB Program (In-Memory + Default Model)
With ChromaDB (`pip install chromadb`), storing and searching vectors takes just **4 simple calls**:

1. **Create Client:** `chroma_client = chromadb.Client()` *(stores data temporarily in RAM)*.
2. **Create Collection:** `collection = chroma_client.create_collection(name="my_collection")` *(think of a Collection like a SQL Table)*.
3. **Add Documents:** `collection.add(ids=CHUNK_IDS, documents=CHUNKS)` — notice we passed **plain text strings**, not numbers! Chroma automatically runs its built-in default ONNX embedding model (`all-MiniLM-L6-v2`, 384-D) behind the scenes on first run.
4. **Query:** `results = collection.query(query_texts=["When is production deployment allowed?"], n_results=1)` — Chroma embeds your query, searches the collection, and returns a dictionary containing nested lists:
   - `results["ids"][0][0]` -> `"c1"`
   - `results["documents"][0][0]` -> `"Deployments to production are allowed only on Tuesdays."`
   - `results["distances"][0][0]` -> `0.5990` *(lower distance = closer match!)*

> [!NOTE]
> Notice ChromaDB returns **Distance**, whereas our Module 13–15 NumPy code returned **Similarity**!
> - **Similarity:** Higher = better match (`1.0` = identical).
> - **Distance:** Lower = better match (`0.0` = identical).

---

#### D. Choosing the Right Distance Metric (`l2`, `cosine`, `ip`)
By default, ChromaDB creates every new collection with **`"l2"` (Euclidean Distance)** unless you configure it otherwise. Understanding all 3 supported metrics prevents subtle ranking bugs:

| Metric Key | Full Name | What It Measures | Ideal Use Case |
| :--- | :--- | :--- | :--- |
| **`"l2"`** *(Default)* | Squared Euclidean Distance | Straight-line distance between two vector tips | Spatial coordinates or normalized fixed-scale vectors |
| **`"cosine"`** *(Best for Text)* | Cosine Distance ($1 - \text{Cosine Similarity}$) | **Angle** between two vectors, ignoring length differences | **RAG & Text Embeddings** (e.g., short query vs. long paragraph) |
| **`"ip"`** | Inner (Dot) Product | Vector alignment multiplied by vector magnitude | Recommendation systems where vector length represents importance |

> [!TIP]
> **💡 Bonus Tips — Cosine Distance vs. Similarity:**
> - **Quick Summary:** In ChromaDB cosine space, $\text{Cosine Distance} = 1 - \text{Cosine Similarity}$, so `distance = 0.1756` means `similarity = 0.8244`.
> - **Intuition (Hinglish):** *L2 do points ke beech seedhi doori (length + direction dono) dekhta hai, jabki Cosine sirf yeh dekhta hai ki dono arrows kis direction (angle) mein point kar rahe hain — isliye text search ke liye Cosine best hota hai!*
> - **Real-World Example:** A 5-word search query and a 60-word policy paragraph talk about the exact same rule: their lengths differ hugely, yet their semantic **angle** is very tight!

---

#### E. Stage 2: Custom Ollama Embeddings + HNSW Indexing
Instead of relying on Chroma's built-in 384-D model, you will often want your **own embedding model** (like our local 768-D `nomic-embed-text` via Ollama) so your vector store stays consistent with your stack.

In ChromaDB `1.5.9`, we set Cosine distance on the HNSW index during collection creation:

```python
collection = chroma_client.create_collection(
    name="my_collection_cosine",
    configuration={"hnsw": {"space": "cosine"}},
)
```

*(Older Chroma versions used `metadata={"hnsw:space": "cosine"}`; ChromaDB `1.5+` natively accepts `configuration={"hnsw": {"space": "cosine"}}`.)*

Then we pass precomputed vectors directly to `add()` and `query()`:
- `collection.add(ids=CHUNK_IDS, documents=CHUNKS, embeddings=chunk_embeddings)`
- `collection.query(query_embeddings=[query_embedding], n_results=1)`

##### What Is HNSW (*Hierarchical Navigable Small World*)?
HNSW is the engine that makes vector databases blazing fast! Instead of checking all vectors in a flat list, HNSW builds a **multi-layered shortcut graph**:
- **Top Layer (Express Highway):** Sparse connections spanning long distances across the entire dataset—quickly jumps to the right broad region.
- **Middle Layers (Regional Roads):** Medium-range links narrowing down to the right cluster of topics.
- **Bottom Layer (Exact Local Street):** Dense connections where the search walks step-by-step to find the exact top-$k$ nearest neighbors.

That is why HNSW gives **Approximate Nearest Neighbor (ANN)** search in roughly $O(\log N)$ time instead of scanning millions of chunks one by one.

---

#### F. Stage 3: Persistent Storage on Disk & Incremental `upsert()`
In-memory `chromadb.Client()` wipes everything when your Python script exits. For a real AI agent, you want vectors saved permanently to disk:

1. **Switch Client:** Replace `chromadb.Client()` with `chromadb.PersistentClient(path=CHROMA_DB_PATH)`.
2. **Safe Collection Re-Use:** Replace `create_collection(...)` with `get_or_create_collection(...)` so your script does not crash on the second run when the collection already exists!
3. **Use `upsert()` Instead of `add()`:**
   - If ID `"c1"` is new -> `upsert()` **inserts** it.
   - If ID `"c1"` already exists -> `upsert()` **updates** its text & embedding cleanly in place without creating duplicates or rebuilding the whole database!

When [`code/RAG/chroma_simple.py`](../code/RAG/chroma_simple.py) runs Stage 3, Chroma writes two things inside `code/RAG/chromadb_storage/` (git-ignored so generated binaries stay out of version control):
- `chroma.sqlite3` — Stores collection schemas, chunk IDs, documents, and metadata.
- `<collection-uuid>/` (`data_level0.bin`, `header.bin`, `length.bin`, `link_lists.bin`) — Stores the serialized HNSW graph index for instant reloading!

> [!TIP]
> **💡 Bonus Tips — Why `get_or_create_collection` + `upsert` Matter in Production:**
> - **Quick Summary:** Combining `PersistentClient` + `get_or_create_collection()` + `upsert()` makes your ingestion pipeline safe to run repeatedly (**idempotent**).
> - **Intuition (Hinglish):** *`add()` dobara chalane par duplicate ID error de sakta hai, aur `create_collection()` doosri baar crash ho jayega. Isliye production mein hamesha `get_or_create_collection()` + `upsert()` use karte hain — naya data ho toh add, purana change hua ho toh update, aur crash bilkul nahi!*
> - **Real-World Example:** A nightly company HR sync job runs `upsert()` on updated policy files at 2 AM without wiping the existing database or re-embedding unchanged files.

---

#### G. How This Connects Back to Our AI Agent (`rag.py`)
Notice how clean our Module 16 SRP separation is! Inside [`code/RAG/rag.py`](../code/RAG/rag.py), `tools.py` only calls `search(query, top_k=2)`. That means upgrading our Agentic RAG assistant to ChromaDB later only requires swapping `load_chunks()` + brute-force NumPy loop inside `rag.py` with `PersistentClient` + `collection.query(...)`—while `tools.py` and `simple_ai_assistant.py` do not need a single line changed!

---

### 4. 💻 Key Code Patterns ([`code/RAG/chroma_simple.py`](../code/RAG/chroma_simple.py))

| Stage | Client & Collection API | Vector Source | Metric | Persistence |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | `chromadb.Client()` + `create_collection("my_collection")` | Built-in ONNX default | `l2` (Default) | RAM only |
| **Stage 2** | `chromadb.Client()` + `configuration={"hnsw": {"space": "cosine"}}` | Ollama `nomic-embed-text` (768-D) | `cosine` | RAM only |
| **Stage 3** | `chromadb.PersistentClient(path=...)` + `get_or_create_collection()` + `upsert()` | Ollama `nomic-embed-text` (768-D) | `cosine` | Disk (`chroma.sqlite3` + `.bin`) |

---

### 5. ❓ Technical Interview Questions & Answers

**Q1: Why do production RAG systems move away from a JSON file (`vector_store.json`) to a Vector Database?**
<details>
<summary>Click to reveal answer</summary>

> A plain JSON file forces brute-force $O(N)$ linear scans over every vector in RAM, requires writing manual similarity/sorting code, and must be rebuilt completely when a single document changes. A Vector Database builds an ANN index (like HNSW) for fast $O(\log N)$ retrieval, handles similarity + metadata filtering natively, and supports incremental `upsert()` / `delete()` on disk.

</details>

**Q2: What does HNSW stand for, and why is it faster than exact search?**
<details>
<summary>Click to reveal answer</summary>

> **HNSW** stands for **Hierarchical Navigable Small World**. It organizes vectors into a multi-layer graph: sparse long-range links at the top layers quickly jump near the target cluster, and dense links at the bottom layer refine to the closest neighbors—achieving sub-millisecond Approximate Nearest Neighbor (ANN) lookup without scanning every vector.

</details>

**Q3: Why is `cosine` preferred over the default `l2` metric in ChromaDB for text RAG?**
<details>
<summary>Click to reveal answer</summary>

> Text queries are usually short while knowledge-base chunks can be longer, so embedding vectors can differ in magnitude or scale depending on the model. `cosine` compares the **angle** (semantic direction) between vectors rather than raw Euclidean straight-line distance (`l2`), keeping similarity ranking consistent across varying text lengths.

</details>

**Q4: How do `get_or_create_collection()` and `upsert()` make a Vector DB ingestion script production-safe?**
<details>
<summary>Click to reveal answer</summary>

> `create_collection()` raises an error if the collection already exists on disk, whereas `get_or_create_collection()` safely opens an existing collection or creates it once. Similarly, `upsert()` inserts new IDs and updates changed IDs in place without failing on duplicate keys or creating duplicate chunk entries.

</details>

---

### 6. 🧪 Live Verification & Test Matrix

Tested locally on **Intel Core i3** running ChromaDB `1.5.9` and Ollama `nomic-embed-text:latest` via [`code/RAG/chroma_simple.py`](../code/RAG/chroma_simple.py) across two consecutive executions:

| Verification Check | Observed Output (`Query: "When is production deployment allowed?"`) | Status |
| :--- | :--- | :---: |
| **Stage 1 (In-Memory Default + L2)** | Matched **`c1`** (`Deployments to production are allowed only on Tuesdays.`) — `L2 Distance: 0.5990` | ✅ **PASS** |
| **Stage 2 (Ollama `nomic-embed-text` 768-D + Cosine HNSW)** | Generated 4 embeddings (`dim=768`) — Matched **`c1`** with `Cosine Distance: 0.1756` (`Cosine Similarity: 0.8244`) | ✅ **PASS** |
| **Stage 3 — Run 1 (Cold Disk Persistence)** | `Records on Start: 0` -> `Records After Add: 4` -> Matched **`c1`** (`0.8244`); Created `chroma.sqlite3` + HNSW `.bin` files (`data_level0.bin`, `header.bin`, `length.bin`, `link_lists.bin`) | ✅ **PASS** |
| **Stage 3 — Incremental Single-Chunk `upsert('c1')`** | `Records Total: 4` *(no duplicate created!)* — Updated Match: `Deployments to production are allowed only on Tuesdays (Tech Lead approval required).` (`Cosine Similarity: 0.8240`, `distance=0.1760`) | ✅ **PASS** |
| **Stage 3 — Run 2 (Warm Disk Reload Check)** | Re-running script showed `Records on Start: 4` loaded immediately from disk and `Records After Add: 4` cleanly via `upsert()` | ✅ **PASS** |

---
