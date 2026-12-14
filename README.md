<div align="center">

# 🧠 AI Agent From Scratch
### *Building Autonomous AI Agents, RAG Systems & MCP Integrations Step by Step*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Chat Model](https://img.shields.io/badge/Chat_Model-Qwen_2.5_1.5B-FF6F00?style=for-the-badge&logo=ai&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-1.5B)
[![Embedding](https://img.shields.io/badge/Embedding-Nomic_Embed_Text-7C4DFF?style=for-the-badge&logo=matrix&logoColor=white)](https://ollama.com/library/nomic-embed-text)

</div>

---

## 🗂️ Repository Structure

All source code is organized inside [`code/`](code/) by topic track, mirroring the learning journals inside [`notes/`](notes/):

```text
ai-agent-scratch/
├── code/
│   ├── Foundation/                  # Modules 1–12: Baseline Agent, Tools & Streaming
│   │   ├── simple_ai_assistant.py   # Core streaming agent loop & safe interrupt handler
│   │   ├── tools.py                 # Function calling schemas & modular tool runner
│   │   ├── stream_test.py           # Standalone text streaming experiment
│   │   ├── stream_tools_test.py     # Streamed tool-call chunk reconstruction test
│   │   └── utilities/
│   │       └── utilities.py         # ANSI-colored debug logger
│   └── RAG/                         # Module 13+: RAG Pipeline & Agentic RAG Assistant
│       ├── knowledge_base/          # Company policy documents (7 .txt files + vector_store.json)
│       ├── test_embedding.py        # Module 13: Single & batch embedding vectors via Ollama (768-D)
│       ├── semantic_search_test.py  # Module 13: Cosine similarity & semantic matching with NumPy
│       ├── doc_search.py            # Module 14: Naive document-level KB search & limitation demo
│       ├── chunk_search.py          # Module 15: Section chunking (\n\n) & vector_store.json persistence
│       ├── rag.py                   # Module 16: Dedicated RAG engine (load_chunks & search)
│       ├── tools.py                 # Module 16: Agent tools including search_knowledge_base()
│       ├── simple_ai_assistant.py   # Module 16: Agentic RAG CLI assistant (unchanged loop + updated prompt)
│       ├── test_agent_rag.py        # Module 16: Automated Agentic RAG + weather routing verification
│       └── chroma_simple.py         # Module 17: ChromaDB vector database demo (L2, Cosine HNSW & persistence)
├── notes/
│   ├── README.md                    # Master notes directory index
│   ├── foundation.md                # Modules 1–12 complete engineering notes
│   ├── RAG.md                       # Module 13+ complete RAG notes & visual diagrams
│   └── images/                      # Custom visual diagrams for detailed understanding
├── DESIGN.md                        # Documentation, Feynman pedagogy & code standards
├── requirements.txt                 # Python dependencies
└── .env.example                     # Environment variable template
```

---

## 🧭 Learning Tracks & Navigation

| Track | Modules | Code Snapshot | Engineering Notes | Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. AI Agent Foundations** | Modules 1 – 12 | [`code/Foundation/`](code/Foundation/) | [`notes/foundation.md`](notes/foundation.md) | ✅ `COMPLETED` |
| **2. RAG & Knowledge Agents** | Module 13+ | [`code/RAG/`](code/RAG/) | [`notes/RAG.md`](notes/RAG.md) | 🚀 `ACTIVE` |
| **3. MCP (Model Context Protocol)** | Upcoming | `code/MCP/` *(Planned)* | *Planned* | ⏳ `PLANNED` |

---

## 🚀 Quick Start

1. **Create & activate virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Pull local Ollama models:**
   ```bash
   ollama pull qwen2.5:1.5b
   ollama pull nomic-embed-text
   ```
4. **Configure environment variables:**
   Copy `.env.example` to `.env` and verify your local Ollama settings (`BASE_URL`, `MODEL`, `EMBED_MODEL`).
5. **Run Foundation Agent or RAG Experiments:**
   ```bash
   # Modules 1–12 Streaming Agent:
   python code/Foundation/simple_ai_assistant.py

   # Module 13 Embeddings & Semantic Search:
   python code/RAG/test_embedding.py
   python code/RAG/semantic_search_test.py

   # Module 14 Document-Level RAG Demo:
   python code/RAG/doc_search.py

   # Module 15 Chunked RAG + Vector Persistence:
   python code/RAG/chunk_search.py

   # Module 16 Full Agentic RAG Assistant:
   python code/RAG/simple_ai_assistant.py
   python code/RAG/test_agent_rag.py

   # Module 17 Vector Database (ChromaDB + HNSW + Disk Persistence):
   python code/RAG/chroma_simple.py
   ```
