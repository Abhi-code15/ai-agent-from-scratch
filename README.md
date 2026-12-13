<div align="center">

# 🧠 AI Agent From Scratch
### *Building Autonomous AI Agents, RAG Systems & MCP Integrations Step by Step*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Model](https://img.shields.io/badge/Model-Qwen_2.5_1.5B-FF6F00?style=for-the-badge&logo=ai&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-1.5B)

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
│   └── RAG/                         # Module 13+: Ready for RAG architecture & scripts
├── notes/
│   ├── README.md                    # Master notes directory index
│   ├── Foundation/
│   │   └── LOGBOOK.md               # Modules 1–12 engineering logbook
│   └── RAG_LOGBOOK.md               # Module 13+ journal (ready for RAG)
├── DESIGN.md                        # Documentation, Feynman pedagogy & code standards
├── requirements.txt                 # Python dependencies
└── .env.example                     # Environment variable template
```

---

## 🧭 Learning Tracks & Navigation

| Track | Modules | Code Snapshot | Engineering Notes | Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. AI Agent Foundations** | Modules 1 – 12 | [`code/Foundation/`](code/Foundation/) | [`notes/Foundation/LOGBOOK.md`](notes/Foundation/LOGBOOK.md) | ✅ `COMPLETED` |
| **2. RAG & Knowledge Agents** | Module 13+ | [`code/RAG/`](code/RAG/) | [`notes/RAG_LOGBOOK.md`](notes/RAG_LOGBOOK.md) | 🚀 `NEXT UP` |
| **3. MCP (Model Context Protocol)** | Upcoming | `code/MCP/` *(Planned)* | *Planned* | ⏳ `PLANNED` |

---

## 🚀 Quick Start (Foundation Track)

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
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and verify your local Ollama settings (`BASE_URL`, `MODEL`).
4. **Run the streaming AI assistant:**
   ```bash
   python code/Foundation/simple_ai_assistant.py
   ```
