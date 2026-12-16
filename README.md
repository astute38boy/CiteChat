# 📄 CiteChat

**AI-powered document assistant with source-grounded answers.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLMs-000000?logo=ollama&logoColor=white)

Chat with your PDFs using **Retrieval-Augmented Generation (RAG)**. Upload one or more documents, ask questions in plain language, and get answers that **cite the file and page** they came from.

Works with **OpenAI**, or **fully locally and free with [Ollama](https://ollama.com)**, so your documents never leave your computer.

![Screenshot of the app answering a question with sources](docs/screenshot.png)

---

## ✨ Features

| | |
|---|---|
| 💬 **Chat with memory** | Ask follow-ups like *"and how many days remotely?"*, and the bot understands the context |
| 📚 **Multiple PDFs** | Upload several files and ask questions across all of them |
| 🔎 **Source citations** | Every answer shows the file, page, and passage it used |
| 🛡️ **Grounded answers** | Says *"I couldn't find that"* instead of making things up |
| 🏠 **Local or cloud** | Switch between OpenAI and Ollama in the sidebar |
| ⚡ **Streaming & caching** | Answers stream in; documents are processed only once |
| 🧰 **Helpful errors** | Clear messages for scanned PDFs, password-protected files, and missing models or keys |
| 🎛️ **Tunable** | Chunk size, overlap, number of retrieved chunks, and temperature |

## 🚀 Quick Start

**1. Install** (Python 3.10+)

```bash
git clone https://github.com/astute38boy/CiteChat.git
cd CiteChat

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

**2. Choose a model provider**

<details open>
<summary><b>Option A: Ollama (free, private, offline)</b></summary>

Install [Ollama](https://ollama.com), then download a chat model and an embedding model:

```bash
ollama pull llama3.2            # chat model (any chat model works, e.g. qwen2.5)
ollama pull nomic-embed-text    # embedding model (required)
```

</details>

<details>
<summary><b>Option B: OpenAI</b></summary>

Copy `.env.example` to `.env` and set your key:

```env
OPENAI_API_KEY=sk-...
```

Or paste the key into the sidebar when the app is running.

</details>

**3. Run**

```bash
streamlit run app.py
```

Open http://localhost:8501, upload a PDF, and start asking questions.

## 🧠 How It Works

```mermaid
flowchart LR
    A[📄 PDFs] --> B[Extract text<br/>per page]
    B --> C[Split into<br/>chunks]
    C --> D[Embed]
    D --> E[(Chroma<br/>vector DB)]
    Q[💬 Question] --> R[Rewrite follow-ups<br/>using chat history]
    R --> S[Retrieve top-k<br/>chunks]
    E --> S
    S --> L[LLM answers from<br/>chunks only]
    L --> O[Answer + sources]
```

1. Text is extracted from each page, keeping the file name and page number.
2. Text is split into overlapping chunks and embedded into an in-memory Chroma database. This happens once per set of files.
3. Follow-up questions are rewritten into standalone questions using the conversation history.
4. The most relevant chunks are retrieved and passed to the LLM, which is told to answer **only** from them and cite them.

## ⚙️ Configuration

All settings are optional. Put them in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | | Your OpenAI API key |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama is running |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Default Ollama chat model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Default Ollama embedding model |

Chunk size, overlap, number of retrieved chunks, and temperature can be changed in the sidebar under **Advanced**.

## 📁 Project Structure

```
├── app.py               # Streamlit UI: sidebar, chat, sources
├── rag.py               # Core logic: PDF loading, chunking, indexing, retrieval, prompts
├── tests/test_rag.py    # Offline unit tests (no API key or Ollama needed)
├── requirements.txt     # Runtime dependencies
├── requirements-dev.txt # + test dependencies
├── pyproject.toml       # pytest & ruff configuration
├── .env.example         # Configuration template
└── .claude/skills/citechat-dev/SKILL.md   # Guide for AI coding agents (Claude Code)
```

> 🤖 **Working with an AI coding agent?** [`SKILL.md`](.claude/skills/citechat-dev/SKILL.md) explains the architecture, commands, and rules of this project, and Claude Code loads it automatically.

## 🧪 Tests

The tests use fake models, so they run offline in a couple of seconds:

```bash
pip install -r requirements-dev.txt
pytest
```

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `This server does not support embeddings` | You selected a chat model as the embedding model. Run `ollama pull nomic-embed-text` and select it. |
| `Can't reach Ollama` | Start Ollama (open the app, or run `ollama serve`). |
| `has no extractable text` | The PDF is scanned (images only). Run it through OCR first. |
| Answers ignore the rules or lack citations | Very small models (around 1–2B) follow instructions less reliably. Try a larger model like `llama3.2` or `qwen2.5:7b`. |

## 🗺️ Roadmap

- [ ] OCR for scanned PDFs
- [ ] Save indexes between sessions
- [ ] Hybrid (keyword + vector) search and re-ranking
- [ ] Export chat history
- [ ] Deploy to Streamlit Community Cloud
