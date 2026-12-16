---
name: citechat-dev
description: How to set up, run, test, and extend CiteChat (Streamlit + LangChain RAG chatbot for PDFs). Use when running the app, changing prompts or retrieval, adding a model provider, or fixing bugs in app.py or rag.py.
---

# CiteChat development

CiteChat is a Streamlit app for chatting with PDFs using RAG. Answers must be grounded in the uploaded documents and cite file + page.

## Architecture

| File | Responsibility |
|---|---|
| `rag.py` | All core logic: PDF loading (`load_pdf`), chunking (`split_documents`), model factories (`get_embeddings`, `get_chat_model`), indexing (`build_index`), retrieval, prompts, follow-up rewriting (`condense_question`), streaming. **No Streamlit imports.** |
| `app.py` | Streamlit UI only: sidebar settings, upload, index caching in `st.session_state`, chat loop, sources panel. |
| `tests/test_rag.py` | Offline tests using fake models (`DeterministicFakeEmbedding`, `FakeListChatModel`) and PDFs generated with reportlab. |

Request flow: upload → `load_pdf` (one `Document` per page, metadata `source` + `page`) → `split_documents` → `build_index` (in-memory Chroma) → per question: `condense_question` → `retrieve` → `build_messages` → `stream_answer`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Windows
# .venv/bin/python -m pip install -r requirements-dev.txt     # macOS / Linux
```

For local models: `ollama pull llama3.2` and `ollama pull nomic-embed-text`. For OpenAI: set `OPENAI_API_KEY` in `.env` (see `.env.example`).

## Run, test, lint

```bash
python -m streamlit run app.py      # http://localhost:8501
python -m pytest                    # offline, ~3s
python -m ruff check . && python -m ruff format --check .
```

Run tests and ruff before every commit; both must pass.

## Rules: keep these invariants

- **Keep `rag.py` free of Streamlit** so it stays testable. UI code goes in `app.py`.
- **Tests never touch the network.** Use fake embeddings and chat models; never require an API key or a running Ollama.
- **Each index needs its own Chroma collection.** `build_index` uses a unique `collection_name` (the fingerprint). Chroma's in-memory client is shared across the process, so reusing a name mixes documents between uploads and users.
- **Only rebuild the index when the files or index settings change.** `app.py` compares `rag.fingerprint(...)` with `st.session_state.index_key`. Re-embedding on every rerun is slow and costs money with OpenAI. If you add a setting that affects indexing, include it in the fingerprint.
- **Keep page metadata.** Every chunk must carry `source` and `page` (1-based), or citations break.
- **Answers stay grounded.** `SYSTEM_PROMPT` and `QUESTION_TEMPLATE` both tell the model to answer only from context and to reply with `NOT_FOUND` otherwise. The rules are repeated next to the question on purpose, because small local models forget the system prompt. Don't remove either copy.
- **Ollama embeddings need a dedicated embedding model.** Chat models (llama, qwen) return HTTP 501 "does not support embeddings".
- Use current LangChain packages (`langchain_core`, `langchain_text_splitters`, `langchain_chroma`, `langchain_openai`, `langchain_ollama`). `langchain.chains` and `langchain.text_splitter` no longer exist in LangChain 1.x.

## Common tasks

**Add a model provider** (e.g. Anthropic, Gemini):
1. Add a constant and append it to `PROVIDERS` in `rag.py`.
2. Add defaults (env-overridable) to `DEFAULT_MODELS`.
3. Add branches to `get_embeddings` and `get_chat_model`, importing the integration lazily inside the branch.
4. Add the sidebar inputs (API key, model names) in `app.py`.
5. Add the package to `requirements.txt` and the variables to `.env.example` and the README configuration table.

**Change prompts:** edit `SYSTEM_PROMPT`, `QUESTION_TEMPLATE` or `CONDENSE_PROMPT` in `rag.py`, then update `test_build_messages_includes_numbered_context_and_history` if the structure changes. Check manually with a small local model, which is the hardest case for following instructions.

**Change chunking or retrieval:** defaults live in the `app.py` Advanced sliders and in the `split_documents` signature. Keep the two in sync.

## Commits

Use short imperative commit messages. Don't commit `.env`, `.venv/` or caches (they're in `.gitignore`).
