"""CiteChat: chat with your PDFs and get answers that cite their sources."""

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import rag  # noqa: E402  (import after load_dotenv so env defaults apply)

st.set_page_config(page_title="CiteChat", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def model_picker(
    label: str, default: str, installed: list[str] | None, key: str, embed: bool = False
) -> str:
    """Selectbox of installed Ollama models when available, else a text input.

    Pre-selects the configured default if installed, otherwise a sensible
    installed model, so the app works out of the box with whatever you have.
    """
    if not installed:
        return st.text_input(label, value=default, key=key)
    matches = [m for m in installed if m == default or m.split(":")[0] == default]
    if not matches:
        matches = [m for m in installed if ("embed" in m) == embed] or installed
    return st.selectbox(label, installed, index=installed.index(matches[0]), key=key)


def show_sources(sources: list[dict]) -> None:
    """Collapsible list of the passages an answer was based on."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']}, page {s['page']}**")
            st.caption(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))


# --------------------------------------------------------------------------- #
# Sidebar: uploads and settings
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("📄 Documents")
    uploaded = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True,
        help="You can upload several PDFs and ask questions across all of them.",
    )

    st.header("⚙️ Settings")
    provider = st.radio("Model provider", rag.PROVIDERS, horizontal=True)
    defaults = rag.DEFAULT_MODELS[provider]
    api_key = None

    if provider == rag.OPENAI:
        if not os.getenv("OPENAI_API_KEY"):
            api_key = st.text_input(
                "OpenAI API key",
                type="password",
                help="Or set OPENAI_API_KEY in a .env file.",
            )
        chat_model = st.text_input("Chat model", value=defaults["chat"])
        embed_model = st.text_input("Embedding model", value=defaults["embed"])
    else:
        installed = rag.list_ollama_models()
        if installed is None:
            st.warning(f"Can't reach Ollama at {rag.OLLAMA_BASE_URL}. Is it running?")
        elif not installed:
            st.warning("Ollama has no models. Try `ollama pull llama3.2`.")
        chat_model = model_picker("Chat model", defaults["chat"], installed, "ollama_chat")
        embed_model = model_picker(
            "Embedding model", defaults["embed"], installed, "ollama_embed", embed=True
        )
        if installed and not any("embed" in m for m in installed):
            st.caption("💡 For best results run `ollama pull nomic-embed-text`.")

    with st.expander("Advanced"):
        top_k = st.slider("Chunks to retrieve", 1, 10, 4)
        chunk_size = st.slider("Chunk size (characters)", 300, 3000, 1000, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 150, step=25)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, step=0.05)

    if st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #

st.title("📄 CiteChat")
st.caption("Ask questions about your PDFs. Answers cite the pages they come from.")

st.session_state.setdefault("messages", [])

if provider == rag.OPENAI and not (api_key or os.getenv("OPENAI_API_KEY")):
    st.info("Enter your OpenAI API key in the sidebar, or switch to Ollama to run locally.")
    st.stop()

if not uploaded:
    st.info("👈 Upload one or more PDFs in the sidebar to get started.")
    st.stop()


# Build the index only when the files or index settings change. Without this,
# Streamlit would re-read and re-embed every PDF on each question (slow, and
# with OpenAI it costs money every time).
pdfs = [rag.UploadedPDF(f.name, f.getvalue()) for f in uploaded]
index_key = rag.fingerprint(pdfs, provider, embed_model, chunk_size, chunk_overlap)

if st.session_state.get("index_key") != index_key:
    with st.status("Processing documents…", expanded=True) as status:
        docs, errors = [], []
        for pdf in pdfs:
            try:
                pages = rag.load_pdf(pdf)
                docs.extend(pages)
                st.write(f"✅ {pdf.name}: {len(pages)} pages")
            except rag.PDFError as exc:
                errors.append(str(exc))
                st.write(f"⚠️ {exc}")

        if not docs:
            status.update(label="No readable text found", state="error")
            st.stop()

        chunks = rag.split_documents(docs, chunk_size, chunk_overlap)
        st.write(f"Split into {len(chunks)} chunks. Creating embeddings…")
        try:
            embeddings = rag.get_embeddings(provider, embed_model, api_key)
            st.session_state.index = rag.build_index(chunks, embeddings, index_key)
        except Exception as exc:
            status.update(label="Failed to create embeddings", state="error")
            st.error(f"Embedding failed with `{embed_model}`: {exc}")
            if provider == rag.OLLAMA:
                st.info(
                    "Ollama needs a dedicated embedding model (chat models like "
                    "llama or qwen can't embed). Run `ollama pull nomic-embed-text` "
                    "and pick it as the embedding model."
                )
            st.stop()

        st.write("✅ Embeddings created.")
        st.session_state.index_key = index_key
        st.session_state.index_stats = (len(pdfs) - len(errors), len(docs), len(chunks))
        st.session_state.index_errors = errors
        status.update(label="Documents ready", state="complete", expanded=bool(errors))

n_files, n_pages, n_chunks = st.session_state.index_stats
st.caption(f"Indexed {n_files} file(s) · {n_pages} pages · {n_chunks} chunks")
for err in st.session_state.get("index_errors", []):
    st.warning(err)


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #

# Replay the conversation so far.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

if question := st.chat_input("Ask a question about your documents"):
    with st.chat_message("user"):
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("assistant"):
        try:
            llm = rag.get_chat_model(provider, chat_model, temperature, api_key)
            with st.spinner("Searching documents…"):
                query = rag.condense_question(llm, history, question)
                hits = rag.retrieve(st.session_state.index, query, top_k)
            answer = st.write_stream(
                rag.stream_answer(llm, rag.build_messages(question, hits, history))
            )
        except Exception as exc:
            st.error(f"Something went wrong talking to `{chat_model}`: {exc}")
            st.stop()

        sources = [
            {
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "text": d.page_content,
            }
            for d in hits
        ]
        show_sources(sources)

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources},
    ]
