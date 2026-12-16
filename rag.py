"""Core RAG logic: PDF loading, chunking, indexing, retrieval and prompting.

Kept separate from the Streamlit UI so it can be tested and reused.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

OPENAI = "OpenAI"
OLLAMA = "Ollama (local)"
PROVIDERS = (OPENAI, OLLAMA)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DEFAULT_MODELS = {
    OPENAI: {
        "chat": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        "embed": os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
    },
    OLLAMA: {
        "chat": os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"),
        "embed": os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
    },
}

NOT_FOUND = "I couldn't find that in the uploaded documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about the user's PDFs.

Rules:
- Answer ONLY from the numbered context passages below. Do not use outside knowledge.
- Cite the passages you used with their numbers in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise. Use bullet points or short paragraphs when helpful.

Context:
{{context}}"""

QUESTION_TEMPLATE = f"""{{question}}

(Answer using only the context passages, citing them like [1]. \
If they don't contain the answer, say: "{NOT_FOUND}")"""

CONDENSE_PROMPT = """Given the conversation below and a follow-up question, rewrite the follow-up \
as a single standalone question that can be understood without the conversation. \
Return ONLY the rewritten question, nothing else.

Conversation:
{history}

Follow-up question: {question}

Standalone question:"""


class PDFError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class UploadedPDF:
    name: str
    data: bytes


# --------------------------------------------------------------------------- #
# Loading & chunking
# --------------------------------------------------------------------------- #


def load_pdf(pdf: UploadedPDF) -> list[Document]:
    """Extract text from each page of a PDF, keeping file name and page number."""
    try:
        reader = PdfReader(io.BytesIO(pdf.data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFError(f"'{pdf.name}' is password-protected.")
        pages = [
            Document(
                page_content=text,
                metadata={"source": pdf.name, "page": i},
            )
            for i, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]
    except PDFError:
        raise
    except Exception as exc:  # pypdf raises many different error types
        raise PDFError(f"Could not read '{pdf.name}': {exc}") from exc

    if not pages:
        raise PDFError(
            f"'{pdf.name}' has no extractable text. "
            "It may be a scanned document (images only), which needs OCR first."
        )
    return pages


def split_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def get_embeddings(provider: str, model: str, api_key: str | None = None) -> Embeddings:
    if provider == OPENAI:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model, api_key=api_key or None)
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=model, base_url=OLLAMA_BASE_URL)


def get_chat_model(
    provider: str, model: str, temperature: float = 0.1, api_key: str | None = None
) -> BaseChatModel:
    if provider == OPENAI:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, api_key=api_key or None)
    from langchain_ollama import ChatOllama

    return ChatOllama(model=model, temperature=temperature, base_url=OLLAMA_BASE_URL)


def list_ollama_models(timeout: float = 2.0) -> list[str] | None:
    """Return locally installed Ollama models, or None if Ollama isn't reachable."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout) as r:
            return sorted(m["name"] for m in json.load(r).get("models", []))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Indexing & retrieval
# --------------------------------------------------------------------------- #


def fingerprint(pdfs: Iterable[UploadedPDF], *settings: object) -> str:
    """Stable ID for a set of files + index settings, used to cache the index."""
    h = hashlib.sha256()
    for pdf in sorted(pdfs, key=lambda p: p.name):
        h.update(pdf.name.encode())
        h.update(hashlib.sha256(pdf.data).digest())
    h.update(repr(settings).encode())
    return h.hexdigest()[:16]


def build_index(chunks: list[Document], embeddings: Embeddings, collection_name: str) -> Chroma:
    # A unique collection name per index matters: Chroma's in-memory client is
    # shared across the process, so reusing the default name would mix chunks
    # from different uploads (and different users) together.
    return Chroma.from_documents(chunks, embeddings, collection_name=f"pdfchat-{collection_name}")


def retrieve(index: Chroma, query: str, k: int = 4) -> list[Document]:
    return index.similarity_search(query, k=k)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source')}, page {d.metadata.get('page')})\n"
        f"{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


# --------------------------------------------------------------------------- #
# Conversation
# --------------------------------------------------------------------------- #


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history)


def condense_question(llm: BaseChatModel, history: list[dict], question: str) -> str:
    """Turn a follow-up like 'what about page 3?' into a standalone search query."""
    if not history:
        return question
    prompt = CONDENSE_PROMPT.format(history=_history_text(history[-6:]), question=question)
    rewritten = str(llm.invoke(prompt).content).strip().strip('"')
    return rewritten or question


def build_messages(
    question: str, docs: list[Document], history: list[dict], max_turns: int = 6
) -> list[BaseMessage]:
    messages: list[BaseMessage] = [
        SystemMessage(SYSTEM_PROMPT.format(context=format_context(docs)))
    ]
    for m in history[-max_turns:]:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        messages.append(cls(m["content"]))
    # Repeat the key rules right next to the question: smaller (local) models
    # tend to forget instructions that only appear in the system prompt.
    messages.append(HumanMessage(QUESTION_TEMPLATE.format(question=question)))
    return messages


def stream_answer(llm: BaseChatModel, messages: list[BaseMessage]) -> Iterator[str]:
    for chunk in llm.stream(messages):
        if chunk.content:
            yield str(chunk.content)
