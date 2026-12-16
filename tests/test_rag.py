"""Offline tests for rag.py: no API keys or Ollama needed."""

import io

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from reportlab.pdfgen import canvas

import rag


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        if text:
            c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_load_pdf_keeps_source_and_page_numbers():
    pdf = rag.UploadedPDF("report.pdf", make_pdf(["Alpha page", "", "Gamma page"]))
    docs = rag.load_pdf(pdf)
    # The blank page is skipped, but numbering still follows the real pages.
    assert [(d.metadata["source"], d.metadata["page"]) for d in docs] == [
        ("report.pdf", 1),
        ("report.pdf", 3),
    ]
    assert "Gamma" in docs[1].page_content


def test_load_pdf_without_text_raises():
    with pytest.raises(rag.PDFError, match="no extractable text"):
        rag.load_pdf(rag.UploadedPDF("scan.pdf", make_pdf([""])))


def test_load_pdf_with_garbage_raises():
    with pytest.raises(rag.PDFError, match="Could not read"):
        rag.load_pdf(rag.UploadedPDF("bad.pdf", b"not a pdf"))


def test_split_documents_respects_chunk_size_and_keeps_metadata():
    doc = rag.Document(page_content="word " * 1000, metadata={"source": "a.pdf", "page": 2})
    chunks = rag.split_documents([doc], chunk_size=300, chunk_overlap=0)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all(c.metadata == {"source": "a.pdf", "page": 2} for c in chunks)


def test_fingerprint_changes_with_content_and_settings_not_order():
    a, b = rag.UploadedPDF("a.pdf", b"1"), rag.UploadedPDF("b.pdf", b"2")
    base = rag.fingerprint([a, b], "x")
    assert rag.fingerprint([b, a], "x") == base
    assert rag.fingerprint([a, b], "y") != base
    assert rag.fingerprint([a, rag.UploadedPDF("b.pdf", b"3")], "x") != base


def test_separate_indexes_do_not_share_chunks():
    emb = DeterministicFakeEmbedding(size=32)
    one = rag.build_index([rag.Document(page_content="cats")], emb, "one")
    two = rag.build_index([rag.Document(page_content="dogs")], emb, "two")
    assert [d.page_content for d in rag.retrieve(one, "anything", k=5)] == ["cats"]
    assert [d.page_content for d in rag.retrieve(two, "anything", k=5)] == ["dogs"]


def test_build_messages_includes_numbered_context_and_history():
    docs = [rag.Document(page_content="The sky is blue.", metadata={"source": "s.pdf", "page": 4})]
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    msgs = rag.build_messages("What colour is the sky?", docs, history)
    assert isinstance(msgs[0], SystemMessage)
    assert "[1] (source: s.pdf, page 4)" in msgs[0].content
    assert "The sky is blue." in msgs[0].content
    assert [type(m) for m in msgs[1:]] == [HumanMessage, AIMessage, HumanMessage]
    assert msgs[-1].content.startswith("What colour is the sky?")
    assert "[1]" in msgs[-1].content  # rules repeated next to the question


def test_condense_question_skips_llm_without_history():
    llm = FakeListChatModel(responses=["should not be used"])
    assert rag.condense_question(llm, [], "What is X?") == "What is X?"


def test_condense_question_uses_llm_with_history():
    llm = FakeListChatModel(responses=['"What is the revenue in 2023?"'])
    history = [
        {"role": "user", "content": "Revenue in 2022?"},
        {"role": "assistant", "content": "$5M"},
    ]
    assert rag.condense_question(llm, history, "And 2023?") == "What is the revenue in 2023?"


def test_stream_answer_yields_text():
    llm = FakeListChatModel(responses=["Hello world"])
    assert "".join(rag.stream_answer(llm, [HumanMessage("hi")])) == "Hello world"
