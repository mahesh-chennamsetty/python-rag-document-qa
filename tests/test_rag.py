"""Tests for chunking, grounded answering, refusal, and citations.

Run with: pytest -q   (no API key or network required)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.rag import (  # noqa: E402
    REFUSAL,
    Citation,
    KeywordRetriever,
    answer_question,
    chunk_text,
    validate_citations,
)

DOC = (
    "Refunds are issued within 14 days of approval. "
    "Shipping is free for orders over 50 dollars. "
    "Support replies within one business day."
)


def make_retriever() -> KeywordRetriever:
    retriever = KeywordRetriever()
    retriever.add(chunk_text("handbook.txt", DOC))
    return retriever


def test_chunk_text_assigns_stable_ids():
    chunks = chunk_text("a.txt", "hello world " * 200, size=200, overlap=40)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "a.txt:0"
    assert all(c.source == "a.txt" for c in chunks)


def test_chunk_text_empty_input():
    assert chunk_text("a.txt", "   \n  ") == []


def test_answer_is_grounded_and_cited():
    result = answer_question(make_retriever(), "How long do refunds take to be issued?")
    assert result.grounded is True
    assert "14 days" in result.answer
    assert "[1]" in result.answer
    assert result.citations and result.citations[0].source == "handbook.txt"


def test_refuses_when_documents_do_not_cover_question():
    result = answer_question(make_retriever(), "What is the capital of France?")
    assert result.grounded is False
    assert result.answer == REFUSAL
    assert result.citations == []


def test_refuses_with_empty_index():
    result = answer_question(KeywordRetriever(), "Anything at all?")
    assert result.grounded is False
    assert result.answer == REFUSAL


def test_validate_citations_strips_invented_markers():
    citations = [Citation(id=1, source="a.txt", chunk_id="a.txt:0", excerpt="x", score=0.9)]
    assert validate_citations("Fact [1] and invented [9].", citations) == "Fact [1] and invented ."


def test_validate_citations_rejects_uncited_answer():
    citations = [Citation(id=1, source="a.txt", chunk_id="a.txt:0", excerpt="x", score=0.9)]
    assert validate_citations("A confident claim with no citation.", citations) is None
    assert validate_citations("Only invented citations [7].", citations) is None
