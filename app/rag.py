"""Core RAG logic: chunking, retrieval, grounded answering, citations.

Design goals
------------
* Answers are grounded in retrieved document chunks only.
* Every answer carries citations that map to real retrieved chunks.
* When evidence is weak or missing, the system refuses instead of
  hallucinating (see ``REFUSAL`` and ``MIN_RELEVANCE_SCORE``).
* LangChain + FAISS are used when ``OPENAI_API_KEY`` is set; otherwise a
  deterministic keyword retriever + extractive answer keeps demos and
  tests runnable with no API key and no network.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

REFUSAL = "I don't have enough information in the provided documents to answer that."
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.15"))
TOP_K = int(os.getenv("TOP_K", "4"))

_WORD = re.compile(r"[a-z0-9]+")
_CITATION = re.compile(r"\[(\d+)\]")
_STOP = {"the", "a", "an", "is", "are", "what", "how", "when", "where", "who", "do", "does", "in", "of", "to", "for", "and", "or"}


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    source: str
    chunk_id: str
    text: str


@dataclass
class Citation:
    id: int
    source: str
    chunk_id: str
    excerpt: str
    score: float


@dataclass
class Answer:
    answer: str
    grounded: bool
    citations: list[Citation] = field(default_factory=list)


def chunk_text(source: str, text: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split ``text`` into overlapping chunks with stable ids (``source:n``)."""
    clean = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not clean:
        return []
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    start, index = 0, 0
    while start < len(clean):
        end = min(start + size, len(clean))
        # Prefer breaking on a sentence/space boundary near the end.
        if end < len(clean):
            boundary = max(clean.rfind(". ", start, end), clean.rfind(" ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(Chunk(source=source, chunk_id=f"{source}:{index}", text=piece))
            index += 1
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


class KeywordRetriever:
    """Deterministic TF-IDF-ish retriever; the no-API-key fallback."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> int:
        self.chunks.extend(chunks)
        return len(chunks)

    def search(self, question: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        query = Counter(_tokens(question))
        if not query or not self.chunks:
            return []
        doc_freq: Counter[str] = Counter()
        tokenised = [Counter(_tokens(c.text)) for c in self.chunks]
        for counts in tokenised:
            doc_freq.update(counts.keys())
        n = len(self.chunks)
        scored: list[tuple[Chunk, float]] = []
        for chunk, counts in zip(self.chunks, tokenised):
            score = 0.0
            for term, q_count in query.items():
                if term in counts:
                    idf = math.log((n + 1) / (doc_freq[term] + 1)) + 1.0
                    score += q_count * (1.0 + math.log(counts[term])) * idf
            # Normalise to roughly 0..1 so the threshold is meaningful.
            score = score / (score + 2.0) if score else 0.0
            if score > 0:
                scored.append((chunk, round(score, 4)))
        return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]


class FaissRetriever:
    """LangChain + FAISS retriever, enabled when OPENAI_API_KEY is set."""

    def __init__(self) -> None:
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings

        self._faiss = FAISS
        self._embeddings = OpenAIEmbeddings()
        self._store = None
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        metadatas = [{"source": c.source, "chunk_id": c.chunk_id} for c in chunks]
        if self._store is None:
            self._store = self._faiss.from_texts(texts, self._embeddings, metadatas=metadatas)
        else:
            self._store.add_texts(texts, metadatas=metadatas)
        self.chunks.extend(chunks)
        return len(chunks)

    def search(self, question: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        if self._store is None:
            return []
        results = self._store.similarity_search_with_relevance_scores(question, k=top_k)
        return [
            (Chunk(source=doc.metadata["source"], chunk_id=doc.metadata["chunk_id"], text=doc.page_content), round(float(score), 4))
            for doc, score in results
        ]


def make_retriever():
    """Prefer LangChain/FAISS with an API key; fall back gracefully."""
    if os.getenv("OPENAI_API_KEY"):
        try:
            return FaissRetriever()
        except Exception:
            pass  # Missing optional deps should not take the API down.
    return KeywordRetriever()


def validate_citations(answer: str, citations: list[Citation]) -> str | None:
    """Return a cleaned answer, or None if it cites nothing real.

    Citation markers that do not map to a retrieved chunk are stripped.
    An answer left with no valid citation is treated as ungrounded.
    """
    valid_ids = {c.id for c in citations}
    found = [int(m) for m in _CITATION.findall(answer)]
    if not any(marker in valid_ids for marker in found):
        return None
    cleaned = _CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid_ids else "", answer)
    return re.sub(r"\s+", " ", cleaned).strip()


def _llm_answer(question: str, hits: list[tuple[Chunk, float]]) -> str | None:
    """Ask the LLM to answer from numbered context only (key-gated)."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
    except Exception:
        return None
    context = "\n\n".join(f"[{i}] ({chunk.source}) {chunk.text}" for i, (chunk, _) in enumerate(hits, 1))
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY from the numbered context passages. "
                   "Cite every claim with its passage number like [1]. "
                   f"If the context does not contain the answer, reply exactly: {REFUSAL}"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return (prompt | llm).invoke({"context": context, "question": question}).content.strip()


def answer_question(retriever, question: str, top_k: int = TOP_K,
                    min_score: float = MIN_RELEVANCE_SCORE) -> Answer:
    """Retrieve, threshold, answer, and validate citations."""
    hits = [(chunk, score) for chunk, score in retriever.search(question, top_k) if score >= min_score]
    if not hits:
        return Answer(answer=REFUSAL, grounded=False, citations=[])
    citations = [
        Citation(id=i, source=chunk.source, chunk_id=chunk.chunk_id,
                 excerpt=chunk.text[:280], score=score)
        for i, (chunk, score) in enumerate(hits, 1)
    ]
    generated = _llm_answer(question, hits)
    if generated is None:
        # Extractive fallback: quote the best chunk verbatim (cannot invent facts).
        generated = f"{hits[0][0].text} [1]"
    if generated.strip() == REFUSAL:
        return Answer(answer=REFUSAL, grounded=False, citations=[])
    cleaned = validate_citations(generated, citations)
    if cleaned is None:
        return Answer(answer=REFUSAL, grounded=False, citations=[])
    used = {int(m) for m in _CITATION.findall(cleaned)}
    return Answer(answer=cleaned, grounded=True,
                  citations=[c for c in citations if c.id in used])
