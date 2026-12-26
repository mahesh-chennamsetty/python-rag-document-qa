"""FastAPI service for grounded document Q&A (RAG).

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.rag import answer_question, chunk_text, make_retriever

app = FastAPI(
    title="python-rag-document-qa",
    description="RAG document Q&A with citations and hallucination controls "
                "(FastAPI + LangChain + FAISS).",
    version="0.1.0",
)

# Single in-memory index for the demo; swap for a persistent FAISS store
# (FaissRetriever.save_local / load_local) in production.
retriever = make_retriever()


class IngestRequest(BaseModel):
    source: str = Field(..., examples=["handbook.txt"])
    text: str = Field(..., min_length=1, examples=["Refunds are issued within 14 days."])


class IngestResponse(BaseModel):
    source: str
    chunks_indexed: int
    total_chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How long do refunds take?"])
    top_k: int = Field(default=4, ge=1, le=20)


class CitationOut(BaseModel):
    id: int
    source: str
    chunk_id: str
    excerpt: str
    score: float


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[CitationOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": len(retriever.chunks),
            "retriever": type(retriever).__name__}


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    chunks = chunk_text(payload.source, payload.text)
    if not chunks:
        raise HTTPException(status_code=422, detail="No indexable text provided.")
    added = retriever.add(chunks)
    return IngestResponse(source=payload.source, chunks_indexed=added,
                          total_chunks=len(retriever.chunks))


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    result = answer_question(retriever, payload.question, top_k=payload.top_k)
    return AskResponse(answer=result.answer, grounded=result.grounded,
                       citations=[CitationOut(**asdict(c)) for c in result.citations])
