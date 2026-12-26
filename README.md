# python-rag-document-qa

A production-minded **Retrieval-Augmented Generation (RAG)** service for asking questions over your own documents — built with **Python, FastAPI, LangChain, and FAISS**. Every answer is grounded in retrieved passages, returned with **citations**, and the system **refuses to guess** when the documents do not contain the answer.

## Why this project

Plain LLM chat can hallucinate confidently. This project shows the controls that make document Q&A trustworthy:

- **Grounded answers only** — the prompt instructs the model to answer solely from retrieved context.
- **Citations on every answer** — each response lists the source document, chunk, and excerpt used.
- **Hallucination control** — a relevance threshold plus citation validation; weak or missing evidence returns `I don't have enough information in the provided documents to answer that.` instead of an invented answer.
- **Works without an API key for demos/tests** — a deterministic extractive fallback retriever is included; set `OPENAI_API_KEY` to enable LangChain + FAISS embeddings and an LLM.
- **Tested core logic** — chunking, citation validation, refusal behaviour, and the API health endpoint are covered by `pytest`.

## Architecture

```text
Documents (text / PDF text)
        |
        v
  Chunking (overlap, stable chunk ids)      app/rag.py
        |
        v
  Embeddings + FAISS vector store           LangChain (optional, key-gated)
        |                                   keyword fallback otherwise
        v
  Retrieval (top-k + score threshold)
        |
        v
  Grounded prompt -> LLM -> answer          citations validated before return
        |
        v
  FastAPI: POST /ingest   POST /ask   GET /health    app/main.py
```

## Quick start

```bash
git clone https://github.com/mahesh-chennamsetty/python-rag-document-qa.git
cd python-rag-document-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENAI_API_KEY for LangChain/FAISS + LLM
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive API.

## Usage

Ingest a document:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"source": "handbook.txt", "text": "Refunds are issued within 14 days of approval."}'
```

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How long do refunds take?"}'
```

Response:

```json
{
  "answer": "Refunds are issued within 14 days of approval. [1]",
  "grounded": true,
  "citations": [
    {"id": 1, "source": "handbook.txt", "chunk_id": "handbook.txt:0", "excerpt": "Refunds are issued within 14 days of approval.", "score": 0.83}
  ]
}
```

Ask something the documents do not cover and the service refuses rather than hallucinating:

```json
{"answer": "I don't have enough information in the provided documents to answer that.", "grounded": false, "citations": []}
```

## Hallucination controls (in detail)

1. **Score threshold** — retrieved chunks below `MIN_RELEVANCE_SCORE` are discarded; if none survive, the service refuses.
2. **Grounded prompt** — the LLM is told to use only the numbered context passages and to cite them as `[1]`, `[2]`, ...
3. **Citation validation** — any citation marker in the model output that does not map to a retrieved chunk is stripped, and an answer with no valid citations is replaced by the refusal message.
4. **Extractive fallback** — without an API key, answers are quoted from the best chunk verbatim, so they cannot invent facts.

## Project structure

```text
app/
  main.py     FastAPI app: /health, /ingest, /ask
  rag.py      Chunking, retrieval, grounded answering, citation validation
tests/
  test_rag.py Chunking, refusal, and citation tests
  test_api.py API smoke tests (health, ingest -> ask round trip)
requirements.txt
.env.example
```

## Run the tests

```bash
pip install pytest httpx
pytest -q
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | _(unset)_ | Enables LangChain FAISS embeddings + LLM answering |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model used for grounded answers |
| `MIN_RELEVANCE_SCORE` | `0.15` | Minimum retrieval score required to answer |
| `TOP_K` | `4` | Number of chunks retrieved per question |

## Roadmap

- PDF/DOCX upload endpoint with page-level citations
- Persistent FAISS index on disk
- Streaming answers and a small web UI
- Evaluation set measuring groundedness and citation precision

## License

MIT — see [LICENSE](LICENSE).
