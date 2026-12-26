"""API smoke tests: health, ingest -> ask round trip, refusal."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rag import REFUSAL  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_then_ask_returns_citations():
    ingest = client.post("/ingest", json={
        "source": "handbook.txt",
        "text": "Refunds are issued within 14 days of approval.",
    })
    assert ingest.status_code == 200
    assert ingest.json()["chunks_indexed"] >= 1

    ask = client.post("/ask", json={"question": "How long do refunds take to be issued?"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["grounded"] is True
    assert "14 days" in body["answer"]
    assert body["citations"][0]["source"] == "handbook.txt"


def test_ask_refuses_out_of_scope_question():
    ask = client.post("/ask", json={"question": "What is the capital of France?"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["grounded"] is False
    assert body["answer"] == REFUSAL
    assert body["citations"] == []
