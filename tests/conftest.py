"""Shared fixtures. No test needs an API key, the internet, the filings or the embedding model."""
import re
import zlib

import pytest

from src import config, embedder, vectorstore

FILINGS = {
    "AAPL": ("Apple Inc.", "2026-11-03", "2026-09-26"),
    "MSFT": ("MICROSOFT CORP", "2026-07-29", "2026-06-30"),
    "NVDA": ("NVIDIA CORP", "2026-02-25", "2026-01-25"),
}
TEXTS = {
    "AAPL": [
        ("table", "Net sales by category (dollars in millions):\n | 2026 | 2025\n"
                  "iPhone | $254,098 | $209,586\nMac | 37,929 | 33,708"),
        ("text", "The Company relies on single-source partners in the U.S. and Asia to supply and "
                 "manufacture components."),
    ],
    "MSFT": [
        ("table", "(In millions) | 2026 | 2025\nResearch and development | $35,562 | $32,488"),
        ("text", "Azure and other cloud services revenue grew 41% driven by demand across the platform."),
    ],
    "NVDA": [
        ("table", "Revenue by specialized markets (in millions):\n | Jan 25, 2026 | Jan 26, 2025\n"
                  "Compute | 162,361 | 102,196\nNetworking | 31,376 | 12,990"),
        ("text", "Our networking platforms connect data center systems and add to revenue."),
    ],
}


def make_chunks():
    return [
        {
            "id": f"{ticker}-{i}",
            "text": text,
            "metadata": {
                "ticker": ticker, "company": company, "filing_date": filed, "period_end": ended,
                "section": "Financial Statements", "item": "8", "type": kind,
                "source_url": "https://www.sec.gov/example",
            },
        }
        for ticker, (company, filed, ended) in FILINGS.items()
        for i, (kind, text) in enumerate(TEXTS[ticker])
    ]


def fake_vector(text):
    """Word counts hashed into 256 slots, so texts that share words score as similar."""
    vector = [0.0] * 256
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vector[zlib.crc32(word.encode()) % 256] += 1
    return vector


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Ignore any real .env, so tests never call a paid API."""
    monkeypatch.setattr(config, "API_KEYS", {"claude": "", "openai": ""})
    monkeypatch.setattr(config, "ANSWER_PROVIDER", "")


@pytest.fixture
def index(tmp_path, monkeypatch):
    """A real ChromaDB index of a few short chunks, with a stand-in for the embedding model."""
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(embedder, "embed_chunks",
                        lambda chunks: [fake_vector(embedder.text_to_embed(c)) for c in chunks])
    monkeypatch.setattr(embedder, "embed_question", fake_vector)
    chunks = make_chunks()
    vectorstore.index_chunks(chunks)
    return chunks
