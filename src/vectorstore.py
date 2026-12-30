"""Store the chunks in ChromaDB and search them."""
import re

import chromadb

from src import config, embedder


def get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    # We pass our own vectors, so Chroma doesn't need its default model.
    return client.get_or_create_collection(
        config.COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_ready():
    # Opening a missing database would create an empty one, so look for the file first.
    return (config.CHROMA_DIR / "chroma.sqlite3").exists() and get_collection().count() > 0


def index_chunks(chunks):
    """Add or update every chunk by id, and remove ones that no longer exist."""
    # Embed first, so stopping halfway doesn't leave an empty index behind.
    vectors = embedder.embed_chunks(chunks)
    collection = get_collection()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    # Re-chunking can produce fewer chunks, which would leave old ones behind.
    stale = set(collection.get(include=[])["ids"]) - {c["id"] for c in chunks}
    if stale:
        collection.delete(ids=list(stale))
    return collection.count()


def find_tickers(question):
    """Tickers of the companies the question names, or whose products it names."""
    for name_lists in (config.COMPANY_NAMES, config.PRODUCT_NAMES):
        tickers = [
            ticker
            for ticker, names in name_lists.items()
            if re.search(rf"\b({'|'.join(names)})s?\b", question, re.IGNORECASE)
        ]
        if tickers:
            return tickers
    return []


def search(question, k=config.TOP_K, chunk_type=None):
    """Top k chunks for each company named, or top k overall if none is.

    chunk_type is "table" or "text" to search only those.
    """
    collection = get_collection()
    vector = embedder.embed_question(question)
    results = []
    for ticker in find_tickers(question) or [None]:
        filters = []
        if ticker:
            filters.append({"ticker": ticker})
        if chunk_type:
            filters.append({"type": chunk_type})
        found = collection.query(
            query_embeddings=[vector],
            n_results=k,
            where={"$and": filters} if len(filters) > 1 else (filters or [None])[0],
        )
        rows = zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0])
        for rank, (chunk_id, text, metadata, distance) in enumerate(rows, start=1):
            results.append({
                "id": chunk_id,
                "rank": rank,
                "score": 1 - distance,  # cosine similarity, higher is closer
                "text": text,
                "metadata": metadata,
            })
    return results


def search_for_answer(question):
    """Best tables and best text chunks. Text can crowd out the table that holds a number."""
    return (search(question, config.TOP_TABLES, "table")
            + search(question, config.TOP_TEXTS, "text"))
