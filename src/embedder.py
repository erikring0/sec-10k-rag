"""Turn chunks and questions into vectors with a local sentence-transformers model."""
from functools import lru_cache

from src import config

# BGE was trained with this in front of questions. Chunks don't get one.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def load_model():
    # Imported here because it pulls in PyTorch, which takes seconds and the tests don't need.
    from sentence_transformers import SentenceTransformer

    local = config.MODEL_DIR
    return SentenceTransformer(str(local) if local.exists() else config.EMBEDDING_MODEL)


def text_to_embed(chunk):
    """The chunk with its company, filing year and section in front.

    Most chunks never name their own company, so without this they are hard to tell apart.
    """
    meta = chunk["metadata"]
    company = config.COMPANY_NAMES[meta["ticker"]][0]
    return f"{company} 10-K filed {meta['filing_date'][:4]}, {meta['section']}\n{chunk['text']}"


def count_tokens(text):
    """Tokens the model sees, including the two it adds at the start and end."""
    return len(load_model().tokenizer(text, truncation=False, verbose=False)["input_ids"])


def embed_chunks(chunks):
    texts = [text_to_embed(c) for c in chunks]
    return load_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=True
    ).tolist()


def embed_question(question):
    return load_model().encode(QUESTION_PREFIX + question, normalize_embeddings=True).tolist()
