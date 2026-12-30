"""Project settings. Other modules import from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"

load_dotenv(BASE_DIR / ".env")

EDGAR_NAME = os.getenv("EDGAR_NAME", "").strip()
EDGAR_EMAIL = os.getenv("EDGAR_EMAIL", "").strip()

TICKERS = ["AAPL", "MSFT", "NVDA"]
FORM_TYPE = "10-K"

# The exact filings the evaluation was built on. The locked questions point to chunks of these
# documents, so a newer 10-K would break them. "python -m src.downloader --latest" ignores this.
PINNED_FILINGS = {
    "AAPL": "0000320193-26-000026",
    "MSFT": "0001193125-26-323660",
    "NVDA": "0001045810-26-000021",
}

# Chunking, in tokens. 400 leaves room under the 512 limit of small embedding models.
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# Embedding and search. The local folder is used if it's there, otherwise the model downloads.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MODEL_DIR = BASE_DIR / "models" / "bge-small-en-v1.5"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "filings"
TOP_K = 5

# The first name goes in front of each chunk. Any of them in a question filters the search.
COMPANY_NAMES = {
    "AAPL": ["Apple", "AAPL"],
    "MSFT": ["Microsoft", "MSFT"],
    "NVDA": ["NVIDIA", "NVDA"],
}

# Products that point to one company. Used only when the question names no company.
# "Vision Pro" was added because of a miss in the evaluation, so eval/results.txt predates it.
PRODUCT_NAMES = {
    "AAPL": ["iPhone", "iPad", "MacBook", "Apple Watch", "AirPods", "iCloud", "Vision Pro"],
    "MSFT": ["Azure", "Microsoft 365", "LinkedIn", "Xbox", "GitHub", "Copilot"],
    "NVDA": ["GeForce", "CUDA", "Blackwell", "H20"],
}

# Answers. For each company, the model sees this many tables and this many text chunks.
TOP_TABLES = 5
TOP_TEXTS = 5
MAX_OUTPUT_TOKENS = 4000  # includes the model's hidden reasoning

# "claude", "openai", or blank to use whichever key is set.
ANSWER_PROVIDER = os.getenv("ANSWER_PROVIDER", "").strip().lower()
API_KEYS = {
    "claude": os.getenv("ANTHROPIC_API_KEY", "").strip(),
    "openai": os.getenv("OPENAI_API_KEY", "").strip(),
}
# Each provider's low-cost model. The task is short extraction from text it is given.
ANSWER_MODELS = {
    "claude": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
}
