from src import config, embedder, vectorstore
from src.vectorstore import find_tickers, search, search_for_answer


def test_company_names_and_products_pick_the_filter():
    assert find_tickers("How fast did Azure grow?") == ["MSFT"]
    assert find_tickers("How many iPhones were sold?") == ["AAPL"]
    assert find_tickers("What does Vision Pro run on?") == ["AAPL"]
    assert find_tickers("Apple, Microsoft or NVIDIA?") == ["AAPL", "MSFT", "NVDA"]
    assert find_tickers("Who is the CEO?") == []


def test_a_company_name_beats_a_product_name():
    assert find_tickers("Does NVIDIA sell through Azure?") == ["NVDA"]


def test_search_only_returns_the_company_named(index):
    assert {r["metadata"]["ticker"] for r in search("Apple revenue")} == {"AAPL"}


def test_answer_search_returns_tables_and_text_for_every_company(index):
    found = {(r["metadata"]["ticker"], r["metadata"]["type"])
             for r in search_for_answer("Compare Apple and Microsoft revenue")}
    assert found == {("AAPL", "table"), ("AAPL", "text"), ("MSFT", "table"), ("MSFT", "text")}


def test_indexing_again_removes_chunks_that_are_gone(index):
    assert vectorstore.index_chunks(index) == len(index)
    assert vectorstore.index_chunks(index[:2]) == 2


def test_missing_index_is_noticed_without_creating_one(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "none")
    assert not vectorstore.index_ready()
    assert not (tmp_path / "none").exists()


def test_context_is_added_for_embedding_only(index):
    chunk = index[0]
    assert embedder.text_to_embed(chunk).startswith("Apple 10-K filed 2026, Financial Statements\n")
    assert "10-K filed" not in chunk["text"]
