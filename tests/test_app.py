"""The web page, run by Streamlit's own test tool."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config, providers
from tests.canned import PROVIDERS, failing_client, good_client, reply

QUESTION = "How much revenue did NVIDIA's networking business bring in?"
APP = str(config.BASE_DIR / "app.py")


def ask(question):
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.text_input(key="question").set_value(question).run()
    assert not page.exception
    return page


def use(monkeypatch, provider, client):
    monkeypatch.setitem(config.API_KEYS, provider, "fake")
    monkeypatch.setattr(providers, "make_client", lambda name: client)


def text_of(page):
    return "\n".join(m.value for m in page.markdown)


def test_without_an_index_it_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "none")
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert "build_index.py" in page.error[0].value


def test_without_a_key_it_shows_passages(index):
    page = ask(QUESTION)
    assert "Search only" in page.info[0].value
    assert page.subheader[0].value == "Closest passages"
    assert "| Networking | 31,376 | 12,990 |" in text_of(page)


def test_comparison_gets_a_tab_per_company(index, monkeypatch):
    monkeypatch.setattr(config, "TOP_TABLES", 1)
    monkeypatch.setattr(config, "TOP_TEXTS", 1)
    page = ask("Compare Apple and Microsoft")
    assert [tab.label for tab in page.tabs] == ["Apple", "Microsoft"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_answer_with_sources(index, monkeypatch, provider):
    quotes = [(n, "Networking | 31,376") for n in (1, 2)]
    use(monkeypatch, provider, good_client(provider, reply("It made $31,376 million [1].", *quotes)))
    page = ask(QUESTION)
    # The dollar sign is escaped, or Streamlit would read it as math.
    assert r"It made \$31,376 million [1]." in text_of(page)
    assert page.subheader[0].value == "Sources"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_not_found_and_errors(index, monkeypatch, provider):
    use(monkeypatch, provider, good_client(provider, reply(answerable=False)))
    assert ask(QUESTION).warning[0].value == "Not found in the filings."
    use(monkeypatch, provider, failing_client(provider, "bad key"))
    assert "rejected the key" in ask(QUESTION).error[0].value
