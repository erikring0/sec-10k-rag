"""Question to checked answer, through both real SDKs with canned replies."""
import pytest

from src import config, prompts
from src.pipeline import NOT_FOUND, answer
from src.providers import SCHEMA, AnswerError, choose_provider
from src.vectorstore import search_for_answer
from tests.canned import PROVIDERS, failing_client, good_client, reply

QUESTION = "How much revenue did NVIDIA's networking business bring in?"
ROW = "Networking | 31,376 | 12,990"

pytestmark = pytest.mark.usefixtures("index")
both_providers = pytest.mark.parametrize("provider", PROVIDERS)


def source_with(text):
    chunks = search_for_answer(QUESTION)
    return next(i for i, c in enumerate(chunks, start=1) if text in c["text"])


@both_providers
def test_good_answer(provider):
    n = source_with(ROW)
    result = answer(QUESTION, provider, good_client(provider, reply(f"$31,376 million [{n}].", (n, ROW))))
    assert result["found"] and result["answer"] == "$31,376 million [1]."
    assert ROW in result["citations"][0]["chunk"]["text"]
    assert (result["usage"].input_tokens, result["usage"].output_tokens) == (100, 20)


def test_both_providers_get_the_same_prompt_and_schema():
    sent = []
    for provider in PROVIDERS:
        answer(QUESTION, provider, good_client(provider, reply(answerable=False), sent))
    (claude_request, claude), (openai_request, openai) = sent
    assert claude_request.url.path == "/v1/messages"
    assert openai_request.url.path == "/v1/responses"
    assert claude["model"] == config.ANSWER_MODELS["claude"]
    assert openai["model"] == config.ANSWER_MODELS["openai"]
    assert claude["system"] == openai["instructions"] == prompts.INSTRUCTIONS
    assert claude["messages"][0]["content"] == openai["input"]
    assert ROW in openai["input"] and QUESTION in openai["input"]
    assert claude["output_config"]["format"]["schema"] == openai["text"]["format"]["schema"] == SCHEMA


@both_providers
def test_made_up_quote_is_rejected(provider):
    made_up = reply("$99,999 million [1].", (1, "Networking revenue was $99,999 million"))
    result = answer(QUESTION, provider, good_client(provider, made_up))
    assert result["found"] is False and result["answer"] == NOT_FOUND
    assert "99,999" not in str(result["answer"]) and result["citations"] == []


@both_providers
def test_model_says_not_found(provider):
    result = answer(QUESTION, provider, good_client(provider, reply(answerable=False)))
    assert result["found"] is False and result["answer"] == NOT_FOUND


@both_providers
@pytest.mark.parametrize("failure, message", [
    ("cut off", "cut off"),
    ("refusal", "declined"),
    ("bad key", "rejected the key"),
    ("no credit", "out of credit"),
    ("rate limit", "limiting requests"),
    ("wrong format", "expected format"),
])
def test_failures_are_errors_and_never_not_found(provider, failure, message):
    with pytest.raises(AnswerError, match=message):
        answer(QUESTION, provider, failing_client(provider, failure))


def test_no_key_gives_passages_and_no_answer():
    result = answer(QUESTION)
    assert result["found"] is None and result["answer"] == ""
    assert any(ROW in c["text"] for c in result["chunks"])


@pytest.mark.parametrize("bad", [
    reply("No source."),
    reply("Source that doesn't exist [99].", (99, ROW)),
    reply("One proven [1], one not [2].", (1, "Networking"), (2, "")),
    reply("Quote too short to prove anything [1].", (1, "31,376")),
])
def test_unsupported_answers_are_rejected(bad):
    assert answer(QUESTION, "claude", good_client("claude", bad))["found"] is False


def test_marks_written_together_are_split():
    quotes = [(i, c["text"][:40]) for i, c in enumerate(search_for_answer(QUESTION)[:2], start=1)]
    result = answer(QUESTION, "openai", good_client("openai", reply("Both [2, 1].", *quotes)))
    assert result["answer"] == "Both [1][2]." and len(result["citations"]) == 2


@pytest.mark.parametrize("setting, keys, expected", [
    ("", "", None),
    ("", "claude", "claude"),
    ("", "openai", "openai"),
    ("", "claude openai", "claude"),
    ("openai", "claude openai", "openai"),
    ("openai", "claude", "claude"),  # only one key, so use it
])
def test_choosing_a_provider(monkeypatch, setting, keys, expected):
    monkeypatch.setattr(config, "ANSWER_PROVIDER", setting)
    monkeypatch.setattr(config, "API_KEYS", {p: "key" if p in keys else "" for p in PROVIDERS})
    assert choose_provider() == expected


def test_misspelled_provider_is_an_error(monkeypatch):
    monkeypatch.setattr(config, "ANSWER_PROVIDER", "cluade")
    with pytest.raises(AnswerError, match="cluade"):
        choose_provider()
