"""Claude and OpenAI behind one function: ask(). Nothing else in the project imports their SDKs.

Both get the same prompt and the same JSON schema. Each call checks why the model stopped before
parsing, because a cut-off reply is broken JSON and should be reported as cut off.
"""
import anthropic
import openai
from pydantic import ValidationError

from src import config, prompts

LABELS = {"claude": "Claude", "openai": "OpenAI"}
KEY_NAMES = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
SCHEMA = prompts.Reply.model_json_schema()
TIMEOUT = 60  # seconds. Both SDKs default to 10 minutes, too long for a web page.

# OpenAI sends 429 for both "slow down" and "out of money". Only these codes mean money.
OPENAI_BILLING_CODES = {
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
}


class AnswerError(Exception):
    """No usable reply. This is a failure, not a "not found"."""


def choose_provider():
    """The provider to use, or None when no key is set."""
    wanted = config.ANSWER_PROVIDER
    if wanted and wanted not in LABELS:
        raise AnswerError(f'ANSWER_PROVIDER in .env must be "claude" or "openai", not "{wanted}".')
    available = [name for name in LABELS if config.API_KEYS[name]]
    if wanted in available:
        return wanted
    return available[0] if available else None


def make_client(provider, **options):
    library = {"claude": anthropic.Anthropic, "openai": openai.OpenAI}[provider]
    return library(api_key=config.API_KEYS[provider], timeout=TIMEOUT, **options)


def _call_claude(client, text):
    response = client.messages.create(
        model=config.ANSWER_MODELS["claude"],
        max_tokens=config.MAX_OUTPUT_TOKENS,
        system=prompts.INSTRUCTIONS,
        messages=[{"role": "user", "content": text}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    if response.stop_reason == "refusal":
        raise AnswerError("Claude declined to answer this question.")
    if response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        raise AnswerError("Claude's reply was cut off before it finished.")
    if response.stop_reason != "end_turn":
        raise AnswerError(f"Claude gave no usable reply ({response.stop_reason}).")
    return "".join(b.text for b in response.content if b.type == "text"), response.usage


def _call_openai(client, text):
    response = client.responses.create(
        model=config.ANSWER_MODELS["openai"],
        max_output_tokens=config.MAX_OUTPUT_TOKENS,
        instructions=prompts.INSTRUCTIONS,
        input=text,
        reasoning={"effort": "low"},
        text={"format": {"type": "json_schema", "name": "reply", "schema": SCHEMA, "strict": True}},
    )
    parts = [p for item in response.output if item.type == "message" for p in item.content]
    if any(part.type == "refusal" for part in parts):
        raise AnswerError("OpenAI declined to answer this question.")
    if response.status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if reason == "content_filter":
            raise AnswerError("OpenAI declined to answer this question.")
        raise AnswerError("OpenAI's reply was cut off before it finished.")
    if response.status != "completed":
        raise AnswerError(f"OpenAI gave no usable reply ({response.status}).")
    return response.output_text, response.usage


def _explain(provider, error):
    """Turn an SDK error into one sentence that says what to fix."""
    label = LABELS[provider]
    status = getattr(error, "status_code", None)
    if status == 401:
        return f"{label} rejected the key. Check {KEY_NAMES[provider]} in .env."
    if status == 402 or getattr(error, "code", None) in OPENAI_BILLING_CODES:
        return f"The {label} account is out of credit or over its spending limit."
    if status == 429:
        return f"{label} is limiting requests right now, or a spending cap was reached. Try again in a minute."
    if isinstance(error, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return f"Couldn't reach {label}. Check the internet connection."
    return f"{label} returned an error{f' ({status})' if status else ''}: {error}"


def ask(provider, question, chunks, client=None):
    """Return (Reply, token usage), or raise AnswerError with a message fit to show the user."""
    client = client or make_client(provider)
    call = {"claude": _call_claude, "openai": _call_openai}[provider]
    try:
        text, usage = call(client, prompts.build_input(question, chunks))
        return prompts.Reply.model_validate_json(text), usage
    except (anthropic.AnthropicError, openai.OpenAIError) as error:
        raise AnswerError(_explain(provider, error)) from error
    except ValidationError as error:
        raise AnswerError(f"{LABELS[provider]}'s reply wasn't in the expected format.") from error
