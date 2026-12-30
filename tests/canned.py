"""Real provider clients with the network swapped for a canned response.

The replies are written by hand. They show that the code treats good and bad replies correctly,
not that the models answer well.
"""
import json

import anthropic
import httpx2
import openai

PROVIDERS = ["claude", "openai"]


def reply(text="", *citations, answerable=True):
    return {"answerable": answerable, "answer": text,
            "citations": [{"source": s, "quote": q} for s, q in citations]}


def claude_body(text, stop_reason):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


def openai_body(part, status, reason=None):
    return {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-luna",
        "status": status, "incomplete_details": {"reason": reason} if reason else None,
        "tools": [], "tool_choice": "auto", "parallel_tool_calls": False,
        "output": [
            {"id": "rs_1", "type": "reasoning", "summary": []},
            {"id": "msg_1", "type": "message", "role": "assistant", "status": status, "content": [part]},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }


def output_text(text):
    return {"type": "output_text", "text": text, "annotations": []}


CUT_OFF_TEXT = '{"answerable": true, "answer": "The reven'
# What each provider sends when something goes wrong: (HTTP status, body).
FAILURES = {
    "claude": {
        "cut off": (200, claude_body(CUT_OFF_TEXT, "max_tokens")),
        "refusal": (200, claude_body("", "refusal")),
        "bad key": (401, {"type": "error", "error": {
            "type": "authentication_error", "message": "invalid x-api-key"}}),
        "no credit": (402, {"type": "error", "error": {
            "type": "billing_error", "message": "billing problem"}}),
        "rate limit": (429, {"type": "error", "error": {
            "type": "rate_limit_error", "message": "slow down"}}),
        "wrong format": (200, claude_body('{"something": "else"}', "end_turn")),
    },
    "openai": {
        "cut off": (200, openai_body(output_text(CUT_OFF_TEXT), "incomplete", "max_output_tokens")),
        "refusal": (200, openai_body({"type": "refusal", "refusal": "I can't help."}, "completed")),
        "bad key": (401, {"error": {
            "type": "invalid_request_error", "code": "invalid_api_key", "message": "Incorrect API key"}}),
        "no credit": (429, {"error": {
            "type": "insufficient_quota", "code": "credit_balance_exhausted", "message": "No credit"}}),
        "rate limit": (429, {"error": {
            "type": "requests", "code": "rate_limit_exceeded", "message": "slow down"}}),
        "wrong format": (200, openai_body(output_text('{"something": "else"}'), "completed")),
    },
}


def client(provider, status, body, sent=None):
    def respond(request):
        if sent is not None:
            sent.append((request, json.loads(request.content)))
        return httpx2.Response(status, json=body)

    library = {"claude": anthropic.Anthropic, "openai": openai.OpenAI}[provider]
    return library(api_key="fake", max_retries=0,
                   http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))


def good_client(provider, content, sent=None):
    text = json.dumps(content)
    body = (claude_body(text, "end_turn") if provider == "claude"
            else openai_body(output_text(text), "completed"))
    return client(provider, 200, body, sent)


def failing_client(provider, failure):
    return client(provider, *FAILURES[provider][failure])
