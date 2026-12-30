"""Question in, checked answer with citations out."""
import re

from src.providers import ask, choose_provider
from src.vectorstore import search_for_answer

NOT_FOUND = "Not found in the filings."
MIN_QUOTE = 10  # characters, so a stray "22%" can't count as proof


def clean(text):
    """Ignore differences in spacing, case, curly quotes and table marks."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("|", " ")
    return " ".join(text.split()).lower()


def check_reply(reply, chunks):
    """Keep an answer only if every source it cites has a quote that is really in that source."""
    def not_found(reason):
        return {"found": False, "answer": NOT_FOUND, "citations": [], "reason": reason}

    if not reply.answerable:
        return not_found("the model said these passages don't answer the question")

    quotes = {}
    for citation in reply.citations:
        quote = clean(citation.quote)
        if (1 <= citation.source <= len(chunks) and len(quote) >= MIN_QUOTE
                and quote in clean(chunks[citation.source - 1]["text"])):
            quotes.setdefault(citation.source, []).append(citation.quote.strip())

    # Models sometimes write [1, 2] instead of [1][2].
    answer = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                    lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m[1])), reply.answer)
    used = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer)))
    if not used:
        return not_found("the model's answer cited no source")
    unproven = [n for n in used if n not in quotes]
    if unproven:
        return not_found("the model's answer was rejected because a quote it gave isn't in the source")

    # Renumber so the reader sees [1], [2] in order.
    new_number = {old: new for new, old in enumerate(used, start=1)}
    answer = re.sub(r"\[(\d+)\]", lambda m: f"[{new_number[int(m[1])]}]", answer)
    citations = [
        {"number": new_number[n], "quotes": quotes[n], "chunk": chunks[n - 1]} for n in used
    ]
    return {"found": True, "answer": answer, "citations": citations, "reason": ""}


def answer(question, provider=None, client=None):
    """found is True, False, or None when there's no API key and so no answer was tried."""
    provider = provider or choose_provider()
    chunks = search_for_answer(question)
    if provider is None:
        return {"found": None, "answer": "", "citations": [], "chunks": chunks,
                "reason": "no API key in .env"}
    reply, usage = ask(provider, question, chunks, client)
    return {**check_reply(reply, chunks), "chunks": chunks, "usage": usage}
