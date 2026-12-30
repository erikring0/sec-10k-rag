"""The prompt and reply format, shared by every provider."""
from pydantic import BaseModel, ConfigDict

INSTRUCTIONS = """You answer questions about SEC 10-K filings using only the numbered sources given.

Rules:
- Use only the sources. Never use outside knowledge and never guess.
- If the sources don't directly answer the question, set answerable to false, and leave answer and citations empty. A related number is not an answer: revenue from a product is not units sold.
- For a comparison, answer only if the sources cover every company asked about. Give each company's figure and the period it covers, since fiscal years end on different dates.
- Several tables can have similar labels. Pick the row and column that match the question exactly. A business segment that combines several things is not the same as one line of business inside it.
- Give numbers with their units and period. Tables state their units, such as "in millions".
- Keep the answer to a few plain sentences.
- After each claim, put its source number in square brackets, like [2].
- For every source number you use, add a citation with a short quote copied exactly from that source. For a table, copy the whole row, including the | marks.
"""


# Both providers require "additionalProperties": false, which extra="forbid" produces.
class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: int
    quote: str


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answerable: bool
    answer: str
    citations: list[Citation]


def build_input(question, chunks):
    sources = []
    for number, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        sources.append(
            f"[{number}] {meta['company']} 10-K, fiscal year ended {meta['period_end']}, "
            f"{meta['section']}\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(sources) + f"\n\n---\n\nQuestion: {question}"
