"""Run the 16 development questions through the whole system, using the provider set in .env.

Run from the project root: python -m eval.answer_check
Without an API key it only checks that the model would be shown the right chunk.
"""
import re

from src import config
from src.embedder import count_tokens
from src.pipeline import answer
from src.prompts import INSTRUCTIONS, build_input
from src.providers import LABELS, AnswerError, choose_provider
from src.vectorstore import search_for_answer
from eval.retrieval_check import QUESTIONS

# List prices in dollars per million tokens (input, output), checked December 2026.
# Claude Haiku 5.5 costs more above 100,000 input tokens. The largest prompt here is far below that.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "gpt-6-luna": (0.10, 0.50)}

# (what a right answer says, patterns it must contain), looked up in the filings.
# In the same order as QUESTIONS. None means "not found" is the right answer.
EXPECTED = [
    ("Less direct control over production and distribution; supply is concentrated in a few places",
     [r"control"]),
    ("From late November 2023, a password spray attack on a legacy test account gave access to "
     "email accounts, then some source code and internal systems", [r"password spray", r"source code"]),
    ("$4.5 billion", [r"4\.5 billion"]),
    ("Product mix and tariff refunds, partly offset by higher costs", [r"mix", r"tariff"]),
    ("41%, driven by demand across the platform", [r"41\s?%", r"demand"]),
    ("22% and 14%", [r"22\s?%", r"14\s?%"]),
    ("$82,378 million", [r"82,378|82\.4 billion|82\.38 billion"]),
    ("$9,300 million", [r"9,300|9\.3 billion"]),
    ("$35,562 million", [r"35,562|35\.6 billion|35\.56 billion"]),
    ("1.35% to 2.68%", [r"1\.35\s?%", r"2\.68\s?%"]),
    ("$206,803 million", [r"206,803|206\.8 billion"]),
    ("$8,774 million", [r"8,774|8\.8 billion|8\.77 billion"]),
    ("$31,376 million", [r"31,376|31\.4 billion|31\.38 billion"]),
    ("$1,448.75", [r"1,448\.75"]),
    ("Apple: $45,765 million, against $35,562 million and $18,497 million",
     [r"45,765|45\.8 billion|45\.77 billion", r"35,562|35\.6 billion|35\.56 billion",
      r"18,497|18\.5 billion"]),
    None,
]


def has_right_chunk(chunks, expected):
    """True if, for every company, one of the chunks holds the known text."""
    return all(any(c["metadata"]["ticker"] == t and text in c["text"] for c in chunks)
               for t, text in expected.items())


def check_search():
    hits = total = 0
    for number, (_, question, expected) in enumerate(QUESTIONS, start=1):
        chunks = search_for_answer(question)
        for ticker, text in expected.items():
            hit = has_right_chunk(chunks, {ticker: text})
            hits += hit
            total += 1
            print(f"{number:>2}. {ticker} {'shown ' if hit else 'MISSED'}  {question}")
    print(f"\nRight chunk is among those the model would see: {hits} of {total}")


def check_answers(provider):
    model = config.ANSWER_MODELS[provider]
    price_in, price_out = PRICES[model]
    tokens = sum(count_tokens(INSTRUCTIONS + build_input(q, search_for_answer(q)))
                 for _, q, _ in QUESTIONS)
    worst = (tokens * price_in + len(QUESTIONS) * config.MAX_OUTPUT_TOKENS * price_out) / 1e6
    print(f"{LABELS[provider]}, {model}. About {tokens:,} tokens in. "
          f"Highest expected cost: ${worst:.3f}\n")

    passed, cost = 0, 0.0
    for number, ((_, question, expected), right) in enumerate(zip(QUESTIONS, EXPECTED), start=1):
        try:
            result = answer(question, provider)
        except AnswerError as error:
            print(f"{number}. {question}\n   ERROR: {error}\n")
            continue
        cost += (result["usage"].input_tokens * price_in
                 + result["usage"].output_tokens * price_out) / 1e6
        if right is None:
            ok = result["found"] is False
        else:
            cited = [c["chunk"] for c in result["citations"]]
            ok = (all(re.search(p, result["answer"], re.IGNORECASE) for p in right[1])
                  and has_right_chunk(cited, expected))
        passed += ok
        print(f"{number}. {question}\n   {result['answer']}")
        for c in result["citations"]:
            meta = c["chunk"]["metadata"]
            print(f"   [{c['number']}] {meta['ticker']}, filed {meta['filing_date']}, "
                  f"{meta['section']}: {' / '.join(c['quotes'])}")
        if result["reason"]:
            print(f"   Reason: {result['reason']}")
        print(f"   Should say: {right[0] if right else 'Not found in the filings'}")
        print(f"   {'PASS' if ok else 'CHECK BY HAND'}\n")
    print(f"Passed: {passed} of {len(QUESTIONS)}. Cost: ${cost:.4f}")
    print("PASS means the key facts and the right source are there. Read the answers too.")


if __name__ == "__main__":
    chosen = choose_provider()
    if chosen:
        check_answers(chosen)
    else:
        print("No API key, so no answers were generated. Checking search only.\n")
        check_search()
