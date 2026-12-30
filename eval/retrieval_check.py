"""Quick check during development: does a plain top 5 search find the right chunk?

These questions guided design choices, so they aren't independent evidence. eval/questions.py is.

Run from the project root, after build_index.py: python -m eval.retrieval_check
"""
import json

from src import config
from src.vectorstore import search

# (topic, question, {ticker: text the right chunk must contain}). The text was looked up in
# the filings before any search was run. An empty dict means the filings can't answer it.
QUESTIONS = [
    ("Risk factors", "What risks does Apple face from relying on outsourcing partners and single-source suppliers?",
     {"AAPL": "relies on single-source partners"}),
    ("Risk factors", "What happened in the nation-state attack on Microsoft's email accounts?",
     {"MSFT": "password spray attack"}),
    ("Risk factors", "How large was the charge NVIDIA took when the U.S. required a license to export H20 chips to China?",
     {"NVDA": "$4.5 billion charge"}),
    ("MD&A", "Why did Apple's Products gross margin percentage increase in 2026?",
     {"AAPL": "primarily due to product mix and tariff refunds"}),
    ("MD&A, no company named", "How fast did Azure and other cloud services revenue grow in fiscal 2026, and what drove it?",
     {"MSFT": "Azure and other cloud services revenue grew 41% driven by"}),
    ("MD&A", "What share of NVIDIA's revenue came from its largest direct customers in fiscal 2026?",
     {"NVDA": "one direct customer represented 22% of total revenue"}),
    ("Exact number, table", "What were Apple's net sales in Greater China in fiscal 2026?",
     {"AAPL": "82,378"}),
    ("Exact number, table", "How much of Apple's term debt principal is due in 2028?",
     {"AAPL": "2028 | 9,300"}),
    ("Exact number, table", "How much did Microsoft spend on research and development in fiscal 2026?",
     {"MSFT": "35,562"}),
    ("Exact number, table", "What is the stated interest rate range on the debt Microsoft issued in 2020?",
     {"MSFT": "2020 issuance of $10.1 billion"}),
    ("NVIDIA financials, Item 15", "What were NVIDIA's total assets as of January 25, 2026?",
     {"NVDA": "Total assets | $206,803"}),
    ("NVIDIA financials, Item 15", "How much finished goods inventory did NVIDIA have at the end of fiscal 2026?",
     {"NVDA": "Finished goods | 8,774"}),
    ("NVIDIA financials, Item 15", "How much revenue did NVIDIA's networking business bring in during fiscal 2026?",
     {"NVDA": "Networking | 31,376"}),
    ("Mostly numbers", "What would $100 invested in NVIDIA stock in January 2021 be worth in January 2026?",
     {"NVDA": "$1,448.75"}),
    ("Comparison", "Which company spent the most on research and development in its latest fiscal year: Apple, Microsoft, or NVIDIA?",
     {"AAPL": "45,765", "MSFT": "35,562", "NVDA": "18,497"}),
    ("Not in the filings", "How many iPhones did Apple sell in fiscal 2026?", {}),
]


def show(results, expected):
    for r in results:
        meta = r["metadata"]
        right = expected.get(meta["ticker"])
        mark = "*" if right and right in r["text"] else " "
        preview = " ".join(r["text"].split())[:90]
        print(f"  {mark} {r['rank']}  {meta['ticker']}  {r['score']:.3f}  {meta['section']} ({meta['type']})  {preview}")


def find_rank(question, ticker, right, chunks):
    """Rank of the first right chunk, searching all the way down."""
    for r in search(question, k=len(chunks)):
        if r["metadata"]["ticker"] == ticker and right in r["text"]:
            return r["rank"], r["score"]


def main():
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    found = total = 0
    for number, (topic, question, expected) in enumerate(QUESTIONS, start=1):
        print(f"\n{number}. [{topic}] {question}")
        show(search(question), expected)
        for ticker, right in expected.items():
            answers = sum(c["metadata"]["ticker"] == ticker and right in c["text"] for c in chunks)
            rank, score = find_rank(question, ticker, right, chunks)
            hit = rank <= config.TOP_K
            found += hit
            total += 1
            print(f"    {ticker}: {'FOUND' if hit else 'MISSED'}, rank {rank}, score {score:.3f}"
                  f" ({answers} chunk{'s' if answers != 1 else ''} hold the answer)")
        if not expected:
            print("    Nothing to find. The filings don't answer this.")
    print(f"\nRight chunk in the top {config.TOP_K}: {found} of {total}")


if __name__ == "__main__":
    main()
