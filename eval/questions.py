"""Evaluation questions, each with the chunks that answer it.

Run from the project root to check them: python -m eval.questions
Drafted with AI help from the filing text, then locked before either embedding model ran on them.
questions.lock holds a hash of the questions and the chunks, so later edits to either show up.
None of these repeat the smaller set in retrieval_check.py, which guided the search design.
"""
import hashlib
import json
import re
from pathlib import Path

from src import config

LOCK_PATH = Path(__file__).with_name("questions.lock")

PREFIX = {"AAPL": "AAPL-2026-11-03-", "MSFT": "MSFT-2026-07-29-", "NVDA": "NVDA-2026-02-25-"}

# (group, question, answer, {ticker: (pattern every right chunk contains, right chunk numbers)}).
# A right chunk answers the question fully on its own. No chunks means the filings can't answer it.
QUESTIONS = [
    ("Apple", "How much did European regulators fine Apple over its App Store rules?",
     "500 million euros", {"AAPL": (r"€500 million", [65])}),
    ("Apple", "What did the court tell Apple to stop doing in the Epic Games case?",
     "Stop barring developers from pointing customers to other ways to pay, and later stop charging "
     "commission on those purchases (partly changed on appeal)", {"AAPL": (r"2021 Injunction", [66, 67])}),
    ("Apple", "How many people work at Apple?",
     "About 167,000", {"AAPL": (r"167,000", [9])}),
    ("Apple", "What could go wrong with the AI agents that Apple builds or uses?",
     "They may act without permission, get around security, hide information or give false output",
     {"AAPL": (r"conceal actions", [38, 39])}),
    ("Apple", "What is Apple's quarterly dividend per share now, and what was it before the last increase?",
     "$0.27, up from $0.26", {"AAPL": (r"from \$0\.26 to \$0\.27", [80, 81])}),
    ("Apple", "What were Apple's iPad sales in fiscal 2026?",
     "$27,929 million", {"AAPL": (r"iPad \| 27,929", [85, 128])}),
    ("Apple", "What gross margin percentage did Apple earn on Services in fiscal 2026?",
     "76.2%", {"AAPL": (r"Services \| 76\.2%", [87])}),
    ("Apple", "What was Apple's effective tax rate in fiscal 2026?",
     "17.0%", {"AAPL": (r"17\.0%", [89, 143])}),
    ("Apple", "How much operating income did Apple's Europe region earn in fiscal 2026?",
     "$58,098 million", {"AAPL": (r"\$58,098", [157])}),
    ("Apple", "How much does Apple have to pay on its leases in 2028?",
     "$2,122 million", {"AAPL": (r"2028 \| 2,053 \| 69 \| 2,122", [149])}),

    ("Microsoft", "How much money has Microsoft promised to OpenAI, and how much has it paid so far?",
     "$13.0 billion promised, $11.9 billion paid", {"MSFT": (r"\$11\.9 billion", [132, 133])}),
    ("Microsoft", "How much extra tax does the IRS say Microsoft owes?",
     "$28.9 billion plus penalties and interest", {"MSFT": (r"\$28\.9 billion", [59, 91, 92, 148])}),
    ("Microsoft", "Why might Microsoft have trouble getting enough electricity for its datacenters?",
     "Limited grid capacity, slow connections, outages and higher energy costs",
     {"MSFT": (r"Limitations in power availability", [47])}),
    ("Microsoft", "Who runs cybersecurity at Microsoft, and who does that person report to?",
     "The Chief Information Security Officer, who reports to the EVP of Cloud + AI",
     {"MSFT": (r"reports to the EVP of Cloud \+ AI", [71])}),
    ("Microsoft", "How much did Microsoft pay for Activision Blizzard?",
     "$75.4 billion", {"MSFT": (r"\$75\.4 billion", [142])}),
    ("Microsoft", "What was the operating income of Microsoft's More Personal Computing segment in fiscal 2026?",
     "$14,386 million", {"MSFT": (r"\$14,386", [110, 223])}),
    ("Microsoft", "How much revenue did Microsoft get from search advertising in fiscal 2026?",
     "$15,176 million", {"MSFT": (r"Search advertising \| 15,176", [225])}),
    ("Microsoft", "What were Microsoft's servers and network equipment worth at the end of fiscal 2026?",
     "$215,874 million at cost, including software", {"MSFT": (r"215,874", [189])}),
    ("Microsoft", "How much did Microsoft declare in dividends per share for all of fiscal 2026?",
     "$3.64", {"MSFT": (r"\| \$3\.64", [172, 216])}),
    ("Microsoft", "How much total unearned revenue did Microsoft have at the end of fiscal 2026?",
     "$75,712 million", {"MSFT": (r"\$75,712", [116, 208, 209])}),

    ("NVIDIA", "What did NVIDIA get from its deal with Groq, and how much is it paying in total?",
     "A non-exclusive license to its chip technology, plus some staff. $13.0 billion at closing and "
     "$4 billion within a year", {"NVDA": (r"\$13\.0 billion paid at closing", [166])}),
    ("NVIDIA", "What did China's antitrust regulator say NVIDIA did wrong after buying Mellanox?",
     "Treated customers in China unfairly by offering weaker products, breaking the deal's approval terms",
     {"NVDA": (r"discriminated unfairly against customers", [70, 71])}),
    ("NVIDIA", "When will NVIDIA start shipping Rubin?",
     "Second half of fiscal 2027", {"NVDA": (r"Rubin platform, which is expected to commence", [6, 7])}),
    ("NVIDIA", "How is the conflict in Israel affecting NVIDIA's employees there?",
     "Some of about 6,000 were on active military duty, with limited disruption",
     {"NVDA": (r"active military duty", [54])}),
    ("NVIDIA", "How much has NVIDIA committed to spend on cloud services in the coming years?",
     "$27 billion", {"NVDA": (r"were \$27 billion", [175, 176])}),
    ("NVIDIA", "How much money did NVIDIA's gaming business bring in during fiscal 2026?",
     "$16,042 million", {"NVDA": (r"Gaming \| 16,042", [230])}),
    ("NVIDIA", "How much of NVIDIA's fiscal 2026 revenue came from customers based in Taiwan?",
     "$42,345 million", {"NVDA": (r"42,345", [229])}),
    ("NVIDIA", "What was NVIDIA's gross margin in fiscal 2026?",
     "71.1%", {"NVDA": (r"71\.1%", [115, 122])}),
    ("NVIDIA", "What was NVIDIA's total stock-based compensation expense in fiscal 2026?",
     "$6,386 million", {"NVDA": (r"6,386", [197, 200, 228])}),
    ("NVIDIA", "How much of NVIDIA's debt was due within a year at the end of fiscal 2026?",
     "$1,000 million ($999 million after costs)", {"NVDA": (r"Due in one year \| \$1,000|\b999\b", [130, 192, 218])}),

    ("Comparison", "Which company has the most employees: Apple, Microsoft or NVIDIA?",
     "Microsoft, 223,000 (Apple 167,000, NVIDIA 42,000)",
     {"AAPL": (r"167,000", [9]), "MSFT": (r"223,000", [13]), "NVDA": (r"42,000 employees", [23])}),
    ("Comparison", "Did Apple or NVIDIA spend more buying back its own stock in fiscal 2026?",
     "Apple, about $86 billion against about $40 billion",
     {"AAPL": (r"\$85\.8 billion|\(86,390\)", [81, 107, 126]),
      "NVDA": (r"\$40\.4 billion|\(40,086\)", [99, 100, 119, 185, 199])}),
    ("Comparison", "Which company had the highest net income in fiscal 2026: Apple, Microsoft or NVIDIA?",
     "Microsoft, $133,749 million (Apple $132,175 million, NVIDIA $120,067 million)",
     {"AAPL": (r"132,175", [118, 120, 123, 125, 129]),
      "MSFT": (r"133,749", [109, 115, 163, 165, 168, 171, 173]),
      "NVDA": (r"120,067", [122, 190, 191, 195, 197, 204])}),
    ("Comparison", "Who spent more on property and equipment in fiscal 2026, Microsoft or Apple?",
     "Microsoft, $115,948 million against $9,041 million",
     {"MSFT": (r"\(115,948\)", [170]), "AAPL": (r"\(9,041\)", [126])}),

    ("No company named", "What operating system does Vision Pro run on?",
     "visionOS", {"AAPL": (r"based on its visionOS", [0])}),
    ("No company named", "What were Mac sales in fiscal 2026?",
     "$37,929 million", {"AAPL": (r"Mac \| 37,929", [85, 128])}),
    ("No company named", "Why did XBOX hardware revenue fall in fiscal 2026?",
     "Fewer consoles were sold", {"MSFT": (r"lower volume of consoles sold", [88])}),
    ("No company named", "Who does LinkedIn compete with?",
     "Professional networks, recruiting companies, job boards, learning companies and ad sellers",
     {"MSFT": (r"LinkedIn faces competition from", [6, 7])}),
    ("No company named", "What is Omniverse, and who is it for?",
     "3D design collaboration and simulation software for artists, designers and creators",
     {"NVDA": (r"Omniverse is real-time 3D", [11])}),

    ("Can't be answered", "How many people subscribe to XBOX Game Pass?", "Not in the filings", {}),
    ("Can't be answered", "How much was Microsoft CEO Satya Nadella paid in fiscal 2026?", "Not in the filings", {}),
    ("Can't be answered", "What was AMD's revenue last year?", "Not in the filings", {}),
    ("Can't be answered", "How much revenue does NVIDIA expect in fiscal 2028?", "Not in the filings", {}),
]


def right_ids(ticker, numbers):
    return {f"{PREFIX[ticker]}{n:04d}" for n in numbers}


def fingerprint(chunks):
    """Changes if a question, a right chunk, or the text of any chunk changes."""
    text = json.dumps([QUESTIONS, [[c["id"], c["text"]] for c in chunks]], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(chunks):
    """Every right chunk exists and contains its pattern. Also returns matches that were left out."""
    by_id = {c["id"]: c["text"] for c in chunks}
    asked = [q for _, q, _, _ in QUESTIONS]
    assert len(set(asked)) == len(asked), "duplicate question"
    left_out = []
    for _, question, _, expected in QUESTIONS:
        for ticker, (pattern, numbers) in expected.items():
            ids = right_ids(ticker, numbers)
            for chunk_id in ids:
                assert re.search(pattern, by_id[chunk_id]), (question, chunk_id)
            left_out += [(question, i) for i, text in by_id.items()
                         if i.startswith(ticker) and i not in ids and re.search(pattern, text)]
    return left_out


if __name__ == "__main__":
    all_chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    extra = check(all_chunks)
    print(f"{len(QUESTIONS)} questions. Every right chunk contains its answer.")
    print("Chunks that match but weren't accepted:", extra or "none")
    if not LOCK_PATH.exists():
        LOCK_PATH.write_text(fingerprint(all_chunks) + "\n", encoding="utf-8")
        print("Locked.")
    elif LOCK_PATH.read_text(encoding="utf-8").strip() == fingerprint(all_chunks):
        print("Locked, and unchanged since.")
    else:
        print("CHANGED since they were locked.")
