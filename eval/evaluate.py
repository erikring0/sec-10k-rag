"""Compare two embedding models on the locked questions. Search only, no API key needed.

Run from the project root: python -m eval.evaluate
Takes about 9 minutes on two CPU cores and downloads the second model (438 MB) the first time.

The published results are in eval/results.txt. This writes to data/eval_results.txt instead, so
they can't be overwritten. "Vision Pro" was added to the product names after they were published,
because of a miss they showed, so a new run scores that question higher.
"""
import json
import random
import statistics
import time

from huggingface_hub import snapshot_download

from src import config, embedder, vectorstore
from eval import questions

SMALL, BASE = "bge-small-en-v1.5", "bge-base-en-v1.5"
INDEXES = {
    SMALL: config.BASE_DIR / "data" / "chroma",
    BASE: config.BASE_DIR / "data" / "chroma_bge-base-en-v1.5",
}
REPORT_PATH = config.BASE_DIR / "data" / "eval_results.txt"
SEARCHES = ["app", "plain"]  # the app's 5 tables plus 5 text decides, plain top 5 is shown too
SPEED_RUNS = 5


def use_model(name):
    """Point the app's own search code at one model and its index, for this run only."""
    config.EMBEDDING_MODEL = f"BAAI/{name}"
    config.MODEL_DIR = config.BASE_DIR / "models" / name
    if not config.MODEL_DIR.exists():
        # A local copy, because the report includes the size of the weights file.
        snapshot_download(config.EMBEDDING_MODEL, local_dir=config.MODEL_DIR,
                          allow_patterns=["*.json", "*.txt", "model.safetensors"])
    config.CHROMA_DIR = INDEXES[name]
    embedder.load_model.cache_clear()


def first_rank(results, ticker, ids):
    """Rank of the first right chunk, or None."""
    return min((r["rank"] for r in results if r["id"] in ids and r["metadata"]["ticker"] == ticker),
               default=None)


def find_ranks(question, ticker, ids, k_all):
    """Rank of the first right chunk in each search, looking all the way down for misses."""
    by_type = [first_rank(vectorstore.search(question, k_all, kind), ticker, ids)
               for kind in ("table", "text")]
    return {
        # The app shows tables and text as two lists, so the rank is within the chunk's own list.
        "app": min(r for r in by_type if r),
        "plain": first_rank(vectorstore.search(question, k_all), ticker, ids),
    }


def hit(rank):
    return float(rank <= config.TOP_K)


def reciprocal(rank):
    return 1 / rank if rank <= config.TOP_K else 0.0


def run_model(name, chunks):
    use_model(name)
    limit = embedder.load_model().max_seq_length
    longest = max(embedder.count_tokens(embedder.text_to_embed(c)) for c in chunks)
    assert longest <= limit, f"{name} would cut off chunks: {longest} > {limit}"

    start = time.perf_counter()
    embedder.embed_chunks(chunks)
    embed_seconds = time.perf_counter() - start
    if vectorstore.get_collection().count() != len(chunks):
        vectorstore.index_chunks(chunks)
    assert vectorstore.get_collection().count() == len(chunks)

    answers, top_scores = [], {}
    types = {c["id"]: c["metadata"]["type"] for c in chunks}
    for number, (group, question, _, expected) in enumerate(questions.QUESTIONS, start=1):
        if not expected:
            top_scores[question] = max(r["score"] for r in vectorstore.search(question))
        for ticker, (_, numbers) in expected.items():
            ids = questions.right_ids(ticker, numbers)
            kinds = {types[i] for i in ids}
            answers.append({
                "number": number, "group": group, "question": question, "ticker": ticker,
                "kind": kinds.pop() if len(kinds) == 1 else "either",
                "ranks": find_ranks(question, ticker, ids, len(chunks)),
            })

    times = []
    for _ in range(SPEED_RUNS):
        for _, question, _, _ in questions.QUESTIONS:
            start = time.perf_counter()
            vectorstore.search_for_answer(question)
            times.append(time.perf_counter() - start)
    size = (config.MODEL_DIR / "model.safetensors").stat().st_size
    return {
        "answers": answers, "top_scores": top_scores, "longest": longest, "limit": limit,
        "size_mb": size / 1e6, "dimensions": embedder.load_model().get_embedding_dimension(),
        "embed_seconds": embed_seconds, "search_ms": statistics.median(times) * 1000,
    }


def per_question(answers, search, score):
    """A comparison question scores the average across its companies."""
    scores = {}
    for a in answers:
        scores.setdefault(a["number"], []).append(score(a["ranks"][search]))
    return {number: statistics.mean(s) for number, s in scores.items()}


def difference_range(small, base):
    """95% range for base minus small, by redrawing the same number of questions many times."""
    gaps = [base[n] - small[n] for n in small]
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(gaps, k=len(gaps))) for _ in range(10_000))
    return statistics.mean(gaps), means[249], means[9749]


def report(results):
    lines = []
    add = lines.append
    small, base = results[SMALL]["answers"], results[BASE]["answers"]

    add(f"{len(questions.QUESTIONS)} questions, {len({a['number'] for a in small})} scored. "
        f"Hit = a right chunk in the top {config.TOP_K} of its list.\n")
    add(f"{'':34}{SMALL:>19}{BASE:>19}")
    for label, key, form in [
        ("Size on disk, MB", "size_mb", "{:.0f}"), ("Numbers per chunk", "dimensions", "{}"),
        ("Longest chunk, tokens", "longest", "{}"), ("Model limit, tokens", "limit", "{}"),
        ("Embed all chunks, seconds", "embed_seconds", "{:.0f}"),
        ("One app search, milliseconds", "search_ms", "{:.0f}"),
    ]:
        add(f"{label:34}{form.format(results[SMALL][key]):>19}{form.format(results[BASE][key]):>19}")

    for search in SEARCHES:
        title = "APP SEARCH, 5 tables plus 5 text (decides)" if search == "app" else "PLAIN TOP 5"
        add(f"\n{title}")
        add(f"{'':28}{'':>5}{'hit rate':>16}{'MRR':>18}")
        add(f"{'':28}{'n':>5}{'small':>8}{'base':>8}{'small':>10}{'base':>8}")
        overall = [[statistics.mean(per_question(m, search, s).values()) for m in (small, base)]
                   for s in (hit, reciprocal)]
        add(f"{'Overall, per question':28}{len({a['number'] for a in small}):>5}"
            f"{overall[0][0]:>8.3f}{overall[0][1]:>8.3f}{overall[1][0]:>10.3f}{overall[1][1]:>8.3f}")
        slices = [(t, "ticker", t) for t in config.TICKERS]
        slices += [("Answer in text", "kind", "text"), ("Answer in table", "kind", "table"),
                   ("Answer in either", "kind", "either")]
        slices += [(g, "group", g) for g in ("Comparison", "No company named")]
        for label, field, value in slices:
            rows = [[a["ranks"][search] for a in m if a[field] == value] for m in (small, base)]
            cells = [statistics.mean(map(s, r)) for s in (hit, reciprocal) for r in rows]
            add(f"{label:28}{len(rows[0]):>5}{cells[0]:>8.3f}{cells[1]:>8.3f}{cells[2]:>10.3f}{cells[3]:>8.3f}")
        for label, score in (("hit rate", hit), ("MRR", reciprocal)):
            gap, low, high = difference_range(per_question(small, search, score), per_question(base, search, score))
            verdict = "could be luck" if low <= 0 <= high else "unlikely to be luck"
            add(f"Base minus small, {label}: {gap:+.3f}, 95% range {low:+.3f} to {high:+.3f} ({verdict})")
        for name, model in ((SMALL, small), (BASE, base)):
            found = [all(hit(a["ranks"][search]) for a in model if a["number"] == n)
                     for n in {a["number"] for a in model if a["group"] == "Comparison"}]
            add(f"Comparisons with every company found, {name}: {sum(found)} of {len(found)}")

    add("\nRows below Overall count each company in a comparison separately.")
    for search in SEARCHES:
        add(f"\nDIFFERENT RANKS OR A MISS, {search} search (rank of the first right chunk)")
        for s, b in zip(small, base):
            rs, rb = s["ranks"][search], b["ranks"][search]
            if rs != rb or rs > config.TOP_K:
                note = {(1, 0): "ONLY SMALL FOUND IT", (0, 1): "ONLY BASE FOUND IT",
                        (0, 0): "BOTH MISSED"}.get((hit(rs), hit(rb)), "")
                add(f"  {s['number']:>2} {s['ticker']}  small {rs:>3}  base {rb:>3}  {note:20}{s['question']}")

    add("\nNOT IN THE FILINGS, not scored (best similarity score found)")
    for question, score in results[SMALL]["top_scores"].items():
        add(f"  small {score:.3f}  base {results[BASE]['top_scores'][question]:.3f}  {question}")
    return "\n".join(lines) + "\n"


def main():
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    questions.check(chunks)
    locked = questions.LOCK_PATH.read_text(encoding="utf-8").strip()
    assert locked == questions.fingerprint(chunks), "questions or chunks changed since they were locked"
    text = report({name: run_model(name, chunks) for name in INDEXES})
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
