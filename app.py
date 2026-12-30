"""Web page for asking questions. Run from the project root: streamlit run app.py"""
import json
import re

import streamlit as st

from src import config
from src.chunker import split_header
from src.downloader import MANIFEST_PATH
from src.pipeline import answer
from src.providers import LABELS, AnswerError, choose_provider
from src.vectorstore import index_ready

EXAMPLES = {
    "Mac sales":
        "What were Mac sales in fiscal 2026?",
    "NVIDIA's Groq deal":
        "What did NVIDIA get from its deal with Groq, and how much is it paying in total?",
    "Azure growth":
        "How fast did Azure and other cloud services revenue grow in fiscal 2026, and what drove it?",
    "Compare R&D spending":
        "Which company spent the most on research and development in its latest fiscal year: "
        "Apple, Microsoft, or NVIDIA?",
    "Not in the filings":
        "How many iPhones did Apple sell in fiscal 2026?",
}


def plain(text):
    """Escape what Streamlit would format. It reads $...$ as math, which garbles dollar amounts."""
    return re.sub(r"([\\`*_{}\[\]<>#~$|])", r"\\\1", text)


def show_table(text):
    """Draw a table chunk as a table: title lines as a caption, header rows merged into one."""
    header, body = split_header(text)
    titles = [row for row in header if " | " not in row]
    header = [row.split(" | ") for row in header if " | " in row]
    # With no column headings, the title lines come back as the first rows.
    while not header and len(body) > 1 and " | " not in body[0]:
        titles.append(body.pop(0))
    body = [row.split(" | ") for row in body]
    width = max(map(len, header + body))
    merged = [" ".join(row[i].strip() for row in header if i < len(row)) for i in range(width)]
    if titles:
        st.caption(plain(" ".join(titles)))
    lines = ["| " + " | ".join(plain(cell.strip()) for cell in row + [""] * (width - len(row))) + " |"
             for row in [merged] + body]
    st.markdown("\n".join([lines[0], "|:--" + "|--:" * (width - 1) + "|"] + lines[1:]))


def show_source(chunk, label, quotes=(), expanded=False):
    meta = chunk["metadata"]
    st.markdown(f"**{label}** {plain(config.COMPANY_NAMES[meta['ticker']][0])}, "
                f"{plain(meta['section'])} · [10-K filed {meta['filing_date']}]({meta['source_url']})")
    for quote in quotes:
        st.markdown(f"> {plain(' '.join(quote.split()))}")
    preview = " ".join(chunk["text"].replace("|", " ").split())[:80]
    with st.expander(plain(preview) + "...", expanded=expanded):
        if meta["type"] == "table":
            show_table(chunk["text"])
        else:
            st.markdown(plain(chunk["text"]).replace("\n", "\n\n"))


def show_passages(chunks):
    """Search results, with one tab per company when the question names several."""
    st.subheader("Closest passages")
    st.caption("Search results, tables and text ranked separately. They may not answer the question.")
    tickers = list(dict.fromkeys(c["metadata"]["ticker"] for c in chunks))
    # Ranks restart for each company only when the search was split by company.
    split = len(chunks) > config.TOP_TABLES + config.TOP_TEXTS
    groups = tickers if split else [None]
    places = st.tabs([config.COMPANY_NAMES[t][0] for t in tickers]) if split else [st.container()]
    for ticker, place in zip(groups, places):
        mine = [c for c in chunks if ticker in (None, c["metadata"]["ticker"])]
        # Tables and text are ranked separately. Lead with the kind that has the closer match.
        best = {}
        for chunk in mine:
            kind = chunk["metadata"]["type"]
            best[kind] = max(best.get(kind, -1), chunk["score"])
        mine.sort(key=lambda c: -best[c["metadata"]["type"]])
        with place:
            for chunk in mine:
                show_source(chunk, f"{chunk['metadata']['type'].capitalize()} {chunk['rank']}.",
                            expanded=chunk["rank"] == 1)


def show_result(result):
    if result["found"] is None:
        show_passages(result["chunks"])
    elif result["found"]:
        # Square brackets stay, so the citation marks read as [1].
        st.markdown(plain(result["answer"]).replace(r"\[", "[").replace(r"\]", "]"))
        st.subheader("Sources")
        for c in result["citations"]:
            show_source(c["chunk"], f"[{c['number']}]", c["quotes"])
    else:
        st.warning(result["answer"])
        st.caption(f"Checked {len(result['chunks'])} passages. Reason: {result['reason']}.")


def pick_example():
    if st.session_state.example:
        st.session_state.question = EXAMPLES[st.session_state.example]
        st.session_state.example = None


st.set_page_config(page_title="10-K Q&A", page_icon=":material/description:")
st.title("Ask the 10-K filings")

if not index_ready():
    st.error("The search index hasn't been built yet. Run `python build_index.py` first.")
    st.stop()

filings = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else []
st.caption(" · ".join(f"{config.COMPANY_NAMES[f['ticker']][0]}, fiscal year ended {f['period_end']}"
                      for f in filings))

try:
    provider = choose_provider()
except AnswerError as error:
    st.error(str(error))
    st.stop()

if provider:
    st.caption(f"Answers by {LABELS[provider]} ({config.ANSWER_MODELS[provider]}). "
               "Every quote is checked against the filing.")
else:
    st.info("Search only. No API key is set, so you'll see the closest passages, "
            "not a written answer.")

question = st.text_input("Your question", key="question",
                         placeholder="Name a company, or a product such as Azure or iPhone").strip()
st.pills("Examples", list(EXAMPLES), key="example", on_change=pick_example)

if question:
    try:
        with st.spinner("Searching the filings..."):
            result = answer(question, provider)
    except AnswerError as error:
        st.error(str(error))
    else:
        show_result(result)
