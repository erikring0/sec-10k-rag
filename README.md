# sec-10k-rag

[![Tests](https://github.com/erikring0/sec-10k-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/erikring0/sec-10k-rag/actions/workflows/tests.yml)

Ask questions about the fiscal 2026 annual reports (10-Ks) of Apple, Microsoft and NVIDIA in plain English. The app finds the passages that answer the question. With a Claude or OpenAI key it also writes a short answer, and code throws that answer out if a quote it cites isn't really in the filing.

![The app answering a question about Mac sales with the matching table from Apple's 10-K](docs/screenshot.png)

*Search mode, which is free and needs no API key.*

**What the tests show**

- **Search finds the right passage most of the time.** Hit rate 0.906 and MRR 0.791 on 39 questions that were locked before either embedding model ran on them.
- **Table numbers stay under the right year.** 2,079 of 2,146 numbers match the year in the filing's own XBRL tags. The other 67 are opening balances and fiscal quarters, where the tag uses an earlier calendar year than the column heading.
- **The bigger model wasn't worth it.** It's three times the size and half the speed, and the scores were too close to call. The app uses the small one.

Two things to know up front: written answers have only been tested with canned replies, not live ones, and questions that compare companies are the weak spot. Both are covered in [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    A[10-K from SEC EDGAR] --> B[Parse into Items]
    B --> C[Text chunks]
    B --> D[Table chunks]
    C --> E[Add company, year, section<br>and embed locally]
    D --> E
    E --> F[(ChromaDB)]
    Q[Question] --> G[Top 5 tables + top 5 text<br>per company]
    F --> G
    G -->|no key| H[Show passages]
    G -->|Claude or OpenAI| I[Answer with quotes]
    I --> J{Every quote<br>in its source?}
    J -->|yes| K[Answer with citations]
    J -->|no| L[Not found in the filings]
```

Python, sentence-transformers, ChromaDB, the Anthropic and OpenAI SDKs, and Streamlit. There's no LangChain, so each step is plain code you can read.

## Quick start

You need Python 3.11 or newer. Setup downloads three filings (12 MB) and an embedding model (133 MB). No API key is needed for search.

**Windows:** download or clone this repo and double-click `start.bat`. The first time, it opens a settings file. Enter a name and email, which the SEC asks for from anyone downloading filings, then save and close it.

**Mac or Linux:**

```bash
git clone https://github.com/erikring0/sec-10k-rag.git
cd sec-10k-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then fill in EDGAR_NAME and EDGAR_EMAIL
python build_index.py           # download, chunk and embed
streamlit run app.py            # opens http://localhost:8501
```

**To get written answers,** put `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in `.env` and restart. If you set both, `ANSWER_PROVIDER` picks one. The models are `claude-haiku-5-5` and `gpt-6-luna`, each company's low-cost option.

**To run the tests** (no key, internet or model download needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Design decisions

**Tables get their own chunks.** Most questions about a 10-K want a number, and the number is in a table. Tables are split only between rows, and every piece repeats the title, units and column headings, so a number never loses its year.

**Table parsing is checked against XBRL.** Companies tag the figures in a 10-K with the period they belong to. [`eval/xbrl_check.py`](eval/xbrl_check.py) compares those tags with where the parser put each number. That tests the riskiest step without anyone having to label data.

**Each chunk is embedded with its company, year and section.** Only about 20% of chunks name their own company, so without this, three tech companies' risk factors look alike. On the 16 development questions, adding it raised plain top 5 search from 12 to 15 of 17 right passages. The stored text stays exactly as filed, so quotes can be checked.

**Tables and text are searched separately.** In a single ranked list, paragraphs pushed out the table that held the answer. Taking the top 5 of each found 17 of 17 on those same development questions. That number guided the design, so it isn't independent evidence. The locked evaluation below is.

**Code checks the quotes, not the model.** The model must copy a quote for every source it cites. If a quote isn't in that source, the whole answer becomes "Not found in the filings." A similarity cutoff can't do this job: "How many iPhones did Apple sell" isn't answered in the filing, yet its top match scored 0.788, higher than several questions that are.

**One small file knows about the providers.** [`src/providers.py`](src/providers.py) sends Claude and OpenAI the same prompt and the same JSON schema, and the same code checks both. It looks at why the model stopped before parsing, so a cut-off reply shows as an error and never as "not found".

**The filings are pinned.** The downloader gets three exact filings by accession number, so the evaluation still works after a company files a new 10-K. `python -m src.downloader --latest` gets the newest ones instead.

More decisions, with what each one cost, are in [docs/decisions.md](docs/decisions.md).

## Evaluation

43 questions: 39 scored, plus 4 the filings can't answer. They were drafted with AI help from the filing text, and a hash of the questions and chunks was saved before either model ran on them ([`eval/questions.lock`](eval/questions.lock)). A hit means a passage that fully answers the question is in the top 5 tables or top 5 text chunks.

| | bge-small (used) | bge-base |
|---|---|---|
| Hit rate | 0.906 | 0.932 |
| MRR (how high the right passage ranks) | 0.791 | 0.771 |
| Comparisons where every company was found | 1 of 4 | 1 of 4 |
| Size | 133 MB | 438 MB |
| One search, 2-core cloud CPU | 59 ms | 126 ms |

bge-base finds slightly more and bge-small ranks slightly higher. The whole hit rate gap comes from one question, and the 95% range for both gaps includes zero. With no clear winner, the smaller and faster model stays.

One miss had a simple cause: "Vision Pro" wasn't on the product list, so the question searched all three companies. It's on the list now. The numbers above are from before that fix and haven't been updated for it. Every miss is listed in [`eval/results.txt`](eval/results.txt).

| Command | What it checks |
|---|---|
| `python -m eval.questions` | The questions and chunks still match the lock |
| `python -m eval.xbrl_check` | Table numbers against XBRL tags |
| `python -m eval.retrieval_check` | The 16 development questions, plain top 5 search |
| `python -m eval.evaluate` | The full model comparison, about 9 minutes, downloads bge-base |
| `python -m eval.answer_check` | Written answers to the 16 questions, if a key is set |

## Limitations

- **No live answer has been tested, from either provider.** The tests run the real Claude and OpenAI libraries with canned replies. They show how the code handles a good answer, a made-up quote, a refusal, a cut-off reply, a bad key and an account with no credit. They don't show how accurate the answers are.
- **A real quote doesn't prove a right answer.** The check confirms the text exists, not that the model read the correct row.
- **Comparisons are weak.** One question that names three companies makes a blurry search. With either model, only 1 of 4 comparison questions found the right passage for every company.
- **The evaluation is small.** 39 questions can only show large differences between models, and the same process wrote the questions and picked the right passages.
- **"Not found" means not in the passages searched.** The answer could be elsewhere in the filing.
- **Three companies, one filing each.** The parser follows the standard 10-K layout, but it has rules for NVIDIA's page headers and its Item 15. A new company may need its own.

## What I'd do next

1. Split a comparison into one search per company. The misses point there, not at a bigger model.
2. Run `eval.answer_check` with a live key on both providers and read every answer.
3. Have someone who hasn't seen the filings write new questions.
4. Check that each number in an answer appears in the quotes it cites.

## Notes

Built with AI assistance. The filings are public documents from [SEC EDGAR](https://www.sec.gov/search-filings) and aren't included in this repo. This isn't investment advice. [MIT license](LICENSE).
