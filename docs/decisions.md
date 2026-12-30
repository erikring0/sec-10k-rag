# Decisions

The main choices, why they were made, and what each one costs. The [README](../README.md) covers the most important ones.

## Data

| Decision | Why | Cost |
|---|---|---|
| Call EDGAR directly instead of using `sec-edgar-downloader` | The library doesn't save the filing date or source URL, and it prints download errors and carries on | About 100 lines to maintain |
| Apple, Microsoft and NVIDIA | Similar companies make search harder, so the evaluation has more to measure | Less variety across industries |
| Pin the filings by accession number | The locked questions point to chunks of exact documents | New filings need `--latest`, and new questions |
| Don't commit the filings | Anyone can download them with one command | Setup needs the internet |

## Parsing and chunking

| Decision | Why | Cost |
|---|---|---|
| Stop if any of the 23 Items is missing | A silent gap would look like "not found" later | A filing with an unusual layout needs a code change |
| About 400 tokens a chunk | Holds a full point and fits models with a 512 limit. The longest is 451 with the added context, so nothing is cut off | Rules out models with a shorter limit, such as all-MiniLM-L6-v2 at 256 |
| Overlap of whole sentences, about 60 tokens | A point that falls on a boundary survives in one piece | Slightly more to store and search |
| Tables in their own chunks, headings repeated | A number is useless without its year and units | More code, and footnotes end up in the text chunks |
| Label NVIDIA's financials "Financial Statements" but keep Item 15 | Its Item 8 only points to Item 15. Search works the same for all three companies, and citations stay true | A rule for one company |

The three filings become 692 chunks: Apple 192, Microsoft 257, NVIDIA 243.

## Search

| Decision | Why | Cost |
|---|---|---|
| bge-small-en-v1.5, run locally | Free, 512 tokens, 133 MB. The evaluation found no clear gain from bge-base | bge-base's hit rate was slightly higher, by one question |
| Company, year and section added before embedding | Only about 20% of chunks name their company | Up to 17 tokens a chunk |
| Filter by the companies or products a question names | Keeps other companies' similar passages out | A short list of names kept by hand in `src/config.py` |
| 5 tables plus 5 text chunks per company | Text was crowding out tables | About twice the tokens sent to the model |

## Answers

| Decision | Why | Cost |
|---|---|---|
| Quotes checked in code | Similarity scores can't tell when the filings have no answer | A right answer with a sloppy quote gets rejected |
| Errors are kept apart from "not found" | A refusal or a cut-off reply says nothing about the filing | More cases to handle and test |
| Parse the reply only after checking why it stopped | Both SDKs' `parse()` helpers read the JSON first, so a cut-off reply fails with a confusing error | A few more lines than `parse()` |
| Low-cost models, `claude-haiku-5-5` and `gpt-6-luna` | The job is short extraction from text the model is given. Both list at $0.10 in and $0.50 out per million tokens for prompts this size (December 2026) | Not compared with larger models |
| No LangChain | Every step is visible and easy to explain | Some code a framework would provide |

## Evaluation

| Decision | Why | Cost |
|---|---|---|
| Lock the questions and right answers before running a model | Stops them drifting toward whichever model looks better | A mistake found later can't be quietly fixed |
| Compare bge-small with bge-base | Same family, so only the size changes | Says nothing about other model families |
| Count a hit only if the passage fully answers the question | Partial matches make search look better than it is | Stricter scores |
| A comparison question scores the average across its companies | Finding two of three companies is better than none | One number hides which company was missed |
| Leave published results alone after the "Vision Pro" fix | The fix came from a miss in this evaluation, so a higher score would be circular | The published score is slightly out of date |
