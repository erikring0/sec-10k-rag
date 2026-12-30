"""Cut the parsed sections into chunks with metadata, saved to data/chunks.json.

Run from the project root: python -m src.chunker
"""
import json
import re

from src import config
from src.parser import load_filings, parse_filing

# A period ends a sentence unless it belongs to one of these.
SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!U\.S\.)(?<!Inc\.)(?<!Corp\.)(?<!Ltd\.)(?<!No\.)(?<!Nos\.)(?<!vs\.)"
    r"(?<!\b[A-Z]\.)\s+(?=[A-Z“\"(•])"
)
NUMBER = re.compile(r"[$(]*[\d,.]*\d[)%]*|\$?—")
YEAR = re.compile(r"(19|20)\d\d")
UNITS = re.compile(r"\(.*\bin (thousands|millions|billions)\b.*\)$", re.IGNORECASE)
FOOTNOTE = re.compile(r"\(\w\)|\*")


def count_tokens(text):
    """Close estimate of what an embedding model counts, so chunking needs no model."""
    return len(re.findall(r"[^\W\d_]{1,10}|\d{1,2}|[^\w\s]", text))


def is_lead_in(block):
    """A heading, or a short line like "Mac" that introduces what comes next."""
    text = block["text"]
    return block["type"] == "heading" or (len(text.split()) <= 12 and text[-1] not in ".;!?")


def split_sentences(text):
    sentences = []
    for sentence in SENTENCE_END.split(text):
        # A single sentence over the limit has to be cut somewhere.
        while count_tokens(sentence) > config.CHUNK_SIZE:
            words = sentence.split()
            half = len(words) // 2
            sentences.append(" ".join(words[:half]))
            sentence = " ".join(words[half:])
        sentences.append(sentence)
    return sentences


def chunk_prose(blocks):
    """Fill each chunk with whole sentences, then repeat the last few in the next one."""
    units = []
    for block in blocks:
        for i, sentence in enumerate(split_sentences(block["text"])):
            units.append({
                "text": sentence,
                "tokens": count_tokens(sentence),
                "glue": "\n" if i == 0 else " ",
                "lead_in": is_lead_in(block),
            })

    chunks = []
    current = []
    new_units = 0  # units in current that aren't overlap
    for unit in units:
        if new_units and sum(u["tokens"] for u in current) + unit["tokens"] > config.CHUNK_SIZE:
            # A heading belongs with the text after it, so don't leave one at the end.
            carried = []
            while len(current) > 1 and current[-1]["lead_in"]:
                carried.insert(0, current.pop())
            chunks.append(current)
            overlap = []
            for previous in reversed(current):
                size = sum(u["tokens"] for u in overlap) + previous["tokens"]
                # One long sentence may go over the overlap size, or it would get no overlap.
                limit = config.CHUNK_OVERLAP if overlap else 2 * config.CHUNK_OVERLAP
                if size > limit:
                    break
                overlap.insert(0, previous)
            room = config.CHUNK_SIZE - unit["tokens"] - sum(u["tokens"] for u in carried)
            if sum(u["tokens"] for u in overlap) > room:
                overlap = []
            current = overlap + carried
            new_units = len(carried)
        current.append(unit)
        new_units += 1
    if new_units:
        chunks.append(current)
    return ["".join(u["glue"] + u["text"] for u in chunk).strip() for chunk in chunks]


def table_intro(blocks, i):
    """The title, units, and lead-in sentence above a table."""
    lines = []
    has_title = False
    for block in reversed(blocks[max(0, i - 4):i]):
        text = block["text"]
        if block["type"] == "table":
            break
        if FOOTNOTE.match(text):
            continue  # belongs to the table before this one
        if UNITS.match(text):
            lines.insert(0, text)
        elif is_lead_in(block):
            lines.insert(0, text)
            has_title = True
        else:
            # A sentence above the title is about something else.
            if not has_title:
                lines.insert(0, split_sentences(text)[-1])
            break
    return "\n".join(lines)


def is_data_row(row):
    cells = row.split(" | ")[1:]
    return any(NUMBER.fullmatch(c) and not YEAR.fullmatch(c) for c in cells)


def is_period_label(row):
    return " | " not in row and len(row.split()) <= 8 and re.search(r"\b20\d\d\b", row)


def split_header(table):
    """Separate the column headers from the rows of data."""
    rows = table.split("\n")
    first_data = next((i for i, row in enumerate(rows) if is_data_row(row)), 0)
    # Labels such as "Current assets:" just above the data are not column headers.
    while first_data and " | " not in rows[first_data - 1]:
        first_data -= 1
    return rows[:first_data], rows[first_data:]


def column_count(rows):
    return max(row.count(" | ") for row in rows)


def chunk_table(header, body, intro):
    """Keep a table whole if it fits. Otherwise split between rows and repeat the headers."""
    top = "\n".join(([intro] if intro else []) + header)
    room = config.CHUNK_SIZE - count_tokens(top) - 10  # 10 covers a repeated date row

    parts = [[]]
    for row in body:
        if parts[-1] and count_tokens("\n".join(parts[-1] + [row])) > room:
            # Prefer to split at a label row, so a group like "Current assets:" stays together.
            part = parts[-1]
            labels = [i for i, r in enumerate(part) if " | " not in r and i > len(part) // 2]
            cut = labels[-1] if labels else len(part)
            while cut > 1 and " | " not in part[cut - 1]:
                cut -= 1
            parts[-1], rest = part[:cut], part[cut:]
            parts.append(rest)
        parts[-1].append(row)

    # Some tables put the date in a row of its own ("June 30, 2026"). Repeat that too.
    period = None
    for part in parts:
        starts_with_period = is_period_label(part[0])
        labels = [row for row in part if is_period_label(row)]
        if period and not starts_with_period:
            part.insert(0, period)
        period = labels[-1] if labels else period
    return ["\n".join(([top] if top else []) + part) for part in parts]


def chunk_section(section):
    """Return (type, text) pairs. Tables get their own chunks; prose flows around them."""
    blocks = [{"type": "heading", "text": section["heading"]}] + section["blocks"]
    prose = [block for block in blocks if block["type"] != "table"]
    chunks = [("text", text) for text in chunk_prose(prose)]
    header, body, intro = [], [], ""
    for i, block in enumerate(blocks):
        if block["type"] != "table":
            continue
        above_header, above_body, above_intro = header, body, intro
        header, body = split_header(block["text"])
        intro = table_intro(blocks, i)
        # Two tables in a row often share one introduction, and sometimes one set of years.
        if not intro and above_body:
            intro = above_intro
            if not header and column_count(body) == column_count(above_body):
                header = above_header
        for text in chunk_table(header, body, intro):
            chunks.append(("table", text))
    return chunks


def chunk_filing(filing):
    chunks = []
    for section in parse_filing(filing):
        if not section["blocks"]:
            continue  # Item 6 is "[Reserved]", so there is nothing to search.
        for kind, text in chunk_section(section):
            chunks.append({
                "id": f"{filing['ticker']}-{filing['filing_date']}-{len(chunks):04d}",
                "text": text,
                "metadata": {
                    "ticker": filing["ticker"],
                    "company": filing["company"],
                    "filing_date": filing["filing_date"],
                    "period_end": filing["period_end"],
                    "section": section["section"],
                    "item": section["item"],
                    "type": kind,
                    "source_url": filing["source_url"],
                },
            })
    return chunks


def build_chunks():
    all_chunks = []
    for filing in load_filings():
        chunks = chunk_filing(filing)
        all_chunks += chunks
        tables = sum(c["metadata"]["type"] == "table" for c in chunks)
        print(f"{filing['ticker']}: {len(chunks)} chunks ({len(chunks) - tables} text, {tables} table)")
    config.CHUNKS_PATH.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(all_chunks)} chunks saved to {config.CHUNKS_PATH.relative_to(config.BASE_DIR)}")


if __name__ == "__main__":
    build_chunks()
