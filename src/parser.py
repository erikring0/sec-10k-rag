"""Split each downloaded 10-K into its Items (Risk Factors, MD&A, and so on).

Run from the project root: python -m src.parser
"""
import json
import re

from bs4 import BeautifulSoup, Comment, NavigableString

from src import config

# Every 10-K uses these Items in this order. The names here become the section metadata,
# so all companies share the same labels.
ITEMS = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Common Equity",
    "6": "[Reserved]",
    "7": "MD&A",
    "7A": "Market Risk",
    "8": "Financial Statements",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Related Transactions and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

# Needs a period and a title, so Microsoft's page headers ("Item 1A") don't match.
ITEM_HEADING = re.compile(r"item\s+(\d{1,2}[ABC]?)\.\s*\S", re.IGNORECASE)

# Page numbers and running headers. Only removed next to a page break.
PAGE_FURNITURE = re.compile(
    r"\d{1,3}|.*\| \d{4} Form 10-K \| \d+|Table of Contents"
    r"|PART [IV]+(, [IV]+)*|Item \d+[ABC]?(, \d+[ABC]?)*"
    r"|NVIDIA Corporation and Subsidiaries|Notes to the Consolidated Financial Statements"
    r"|\(Continued\)",
    re.IGNORECASE,
)

BLOCK_TAGS = {"div", "p", "table", "tr", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"}
PAGE_BREAK = {"type": "page_break", "text": ""}


def clean(text):
    return " ".join(text.replace("\u200b", "").split())


def style_of(tag):
    return (tag.get("style") or "").replace(" ", "").lower()


def table_to_text(table):
    """One line per row, cells separated by " | ", with blanks kept so numbers stay under
    the right year."""
    # Line breaks and inner blocks separate words. Other tags can fall mid-word.
    for tag in table.find_all(["br", "div", "p"]):
        tag.insert_after(" ")
    rows = []
    taken = {}  # grid column -> how many more rows a tall cell from above still covers
    for row in table.find_all("tr"):
        covered = {column for column, left in taken.items() if left > 0}
        taken = {column: left - 1 for column, left in taken.items() if left > 1}
        cells = []  # [first grid column, last grid column + 1, text]
        position = 0
        for cell in row.find_all(["td", "th"]):
            while position in covered:
                position += 1
            end = position + int(cell.get("colspan") or 1)
            extra_rows = int(cell.get("rowspan") or 1) - 1
            if extra_rows:
                taken.update({column: extra_rows for column in range(position, end)})
            text = clean(cell.get_text())
            # Filings put "$", ")" and "%" in their own cells. Glue them to the number.
            is_suffix = re.fullmatch(r"[)%]+", text) and cells
            if text and (is_suffix or (cells and cells[-1][2] == "$")):
                cells[-1][1] = end
                cells[-1][2] += text
            elif text:
                cells.append([position, end, text])
            position = end
        if cells:
            rows.append(cells)
    if not rows:
        return ""

    # The fullest row defines the columns. Every other cell goes in the one it sits under.
    columns = max(rows, key=len)
    lines = []
    for cells in rows:
        line = [""] * len(columns)
        for start, end, text in cells:
            under = [i for i, c in enumerate(columns) if start < c[1] and end > c[0]]
            nearest = min(range(len(columns)), key=lambda i: abs(columns[i][0] - start))
            i = under[0] if under else nearest
            line[i] = f"{line[i]} {text}".strip()
        lines.append(" | ".join(line).rstrip(" |"))
    return "\n".join(lines)


def extract_blocks(html):
    """Turn the HTML into a flat list of headings, paragraphs, tables and page breaks."""
    soup = BeautifulSoup(html, "html.parser")
    for hidden in soup.find_all(["ix:header", "script", "title"]):
        hidden.decompose()

    blocks = []
    parts = []  # (text, is_bold) pieces of the paragraph being read

    def finish_paragraph():
        text = clean("".join(piece for piece, _ in parts))
        if text:
            all_bold = all(bold for piece, bold in parts if clean(piece))
            is_heading = all_bold and len(text.split()) <= 40
            blocks.append({"type": "heading" if is_heading else "text", "text": text})
        parts.clear()

    def walk(node, bold):
        for child in node.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, Comment):
                    parts.append((str(child), bold))
                continue
            style = style_of(child)
            if "display:none" in style:
                continue
            if child.name == "table":
                finish_paragraph()
                text = table_to_text(child)
                if text:
                    blocks.append({"type": "table", "text": text})
            elif child.name == "hr":
                finish_paragraph()
                if "page-break" in style:
                    blocks.append(PAGE_BREAK)
            elif child.name == "br":
                parts.append((" ", bold))
            else:
                weight = re.search(r"font-weight:(\w+)", style)
                child_bold = weight.group(1) in ("700", "bold") if weight else bold
                is_block = child.name in BLOCK_TAGS and "display:inline" not in style
                if is_block:
                    finish_paragraph()
                walk(child, child_bold)
                if is_block:
                    finish_paragraph()

    walk(soup.body, False)
    finish_paragraph()
    return blocks


def remove_page_breaks(blocks):
    """Drop page numbers and running headers, and rejoin paragraphs split across pages."""
    drop = set()
    for i, block in enumerate(blocks):
        if re.fullmatch(r"PART [IV]+", block["text"], re.IGNORECASE):
            drop.add(i)
        if block["type"] != "page_break":
            continue
        drop.add(i)
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(blocks) and PAGE_FURNITURE.fullmatch(blocks[j]["text"]):
                drop.add(j)
                j += step

    result = []
    crossed_page = False
    for i, block in enumerate(blocks):
        if i in drop:
            crossed_page = True
            continue
        previous = result[-1] if result else None
        if (
            crossed_page
            and previous
            and previous["type"] == block["type"] == "text"
            and previous["text"][-1] not in ".:;!?"
            and block["text"][0].islower()
        ):
            previous["text"] += " " + block["text"]
        else:
            result.append(dict(block))
        crossed_page = False
    return result


def split_into_items(blocks):
    """Cut the blocks at each Item heading. Stops with an error if any Item is missing."""
    starts = []
    expected = list(ITEMS)
    for i, block in enumerate(blocks):
        # The table of contents is a table, so checking headings only skips it.
        match = ITEM_HEADING.match(block["text"]) if block["type"] == "heading" else None
        if match and len(starts) < len(expected) and match.group(1).upper() == expected[len(starts)]:
            starts.append(i)
    if len(starts) < len(expected):
        raise ValueError(f"Could not find the heading for Item {expected[len(starts)]}")

    end = next(
        i for i in range(starts[-1], len(blocks))
        if blocks[i]["text"].lower() == "signatures"
    )
    sections = []
    for item, start, stop in zip(expected, starts, starts[1:] + [end]):
        sections.append({
            "item": item,
            "section": ITEMS[item],
            "heading": blocks[start]["text"],
            "blocks": blocks[start + 1:stop],
        })
    return sections


def label_financials_in_item_15(sections):
    """NVIDIA's Item 8 only points to Item 15, where its financial statements really are.

    Label that part "Financial Statements" like the other companies, but keep item "15" so
    citations point to the right place. Filings that don't do this come back unchanged.
    """
    result = []
    for section in sections:
        headings = {
            block["text"].lower(): i
            for i, block in enumerate(section["blocks"]) if block["type"] == "heading"
        }
        start = headings.get("report of independent registered public accounting firm")
        end = headings.get("exhibit index")
        if section["item"] != "15" or start is None or end is None:
            result.append(section)
            continue
        blocks = section["blocks"]
        result.append({**section, "section": ITEMS["8"], "blocks": blocks[start:end]})
        result.append({**section, "blocks": blocks[:start] + blocks[end:]})
    return result


def parse_filing(filing):
    html = (config.RAW_DIR / filing["file"]).read_bytes().decode("utf-8")
    sections = split_into_items(remove_page_breaks(extract_blocks(html)))
    return label_financials_in_item_15(sections)


def word_count(section):
    return sum(len(block["text"].split()) for block in section["blocks"])


def load_filings():
    return json.loads((config.RAW_DIR / "filings.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    for filing in load_filings():
        print(f"\n{filing['ticker']}, filed {filing['filing_date']}")
        for section in parse_filing(filing):
            print(f"  Item {section['item']:<4}{section['section']:<56}{word_count(section):>7,} words")
