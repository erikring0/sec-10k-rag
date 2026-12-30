"""Parser and chunker, on small pieces of HTML written like real filings."""
import pytest
from bs4 import BeautifulSoup

from src import chunker, config, parser


def to_text(html):
    return parser.table_to_text(BeautifulSoup(html, "html.parser").table)


def test_numbers_stay_under_their_year():
    text = to_text("""<table>
        <tr><td></td><td colspan="3">2026</td><td colspan="3">2025</td></tr>
        <tr><td>Services</td><td>$</td><td>123</td><td></td><td>$</td><td>109</td><td></td></tr>
        <tr><td>Change</td><td></td><td>(4</td><td>)%</td><td></td><td>14</td><td>%</td></tr>
        <tr><td>New line</td><td colspan="3"></td><td></td><td>7</td><td></td></tr>
    </table>""")
    assert text.split("\n") == [
        " | 2026 | 2025", "Services | $123 | $109", "Change | (4)% | 14%", "New line |  | 7"]


def test_page_breaks_are_removed_and_paragraphs_rejoined():
    blocks = parser.extract_blocks(
        "<body><p>The company sells phones and</p><p>12</p><hr style='page-break-after:always'>"
        "<p>Table of Contents</p><p>tablets around the world.</p></body>")
    assert [b["text"] for b in parser.remove_page_breaks(blocks)] == [
        "The company sells phones and tablets around the world."]


def filing_html(skip=None):
    bold = '<span style="font-weight:700">'
    items = "".join(f"<p>{bold}Item {n}. {title}</span></p><p>Text of item {n}.</p>"
                    for n, title in parser.ITEMS.items() if n != skip)
    return f"<body>{items}<p>{bold}SIGNATURES</span></p></body>"


def test_every_item_is_found():
    sections = parser.split_into_items(parser.extract_blocks(filing_html()))
    assert [s["item"] for s in sections] == list(parser.ITEMS)
    assert sections[1]["blocks"][0]["text"] == "Text of item 1A."


def test_a_missing_item_stops_the_build():
    with pytest.raises(ValueError, match="Item 7A"):
        parser.split_into_items(parser.extract_blocks(filing_html(skip="7A")))


def test_long_table_repeats_its_title_and_years():
    rows = "\n".join(f"Product line number {i} | {i},000 | {i},500" for i in range(1, 80))
    section = {"heading": "Item 8. Financial Statements", "blocks": [
        {"type": "text", "text": "The following table shows sales by product:"},
        {"type": "table", "text": f"(In millions) | 2026 | 2025\n{rows}"},
    ]}
    tables = [text for kind, text in chunker.chunk_section(section) if kind == "table"]
    assert len(tables) > 1
    top = ("Item 8. Financial Statements\nThe following table shows sales by product:\n"
           "(In millions) | 2026 | 2025\n")
    for text in tables:
        assert text.startswith(top)
        assert chunker.count_tokens(text) <= config.CHUNK_SIZE
    kept = [line for text in tables for line in text.split("\n")[3:]]
    assert kept == rows.split("\n")


def test_prose_chunks_overlap_and_lose_nothing():
    sentences = [f"Sentence number {i} says something about the business and its risks." for i in range(100)]
    chunks = chunker.chunk_prose([{"type": "text", "text": " ".join(sentences)}])
    assert len(chunks) > 1
    assert all(any(s in chunk for chunk in chunks) for s in sentences)
    assert all(chunker.count_tokens(c) <= config.CHUNK_SIZE for c in chunks)
    first_sentence = chunks[1].split(". ")[0]
    assert first_sentence in chunks[0]
