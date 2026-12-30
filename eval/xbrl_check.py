"""Check that table numbers land under the right year, using the filings' own XBRL tags.

Run from the project root: python -m eval.xbrl_check
Companies tag figures in a 10-K with the period they belong to. This parses each table twice, once
as the app does and once with every tagged number swapped for a marker, then compares the year
heading above each number with the year in its tag.
"""
import copy
import re

from bs4 import BeautifulSoup

from src import config
from src.chunker import split_header
from src.parser import load_filings, table_to_text

YEAR = re.compile(r"\b20\d\d\b")
MARKER = re.compile(r"XBRL(\d+)X")


def period_years(soup):
    """Context id -> the year its period ends in."""
    return {
        context["id"]: re.match(r"\s*(\d{4})", (context.find("xbrli:enddate")
                                                or context.find("xbrli:instant")).get_text())[1]
        for context in soup.find_all("xbrli:context")
    }


def heading_years(header, columns):
    """The one year named above each column, or None if there isn't exactly one."""
    years = []
    for column in range(columns):
        cells = [row.split(" | ")[column] for row in header if row.count(" | ") >= column]
        found = set(YEAR.findall(" ".join(cells)))
        years.append(found.pop() if len(found) == 1 else None)
    return years


def check_table(table, years):
    """Yield (row label, year in our table, year in the tag) for each tagged number."""
    facts = []
    marked = copy.copy(table)
    for tag in marked.find_all("ix:nonfraction"):
        tag.string = f"XBRL{len(facts)}X"
        facts.append(years[tag["contextref"]])
    if not facts:
        return
    # The header is found in the plain version, since markers don't look like numbers.
    header, _ = split_header(table_to_text(copy.copy(table)))
    rows = table_to_text(marked).split("\n")
    columns = heading_years(header, max(row.count(" | ") for row in rows) + 1)
    for row in rows:
        cells = row.split(" | ")
        for cell, year in zip(cells, columns):
            for marker in MARKER.findall(cell):
                if year:
                    yield cells[0], year, facts[int(marker)]


def main():
    total = wrong = 0
    for filing in load_filings():
        html = (config.RAW_DIR / filing["file"]).read_bytes().decode("utf-8")
        soup = BeautifulSoup(html, "html.parser")
        years = period_years(soup)
        results = [r for table in soup.find_all("table") for r in check_table(table, years)]
        different = [r for r in results if r[1] != r[2]]
        total += len(results)
        wrong += len(different)
        print(f"\n{filing['ticker']}: {len(results) - len(different)} of {len(results)} "
              "tagged numbers sit under the year in their tag. The rest:")
        for label in sorted({r[0] for r in different}):
            rows = [r for r in different if r[0] == label]
            print(f"  {len(rows):>3}  {label[:70]}  (table {rows[0][1]}, tag {rows[0][2]})")
    print(f"\nTotal: {total - wrong} of {total} match")


if __name__ == "__main__":
    main()
