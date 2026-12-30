"""Download one 10-K per company from SEC EDGAR.

Run from the project root: python -m src.downloader
By default this gets the exact filings the evaluation uses. Add --latest for the newest ones.
"""
import json
import sys
import time

import requests

from src import config

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
DOCUMENT_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
MANIFEST_PATH = config.RAW_DIR / "filings.json"


def fetch(url):
    # The SEC allows 10 requests per second. This stays well under it.
    time.sleep(0.2)
    headers = {"User-Agent": f"{config.EDGAR_NAME} {config.EDGAR_EMAIL}"}
    response = requests.get(url, headers=headers, timeout=60)
    response.raise_for_status()
    return response


def get_ciks():
    """Map each ticker to its CIK, the SEC's company ID."""
    companies = fetch(TICKERS_URL).json().values()
    return {c["ticker"]: c["cik_str"] for c in companies}


def find_filing(ticker, cik, accession=None):
    """The filing with this accession number, or the newest 10-K if none is given."""
    submissions = fetch(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json")).json()
    pages = [submissions["filings"]["recent"]]
    # Filings eventually move from "recent" to older pages, so a pinned one may be there.
    older = [page["name"] for page in submissions["filings"].get("files", [])]
    # An exact form match skips amendments, which are filed as "10-K/A".
    field, wanted = ("accessionNumber", accession) if accession else ("form", config.FORM_TYPE)
    while wanted not in pages[-1][field]:
        if not older:
            raise ValueError(f"{wanted} not found for {ticker}")
        pages.append(fetch(SUBMISSIONS_URL.format(name=older.pop(0))).json())

    # Each field is its own list, newest first. Index i is the same filing in all of them.
    page = pages[-1]
    i = page[field].index(wanted)
    accession = page["accessionNumber"][i]
    return {
        "ticker": ticker,
        "company": submissions["name"],
        "form": page["form"][i],
        "filing_date": page["filingDate"][i],
        "period_end": page["reportDate"][i],
        "accession_number": accession,
        "source_url": DOCUMENT_URL.format(
            cik=cik,
            accession=accession.replace("-", ""),
            document=page["primaryDocument"][i],
        ),
        "file": f"{ticker}_{config.FORM_TYPE}_{accession}.html",
    }


def download_filings(latest=False):
    if not config.EDGAR_NAME or "@" not in config.EDGAR_EMAIL:
        raise SystemExit("The SEC asks who is downloading. Set EDGAR_NAME and EDGAR_EMAIL in .env.")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    ciks = get_ciks()
    filings = []
    for ticker in config.TICKERS:
        filing = find_filing(ticker, ciks[ticker], None if latest else config.PINNED_FILINGS.get(ticker))
        path = config.RAW_DIR / filing["file"]
        status = "already saved"
        if not path.exists():
            path.write_bytes(fetch(filing["source_url"]).content)
            status = "downloaded"
        filings.append(filing)
        print(f"{ticker}: {status}, {path.stat().st_size / 1e6:.1f} MB, "
              f"filed {filing['filing_date']}, period ending {filing['period_end']}")

    MANIFEST_PATH.write_text(json.dumps(filings, indent=2), encoding="utf-8")
    if latest and any(f["accession_number"] not in config.PINNED_FILINGS.values() for f in filings):
        print("Newer filings than the evaluation uses, so eval.questions and eval.evaluate won't run on them.")


if __name__ == "__main__":
    download_filings(latest="--latest" in sys.argv[1:])
