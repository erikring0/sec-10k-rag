"""Which filing gets downloaded, using a fake EDGAR."""
import json

import pytest

from src import config, downloader

PINNED = config.PINNED_FILINGS["NVDA"]


def page(*filings):
    return {
        "form": [f[0] for f in filings],
        "accessionNumber": [f[1] for f in filings],
        "filingDate": ["2026-02-25"] * len(filings),
        "reportDate": ["2026-01-25"] * len(filings),
        "primaryDocument": ["nvda.htm"] * len(filings),
    }


class Response:
    def __init__(self, data):
        self.data = data
        self.content = b"<html></html>"

    def json(self):
        return self.data


@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """The pinned 10-K has moved to an older page, behind a newer 10-K and an amendment."""
    recent = page(("8-K", "1"), ("10-K/A", "2"), ("10-K", "newest"))
    urls = []

    def fetch(url):
        urls.append(url)
        if url == downloader.TICKERS_URL:
            return Response({"0": {"ticker": "NVDA", "cik_str": 1045810}})
        if url.endswith("CIK0001045810.json"):
            return Response({"name": "NVIDIA CORP", "filings": {
                "recent": recent, "files": [{"name": "older.json"}]}})
        if url.endswith("older.json"):
            return Response(page(("10-K", PINNED)))
        return Response(None)

    monkeypatch.setattr(downloader, "fetch", fetch)
    monkeypatch.setattr(downloader, "MANIFEST_PATH", tmp_path / "filings.json")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(config, "TICKERS", ["NVDA"])
    monkeypatch.setattr(config, "EDGAR_NAME", "Test")
    monkeypatch.setattr(config, "EDGAR_EMAIL", "test@example.com")
    return urls


def saved(tmp_path):
    return json.loads((tmp_path / "filings.json").read_text())[0]


def test_default_is_the_pinned_filing(edgar, tmp_path):
    downloader.download_filings()
    assert saved(tmp_path)["accession_number"] == PINNED
    assert edgar[-1].endswith(f"/1045810/{PINNED.replace('-', '')}/nvda.htm")


def test_latest_skips_amendments(edgar, tmp_path):
    downloader.download_filings(latest=True)
    assert saved(tmp_path)["accession_number"] == "newest"


def test_saved_filings_are_not_downloaded_again(edgar):
    downloader.download_filings()
    downloader.download_filings()
    assert sum(url.endswith("nvda.htm") for url in edgar) == 1


def test_name_and_email_are_required(edgar, monkeypatch):
    monkeypatch.setattr(config, "EDGAR_EMAIL", "")
    with pytest.raises(SystemExit, match="EDGAR_EMAIL"):
        downloader.download_filings()


def test_every_company_is_pinned():
    assert set(config.PINNED_FILINGS) == set(config.TICKERS)
