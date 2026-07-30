"""SEC EDGAR API access."""

import json
import time

import requests

from pathlib import Path

from app.config import (
    DATA_DIR,
    FILINGS_DIR,
    REQUEST_DELAY_SECONDS,
    TICKERS_FILE,
    USER_AGENT,
)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def _get(url: str) -> requests.Response:
    """Make an identified, throttled GET request to an SEC endpoint.

    Raises:
        requests.HTTPError: The response status was 4xx or 5xx. A 403 here
            almost always means the User-Agent header was missing or rejected.
    """
    response = requests.get(url, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    time.sleep(REQUEST_DELAY_SECONDS)
    return response


def download_company_tickers() -> None:
    if TICKERS_FILE.is_file():
        return
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    response = _get(TICKERS_URL)
    TICKERS_FILE.write_text(response.text)


def load_ticker_map() -> dict[str, str]:
    """Build a {ticker: zero-padded CIK} lookup from the cached mapping file.

    The SEC's JSON is keyed by row index rather than by ticker, so the values
    hold the data and the keys are meaningless:

        {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
         "1": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"}}

    CIKs arrive as integers, but EDGAR URLs require them padded to exactly ten
    digits — an unpadded CIK returns 404 with no indication of why.
    """
    with open(TICKERS_FILE) as f:
        raw = json.load(f)

    ticker_map = {}
    for company in raw.values():
        ticker_map[company["ticker"]] = str(company["cik_str"]).zfill(10)
        
    return ticker_map


def get_submissions(padded_cik: str) -> dict:
    response = _get(f"https://data.sec.gov/submissions/CIK{padded_cik}.json")
    return response.json()


def find_latest_10k(submissions: dict) -> tuple[str, str]:
    """Return the accession number and document name of the newest 10-K.

    EDGAR returns filing history as parallel arrays rather than a list of
    filing objects — position i in "form", "accessionNumber", and
    "primaryDocument" all refer to the same filing. Entries are ordered
    newest first, so the first "10-K" match is the most recent one.

    Matching is exact, which excludes "10-K/A" amendments.

    Raises:
        ValueError: The company has no 10-K in its recent filing history.
    """
    recent = submissions["filings"]["recent"]
    index = recent["form"].index("10-K")
    return recent["accessionNumber"][index], recent["primaryDocument"][index]
    
    
def download_filing(cik: str, accession: str, document: str, ticker: str) -> Path:
    """Download one filing document and cache it under data/filings/.

    The archive URL requires the CIK without leading zeros and the accession
    number without dashes — both differ from the forms the submissions
    endpoint uses, and either mistake returns a 404 rather than an error
    explaining the problem.
    """
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    destination = FILINGS_DIR / f"{ticker}_10K.htm"
    if destination.is_file():
        return destination
    
    response = _get(f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{accession.replace('-', '')}/{document}")
    destination.write_text(response.text)
    return destination


def download_latest_10k(ticker: str, cik: str) -> Path:
    submissions = get_submissions(cik)
    accession, document = find_latest_10k(submissions)
    return download_filing(cik, accession, document, ticker)