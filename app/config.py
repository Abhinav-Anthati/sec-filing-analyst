"""Configuration: environment loading, paths, and tunable constants."""

import os

from dotenv import load_dotenv

from pathlib import Path

load_dotenv()

EMAIL = os.environ["EMAIL"]

# SEC requires a User-Agent identifying the caller on every request
USER_AGENT = f"sec-filing-analyst/1.0 ({EMAIL})"


# SEC fair-access policy caps requests at 10/second
REQUEST_DELAY_SECONDS = 0.125

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FILINGS_DIR = DATA_DIR / "filings"
TICKERS_FILE = DATA_DIR / "company_tickers.json"