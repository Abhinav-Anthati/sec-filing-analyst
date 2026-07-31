"""Configuration: environment loading, paths, and tunable constants."""

import os

from dotenv import load_dotenv

from pathlib import Path

load_dotenv()

EMAIL = os.environ["EMAIL"]
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
LANGFUSE_SECRET_KEY = os.environ["LANGFUSE_SECRET_KEY"]
LANGFUSE_PUBLIC_KEY = os.environ["LANGFUSE_PUBLIC_KEY"]
LANGFUSE_BASE_URL = os.environ["LANGFUSE_BASE_URL"]

# SEC requires a User-Agent identifying the caller on every request
USER_AGENT = f"sec-filing-analyst/1.0 ({EMAIL})"

# SEC fair-access policy caps requests at 10/second
REQUEST_DELAY_SECONDS = 0.125

MIN_SECTION_CHARS = 75

MODEL = "anthropic/claude-haiku-4-5-20251001"

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FILINGS_DIR = DATA_DIR / "filings"
TICKERS_FILE = DATA_DIR / "company_tickers.json"
CHROMA_PATH = DATA_DIR / "chroma"