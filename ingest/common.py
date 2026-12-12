"""Shared paths and helpers used by every ingest script."""
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # files exactly as downloaded
DB_PATH = DATA_DIR / "airports.db"  # the cleaned tables the agent reads

TIMEOUT_SECONDS = 60


def save_bytes(dest: Path, content: bytes) -> None:
    """Write a file in one step: to a temporary name first, then rename it.

    If the process stops while writing, no half-written file is left behind
    to be mistaken for a complete download.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(dest)


def download_file(url: str, filename: str, refresh: bool = False) -> Path:
    """Download url into data/raw/<filename> and return the path.

    A file that is already there is reused, so running a script again does not
    download it again. Pass refresh=True to fetch a new copy.
    """
    dest = RAW_DIR / filename
    if dest.exists() and not refresh:
        return dest
    response = requests.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    save_bytes(dest, response.content)
    return dest


def last_twelve_months(latest: pd.Timestamp) -> list[pd.Timestamp]:
    """The first day of each of the twelve months ending with `latest`, oldest first.

    Metrics are averaged over twelve months, never one, so a single unusual month
    (a storm, a strike) does not decide the answer.
    """
    return list(pd.date_range(end=latest, periods=12, freq="MS"))
