"""Tests for ingest/common.py."""
import pandas as pd

from ingest.common import last_twelve_months


def test_last_twelve_months_ends_with_the_latest_month():
    months = last_twelve_months(pd.Timestamp("2026-09-01"))
    assert len(months) == 12
    assert months[0] == pd.Timestamp("2025-10-01")
    assert months[-1] == pd.Timestamp("2026-09-01")
