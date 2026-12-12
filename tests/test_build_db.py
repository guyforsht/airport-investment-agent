"""Tests for ingest/build_db.py."""
import pandas as pd

from ingest.build_db import unmatched_codes


def test_unmatched_codes_are_summed_and_largest_first():
    airports = pd.DataFrame({"iata": ["BOS", "SFO"]})
    months = pd.DataFrame({"iata": ["BOS", "SJU", "LHR", "LHR"], "passengers": [100, 5, 7, 8]})
    missing = unmatched_codes(months, airports)
    assert list(missing.index) == ["LHR", "SJU"]
    assert missing["LHR"] == 15
