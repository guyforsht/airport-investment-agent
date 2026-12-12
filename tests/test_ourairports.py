"""Tests for the OurAirports parsing. They use small hand-made tables, so they need no network."""
import pandas as pd

from ingest.ourairports import parse_airports, summarize_runways


def test_parse_airports_keeps_only_us_airports_with_an_iata_code():
    raw = pd.DataFrame({
        "ident": ["KBOS", "KXYZ", "CYYZ", "K1H"],
        "type": ["large_airport", "small_airport", "large_airport", "heliport"],
        "name": ["Boston Logan", "No IATA Field", "Toronto Pearson", "A Heliport"],
        "iso_country": ["US", "US", "CA", "US"],
        "iso_region": ["US-MA", "US-NH", "CA-ON", "US-VT"],
        "municipality": ["Boston", "Nowhere", "Toronto", "Somewhere"],
        "iata_code": ["BOS", None, "YYZ", "HHH"],
        "scheduled_service": ["yes", "no", "yes", "no"],
        "latitude_deg": [42.36, 43.0, 43.68, 44.0],
        "longitude_deg": [-71.01, -71.5, -79.63, -72.0],
    })

    result = parse_airports(raw)

    assert list(result["iata"]) == ["BOS"]
    assert result.loc[0, "state"] == "MA"
    assert bool(result.loc[0, "scheduled_service"])


def test_summarize_runways_skips_closed_runways_and_helipads():
    raw = pd.DataFrame({
        "airport_ident": ["KBOS", "KBOS", "KBOS", "KBOS"],
        "le_ident": ["04R", "15R", "H1", "14"],
        "length_ft": [10005, 10083, 60, 5000],
        "closed": [0, 0, 0, 1],
    })

    result = summarize_runways(raw)

    assert result.loc[0, "runways"] == 2
    assert result.loc[0, "longest_runway_ft"] == 10083
