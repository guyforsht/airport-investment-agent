"""Tests for ingest/bts_segments.py, on small made-up inputs (no download)."""
import pandas as pd
import pytest

from ingest.bts_segments import FIELDS, form_payload, parse_segments


def form_page(columns: list[str]) -> str:
    """A minimal copy of the TranStats page: a site-search form, then the download form."""
    boxes = "".join(f'<input type="checkbox" name="{name}">' for name in columns)
    return (
        '<form id="search"><input type="hidden" name="affiliate" value="x"></form>'
        '<form id="form1">'
        '<input type="hidden" name="__VIEWSTATE" value="abc">'
        '<input type="hidden" name="__EVENTVALIDATION" value="def">'
        f"{boxes}</form>"
    )


def test_payload_echoes_hidden_fields_and_ticks_our_columns():
    payload = form_payload(form_page(FIELDS + ["MAIL"]), 2025)
    assert payload["__VIEWSTATE"] == "abc"
    assert payload["__EVENTVALIDATION"] == "def"
    assert "affiliate" not in payload  # the site-search form is not the one submitted
    assert all(payload[name] == "on" for name in FIELDS)
    assert "MAIL" not in payload       # a column we did not ask for stays unticked
    assert payload["cboYear"] == "2025"


def test_payload_stops_when_a_column_is_gone():
    with pytest.raises(RuntimeError, match="DISTANCE"):
        form_payload(form_page([name for name in FIELDS if name != "DISTANCE"]), 2025)


def segment_row(service_class: str, departures: float, passengers: float = 0.0, freight: float = 0.0) -> dict:
    """One CSV row: one carrier and aircraft type on ANC -> ORD in March 2026."""
    return {
        "YEAR": 2026, "MONTH": 3, "ORIGIN": "ANC", "DEST": "ORD", "DISTANCE": 2846.0,
        "CLASS": service_class, "DEPARTURES_PERFORMED": departures, "SEATS": 150.0 * departures,
        "PASSENGERS": passengers, "FREIGHT": freight,
    }


def test_carriers_are_summed_and_cargo_flights_kept_apart():
    raw = pd.DataFrame([
        segment_row("F", departures=10, passengers=1000),     # scheduled passenger flights
        segment_row("L", departures=2, passengers=300),       # charter passenger flights
        segment_row("G", departures=5, freight=500_000),      # scheduled all-cargo flights
        segment_row("F", departures=0),                       # reported, but no flight performed
    ])
    routes = parse_segments(raw).set_index("service")
    assert sorted(routes.index) == ["cargo", "passenger"]
    assert routes.loc["passenger", "departures"] == 12
    assert routes.loc["passenger", "passengers"] == 1300
    assert routes.loc["cargo", "freight_lbs"] == 500_000
    assert routes.loc["cargo", "distance_miles"] == 2846
    assert routes.loc["cargo", "month"] == pd.Timestamp("2026-03-01")
