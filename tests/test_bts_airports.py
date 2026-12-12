"""Tests for cleaning the T-100 airport rows. They use hand-made rows in the API's format, so they need no network."""
import pandas as pd
import pytest

from ingest.bts_airports import parse_months


def api_row(**overrides):
    """One row as the API sends it: every value is text, and a field with no value is left out."""
    row = {
        "reporting_month": "2026-08-01T00:00:00.000",
        "origin_airport_code": "ANC",
        "total_departures": "9005",
        "total_passengers": "374027",
        "total_seats": "457522",
        "total_freight_lbs": "508734969",
        "total_distance_flight_sm": "1748.5",
        "domestic_departures": "7955",
        "domestic_passengers": "369468",
        "outbound_international": "1050",
        "outbound_international_1": "4559",
    }
    row.update(overrides)
    return {field: value for field, value in row.items() if value is not None}


def test_parse_months_converts_types_and_makes_distance_additive():
    row = parse_months(pd.DataFrame([api_row()])).iloc[0]

    assert row["month"] == pd.Timestamp("2026-08-01")
    assert row["passengers"] == 374027
    assert row["intl_departures"] == 1050
    assert row["flight_miles"] == pytest.approx(1748.5 * 9005)


def test_missing_international_fields_count_as_zero_when_the_totals_add_up():
    domestic_only = api_row(
        total_departures="7955",
        total_passengers="369468",
        outbound_international=None,
        outbound_international_1=None,
    )

    row = parse_months(pd.DataFrame([domestic_only])).iloc[0]

    assert row["intl_departures"] == 0
    assert row["intl_passengers"] == 0


def test_totals_that_do_not_add_up_stop_the_script():
    broken = api_row(total_departures="9999")

    with pytest.raises(ValueError):
        parse_months(pd.DataFrame([broken]))
