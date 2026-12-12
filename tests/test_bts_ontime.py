"""Tests for ingest/bts_ontime.py, on a few made-up flights (no download)."""
import numpy as np
import pandas as pd

from ingest.bts_ontime import summarize_month

MONTH = pd.Timestamp("2026-03-01")


def flight(cancelled=0.0, dep_delayed=0.0, taxi_out=10.0, arr_delayed=0.0, nas_minutes=np.nan) -> dict:
    """One SFO -> LAX flight. Missing values are NaN, as in the BTS file."""
    return {
        "Origin": "SFO", "Dest": "LAX", "Cancelled": cancelled, "DepDel15": dep_delayed,
        "TaxiOut": taxi_out, "ArrDel15": arr_delayed, "CarrierDelay": np.nan,
        "WeatherDelay": np.nan, "NASDelay": nas_minutes, "SecurityDelay": np.nan,
        "LateAircraftDelay": np.nan,
    }


def test_departure_side_and_arrival_side():
    flights = pd.DataFrame([
        flight(taxi_out=20),
        flight(dep_delayed=1, taxi_out=30, arr_delayed=1, nas_minutes=25),
        flight(cancelled=1, dep_delayed=np.nan, taxi_out=np.nan, arr_delayed=np.nan),
    ])
    table = summarize_month(flights, MONTH).set_index("iata")
    sfo, lax = table.loc["SFO"], table.loc["LAX"]

    assert sfo["departures"] == 3 and sfo["cancelled"] == 1
    # The cancelled flight never taxied and has no delay status, so it is not counted in them.
    assert sfo["taxi_out_minutes"] == 50 and sfo["taxi_out_flights"] == 2
    assert sfo["dep_delayed_15"] == 1 and sfo["dep_with_status"] == 2
    assert lax["arrivals"] == 3 and lax["arr_with_status"] == 2 and lax["arr_delayed_15"] == 1
    assert lax["delay_nas_min"] == 25
    # Each airport appears on one side only: the other side's counts are 0, not missing.
    assert sfo["arrivals"] == 0 and lax["departures"] == 0
    assert (table["month"] == MONTH).all()
