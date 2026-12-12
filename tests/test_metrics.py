"""Tests for core/metrics.py, on made-up tables (no database)."""
import math

import pandas as pd
import pytest

from core.metrics import merge_code_changes, ontime_metrics, route_distance_breakdown, traffic_metrics
from ingest.common import last_twelve_months

MONTHS = last_twelve_months(pd.Timestamp("2026-08-01"))  # Sep 2025 to Aug 2026


def traffic_row(month: str, iata: str, passengers: int, seats: int) -> dict:
    return {"month": pd.Timestamp(month), "iata": iata, "passengers": passengers, "seats": seats,
            "departures": 10, "intl_passengers": 0}


def test_load_factor_is_a_ratio_of_sums_and_growth_uses_2019():
    airport_months = pd.DataFrame([
        traffic_row("2019-06-01", "AAA", 200, 400),
        traffic_row("2025-09-01", "AAA", 100, 200),  # a quiet month, half full
        traffic_row("2026-07-01", "AAA", 300, 300),  # a busy month, full
        traffic_row("2026-07-01", "NEW", 50, 100),   # no traffic in 2019
    ])
    out = traffic_metrics(airport_months, MONTHS)
    assert out.at["AAA", "passengers"] == 400
    assert out.at["AAA", "load_factor_pct"] == 80   # 400 / 500, not the average of 50% and 100%
    assert out.at["AAA", "growth_vs_2019_pct"] == 100
    assert math.isnan(out.at["NEW", "growth_vs_2019_pct"])  # no base year: no growth, not infinity


def ontime_row(month: str, departures: int, taxi_minutes: int) -> dict:
    """One airport-month of On-Time totals, where every flight taxied and has a status."""
    return {
        "month": pd.Timestamp(month), "iata": "AAA", "departures": departures, "cancelled": 0,
        "dep_delayed_15": 0, "dep_with_status": departures, "taxi_out_minutes": taxi_minutes,
        "taxi_out_flights": departures, "arrivals": departures, "arr_delayed_15": 0,
        "arr_with_status": departures, "delay_carrier_min": 0, "delay_weather_min": 0,
        "delay_nas_min": 2 * departures, "delay_security_min": 0, "delay_late_aircraft_min": 0,
    }


def test_taxi_out_without_deicing_uses_the_warm_months():
    ontime = pd.DataFrame([
        ontime_row("2026-01-01", 500, 500 * 30),  # January: 30 minutes, with de-icing
        ontime_row("2026-07-01", 500, 500 * 15),  # July: 15 minutes
    ])
    out = ontime_metrics(ontime, MONTHS, {"min_departures": 100, "no_deicing_months": [4, 5, 6, 7, 8, 9, 10]})
    assert out.at["AAA", "avg_taxi_out_min"] == pytest.approx(22.5)
    assert out.at["AAA", "taxi_out_no_deicing_min"] == pytest.approx(15)
    assert out.at["AAA", "nas_delay_min_per_arrival"] == pytest.approx(2)


def test_too_few_ontime_flights_leave_the_metrics_empty():
    ontime = pd.DataFrame([ontime_row("2026-07-01", 50, 50 * 15)])
    out = ontime_metrics(ontime, MONTHS, {"min_departures": 100, "no_deicing_months": [7]})
    assert out.at["AAA", "ontime_departures"] == 50
    assert math.isnan(out.at["AAA", "avg_taxi_out_min"])
    assert math.isnan(out.at["AAA", "taxi_out_no_deicing_min"])


def test_long_haul_share_by_service():
    routes = pd.DataFrame([
        {"origin": "ANC", "dest": "SEA", "service": "passenger", "distance_miles": 1448, "departures": 90, "passengers": 9000},
        {"origin": "ANC", "dest": "ORD", "service": "passenger", "distance_miles": 2846, "departures": 10, "passengers": 1000},
        {"origin": "ANC", "dest": "HKG", "service": "cargo", "distance_miles": 5065, "departures": 100, "passengers": 0},
    ])
    out = route_distance_breakdown(routes, "ANC", [2485]).set_index("service")
    assert out.at["all", "long_departures_pct"] == pytest.approx(55)        # 110 of 200 flights
    assert out.at["passenger", "long_departures_pct"] == pytest.approx(10)  # 10 of 100
    assert out.at["passenger", "long_passengers_pct"] == pytest.approx(10)
    assert out.at["cargo", "long_departures_pct"] == pytest.approx(100)
    assert math.isnan(out.at["cargo", "long_passengers_pct"])               # no passengers: no share


def test_an_old_airport_code_counts_as_the_new_one():
    tables = {
        "ontime_months": pd.DataFrame({"month": MONTHS[-2:], "iata": ["PBI", "DJT"], "departures": [100, 90]}),
        "route_months": pd.DataFrame({"month": MONTHS[-2:], "origin": ["PBI", "DJT"], "dest": ["BOS", "PBI"]}),
    }
    merged = merge_code_changes(tables)
    assert list(merged["ontime_months"]["iata"]) == ["DJT", "DJT"]
    assert list(merged["route_months"]["origin"]) == ["DJT", "DJT"]
    assert list(merged["route_months"]["dest"]) == ["BOS", "DJT"]
