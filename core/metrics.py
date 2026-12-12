"""Metrics per airport, computed from the tables in data/airports.db.

Pure functions: tables in, numbers out. No model, no network. Every metric is a total
over twelve months, or a ratio of two such totals: a ratio of sums, never an average of
monthly ratios, so a quiet month does not count as much as a busy one.

Run it to see the result:  python -m core.metrics
"""
import sqlite3
from contextlib import closing

import pandas as pd

from ingest.bts_ontime import DELAY_CAUSES
from ingest.common import DB_PATH, last_twelve_months

TABLES = ["airports", "airport_months", "route_months", "ontime_months", "sources"]

# Airport codes the BTS changed during the twelve months: old code -> new code. Palm Beach moved
# from PBI to DJT in August 2026. The T-100 airport table already uses DJT for every month, but the
# route and On-Time tables keep PBI for the months before, which would leave DJT with one month.
CODE_CHANGES = {"PBI": "DJT"}
KM_PER_MILE = 1.609344

T100 = "BTS T-100"
ONTIME = "BTS On-Time"
OURAIRPORTS = "OurAirports"

# Every metric: name -> (label, unit, source). The tools show these next to each value.
METRICS = {
    "passengers": ("Departing passengers, last twelve months", "passengers", T100),
    "departures": ("Departing flights, last twelve months", "flights", T100),
    "seats": ("Departing seats, last twelve months", "seats", T100),
    "passengers_2019": ("Departing passengers, calendar 2019", "passengers", T100),
    "passengers_year_before": ("Departing passengers, the twelve months before", "passengers", T100),
    "growth_vs_2019_pct": ("Change in departing passengers since 2019", "%", T100),
    "growth_last_year_pct": ("Change in departing passengers over the last year", "%", T100),
    "load_factor_pct": ("Share of seats filled (load factor)", "%", T100),
    "intl_passenger_share_pct": ("Share of departing passengers on international flights", "%", T100),
    "runways": ("Runways", "runways", OURAIRPORTS),
    "longest_runway_ft": ("Longest runway", "feet", OURAIRPORTS),
    "daily_departures_per_runway": ("Departing flights per day per runway", "flights", f"{T100}, {OURAIRPORTS}"),
    "ontime_departures": ("Departing flights in the On-Time data", "flights", ONTIME),
    "ontime_coverage_pct": ("Share of T-100 departures that are in the On-Time data", "%", f"{ONTIME}, {T100}"),
    "avg_taxi_out_min": ("Average taxi-out time, gate to take-off, all twelve months", "minutes", ONTIME),
    "taxi_out_no_deicing_min": ("Average taxi-out time, gate to take-off, April to October (no de-icing)", "minutes", ONTIME),
    "departures_delayed_15_pct": ("Departures 15 minutes or more late", "%", ONTIME),
    "cancelled_pct": ("Departures cancelled", "%", ONTIME),
    "nas_delay_min_per_arrival": ("NAS delay per arriving flight (traffic volume, air traffic control, airport operations)", "minutes", ONTIME),
    "nas_share_of_delay_pct": ("Share of delay minutes caused by NAS", "%", ONTIME),
    "weather_share_of_delay_pct": ("Share of delay minutes caused by extreme weather", "%", ONTIME),
}


def load_tables() -> dict[str, pd.DataFrame]:
    """Every table in data/airports.db, with the month columns read as dates."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found. Build it first:  python -m ingest.build_db")
    with closing(sqlite3.connect(DB_PATH)) as conn:
        tables = {name: pd.read_sql(f"SELECT * FROM {name}", conn) for name in TABLES}
    for df in tables.values():
        if "month" in df.columns:
            df["month"] = pd.to_datetime(df["month"])
    return merge_code_changes(tables)


def merge_code_changes(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Count an airport's old code as its new one in the route and On-Time tables (CODE_CHANGES)."""
    tables["ontime_months"]["iata"] = tables["ontime_months"]["iata"].replace(CODE_CHANGES)
    for column in ["origin", "dest"]:
        tables["route_months"][column] = tables["route_months"][column].replace(CODE_CHANGES)
    return tables


def study_months(tables: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    """The twelve months every metric covers: the twelve ending with the latest T-100 month."""
    return last_twelve_months(tables["airport_months"]["month"].max())


def percent(part: pd.Series, whole: pd.Series) -> pd.Series:
    """100 * part / whole. Empty (NaN) where whole is 0 or missing, instead of an error or infinity."""
    return 100 * part / whole.where(whole > 0)


def traffic_metrics(airport_months: pd.DataFrame, months: list[pd.Timestamp]) -> pd.DataFrame:
    """Demand, growth and seat metrics per airport, from T-100."""
    def totals(period) -> pd.DataFrame:
        rows = airport_months[airport_months["month"].isin(period)]
        return rows.groupby("iata")[["passengers", "departures", "seats", "intl_passengers"]].sum()

    recent = totals(months)
    year_before = totals([month - pd.DateOffset(years=1) for month in months])
    year_2019 = totals(pd.date_range("2019-01-01", periods=12, freq="MS"))

    out = recent[["passengers", "departures", "seats"]].copy()
    # reindex: an airport with no traffic in 2019 or the year before gets NaN there, so no growth.
    out["passengers_2019"] = year_2019["passengers"].reindex(out.index)
    out["passengers_year_before"] = year_before["passengers"].reindex(out.index)
    out["growth_vs_2019_pct"] = percent(out["passengers"] - out["passengers_2019"], out["passengers_2019"])
    out["growth_last_year_pct"] = percent(
        out["passengers"] - out["passengers_year_before"], out["passengers_year_before"]
    )
    out["load_factor_pct"] = percent(recent["passengers"], recent["seats"])
    out["intl_passenger_share_pct"] = percent(recent["intl_passengers"], recent["passengers"])
    return out


def ontime_metrics(ontime_months: pd.DataFrame, months: list[pd.Timestamp], settings: dict) -> pd.DataFrame:
    """Congestion metrics per airport, from On-Time.

    With fewer than settings["min_departures"] flights in the twelve months, the averages
    would move a lot with a few flights, so they are left empty: missing, not zero.
    """
    rows = ontime_months[ontime_months["month"].isin(months)]
    totals = rows.groupby("iata").sum(numeric_only=True)
    out = pd.DataFrame(index=totals.index)
    out["ontime_departures"] = totals["departures"]
    out["avg_taxi_out_min"] = totals["taxi_out_minutes"] / totals["taxi_out_flights"].where(totals["taxi_out_flights"] > 0)
    no_deicing = rows[rows["month"].dt.month.isin(settings["no_deicing_months"])].groupby("iata").sum(numeric_only=True)
    out["taxi_out_no_deicing_min"] = (
        no_deicing["taxi_out_minutes"] / no_deicing["taxi_out_flights"].where(no_deicing["taxi_out_flights"] > 0)
    ).reindex(out.index)
    out["departures_delayed_15_pct"] = percent(totals["dep_delayed_15"], totals["dep_with_status"])
    out["cancelled_pct"] = percent(totals["cancelled"], totals["departures"])
    out["nas_delay_min_per_arrival"] = totals["delay_nas_min"] / totals["arr_with_status"].where(totals["arr_with_status"] > 0)
    delay_minutes = totals[list(DELAY_CAUSES.values())].sum(axis=1)
    out["nas_share_of_delay_pct"] = percent(totals["delay_nas_min"], delay_minutes)
    out["weather_share_of_delay_pct"] = percent(totals["delay_weather_min"], delay_minutes)

    too_few = out["ontime_departures"] < settings["min_departures"]
    out.loc[too_few, out.columns.drop("ontime_departures")] = float("nan")
    return out


def airport_metrics(tables: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    """One row per airport in the list that had T-100 traffic in the twelve months, every metric as a column."""
    months = study_months(tables)
    airports = tables["airports"].set_index("iata")[["name", "city", "state", "runways", "longest_runway_ft"]]
    traffic = traffic_metrics(tables["airport_months"], months)
    ontime = ontime_metrics(tables["ontime_months"], months, config["ontime"])

    # inner join: only airports that are in the list (50 states and DC) and have traffic.
    out = airports.join(traffic, how="inner").join(ontime, how="left")
    days = (months[-1] + pd.DateOffset(months=1) - months[0]).days
    out["daily_departures_per_runway"] = out["departures"] / days / out["runways"].where(out["runways"] > 0)
    out["ontime_coverage_pct"] = percent(out["ontime_departures"], out["departures"])
    out["in_peer_set"] = out["passengers"] >= config["peer_set"]["min_departing_passengers"]
    return out


def route_distance_breakdown(route_months: pd.DataFrame, iata: str, thresholds_miles: list[float]) -> pd.DataFrame:
    """For one airport: the share of departing flights and passengers on routes longer than
    each threshold, for passenger flights, cargo flights, and all flights together."""
    routes = route_months[route_months["origin"] == iata]
    rows = []
    for service, group in [("all", routes), *routes.groupby("service")]:
        flights, passengers = group["departures"].sum(), group["passengers"].sum()
        for threshold in thresholds_miles:
            longer = group[group["distance_miles"] > threshold]
            rows.append({
                "service": service,
                "threshold_miles": threshold,
                "threshold_km": threshold * KM_PER_MILE,
                "departures": flights,
                "long_departures": longer["departures"].sum(),
                "long_departures_pct": 100 * longer["departures"].sum() / flights if flights else float("nan"),
                "passengers": passengers,
                "long_passengers_pct": 100 * longer["passengers"].sum() / passengers if passengers else float("nan"),
            })
    return pd.DataFrame(rows)


def top_routes(route_months: pd.DataFrame, iata: str, min_miles: float = 0, n: int = 5) -> pd.DataFrame:
    """The destinations with the most departing flights from one airport, on routes longer than min_miles."""
    routes = route_months[(route_months["origin"] == iata) & (route_months["distance_miles"] > min_miles)]
    return (
        routes.groupby(["dest", "service"], as_index=False)
        .agg(distance_miles=("distance_miles", "max"), departures=("departures", "sum"), passengers=("passengers", "sum"))
        .sort_values("departures", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    from core.scoring import load_config

    config = load_config()
    tables = load_tables()
    months = study_months(tables)
    metrics = airport_metrics(tables, config)
    print(f"{len(metrics):,} airports, {metrics['in_peer_set'].sum()} in the peer set, {months[0]:%b %Y} to {months[-1]:%b %Y}\n")

    columns = ["passengers", "growth_vs_2019_pct", "load_factor_pct", "daily_departures_per_runway",
               "avg_taxi_out_min", "taxi_out_no_deicing_min", "nas_delay_min_per_arrival", "nas_share_of_delay_pct"]
    print(metrics.loc[["BOS", "LAX", "SNA", "SFO", "ANC"], columns].round(1).to_string())

    threshold = config["long_haul"]["threshold_km"] / KM_PER_MILE
    print("\nANC, flights longer than 4,000 km and 3,000 miles:")
    breakdown = route_distance_breakdown(tables["route_months"], "ANC", [threshold, config["long_haul"]["extra_threshold_miles"]])
    print(breakdown.round(1).to_string(index=False))
