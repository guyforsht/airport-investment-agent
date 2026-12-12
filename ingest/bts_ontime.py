"""BTS On-Time performance, from the TranStats PREZIP folder: one ZIP per month.

Every flight operated by the large US airlines that report on-time data, domestic only.
Reduced here to one row per airport per month, with additive counts and minutes.
Averages are taken over twelve months later, never over one month.

Departure side (the airport as origin): flights, cancellations, departures delayed
15 minutes or more, and taxi-out time (gate to take-off). A long taxi-out means a
queue for the runway.

Arrival side (the airport as destination): arrivals delayed 15 minutes or more, and
delay minutes by cause. NAS ("National Aviation System") delay covers heavy traffic
volume, airport operations, air traffic control and non-extreme weather: of the five
causes, the one closest to congestion.

Run it to see the result:  python -m ingest.bts_ontime
"""
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ingest.common import download_file, last_twelve_months

URL = (
    "https://www.transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
PARALLEL_DOWNLOADS = 6  # files downloaded at the same time

# BTS column -> our column, for the delay minutes by cause.
DELAY_CAUSES = {
    "CarrierDelay": "delay_carrier_min",
    "WeatherDelay": "delay_weather_min",
    "NASDelay": "delay_nas_min",
    "SecurityDelay": "delay_security_min",
    "LateAircraftDelay": "delay_late_aircraft_min",
}
COLUMNS = ["Origin", "Dest", "Cancelled", "DepDel15", "TaxiOut", "ArrDel15", *DELAY_CAUSES]


def read_month(path: Path) -> pd.DataFrame:
    """Read only the columns we use from one monthly ZIP (its CSV has about 110 columns)."""
    with zipfile.ZipFile(path) as archive:
        csv_name = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(csv_name) as csv_file:
            return pd.read_csv(csv_file, usecols=COLUMNS)


def summarize_month(flights: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """One row per airport for one month: departure-side and arrival-side totals.

    "count" skips missing values, which matters here: a cancelled flight never
    taxied, and a cancelled or diverted flight has no arrival status.
    """
    departures = flights.groupby("Origin").agg(
        departures=("Origin", "size"),
        cancelled=("Cancelled", "sum"),
        dep_delayed_15=("DepDel15", "sum"),
        dep_with_status=("DepDel15", "count"),
        taxi_out_minutes=("TaxiOut", "sum"),
        taxi_out_flights=("TaxiOut", "count"),
    )
    arrivals = flights.groupby("Dest").agg(
        arrivals=("Dest", "size"),
        arr_delayed_15=("ArrDel15", "sum"),
        arr_with_status=("ArrDel15", "count"),
        **{ours: (theirs, "sum") for theirs, ours in DELAY_CAUSES.items()},
    )
    # An airport can appear on only one side in a month; the other side's counts are then 0.
    table = departures.join(arrivals, how="outer").fillna(0).round().astype("int64")
    table = table.rename_axis("iata").reset_index()
    table.insert(0, "month", month)
    return table


def download_month(month: pd.Timestamp, refresh: bool = False) -> Path:
    """Download one month's ZIP into data/raw/, or reuse the saved copy."""
    url = URL.format(year=month.year, month=month.month)
    return download_file(url, f"ontime_{month:%Y_%m}.zip", refresh)


def load_ontime(months: list[pd.Timestamp], refresh: bool = False) -> pd.DataFrame:
    """Per-airport totals for each of the given months. Downloads about 30 MB per month.

    TranStats sends each connection only about 110 KB a second, so one file takes
    about five minutes. The files are downloaded side by side, which is several times faster.
    """
    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        paths = list(pool.map(lambda month: download_month(month, refresh), months))
    tables = [summarize_month(read_month(path), month) for path, month in zip(paths, months)]
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    from ingest import bts_airports

    months = last_twelve_months(bts_airports.load_airport_months()["month"].max())
    totals = load_ontime(months).groupby("iata").sum(numeric_only=True)
    sample = totals.loc[["LAX", "SNA", "SFO", "BOS", "ANC"]]
    print(f"{months[0]:%b %Y} to {months[-1]:%b %Y}, twelve-month totals turned into rates:")
    print(pd.DataFrame({
        "avg_taxi_out_min": sample["taxi_out_minutes"] / sample["taxi_out_flights"],
        "departures_delayed_15_pct": 100 * sample["dep_delayed_15"] / sample["dep_with_status"],
        "nas_share_of_delay_minutes_pct": 100 * sample["delay_nas_min"] / sample[list(DELAY_CAUSES.values())].sum(axis=1),
    }).round(1).to_string())
