"""One command that runs every ingest script and builds data/airports.db.

    python -m ingest.build_db            # reuse the files already in data/raw/
    python -m ingest.build_db --refresh  # download everything again

The first run downloads about 400 MB and takes several minutes. Later runs read the cache.

Tables in data/airports.db:
    airports        one row per US airport with an IATA code (OurAirports)
    airport_months  T-100 traffic per airport per month, from January 2019
    route_months    T-100 traffic per route, month and service, last twelve months
    ontime_months   On-Time totals per airport per month, last twelve months
    sources         where each table came from, and the period it covers

The sources are joined on the IATA code. Codes that do not match the airport list are reported.
"""
import argparse
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from ingest import bts_airports, bts_ontime, bts_segments, ourairports
from ingest.common import DB_PATH, last_twelve_months


def unmatched_codes(airport_months: pd.DataFrame, airports: pd.DataFrame) -> pd.Series:
    """Passengers per T-100 airport code that has no row in the airport list, largest first."""
    missing = airport_months[~airport_months["iata"].isin(airports["iata"])]
    return missing.groupby("iata")["passengers"].sum().sort_values(ascending=False)


def describe(table_name: str, source: str, url: str, df: pd.DataFrame) -> dict:
    """One row of the sources table: what a table holds and where it came from."""
    has_months = "month" in df.columns
    return {
        "table_name": table_name,
        "source": source,
        "url": url,
        "rows": len(df),
        "first_month": f"{df['month'].min():%Y-%m}" if has_months else None,
        "last_month": f"{df['month'].max():%Y-%m}" if has_months else None,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_tables(tables: dict[str, pd.DataFrame]) -> None:
    """Replace every table in data/airports.db. Months are stored as text, such as "2026-08-01"."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        for name, df in tables.items():
            df = df.copy()
            if "month" in df.columns:
                df["month"] = df["month"].dt.strftime("%Y-%m-%d")
            df.to_sql(name, conn, if_exists="replace", index=False)
        conn.commit()


def build(refresh: bool = False) -> None:
    print("1/4 Airport list (OurAirports)")
    airports = ourairports.load_airports(refresh)

    print("2/4 T-100 per airport (data.bts.gov API)")
    airport_months = bts_airports.load_airport_months(refresh)
    months = last_twelve_months(airport_months["month"].max())
    print(f"    The last twelve months: {months[0]:%b %Y} to {months[-1]:%b %Y}")

    print("3/4 T-100 per route (TranStats form, about a minute per year)")
    routes = bts_segments.load_segments(sorted({month.year for month in months}), refresh)
    routes = routes[routes["month"].isin(months)].reset_index(drop=True)

    print("4/4 On-Time (TranStats PREZIP, one file per month)")
    ontime = bts_ontime.load_ontime(months, refresh)

    sources = pd.DataFrame([
        describe("airports", "OurAirports", ourairports.AIRPORTS_URL, airports),
        describe("airport_months", "BTS T-100 Segment Summary by Origin Airport", bts_airports.API_URL, airport_months),
        describe("route_months", "BTS T-100 Segment (All Carriers)", bts_segments.FORM_URL, routes),
        describe("ontime_months", "BTS Reporting Carrier On-Time Performance", bts_ontime.URL, ontime),
    ])
    write_tables({
        "airports": airports,
        "airport_months": airport_months,
        "route_months": routes,
        "ontime_months": ontime,
        "sources": sources,
    })
    print(f"\nWrote {DB_PATH}")
    print(sources[["table_name", "rows", "first_month", "last_month"]].to_string(index=False))

    recent = airport_months[airport_months["month"].isin(months)]
    missing = unmatched_codes(recent, airports)
    share = missing.sum() / recent["passengers"].sum()
    print(f"\n{len(missing)} T-100 codes are not in the airport list: {share:.2%} of passengers in the last twelve months.")
    print("Largest: " + ", ".join(f"{code} ({passengers:,})" for code, passengers in missing.head(8).items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build data/airports.db from the public sources.")
    parser.add_argument("--refresh", action="store_true", help="download everything again")
    build(parser.parse_args().refresh)
