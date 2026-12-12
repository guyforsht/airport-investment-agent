"""Monthly T-100 traffic per origin airport, from the BTS open-data API.

Source: data.bts.gov, dataset r495-tyji ("AFF - T100 Segment Summary By Origin
Airport"), no API key. One row per airport per month from January 2019, all
carriers, passenger and cargo flights. "Total" means departures from the airport:
domestic plus outbound international. Passengers are departing passengers, so they
are about half of the "total passengers" an airport publishes, which counts arrivals too.

Run it to see the result:  python -m ingest.bts_airports
"""
import json
from urllib.parse import urlencode

import pandas as pd

from ingest.common import download_file

API_URL = "https://data.bts.gov/resource/r495-tyji.json"
FIRST_MONTH = "2019-01-01"  # 2019 is the pre-COVID baseline for growth
PAGE_SIZE = 50_000          # rows per request

# API field -> our column name. Only the fields we use.
FIELDS = {
    "reporting_month": "month",
    "origin_airport_code": "iata",
    "total_departures": "departures",
    "total_passengers": "passengers",
    "total_seats": "seats",
    "total_freight_lbs": "freight_lbs",
    "total_distance_flight_sm": "avg_flight_miles",
    "domestic_departures": "domestic_departures",
    "domestic_passengers": "domestic_passengers",
    "outbound_international": "intl_departures",
    "outbound_international_1": "intl_passengers",
}

OUTPUT_COLUMNS = [
    "month", "iata", "departures", "passengers", "seats", "freight_lbs",
    "flight_miles", "intl_departures", "intl_passengers",
]

def page_url(offset: int) -> str:
    """The API request for one page of rows, starting at row number `offset`.
    Every page must use the same sort order, or rows can move between pages and be
    skipped or repeated. (month, airport id) is unique, so the order is stable.
    """
    params = {
        "$select": ",".join(FIELDS),
        "$where": f"reporting_month >= '{FIRST_MONTH}'",
        "$order": "reporting_month, origin_airport_id",
        "$limit": PAGE_SIZE,
        "$offset": offset,
    }
    return f"{API_URL}?{urlencode(params)}"

def fetch_raw(refresh: bool = False) -> pd.DataFrame:
    """Download every page, or reuse the cached pages, and return the rows exactly as the API sent them."""
    rows = []
    offset = 0
    while True:
        path = download_file(page_url(offset), f"bts_t100_airports_{offset}.json", refresh)
        page = json.loads(path.read_text())
        rows.extend(page)
        if len(page) < PAGE_SIZE:  # a short page is the last one
            return pd.DataFrame(rows)
        offset += PAGE_SIZE

def check_totals_add_up(df: pd.DataFrame) -> None:
    """Stop if total departures or passengers differ from domestic + international in any row."""
    for kind in ("departures", "passengers"):
        mismatch = df[kind] != df[f"domestic_{kind}"] + df[f"intl_{kind}"]
        if mismatch.any():
            raise ValueError(f"{mismatch.sum()} rows where total {kind} != domestic + international")


def parse_months(raw: pd.DataFrame) -> pd.DataFrame:
    """A typed table: one row per airport per month, with additive quantities only.

    The API sends every number as text, and leaves a field out when it has no value.
    Average distance per flight is turned into total flight miles, so every column can
    be summed over any period. Ratios such as load factor and average distance are
    computed after summing, in core/metrics.py: a ratio of sums, not an average of monthly ratios.
    """
    # reindex instead of raw[...]: a field that is missing from every row becomes NaN, not a KeyError.
    df = raw.reindex(columns=list(FIELDS)).rename(columns=FIELDS)
    df["month"] = pd.to_datetime(df["month"])
    numeric = [column for column in df.columns if column not in ("month", "iata")]
    df[numeric] = df[numeric].apply(pd.to_numeric)

    # An airport with only domestic flights has no international fields, and the other
    # way round. Treat those as 0, then check that the totals add up, so a missing value
    # that is not really zero stops the script instead of becoming a wrong number.
    split = ["domestic_departures", "domestic_passengers", "intl_departures", "intl_passengers"]
    df[split] = df[split].fillna(0).astype("int64")
    check_totals_add_up(df)

    df["flight_miles"] = df["avg_flight_miles"] * df["departures"]
    return df[OUTPUT_COLUMNS]


def load_airport_months(refresh: bool = False) -> pd.DataFrame:
    """The full monthly table, from the API or from the cached pages."""
    return parse_months(fetch_raw(refresh))


if __name__ == "__main__":
    months = load_airport_months()
    print(
        f"{len(months):,} rows: {months['iata'].nunique():,} airports, "
        f"{months['month'].min():%b %Y} to {months['month'].max():%b %Y}\n"
    )
    sample = months[
        months["iata"].isin(["BOS", "SFO", "LAX", "SNA", "ANC"]) & (months["month"].dt.year == 2025)
    ]
    print("Calendar 2025, departing traffic:")
    print(sample.groupby("iata")[["departures", "passengers", "seats", "intl_departures"]].sum().to_string())
