"""The list of US airports and their runways, from OurAirports (public domain, updated daily).

Gives each airport its codes, name, city, state and location, plus two capacity
facts: how many open runways it has, and how long the longest one is.

Run it to see the result:  python -m ingest.ourairports
"""
import pandas as pd

from ingest.common import download_file

AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
RUNWAYS_URL = "https://davidmegginson.github.io/ourairports-data/runways.csv"

# Airport types that can have airline service. Leaves out heliports,
# seaplane bases, balloon ports and closed airports.
AIRPORT_TYPES = {"large_airport", "medium_airport", "small_airport"}

# Used only by the demo at the bottom. The regions the agent uses are in config/scoring.yaml.
NEW_ENGLAND = ["ME", "NH", "VT", "MA", "RI", "CT"]


def read_ourairports_csv(path) -> pd.DataFrame:
    """Read an OurAirports CSV file. Only empty cells count as missing values.

    By default pandas also reads the text "NA" as missing, and in OurAirports
    "NA" is Namibia's country code. keep_default_na=False turns that off.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def parse_airports(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep US airports that have an IATA code, with the columns we use.

    iso_country "US" covers the 50 states and DC. Territories such as Puerto Rico
    have their own country code in OurAirports, so they are left out.
    The IATA code is the key that joins every other source to this table.
    """
    us = raw[
        (raw["iso_country"] == "US")
        & raw["type"].isin(AIRPORT_TYPES)
        & raw["iata_code"].notna()
    ]
    return pd.DataFrame({
        "iata": us["iata_code"],
        "ident": us["ident"],  # OurAirports' own id, used to attach the runways
        "name": us["name"],
        "city": us["municipality"],
        "state": us["iso_region"].str.removeprefix("US-"),
        "latitude": us["latitude_deg"],
        "longitude": us["longitude_deg"],
        "airport_type": us["type"],
        "scheduled_service": us["scheduled_service"] == "yes",
    }).reset_index(drop=True)


def summarize_runways(raw: pd.DataFrame) -> pd.DataFrame:
    """Count each airport's open runways and find its longest one.

    OurAirports lists helipads as runways, with idents such as "H1".
    They are left out, because they add no airline capacity.
    """
    is_helipad = raw["le_ident"].fillna("").str.startswith("H")
    open_runways = raw[(raw["closed"] == 0) & ~is_helipad]
    return (
        open_runways.groupby("airport_ident")
        .agg(runways=("le_ident", "size"), longest_runway_ft=("length_ft", "max"))
        .reset_index()
        .rename(columns={"airport_ident": "ident"})
    )

def load_airports(refresh: bool = False) -> pd.DataFrame:
    """Download both files (or reuse the cached copies) and return one row per airport."""
    airports = parse_airports(
        read_ourairports_csv(download_file(AIRPORTS_URL, "ourairports_airports.csv", refresh))
    )
    runways = summarize_runways(
        read_ourairports_csv(download_file(RUNWAYS_URL, "ourairports_runways.csv", refresh))
    )
    merged = airports.merge(runways, on="ident", how="left")
    # An airport with no runway rows has an unknown runway count, not zero runways.
    # The nullable Int64 type keeps it as <NA> instead of turning it into 0.
    merged["runways"] = merged["runways"].astype("Int64")
    return merged


if __name__ == "__main__":
    airports = load_airports()
    print(f"{len(airports)} US airports with an IATA code, in {airports['state'].nunique()} states (DC counted as one)\n")
    new_england = airports[airports["state"].isin(NEW_ENGLAND) & airports["scheduled_service"]]
    print("New England airports marked with scheduled service:")
    print(new_england[["iata", "name", "city", "state", "runways", "longest_runway_ft"]].to_string(index=False))
