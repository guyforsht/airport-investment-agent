"""Route-level T-100 Segment data (all carriers), from the TranStats download form.

There is no API for route-level data, so the script fills in and submits the same form
a person would use on the website. One download per year: TranStats
builds the file on request (about a minute) and returns a ZIP that holds one CSV.

Needed for the long-haul question: the distance of every route, and whether the
flights on it were passenger or all-cargo services.

Run it to see the result:  python -m ingest.bts_segments
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from ingest.common import RAW_DIR, last_twelve_months, save_bytes

# "T-100 Segment (All Carriers)". TranStats encodes the table id in the address: FMG.
FORM_URL = "https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FMG&QO_fu146_anzr=Nv4%20Pn44vr45"
DOWNLOAD_TIMEOUT_SECONDS = 600

# The columns to download. In the form, each one is a checkbox with the column's name.
FIELDS = [
    "YEAR", "MONTH", "ORIGIN", "DEST", "DISTANCE", "CLASS",
    "DEPARTURES_PERFORMED", "SEATS", "PASSENGERS", "FREIGHT",
]

# T-100 service classes: G (scheduled) and P (non-scheduled) are all-cargo flights.
# F and L carry passengers, and often cargo in the hold as well.
CARGO_CLASSES = {"G", "P"}


def form_payload(form_html: str, year: int) -> dict:
    """The data to send back with the form: the page's hidden fields, plus our choices.

    TranStats is an ASP.NET page. It accepts a submission only if it echoes back the
    hidden fields the page sent (__VIEWSTATE and others), so they are copied from the page.
    If the page no longer has the form or one of our columns, stop with a clear message.
    """
    form = BeautifulSoup(form_html, "html.parser").find("form", id="form1")
    if form is None:
        raise RuntimeError("TranStats download form not found: the page may have changed")
    payload = {field["name"]: field.get("value", "") for field in form.find_all("input", type="hidden")}

    available = {box["name"] for box in form.find_all("input", type="checkbox")}
    missing = [name for name in FIELDS if name not in available]
    if missing:
        raise RuntimeError(f"TranStats form no longer offers the columns {missing}")

    payload.update({name: "on" for name in FIELDS})  # "on" is how a browser sends a ticked checkbox
    payload.update({"cboGeography": "All", "cboYear": str(year), "cboPeriod": "All", "btnDownload": "Download"})
    return payload


def download_year(year: int, refresh: bool = False) -> Path:
    """Download one year as a ZIP into data/raw/, or reuse the saved copy.

    The current year is incomplete: pass refresh=True to pick up newly published months.
    """
    dest = RAW_DIR / f"t100_segment_{year}.zip"
    if dest.exists() and not refresh:
        return dest

    with requests.Session() as session:  # the session keeps the page's cookie for the submission
        page = session.get(FORM_URL, timeout=60)
        page.raise_for_status()
        response = session.post(FORM_URL, data=form_payload(page.text, year), timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()

    if not response.content.startswith(b"PK"):  # every ZIP file starts with the bytes "PK"
        raise RuntimeError(f"TranStats did not return a ZIP file for {year}: the form may have changed")
    save_bytes(dest, response.content)
    return dest


def read_year(path: Path) -> pd.DataFrame:
    """Read the CSV inside a downloaded ZIP."""
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(io.BytesIO(archive.read(archive.namelist()[0])))


def parse_segments(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per month, route and service (passenger or cargo), with additive totals.

    The file has one row per carrier and aircraft type on each route. They are summed,
    because the questions are about airports and routes, not airlines. Rows where no
    flight was actually performed are dropped. Distance is a property of the route,
    the same on all of its rows.
    """
    df = raw[raw["DEPARTURES_PERFORMED"] > 0].copy()
    df["month"] = pd.to_datetime({"year": df["YEAR"], "month": df["MONTH"], "day": 1})
    df["service"] = df["CLASS"].isin(CARGO_CLASSES).map({True: "cargo", False: "passenger"})
    grouped = (
        df.groupby(["month", "ORIGIN", "DEST", "service"], as_index=False)
        .agg(
            distance_miles=("DISTANCE", "max"),
            departures=("DEPARTURES_PERFORMED", "sum"),
            seats=("SEATS", "sum"),
            passengers=("PASSENGERS", "sum"),
            freight_lbs=("FREIGHT", "sum"),
        )
        .rename(columns={"ORIGIN": "origin", "DEST": "dest"})
    )
    counts = ["distance_miles", "departures", "seats", "passengers", "freight_lbs"]
    grouped[counts] = grouped[counts].round().astype("int64")
    return grouped


def load_segments(years: list[int], refresh: bool = False) -> pd.DataFrame:
    """All routes for the given years, one row per month, route and service."""
    return pd.concat(
        [parse_segments(read_year(download_year(year, refresh))) for year in years],
        ignore_index=True,
    )


if __name__ == "__main__":
    from ingest import bts_airports

    months = last_twelve_months(bts_airports.load_airport_months()["month"].max())
    routes = load_segments(sorted({month.year for month in months}))
    routes = routes[routes["month"].isin(months)]
    print(f"{len(routes):,} route-month rows, {months[0]:%b %Y} to {months[-1]:%b %Y}\n")

    anc = routes[routes["origin"] == "ANC"]
    # 932 miles = 1,500 km and 2,485 miles = 4,000 km: the EUROCONTROL distance bands.
    band = pd.cut(
        anc["distance_miles"], [0, 932, 2485, float("inf")],
        labels=["under 1,500 km", "1,500-4,000 km", "over 4,000 km"],
    )
    print("ANC departures by distance and service:")
    print(anc.groupby([band, "service"], observed=True)["departures"].sum().unstack().to_string())
