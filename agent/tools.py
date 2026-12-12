"""The tools the model can call, and their JSON schemas.

Each tool is a plain function over the tables and the score. The model chooses the tool
and its arguments; the code computes every number. Every result says which period it
covers and where the data came from, so the answer can cite it. Numbers are rounded here
(counts to whole numbers, the rest to one decimal), so the model quotes them as they are.

Try the tools without the model:  python -m agent.tools
"""
import json

import pandas as pd

from core.metrics import (
    KM_PER_MILE, METRICS, airport_metrics, load_tables, route_distance_breakdown, study_months, top_routes,
)
from core.scoring import breakdown, largest_contribution, load_config, resolve_weights, score_airports, sensitivity

MAX_AIRPORTS = 8  # per get_airport_metrics call, to keep results short
MAX_ROWS = 30     # longest list a tool returns
WHOLE_NUMBER_UNITS = {"passengers", "flights", "seats", "feet", "runways"}


def rounded(value, unit: str | None = None, digits: int = 1):
    """A value ready for JSON: None when missing, a whole number for counts, else `digits` decimals."""
    if value is None or pd.isna(value):
        return None
    if unit in WHOLE_NUMBER_UNITS:
        return int(round(float(value)))
    return round(float(value), digits)


def percentile(value):
    return None if pd.isna(value) else int(round(float(value)))


def text(value):
    """A text value ready for JSON: None when missing. pandas reads an empty SQLite cell as NaN,
    and json.dumps would write NaN, which is not valid JSON."""
    return None if pd.isna(value) else value


def function_schema(name: str, description: str, properties: dict, required: tuple = ()) -> dict:
    """One tool in the OpenAI format, which Gemini, Groq and OpenRouter all accept."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)},
        },
    }


class Toolbox:
    """The data, loaded once, and the tools that read it."""

    def __init__(self, tables: dict[str, pd.DataFrame] | None = None, config: dict | None = None):
        self.config = config or load_config()
        self.tables = tables if tables is not None else load_tables()
        self.metrics = airport_metrics(self.tables, self.config)
        months = study_months(self.tables)
        # The month count is in the text so that "the latest 12 months" in an answer is backed by a
        # tool result: without it the number check flagged 12 in most answers (found by the evals).
        self.period = f"{months[0]:%B %Y} to {months[-1]:%B %Y} ({len(months)} months)"
        self.peer_count = int(self.metrics["in_peer_set"].sum())
        self.peer_threshold = self.config["peer_set"]["min_departing_passengers"]
        self.functions = {
            "find_airports": self.find_airports,
            "get_airport_metrics": self.get_airport_metrics,
            "rank_airports": self.rank_airports,
            "explain_score": self.explain_score,
            "route_distance_breakdown": self.route_distance_breakdown,
            "get_methodology": self.get_methodology,
        }
        self.schemas = self._schemas()

    def call(self, name: str, arguments: str | dict | None) -> dict:
        """Run one tool call from the model. A bad call returns an error the model can read and fix."""
        if name not in self.functions:
            return {"error": f"Unknown tool {name!r}. Tools: {list(self.functions)}"}
        try:
            kwargs = json.loads(arguments or "{}") if isinstance(arguments, str) else dict(arguments or {})
            return self.functions[name](**kwargs)
        except (ValueError, TypeError, KeyError) as error:  # a bad JSON string is a ValueError too
            return {"error": str(error)}

    # ---- helpers -------------------------------------------------------------------

    def _codes(self, airports: list[str] | str) -> list[str]:
        """Upper-case the codes, and check each one is an airport we have data for."""
        if isinstance(airports, str):
            airports = [airports]
        codes = [code.strip().upper() for code in airports]
        unknown = [code for code in codes if code not in self.metrics.index]
        if unknown:
            raise ValueError(
                f"No data for {unknown}: not an airport in the 50 states and DC with airline traffic "
                f"in {self.period}. Use find_airports to look up a code by name or city."
            )
        return codes

    def _filter(self, region: str | None = None, states: list[str] | None = None,
                airports: list[str] | None = None) -> pd.DataFrame:
        df = self.metrics
        if region:
            regions = self.config["regions"]
            key = region.strip().lower().replace(" ", "_")
            if key not in regions:
                raise ValueError(f"Unknown region {region!r}. Regions: {list(regions)}. Or pass a list of states.")
            df = df[df["state"].isin(regions[key])]
        if states:
            df = df[df["state"].isin([state.strip().upper() for state in states])]
        if airports:
            df = df[df.index.isin(self._codes(airports))]
        return df

    def _airport(self, code: str) -> dict:
        row = self.metrics.loc[code]
        return {"iata": code, "name": row["name"], "city": row["city"], "state": row["state"],
                "in_peer_set": bool(row["in_peer_set"])}

    def _national_ranks(self, scored: pd.DataFrame) -> dict[str, int]:
        peers = scored[self.metrics.loc[scored.index, "in_peer_set"] & scored["score"].notna()]
        return {code: rank for rank, code in enumerate(peers.index, start=1)}

    def _peer_note(self) -> str:
        return (f"Percentiles compare with the {self.peer_count} peer airports: US airports with at least "
                f"{self.peer_threshold:,} departing passengers in {self.period}.")

    # ---- the tools ----------------------------------------------------------------

    def find_airports(self, region: str | None = None, states: list[str] | None = None,
                      name_contains: str | None = None, min_passengers: int = 0) -> dict:
        df = self._filter(region, states)
        if name_contains:
            text = name_contains.strip().lower()
            in_name = df["name"].str.lower().str.contains(text, regex=False, na=False)
            in_city = df["city"].str.lower().str.contains(text, regex=False, na=False)
            df = df[in_name | in_city]
        df = df[df["passengers"] >= min_passengers].sort_values("passengers", ascending=False)
        return {
            "period": self.period,
            "source": "OurAirports (names and places), BTS T-100 (passengers)",
            "matches": len(df),
            "airports": [
                {**self._airport(code), "departing_passengers": rounded(df.at[code, "passengers"], "passengers")}
                for code in df.index[:MAX_ROWS]
            ],
            "note": "Largest first, by departing passengers. " + self._peer_note(),
        }

    def get_airport_metrics(self, airports: list[str], metrics: list[str] | None = None) -> dict:
        codes = self._codes(airports)
        if len(codes) > MAX_AIRPORTS:
            raise ValueError(f"At most {MAX_AIRPORTS} airports per call")
        names = metrics or list(METRICS)
        unknown = [name for name in names if name not in METRICS]
        if unknown:
            raise ValueError(f"Unknown metrics {unknown}. Metrics: {list(METRICS)}")

        scored = score_airports(self.metrics, self.config, resolve_weights(self.config))
        rows = []
        for code in codes:
            values = {name: rounded(self.metrics.at[code, name], METRICS[name][1]) for name in names}
            percentiles = {
                name: percentile(scored.at[code, f"{name}_pctile"])
                for name in names if f"{name}_pctile" in scored.columns
            }
            rows.append({**self._airport(code), "values": values, "percentile_vs_peers": percentiles})

        result = {
            "period": self.period,
            "definitions": {name: f"{METRICS[name][0]} [{METRICS[name][1]}], source: {METRICS[name][2]}" for name in names},
            "airports": rows,
            "note": self._peer_note() + " Percentiles are given for the metrics that count in the score.",
        }
        if len(rows) == 2:
            # Differences from the rounded values, so they match the numbers shown above.
            first, second = rows
            result["difference"] = {
                "description": f"{first['iata']} minus {second['iata']}, in each metric's unit",
                "values": {
                    name: round(first["values"][name] - second["values"][name], 1)
                    for name in names
                    if first["values"][name] is not None and second["values"][name] is not None
                },
            }
        return result

    def rank_airports(self, region: str | None = None, states: list[str] | None = None,
                      airports: list[str] | None = None, profile: str = "expansion",
                      weights: dict | None = None, top_n: int = 10, include_small: bool = False) -> dict:
        used = resolve_weights(self.config, profile, weights)
        scored = score_airports(self.metrics, self.config, used)
        national = self._national_ranks(scored)

        pool = self._filter(region, states, airports)
        small = pool[~pool["in_peer_set"]].sort_values("passengers", ascending=False)
        candidates = pool.index if include_small else pool.index[pool["in_peer_set"]]
        ranked = scored[scored.index.isin(candidates) & scored["score"].notna()]
        if ranked.empty:
            raise ValueError("No airport matches. Try include_small=true, or another region or list of states.")

        top_n = max(1, min(int(top_n), MAX_ROWS))
        ranking = []
        for rank, code in enumerate(ranked.index[:top_n], start=1):
            row = ranked.loc[code]
            largest = largest_contribution(row, used)
            ranking.append({
                "rank": rank,
                **self._airport(code),
                "score": rounded(row["score"]),
                "national_rank": national.get(code),
                "pillar_scores": {pillar: rounded(row[f"{pillar}_score"]) for pillar in self.config["pillars"]},
                # the pillar that drives the score: the most points, not always the highest pillar score
                "largest_contribution": largest and {"pillar": largest["pillar"], "points": rounded(largest["points"])},
                "departing_passengers": rounded(self.metrics.at[code, "passengers"], "passengers"),
                "low_confidence": bool(row["low_confidence"]),
                "missing_pillars": row["missing_pillars"],
            })

        settings = self.config["sensitivity"]
        if len(ranked) > settings["top_n"]:
            check = sensitivity(scored, used, list(ranked.index), settings["step"], settings["top_n"])
            robustness = {
                "description": (f"Each weight moved {settings['step'] * 100:.0f} points up and then down, "
                                "the other weights scaled to keep the total at 1, and the ranking redone."),
                "top": check["top"],
                "changes_tried": check["tried"],
                "top_unchanged_in": check["held"],
                "changes_each_stays_in_top": check["stays_in_top"],
                "changes_where_top_differs": [
                    {"change": change["change"], "top": change["top"]}
                    for change in check["changes"] if not change["same_airports"]
                ],
            }
        else:
            robustness = {"description": f"Not run: only {len(ranked)} airports were ranked."}

        return {
            "period": self.period,
            "profile": profile,
            "weights_used": {pillar: round(weight, 2) for pillar, weight in used.items()},
            "method": ("Score 0 to 100 = weighted sum of pillar scores. A pillar score is the average "
                       "percentile of its metrics. " + self._peer_note()),
            "airports_ranked": len(ranked),
            "ranking": ranking,
            "sensitivity": robustness,
            "left_out_below_peer_threshold": [] if include_small else [
                {"iata": code, "name": small.at[code, "name"],
                 "departing_passengers": rounded(small.at[code, "passengers"], "passengers")}
                for code in small.index[:15]
            ],
            "source": "BTS T-100, BTS On-Time, OurAirports",
        }

    def explain_score(self, airport: str, profile: str = "expansion", weights: dict | None = None) -> dict:
        code = self._codes([airport])[0]
        used = resolve_weights(self.config, profile, weights)
        scored = score_airports(self.metrics, self.config, used)
        parts = breakdown(scored, self.metrics, code, self.config, used)
        return {
            "period": self.period,
            "profile": profile,
            "airport": self._airport(code),
            "score": rounded(parts["score"]),
            "national_rank": self._national_ranks(scored).get(code),
            "of_peer_airports": self.peer_count,
            "low_confidence": parts["low_confidence"],
            "missing_pillars": parts["missing_pillars"],
            "pillars": [
                {
                    "pillar": pillar["pillar"],
                    "score": rounded(pillar["score"]),
                    "weight": round(pillar["weight"], 2),
                    "weight_used": round(pillar["weight_used"], 2),
                    "contribution": rounded(pillar["contribution"]),
                    "metrics": [
                        {"label": m["label"], "value": rounded(m["value"], m["unit"]), "unit": m["unit"],
                         "percentile": percentile(m["percentile"]), "source": m["source"]}
                        for m in pillar["metrics"]
                    ],
                }
                for pillar in parts["pillars"]
            ],
            "note": ("The contributions add up to the score, up to rounding. weight_used is the weight "
                     "after scaling up for missing pillars. " + self._peer_note()),
        }

    def route_distance_breakdown(self, airport: str, threshold_km: float | None = None) -> dict:
        code = self._codes([airport])[0]
        settings = self.config["long_haul"]
        default_miles = settings["threshold_km"] / KM_PER_MILE
        thresholds = [default_miles, settings["extra_threshold_miles"]]
        if threshold_km:
            thresholds.insert(0, float(threshold_km) / KM_PER_MILE)
        table = route_distance_breakdown(self.tables["route_months"], code, thresholds)
        longest = top_routes(self.tables["route_months"], code, min_miles=default_miles, n=6)
        return {
            "period": self.period,
            "source": "BTS T-100 Segment (all carriers), from TranStats",
            "airport": self._airport(code),
            "definitions": (
                f"Long-haul: a route longer than the threshold. {settings['threshold_km']:,} km is the long-haul "
                "boundary attributed to EUROCONTROL (found in secondary sources only); "
                f"{settings['extra_threshold_miles']:,} miles is shown as a second definition. 'cargo' means "
                "all-cargo flights (T-100 service classes G and P); passenger flights may carry cargo too."
            ),
            "shares": [
                {
                    "service": row["service"],
                    "threshold_km": rounded(row["threshold_km"], digits=0),
                    "threshold_miles": rounded(row["threshold_miles"], digits=0),
                    "departing_flights": rounded(row["departures"], "flights"),
                    "long_haul_flights": rounded(row["long_departures"], "flights"),
                    "long_haul_flights_pct": rounded(row["long_departures_pct"]),
                    "departing_passengers": rounded(row["passengers"], "passengers"),
                    "long_haul_passengers_pct": rounded(row["long_passengers_pct"]),
                }
                for _, row in table.iterrows()
            ],
            "top_long_haul_routes": [
                {"destination": row["dest"], "service": row["service"],
                 "distance_miles": rounded(row["distance_miles"], "flights"),
                 "flights": rounded(row["departures"], "flights"),
                 "passengers": rounded(row["passengers"], "passengers")}
                for _, row in longest.iterrows()
            ],
        }

    def get_methodology(self) -> dict:
        sources = self.tables["sources"]
        return {
            "period": self.period,
            "scope": ("Airports in the 50 US states and DC with airline traffic. Puerto Rico, Guam, the US "
                      "Virgin Islands and other territories are not included."),
            "peer_set": {"rule": f"at least {self.peer_threshold:,} departing passengers in the period",
                         "airports": self.peer_count},
            "pillars": {pillar: [f"{METRICS[name][0]} [{METRICS[name][1]}]" for name in names]
                        for pillar, names in self.config["pillars"].items()},
            "profiles": self.config["profiles"],
            "score": ("Each metric becomes a percentile against the peer set (the share of peers with the "
                      "same value or lower). A pillar is the average percentile of its metrics. The score "
                      "is the weighted sum of the pillars, 0 to 100."),
            "missing_data": ("A pillar with no data is left out for that airport, the other weights are "
                             "scaled up, and the airport is flagged low-confidence. Never filled with zero."),
            "sensitivity": (f"Each weight moved {self.config['sensitivity']['step'] * 100:.0f} points up and down; "
                            f"reports whether the top {self.config['sensitivity']['top_n']} stays the same."),
            "sources": [
                {"table": row["table_name"], "source": row["source"], "url": row["url"], "rows": int(row["rows"]),
                 "first_month": text(row["first_month"]), "last_month": text(row["last_month"])}
                for _, row in sources.iterrows()
            ],
            "limits": [
                "Historical data only, no live data: figures cover the period above.",
                "Passengers are departing (enplaned) passengers, about half of the total an airport publishes.",
                "Profitability (revenue, construction cost) and terminal size (gates, floor area) are not in "
                "the data; the score measures demand pressure as a proxy.",
                "On-Time data (taxi-out, delays) covers only the large US airlines, domestic flights.",
                "Growth is historical, against 2019 and against the year before; there is no forecast.",
                "Taxi-out uses April to October only, because de-icing in winter inflates it.",
            ],
        }

    # ---- schemas ------------------------------------------------------------------

    def _schemas(self) -> list[dict]:
        airports = {"type": "array", "items": {"type": "string"}, "description": "IATA codes, such as SFO or BOS"}
        region = {"type": "string", "enum": list(self.config["regions"]), "description": "A named region"}
        states = {"type": "array", "items": {"type": "string"}, "description": "Two-letter state codes, such as MA"}
        profile = {
            "type": "string", "enum": list(self.config["profiles"]),
            "description": "expansion: strong candidates for expansion or renovation. "
                           "unmet_demand: demand the airport struggles to serve.",
        }
        weights = {
            "type": "object",
            "properties": {pillar: {"type": "number"} for pillar in self.config["pillars"]},
            "description": "Optional changes to the profile's weights, such as {\"growth\": 0.5}. Pillars not "
                           "given keep the profile's weight; all are scaled to sum to 1.",
        }
        return [
            function_schema(
                "find_airports",
                "Look up airports by region, state, or part of the name or city. Returns codes and departing "
                "passengers, largest first. Use it only when you do not know an airport's IATA code. Do not "
                "call it before the other tools: rank_airports, get_airport_metrics and explain_score already "
                "return each airport's name, city and state, and rank_airports also lists its passengers.",
                {"region": region, "states": states,
                 "name_contains": {"type": "string", "description": "Part of the airport name or city"},
                 "min_passengers": {"type": "integer", "description": "Minimum departing passengers"}},
            ),
            function_schema(
                "get_airport_metrics",
                "Every metric for one or more airports (traffic, growth, load factor, runways, taxi-out, "
                "delays by cause), with percentiles against the peer set. With exactly two airports it also "
                "returns the differences. Use it to compare airports or to describe one.",
                {"airports": airports,
                 "metrics": {"type": "array", "items": {"type": "string", "enum": list(METRICS)},
                             "description": "Optional: only these metrics"}},
                required=("airports",),
            ),
            function_schema(
                "rank_airports",
                "Rank airports by score, with pillar scores, the pillar that adds the most points to each "
                "score (largest_contribution), low-confidence flags and a sensitivity check. "
                "Filter by region, states or a list of airports; with no filter, ranks the whole country.",
                {"region": region, "states": states, "airports": airports, "profile": profile, "weights": weights,
                 "top_n": {"type": "integer", "description": "How many to return (default 10)"},
                 "include_small": {"type": "boolean",
                                   "description": "Also rank airports below the peer-set threshold"}},
            ),
            function_schema(
                "explain_score",
                "Where one airport's score comes from: each pillar's score, weight and contribution, and "
                "each metric's value and percentile. Use it to explain why an airport ranks where it does.",
                {"airport": {"type": "string", "description": "IATA code"}, "profile": profile, "weights": weights},
                required=("airport",),
            ),
            function_schema(
                "route_distance_breakdown",
                "Share of an airport's departing flights and passengers on long-haul routes, for passenger "
                "flights, all-cargo flights and both, at the default thresholds, plus the busiest long-haul routes.",
                {"airport": {"type": "string", "description": "IATA code"},
                 "threshold_km": {"type": "number", "description": "Optional extra threshold, in km"}},
                required=("airport",),
            ),
            function_schema(
                "get_methodology",
                "How the score works, the weights, the peer set, the data sources and periods, and the known "
                "limits. Use it for questions about method, data or assumptions.",
                {},
            ),
        ]


if __name__ == "__main__":
    toolbox = Toolbox()
    examples = [
        ("find_airports", {"name_contains": "Los Angeles"}),
        ("get_airport_metrics", {"airports": ["LAX", "SNA"], "metrics": ["taxi_out_no_deicing_min", "nas_delay_min_per_arrival"]}),
        ("rank_airports", {"region": "new_england", "top_n": 5}),
        ("route_distance_breakdown", {"airport": "ANC"}),
        ("explain_score", {"airport": "SFO", "profile": "unmet_demand"}),
        ("get_airport_metrics", {"airports": ["XYZ"]}),
    ]
    for name, arguments in examples:
        print(f"\n=== {name}({arguments})")
        print(json.dumps(toolbox.call(name, json.dumps(arguments)), indent=1)[:1500])
