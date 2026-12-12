"""The chat UI in the browser:  streamlit run app.py

A thin layer over agent.ask(), like cli.py. It keeps the conversation in the browser session,
shows each answer, and under it the tool calls and the tables they returned. The tables come
straight from the tool results, so they show the code's numbers, not the model's words.

The table functions are plain functions (a tool result in, tables out), tested in
tests/test_app.py. The Streamlit part runs only through main().
"""
import re
from datetime import datetime
from html import escape
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAIError

from agent.agent import ask
from agent.llm import LLM
from agent.tools import Toolbox
from core.metrics import METRICS
from core.scoring import load_config
from report import conversation_pdf

TITLE = "Airport Investment Agent"
EXAMPLES = [  # the four questions from the assignment
    "Which airports in New England are strong candidates for terminal expansion?",
    "Compare LA and Santa Ana airport congestion levels.",
    "What is the percentage of long haul flights out of Anchorage airport?",
    "What is the unmet flight demand in SFO airport and why?",
]
WAIT_MESSAGE = "Looking up the data and checking every number. This takes about a minute."
STYLE = Path(__file__).parent / "assets" / "glass.css"  # the glass look; the theme is in .streamlit/config.toml

Tables = list[tuple[str, pd.DataFrame]]  # (caption, table) pairs, in the order to show them


# ---- tables from tool results ---------------------------------------------------------

def title(name: str) -> str:
    """capacity_pressure -> Capacity pressure"""
    return name.replace("_", " ").capitalize()


def metric_label(name: str) -> str:
    """A metric's label with its unit, e.g. 'Share of seats filled (load factor) [%]'."""
    label, unit, _source = METRICS.get(name, (name, "", ""))
    return f"{label} [{unit}]" if unit else label


def percent(weight: float | None) -> int | None:
    """A weight as whole percent (0.4 -> 40), so the tables show 40 and not 0.4."""
    return None if weight is None else int(round(weight * 100))


def find_tables(result: dict) -> Tables:
    table = pd.DataFrame([{
        "Airport": item["iata"], "Name": item["name"], "City": item["city"], "State": item["state"],
        "Departing passengers": item["departing_passengers"], "In peer set": item["in_peer_set"],
    } for item in result["airports"]])
    return [(f"Airports found: {result['matches']}", table)]


def rank_tables(result: dict) -> Tables:
    ranking = pd.DataFrame([{
        "Rank": item["rank"], "Airport": item["iata"], "Name": item["name"], "State": item["state"],
        "Score": item["score"], "National rank": item["national_rank"],
        **{title(pillar): score for pillar, score in item["pillar_scores"].items()},
        "Departing passengers": item["departing_passengers"],
        "Missing data": ", ".join(title(pillar) for pillar in item["missing_pillars"]),
    } for item in result["ranking"]])
    weights = ", ".join(f"{title(p)} {percent(w)}%" for p, w in result["weights_used"].items())
    tables = [(f"Ranking, {result['profile']} profile ({weights}), period {result['period']}", ranking)]

    check = result["sensitivity"]
    if "top" in check:  # not run when too few airports were ranked
        rows = [{"Weights": "As scored", "Top 3": ", ".join(check["top"])}]
        rows += [{"Weights": change["change"], "Top 3": ", ".join(change["top"])}
                 for change in check["changes_where_top_differs"]]
        tables.append((f"Sensitivity: the top 3 stayed the same in {check['top_unchanged_in']} of "
                       f"{check['changes_tried']} weight changes. The changes that moved it:", pd.DataFrame(rows)))

    left_out = result.get("left_out_below_peer_threshold") or []
    if left_out:
        table = pd.DataFrame([{"Airport": item["iata"], "Name": item["name"],
                               "Departing passengers": item["departing_passengers"]} for item in left_out])
        tables.append(("Left out of the ranking: below the peer-set threshold", table))
    return tables


def metrics_tables(result: dict) -> Tables:
    airports = result["airports"]
    names = list(airports[0]["values"])
    difference = result.get("difference")
    rows = []
    for name in names:
        row = {"Metric": metric_label(name)}
        for airport in airports:
            row[airport["iata"]] = airport["values"][name]
            row[f"{airport['iata']} percentile"] = airport.get("percentile_vs_peers", {}).get(name)
        if difference:
            # "LAX minus SNA, in each metric's unit" -> "LAX minus SNA"
            row[difference["description"].split(",")[0]] = difference["values"].get(name)
        rows.append(row)
    codes = ", ".join(airport["iata"] for airport in airports)
    # dtype=object: a column mixes counts and decimals, and pandas would turn 190107 into 190107.0
    return [(f"Metrics for {codes}, period {result['period']}. Percentiles are against the peer set.",
             pd.DataFrame(rows, dtype=object))]


def explain_tables(result: dict) -> Tables:
    pillars = pd.DataFrame([{
        "Pillar": title(pillar["pillar"]), "Pillar score": pillar["score"],
        "Weight %": percent(pillar["weight_used"]), "Contribution": pillar["contribution"],
    } for pillar in result["pillars"]])
    metrics = pd.DataFrame([{
        "Pillar": title(pillar["pillar"]), "Metric": metric["label"], "Value": metric["value"],
        "Unit": metric["unit"], "Percentile": metric["percentile"], "Source": metric["source"],
    } for pillar in result["pillars"] for metric in pillar["metrics"]], dtype=object)  # as in metrics_tables
    airport = result["airport"]["iata"]
    return [
        (f"{airport}: score {result['score']}, national rank {result['national_rank']} of "
         f"{result['of_peer_airports']} ({result['profile']} profile). The contributions add up to the score.", pillars),
        ("The metrics behind each pillar", metrics),
    ]


def route_tables(result: dict) -> Tables:
    shares = pd.DataFrame([{
        "Service": share["service"],
        "Long-haul threshold": f"{share['threshold_miles']:,.0f} mi / {share['threshold_km']:,.0f} km",
        "Departing flights": share["departing_flights"], "Long-haul flights": share["long_haul_flights"],
        "Long-haul % of flights": share["long_haul_flights_pct"],
        "Long-haul % of passengers": share["long_haul_passengers_pct"],
    } for share in result["shares"]])
    airport = result["airport"]["iata"]
    tables = [(f"{airport}: long-haul share by service, period {result['period']}", shares)]
    routes = result.get("top_long_haul_routes") or []
    if routes:
        table = pd.DataFrame([{
            "Destination": route["destination"], "Service": route["service"],
            "Distance (miles)": route["distance_miles"], "Flights": route["flights"],
            "Passengers": route["passengers"],
        } for route in routes])
        tables.append((f"{airport}: busiest long-haul routes", table))
    return tables


def methodology_tables(result: dict) -> Tables:
    profiles = result["profiles"]
    pillars = list(next(iter(profiles.values())))
    table = pd.DataFrame([{"Pillar": title(pillar), **{f"{name} %": percent(weights.get(pillar))
                                                       for name, weights in profiles.items()}}
                          for pillar in pillars])
    return [("Weight profiles", table)]


TABLE_BUILDERS = {
    "find_airports": find_tables,
    "rank_airports": rank_tables,
    "get_airport_metrics": metrics_tables,
    "explain_score": explain_tables,
    "route_distance_breakdown": route_tables,
    "get_methodology": methodology_tables,
}


def result_tables(name: str, result: dict) -> Tables:
    """The tables to show for one tool result. None for an error or a tool without tables."""
    if "error" in result or name not in TABLE_BUILDERS:
        return []
    return TABLE_BUILDERS[name](result)


def rank_change(before: int | None, after: int) -> str:
    """How far an airport moved: '▲ 2' up two places, '▼ 1' down one, '–' no change, 'new' from outside the list."""
    if before is None:
        return "new"
    if before == after:
        return "–"
    return f"▲ {before - after}" if before > after else f"▼ {after - before}"


def whatif_table(base: dict, new: dict, top_n: int = 10) -> pd.DataFrame:
    """The ranking under the user's weights, with each airport's move against the profile's own weights."""
    before = {item["iata"]: item["rank"] for item in base["ranking"]}
    return pd.DataFrame([{
        "Rank": item["rank"], "Move": rank_change(before.get(item["iata"]), item["rank"]),
        "Airport": item["iata"], "Name": item["name"], "State": item["state"], "Score": item["score"],
        **{title(pillar): score for pillar, score in item["pillar_scores"].items()},
        "Missing data": ", ".join(title(pillar) for pillar in item["missing_pillars"]),
    } for item in new["ranking"][:top_n]])


WHATIF_MAIN = ["Rank", "Move", "Airport", "Name", "Score"]  # what the What if window shows first


def split_whatif(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The What if table in two: the five columns that say who moved, and the pillar scores behind
    them, which the window folds away so the first view is not a wall of numbers."""
    details = ["Airport"] + [column for column in table.columns if column not in WHATIF_MAIN + ["State"]]
    return table[WHATIF_MAIN], table[details]


PROFILE_USE = {"expansion": "strong candidates for expansion", "unmet_demand": "unmet demand"}

WHATIF_ILLUSTRATION = ("**For illustration.** The table shows how a change in the weights can move the ranking; "
                       "it is not a recommendation. Before drawing a conclusion about an airport, ask the agent: "
                       "its answer brings together the score, the metrics behind it, the sensitivity check and "
                       "the limits of the data.")

WHATIF_NOTE = ("Changing the default weights changes the scores, and can change the ranking: the result shows "
               "your view, not the default method. The chat keeps the default weights; to use others there, "
               "ask in words, for example \"give congestion 50%\".")


def whatif_intro(period: str) -> str:
    """What the What if window does and what it gives: at its top."""
    return ("**Weigh the score by your own view.** The investment score adds up four pillars: demand size, "
            "growth, capacity pressure and congestion. The default weights are one view of what matters: one "
            "investor may care most about how full the airport is today, another about congestion. Set the "
            "weights to yours, and the ranking is recomputed at once, in code, from the same "
            f"{period} of data the agent uses, with no model call.")


def pillar_help(config: dict, pillar: str) -> str:
    """What a pillar measures, from the metrics it is built of: the tooltip of its slider."""
    labels = [METRICS[name][0] for name in config["pillars"][pillar]]
    return f"Measures: {'; '.join(labels)}. Higher values mean more pressure."


def profile_help(config: dict) -> str:
    """Each profile's default weights, and the questions it is for: the tooltip of 'Default weights'."""
    lines = []
    for profile, weights in config["profiles"].items():
        use = f" (for questions about {PROFILE_USE[profile]})" if profile in PROFILE_USE else ""
        shares = ", ".join(f"{title(pillar)} {percent(weight)}%" for pillar, weight in weights.items())
        lines.append(f"**{title(profile)}**{use}: {shares}.")
    return "  \n".join(lines)


def profile_percents(config: dict, profile: str) -> dict[str, int]:
    """A profile's default weights in whole percent, in the order of the pillars. They add up to 100."""
    return {pillar: percent(config["profiles"][profile][pillar]) for pillar in config["pillars"]}


def rebalance(weights: dict[str, int], changed: str) -> dict[str, int]:
    """Keep the weights at 100% after one of them moved: the others share what is left, in proportion
    to their current weights (equally, if they are all 0). Whole percent, so the remainder after
    rounding down goes to the largest fractions, and the total is exactly 100."""
    others = [pillar for pillar in weights if pillar != changed]
    left = 100 - weights[changed]
    current = sum(weights[pillar] for pillar in others)
    exact = {pillar: left * weights[pillar] / current if current else left / len(others) for pillar in others}
    result = {pillar: int(exact[pillar]) for pillar in others}
    remainder = left - sum(result.values())
    for pillar in sorted(others, key=lambda pillar: exact[pillar] - result[pillar], reverse=True)[:remainder]:
        result[pillar] += 1
    return {pillar: weights[changed] if pillar == changed else result[pillar] for pillar in weights}


def whatif_legend(peer_threshold: int) -> str:
    """How to read the What if table: under it."""
    return (f"**How to read the table.** The top 10 airports in the area with at least {peer_threshold:,} "
            "departing passengers. **Score:** 0 to 100, the pillar scores counted by your weights. "
            "**Move:** places gained (▲) or lost (▼) against the default weights.")


def pillar_legend(peer_count: int, peer_threshold: int) -> str:
    """How to read the folded pillar scores."""
    return ("**A pillar's score:** the airport's average percentile on the pillar's metrics, against the "
            f"{peer_count} US airports with at least {peer_threshold:,} departing passengers: 100 is the most "
            "pressure of them all, 50 the middle. "
            "**Missing data:** no data for that pillar, so it is left out and the other pillars count more.")


def next_whatif_round(state) -> int:
    """Count the openings of the What if window. The count goes into every widget key in it, so
    each opening draws new widgets that start from "All US" and the profile's own weights.
    Why: Streamlit keeps a keyed widget's value while every run draws it, and closing a dialog
    starts no run, so the same keys reopened the window with old values. Deleting the old values
    is not enough: the browser keeps showing them, while the code computes with the defaults."""
    state["whatif_round"] = state.get("whatif_round", 0) + 1
    return state["whatif_round"]


def top_change(base: dict, new: dict, n: int = 3) -> str:
    """One line on what the user's weights did to the top n."""
    before = [item["iata"] for item in base["ranking"][:n]]
    after = [item["iata"] for item in new["ranking"][:n]]
    if before == after:
        return f"The top {n} is the same as with the default weights: {', '.join(after)}."
    entered = [code for code in after if code not in before]
    if not entered:
        return f"The same top {n} in a new order: {', '.join(after)} (was {', '.join(before)})."
    left = [code for code in before if code not in after]
    return f"Top {n} now: {', '.join(after)}. In: {', '.join(entered)}. Out: {', '.join(left)}."


def markdown_safe(text: str) -> str:
    """Streamlit reads $...$ as a formula: escape it, so '$2 billion' shows as written. And it shows
    HTML as text: a <br> the model puts in a table cell, though the prompt asks it not to, becomes '; '."""
    return re.sub(r"<br\s*/?>", "; ", text, flags=re.IGNORECASE).replace("$", r"\$")


# ---- figures as HTML: data cards, key-figure cards, badges ------------------------------
# Plain HTML and the CSS in assets/glass.css, after the dashboard look of BoardUI: flat cards,
# a quiet header row, digits that line up. Every number is text in the page, so it can be
# selected, copied and found with Cmd+F (st.dataframe draws its cells on a canvas).

SCORE_COLUMNS = {"Score", "Pillar score", "Percentile"} | {title(p) for p in load_config()["pillars"]}  # 0 to 100
BADGE_COLUMNS = {"Missing data": "amber"}  # text in such a cell is a warning, shown as badges
MOVE_BADGES = {"▲": "green", "▼": "red", "new": "blue"}  # the What if "Move" column, by its first sign

Card = tuple[str, str, str]  # (label, value, unit) of one key figure, all text
PROFILES = load_config()["profiles"]  # the default weights, to tell when a tool used the user's own


def is_missing(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value))


def is_number(value) -> bool:
    return isinstance(value, Real) and not pd.api.types.is_bool(value) and not is_missing(value)


def cell_display(value) -> str:
    """A cell as text, by the same rules as the PDF: thousands separators, one decimal, empty when missing."""
    if is_missing(value):
        return ""
    if pd.api.types.is_bool(value):
        return "Yes" if value else "No"
    if isinstance(value, Integral):
        return f"{value:,}"
    if isinstance(value, Real):
        return f"{value:,.1f}"
    return str(value)


def numeric_columns(table: pd.DataFrame) -> set[str]:
    """The columns whose filled cells are all numbers: right-aligned, so the digits line up."""
    return {column for column in table.columns
            if (filled := [value for value in table[column] if not is_missing(value)])
            and all(is_number(value) for value in filled)}


def cell_html(column: str, value, numeric: bool) -> str:
    text = cell_display(value)
    if column in BADGE_COLUMNS and text:
        badges = "".join(f'<span class="badge badge-{BADGE_COLUMNS[column]}">{escape(part)}</span>'
                         for part in text.split(", "))
        return f"<td>{badges}</td>"
    if column == "Move":  # '▲ 2' up, '▼ 1' down, 'new', or '–' for no change, which stays plain
        kind = MOVE_BADGES.get(text) or MOVE_BADGES.get(text[:1])
        return f'<td><span class="badge badge-{kind}">{escape(text)}</span></td>' if kind else f"<td>{escape(text)}</td>"
    if (column in SCORE_COLUMNS or column.endswith(" percentile")) and is_number(value):  # "SFO percentile" too
        # The bar behind the number is only a background: the number itself stays text.
        width = max(0.0, min(100.0, float(value)))
        return f'<td class="num"><span class="bar" style="--bar:{width:.1f}%">{escape(text)}</span></td>'
    if numeric:
        return f'<td class="num">{escape(text)}</td>'
    # Cells stay on one line, and the table scrolls sideways; only long text, a metric's name, wraps.
    return f'<td><span class="long">{escape(text)}</span></td>' if len(text) > 32 else f"<td>{escape(text)}</td>"


def table_html(caption: str, table: pd.DataFrame) -> str:
    """One result table as a data card: the caption, a header row, and every number as text."""
    numeric = numeric_columns(table)
    head = "".join(f'<th class="num">{escape(str(c))}</th>' if c in numeric else f"<th>{escape(str(c))}</th>"
                   for c in table.columns)
    rows = "".join("<tr>" + "".join(cell_html(column, value, column in numeric)
                                    for column, value in zip(table.columns, record)) + "</tr>"
                   for record in table.itertuples(index=False, name=None))
    heading = f'<div class="data-card-title">{escape(caption)}</div>' if caption else ""
    return (f'<div class="data-card">{heading}'
            f'<div class="data-scroll"><table class="data-table"><thead><tr>{head}</tr></thead>'
            f"<tbody>{rows}</tbody></table></div></div>")


def rank_cards(result: dict) -> list[Card]:
    cards = [(f"#{item['rank']} {item['iata']}", cell_display(item["score"]), "score")
             for item in result["ranking"][:3]]
    check = result["sensitivity"]
    if "top" in check:
        cards.append(("Top 3 held", f"{check['top_unchanged_in']} of {check['changes_tried']}", "weight changes"))
    return cards


def weights_label(result: dict) -> str:
    """'Expansion profile', or 'Custom weights' when the weights a tool used are not its profile's."""
    profile = result.get("profile", "")
    used = result.get("weights_used") or {pillar["pillar"]: pillar.get("weight") for pillar in result.get("pillars", [])}
    default = PROFILES.get(profile, {})
    if not default or any(not is_number(used.get(pillar)) for pillar in default):
        return f"{title(profile)} profile"  # the weights are not in this result: name what was asked
    custom = any(abs(used[pillar] - weight) > 0.006 for pillar, weight in default.items())  # tools round to 0.01
    return "Custom weights" if custom else f"{title(profile)} profile"


def national_rank_card(result: dict) -> Card:
    if result["national_rank"] is None:  # below the peer-set threshold: scored, but not ranked
        return ("National rank", "Not ranked", "below the peer-set threshold")
    return ("National rank", f"{result['national_rank']}", f"of {result['of_peer_airports']}")


def explain_cards(result: dict) -> list[Card]:
    cards = [(f"{result['airport']['iata']} score", cell_display(result["score"]), weights_label(result)),
             national_rank_card(result)]
    counted = [pillar for pillar in result["pillars"] if is_number(pillar["contribution"])]
    if counted:
        top = max(counted, key=lambda pillar: pillar["contribution"])
        cards.append(("Largest contribution", cell_display(top["contribution"]), title(top["pillar"])))
    return cards


def route_cards(result: dict) -> list[Card]:
    first = result["shares"][0]["threshold_miles"]  # the main definition, 4,000 km
    return [(f"{share['service'].capitalize()} flights", cell_display(share["long_haul_flights_pct"]),
             f"% long-haul, over {first:,.0f} mi")
            for share in result["shares"] if share["threshold_miles"] == first]


def compare_cards(results: list[dict]) -> list[Card]:
    """One card for each airport an answer compares: its score and national rank."""
    cards = []
    for result in results[:4]:
        _label, rank, of = national_rank_card(result)
        unit = f"national rank {rank} {of}" if result["national_rank"] is not None else of
        cards.append((f"{result['airport']['iata']} score", cell_display(result["score"]), unit))
    return cards


CARD_BUILDERS = {"rank_airports": rank_cards, "explain_score": explain_cards,
                 "route_distance_breakdown": route_cards}


def safe_cards(builder, source) -> list[Card]:
    try:
        return builder(source)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):  # a shape the cards do not expect
        return []


def key_figures(tool_calls: list[dict]) -> tuple[str, list[Card]] | None:
    """The headline figures of an answer, shown above the tables as cards. They are the tool's
    numbers, never the model's. The cards follow who the answer is about:
    - several airports explained, as in a comparison: one score card for each;
    - a ranking of two or more, alone or with its first airport explained: the top of the ranking;
    - one airport explained: that airport, even when a ranking was run for context (SFO in the country);
    - otherwise the last result that has cards, such as the long-haul shares.
    None when no result has any."""
    usable = [(call["name"], call["result"]) for call in tool_calls
              if call["name"] in CARD_BUILDERS and isinstance(call["result"], dict) and "error" not in call["result"]]
    explained: dict[str, dict] = {}  # airport -> its last explain_score result, in the order first asked
    for name, result in usable:
        if name == "explain_score" and isinstance(result.get("airport"), dict) and result["airport"].get("iata"):
            explained[result["airport"]["iata"]] = result
    rankings = [result for name, result in usable
                if name == "rank_airports" and len(result.get("ranking") or []) > 1]

    picks = []  # (source, builder), the best first
    if len(explained) > 1:
        picks.append((list(explained.values()), compare_cards))
    if rankings and (not explained or list(explained) == [rankings[-1]["ranking"][0]["iata"]]):
        picks.append((rankings[-1], rank_cards))
    if len(explained) == 1:
        picks.append((next(iter(explained.values())), explain_cards))
    picks += [(result, CARD_BUILDERS[name]) for name, result in reversed(usable)]

    for source, builder in picks:
        cards = safe_cards(builder, source)
        if cards:
            first = source[0] if isinstance(source, list) else source
            # explain cards name their weights on the score card; the others say it in the heading
            custom = builder is not explain_cards and weights_label(first) == "Custom weights"
            period = first.get("period")
            return (f"Key figures, computed in code{' · custom weights' if custom else ''}"
                    f"{f' · {period}' if period else ''}", cards)
    return None


def figures_html(heading: str, cards: list[Card]) -> str:
    items = "".join(f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
                    f'<div class="metric-value">{escape(value)}<span class="metric-unit">{escape(unit)}</span></div></div>'
                    for label, value, unit in cards)
    return f'<div class="figures"><div class="figures-title">{escape(heading)}</div><div class="metric-row">{items}</div></div>'


# ---- the Streamlit app ----------------------------------------------------------------

def apply_style() -> None:
    """Adds the glass CSS to the page. Only looks: nothing in the app depends on it."""
    st.html(f"<style>{STYLE.read_text()}</style>")


@st.cache_resource(show_spinner="Loading the airport data...")
def load_toolbox() -> Toolbox:
    """Loaded once per server, not on every click: it computes the metrics for every airport."""
    return Toolbox()


@st.cache_resource(show_spinner=False)
def load_llm() -> LLM:
    return LLM()


def show_tool_calls(tool_calls: list[dict]) -> None:
    with st.expander(f"How this was computed: {len(tool_calls)} tool calls and the data they returned"):
        for number, call in enumerate(tool_calls, start=1):
            st.markdown(f"**{number}. `{call['name']}`** `{call['arguments']}`")
            result = call["result"]
            if "error" in result:
                st.warning(f"The tool returned an error, and the model saw it: {result['error']}")
                continue
            try:
                tables = result_tables(call["name"], result)
            except (KeyError, TypeError, ValueError, IndexError):
                # A result shape the table code does not expect: show the raw result rather than nothing.
                st.caption("Raw result (it could not be shown as a table):")
                st.json(result, expanded=False)
                continue
            for caption, table in tables:
                st.html(table_html(caption, table))


def show_content(turn: dict) -> None:
    st.markdown(markdown_safe(turn["text"]))
    if turn["role"] == "assistant" and turn["tool_calls"]:
        figures = key_figures(turn["tool_calls"])
        if figures:
            st.html(figures_html(*figures))
        if not turn["unverified"]:
            st.badge("Number check passed", icon=":material/verified:", color="green",
                     help="Every number in this answer appears in the tool results below.")
        show_tool_calls(turn["tool_calls"])


def scope_sections(period: str, peer_count: int, peer_threshold: int) -> list[tuple[str, str, str]]:
    """The scope and assumptions as (title, icon, Markdown) sections: folded in the sidebar,
    and written out in the PDF report."""
    return [
        ("Data and period", ":material/database:",
         f"- **Period:** {period}, the latest in the BTS data.\n"
         "- **Historical only:** no live delays and no forecasts.\n"
         "- **Sources:** BTS T-100 (passengers, seats, flights, routes), BTS On-Time "
         "(taxi-out and delays), OurAirports (names and runways)."),
        ("How the score works", ":material/calculate:",
         "- **Score:** 0 to 100, from four pillars: demand size, growth, capacity pressure and congestion.\n"
         f"- **Peer set:** {peer_count} US airports with at least {peer_threshold:,} departing passengers. "
         "Each metric is a percentile against them.\n"
         "- **Weights:** expansion questions weigh the four pillars equally. Unmet-demand questions "
         "leave out size and weigh capacity pressure and congestion most. You can change the weights in the chat.\n"
         "- **Sensitivity:** every ranking is rerun with each weight moved 10 points, to show which places hold."),
        ("What the AI does", ":material/smart_toy:",
         "- **The code computes** every number. The model picks the tools and explains the results.\n"
         "- **Number check:** every number in an answer must appear in the tool results. If one does not, "
         "the model rewrites the answer once, and after that the answer carries a warning."),
        ("Limits", ":material/report:",
         "- **Congestion data** covers domestic flights of the large US airlines only. Airports without it "
         "are flagged low-confidence.\n"
         "- **Passengers** are departing passengers, about half of the total an airport publishes.\n"
         "- **Not in the data:** gate counts, terminal size, construction costs, airport revenue."),
    ]


def report_turns(turns: list[dict]) -> list[dict]:
    """The turns as report.py needs them: each answer with its tables built from the tool results."""
    out = []
    for turn in turns:
        if turn["role"] == "user":
            out.append({"role": "user", "text": turn["text"]})
            continue
        tables = []
        for call in turn["tool_calls"]:
            try:
                tables += result_tables(call["name"], call["result"])
            except (KeyError, TypeError, ValueError, IndexError):
                pass  # a result the table code does not expect: the answer still goes in, without its table
        out.append({"role": "assistant", "text": turn["text"], "unverified": turn["unverified"],
                    "checked": bool(turn["tool_calls"]), "tables": tables})
    return out


def set_whatif_weights(key: str, weights: dict[str, int]) -> None:
    for pillar, weight in weights.items():
        st.session_state[f"{key}{pillar}"] = weight


def on_whatif_profile(key: str, config: dict) -> None:
    """A profile chosen, or Reset pressed: the sliders go back to that profile's default weights."""
    set_whatif_weights(key, profile_percents(config, st.session_state[f"{key}profile"]))


def on_whatif_slider(key: str, pillars: list[str], changed: str) -> None:
    """One slider moved: move the others so the four still add up to 100%. Runs before the window
    is drawn again, so the sliders show the new values."""
    weights = rebalance({pillar: st.session_state[f"{key}{pillar}"] for pillar in pillars}, changed)
    set_whatif_weights(key, {pillar: weight for pillar, weight in weights.items() if pillar != changed})


@st.dialog("What if: change the weights", width="large", icon=":material/tune:")
def whatif_dialog(toolbox: Toolbox, round_: int) -> None:
    """The investor's own weights, and the ranking redone in code at every move: no model call, so it is
    instant and every number comes from the code. It is apart from the chat on purpose: the chat keeps
    the default weights, or the ones the user asks for there in words."""
    key = f"whatif{round_}_"  # new keys at each opening (next_whatif_round); moves inside keep the same round
    config = toolbox.config
    pillars = list(config["pillars"])
    st.markdown(whatif_intro(toolbox.period))
    st.info(WHATIF_NOTE, icon=":material/info:")

    regions = [None] + list(config["regions"])  # None: every US airport in the peer set
    left, right = st.columns(2)
    region = left.selectbox("Airports", regions, key=f"{key}region",
                            format_func=lambda r: "All US" if r is None else r.replace("_", " ").title())
    states = right.multiselect("Or these states", sorted(toolbox.metrics["state"].dropna().unique()),
                               key=f"{key}states", placeholder="For example TX and CA")
    profile = st.radio("Default weights", list(config["profiles"]), format_func=title, horizontal=True,
                       key=f"{key}profile", help=profile_help(config),
                       on_change=on_whatif_profile, args=(key, config))
    for pillar, weight in profile_percents(config, profile).items():
        st.session_state.setdefault(f"{key}{pillar}", weight)  # the first draw of this opening: the defaults

    st.markdown("**Your weights.** They always add up to 100%: moving one shares the difference among the "
                "others, in proportion. Hover over a name to see what it measures.")
    columns = st.columns(len(pillars))
    chosen = {pillar: column.slider(title(pillar), 0, 100, step=1, format="%d%%", key=f"{key}{pillar}",
                                    help=pillar_help(config, pillar),
                                    on_change=on_whatif_slider, args=(key, pillars, pillar))
              for column, pillar in zip(columns, pillars)}
    st.button("Reset to the default weights", icon=":material/restart_alt:",
              on_click=on_whatif_profile, args=(key, config))

    where = {"states": states} if states else ({"region": region} if region else {})
    base = toolbox.call("rank_airports", {**where, "profile": profile, "top_n": 30})
    new = toolbox.call("rank_airports", {**where, "profile": profile, "top_n": 30,
                                         "weights": {pillar: weight / 100 for pillar, weight in chosen.items()}})
    if "error" in new:  # no airport in the chosen states
        st.warning(new["error"])
        return
    st.caption(WHATIF_ILLUSTRATION)
    st.markdown(f"**{top_change(base, new)}**")
    main, details = split_whatif(whatif_table(base, new))
    st.html(table_html("", main))  # a data card, as under the answers: every number is text
    st.caption(whatif_legend(toolbox.peer_threshold))
    with st.expander("Show the pillar scores", icon=":material/table_view:"):
        st.html(table_html("", details))
        st.caption(pillar_legend(toolbox.peer_count, toolbox.peer_threshold))


def show_sidebar(toolbox: Toolbox, llm: LLM) -> None:
    sections = scope_sections(toolbox.period, toolbox.peer_count, toolbox.peer_threshold)
    with st.sidebar:
        st.header("Scope and assumptions")
        for name, icon, text in sections:  # folded by default: open the one you need
            with st.expander(name, icon=icon):
                st.markdown(text)

        st.subheader("Explore")
        if st.button("What if: change the weights", icon=":material/tune:", width="stretch"):
            whatif_dialog(toolbox, next_whatif_round(st.session_state))  # a fresh window every time

        st.subheader("This conversation")
        turns = st.session_state.turns
        st.download_button(
            "Download as PDF", icon=":material/picture_as_pdf:", width="stretch",
            data=lambda: conversation_pdf(report_turns(turns), [(name, text) for name, _, text in sections],
                                          toolbox.period),
            file_name=f"airport-investment-report-{datetime.now():%Y-%m-%d}.pdf", mime="application/pdf",
            disabled=not turns, on_click="ignore",
            help="The questions, the answers and the data behind them, for a client to keep." if turns
            else "Ask a question first.")
        if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
            st.session_state.history = []
            st.session_state.turns = []
            st.rerun()
        st.caption(f"Model: {llm.model}")


def ask_and_show(question: str, toolbox: Toolbox, llm: LLM) -> None:
    user_turn = {"role": "user", "text": question}
    with st.chat_message("user"):
        show_content(user_turn)
    with st.chat_message("assistant"):
        with st.spinner(WAIT_MESSAGE):
            try:
                reply = ask(question, st.session_state.history, llm, toolbox)
            except OpenAIError as error:
                # Rate limits are retried inside the SDK first (agent/llm.py); this is what is left.
                st.error(f"The model call failed, so there is no answer. Try again in a minute.\n\n{error}")
                return
        turn = {"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls,
                "unverified": reply.unverified}
        show_content(turn)
    st.session_state.history = reply.messages
    st.session_state.turns += [user_turn, turn]


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    apply_style()
    st.title(TITLE)
    st.caption("Ranks and compares US airports for terminal investment, from public BTS and OurAirports "
               "data. Every number is computed in code, and the answer's numbers are checked against it.")
    try:
        toolbox = load_toolbox()
        llm = load_llm()
    except (FileNotFoundError, RuntimeError) as error:  # no airports.db, or a value missing in .env
        st.error(str(error))
        st.stop()

    st.session_state.setdefault("history", [])  # the messages ask() needs, tool calls included
    st.session_state.setdefault("turns", [])    # what the page shows

    for turn in st.session_state.turns:
        with st.chat_message(turn["role"]):
            show_content(turn)

    question = st.chat_input("Ask about US airports, e.g. compare BOS and BDL")
    if not st.session_state.turns:
        intro = st.empty()
        with intro.container(key="examples"):  # the key gives the CSS a class to style these buttons as cards
            st.markdown("**Try a question from the brief:**")
            for row in range(0, len(EXAMPLES), 2):  # rows of two, so a phone stacks them in order
                for column, example in zip(st.columns(2), EXAMPLES[row:row + 2]):
                    if column.button(example, width="stretch", wrap=True):
                        question = example
        if question:
            intro.empty()
    if question:
        ask_and_show(question, toolbox, llm)
    # Last, so the PDF button already counts the answer just given.
    show_sidebar(toolbox, llm)


if __name__ == "__main__":  # Streamlit runs the script as __main__; the tests only import it
    main()
