"""The chat UI in the browser:  streamlit run app.py

A thin layer over agent.ask(), like cli.py. It keeps the conversation in the browser session,
shows each answer, and under it the tool calls and the tables they returned. The tables come
straight from the tool results, so they show the code's numbers, not the model's words.

The table functions are plain functions (a tool result in, tables out), tested in
tests/test_app.py. The Streamlit part runs only through main().
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAIError

from agent.agent import ask
from agent.llm import LLM
from agent.tools import Toolbox
from core.metrics import METRICS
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


def top_change(base: dict, new: dict, n: int = 3) -> str:
    """One line on what the user's weights did to the top n."""
    before = [item["iata"] for item in base["ranking"][:n]]
    after = [item["iata"] for item in new["ranking"][:n]]
    if before == after:
        return f"The top {n} is the same as with the profile's weights: {', '.join(after)}."
    entered = [code for code in after if code not in before]
    if not entered:
        return f"The same top {n} in a new order: {', '.join(after)} (was {', '.join(before)})."
    left = [code for code in before if code not in after]
    return f"Top {n} now: {', '.join(after)}. In: {', '.join(entered)}. Out: {', '.join(left)}."


def styled(table: pd.DataFrame):
    """Thousands separators, one decimal, and empty cells for missing values."""
    return table.style.format(thousands=",", precision=1, na_rep="")


def markdown_safe(text: str) -> str:
    """Streamlit reads $...$ as a formula. Escape it so '$2 billion' shows as written."""
    return text.replace("$", r"\$")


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
                st.caption(caption)
                st.dataframe(styled(table), hide_index=True)


def show_content(turn: dict) -> None:
    st.markdown(markdown_safe(turn["text"]))
    if turn["role"] == "assistant" and turn["tool_calls"]:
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


@st.dialog("What if: change the weights", width="large", icon=":material/tune:")
def whatif_dialog(toolbox: Toolbox) -> None:
    """Sliders over the score's weights, and the ranking redone in code at every move: no model call,
    so it is instant and every number comes from the code. It is apart from the chat on purpose:
    the chat's answers keep the weights the user asked for there."""
    config = toolbox.config
    regions = [None] + list(config["regions"])  # None: every US airport in the peer set
    left, right = st.columns(2)
    region = left.selectbox("Airports", regions, key="whatif_region",
                            format_func=lambda r: "All US" if r is None else r.replace("_", " ").title())
    states = right.multiselect("Or these states", sorted(toolbox.metrics["state"].dropna().unique()),
                               key="whatif_states", placeholder="For example TX and CA")
    profile = st.radio("Start from", list(config["profiles"]), format_func=title, horizontal=True,
                       key="whatif_profile")
    defaults = config["profiles"][profile]
    columns = st.columns(len(config["pillars"]))
    chosen = {pillar: column.slider(title(pillar), 0, 100, int(round(defaults[pillar] * 100)), step=5,
                                    format="%d%%", key=f"whatif_{profile}_{pillar}")  # a key per profile: switching resets
              for column, pillar in zip(columns, config["pillars"])}

    where = {"states": states} if states else ({"region": region} if region else {})
    base = toolbox.call("rank_airports", {**where, "profile": profile, "top_n": 30})
    new = toolbox.call("rank_airports", {**where, "profile": profile, "top_n": 30,
                                         "weights": {pillar: weight / 100 for pillar, weight in chosen.items()}})
    if "error" in new:  # all weights at 0, or no airport in the chosen states
        st.warning(new["error"])
        return
    used = ", ".join(f"{title(pillar)} {percent(weight)}%" for pillar, weight in new["weights_used"].items())
    st.caption(f"Weights used, scaled to add up to 100%: {used}. Period {new['period']}. "
               "Computed in code, with no model call.")
    st.markdown(f"**{top_change(base, new)}** The Move column compares each airport with the "
                f"{title(profile).lower()} profile's own weights.")
    st.dataframe(styled(whatif_table(base, new)), hide_index=True)


def show_sidebar(toolbox: Toolbox, llm: LLM) -> None:
    sections = scope_sections(toolbox.period, toolbox.peer_count, toolbox.peer_threshold)
    with st.sidebar:
        st.header("Scope and assumptions")
        for name, icon, text in sections:  # folded by default: open the one you need
            with st.expander(name, icon=icon):
                st.markdown(text)

        st.subheader("Explore")
        if st.button("What if: change the weights", icon=":material/tune:", width="stretch"):
            whatif_dialog(toolbox)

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
