"""The tables the UI builds from tool results. No database and no model: the results are
written by hand, in the same shape the tools return."""
import pandas as pd

from core.scoring import load_config
from app import (cell_display, figures_html, key_figures, markdown_safe, metric_label, next_whatif_round,
                 percent, pillar_help, pillar_legend, profile_help, profile_percents, rank_change, rebalance,
                 report_turns, result_tables, scope_sections, split_whatif, table_html, title, top_change,
                 whatif_legend, whatif_table)

PERIOD = "September 2025 to August 2026"


def rank_result(**sensitivity):
    return {
        "period": PERIOD, "profile": "expansion",
        "weights_used": {"demand_size": 0.25, "growth": 0.25, "capacity_pressure": 0.25, "congestion": 0.25},
        "airports_ranked": 2,
        "ranking": [
            {"rank": 1, "iata": "BOS", "name": "Boston Logan", "city": "Boston", "state": "MA", "in_peer_set": True,
             "score": 75.5, "national_rank": 10,
             "pillar_scores": {"demand_size": 93.4, "growth": 28.9, "capacity_pressure": 84.6, "congestion": 94.9},
             "departing_passengers": 20984982, "low_confidence": False, "missing_pillars": []},
            {"rank": 2, "iata": "HVN", "name": "Tweed New Haven", "city": "New Haven", "state": "CT", "in_peer_set": True,
             "score": 58.7, "national_rank": 67,
             "pillar_scores": {"demand_size": 40.0, "growth": 78.1, "capacity_pressure": 50.0, "congestion": None},
             "departing_passengers": 726028, "low_confidence": True, "missing_pillars": ["congestion"]},
        ],
        "sensitivity": sensitivity or {"description": "Not run: only 2 airports were ranked."},
        "left_out_below_peer_threshold": [{"iata": "PSM", "name": "Portsmouth", "departing_passengers": 86109}],
        "source": "BTS T-100, BTS On-Time, OurAirports",
    }


def test_helpers():
    assert title("capacity_pressure") == "Capacity pressure"
    assert metric_label("load_factor_pct") == "Share of seats filled (load factor) [%]"
    assert metric_label("unknown_metric") == "unknown_metric"
    assert percent(0.4) == 40 and percent(0.25) == 25 and percent(None) is None
    assert markdown_safe("from $2 to $3 billion") == r"from \$2 to \$3 billion"
    assert markdown_safe("| 6.8 min<br>15.3 min<BR/>2 |") == "| 6.8 min; 15.3 min; 2 |"  # Streamlit shows <br> as text


def test_errors_and_unknown_tools_have_no_tables():
    assert result_tables("rank_airports", {"error": "Unknown region"}) == []
    assert result_tables("no_such_tool", {"anything": 1}) == []


def test_ranking_table_keeps_the_order_and_names_missing_data():
    (caption, ranking), (left_caption, left_out) = result_tables("rank_airports", rank_result())

    assert list(ranking["Airport"]) == ["BOS", "HVN"]
    assert list(ranking.columns[:6]) == ["Rank", "Airport", "Name", "State", "Score", "National rank"]
    assert {"Demand size", "Growth", "Capacity pressure", "Congestion"} <= set(ranking.columns)
    assert list(ranking["Missing data"]) == ["", "Congestion"]
    assert "expansion profile" in caption and "Growth 25%" in caption and PERIOD in caption
    assert "below the peer-set threshold" in left_caption
    assert list(left_out["Airport"]) == ["PSM"]


def test_ranking_shows_the_sensitivity_check_when_it_ran():
    result = rank_result(top=["BOS", "BGR", "HVN"], changes_tried=8, top_unchanged_in=5,
                         changes_where_top_differs=[{"change": "growth -10 points", "top": ["BOS", "BGR", "BTV"]}])
    _ranking, (caption, check), _left_out = result_tables("rank_airports", result)

    assert "5 of 8" in caption
    assert check.to_dict("records") == [
        {"Weights": "As scored", "Top 3": "BOS, BGR, HVN"},
        {"Weights": "growth -10 points", "Top 3": "BOS, BGR, BTV"},
    ]


def test_metrics_table_puts_two_airports_and_their_difference_side_by_side():
    result = {
        "period": PERIOD,
        "airports": [
            {"iata": "LAX", "values": {"taxi_out_no_deicing_min": 18.2, "runways": 4},
             "percentile_vs_peers": {"taxi_out_no_deicing_min": 77}},
            {"iata": "SNA", "values": {"taxi_out_no_deicing_min": 16.3, "runways": 2},
             "percentile_vs_peers": {"taxi_out_no_deicing_min": 52}},
        ],
        "difference": {"description": "LAX minus SNA, in each metric's unit",
                       "values": {"taxi_out_no_deicing_min": 1.9, "runways": 2}},
    }
    [(caption, table)] = result_tables("get_airport_metrics", result)

    assert list(table.columns) == ["Metric", "LAX", "LAX percentile", "SNA", "SNA percentile", "LAX minus SNA"]
    taxi, runways = table.to_dict("records")
    assert taxi["LAX"] == 18.2 and taxi["SNA percentile"] == 52 and taxi["LAX minus SNA"] == 1.9
    assert pd.isna(runways["LAX percentile"])  # only the metrics in the score have percentiles
    assert runways["LAX"] == 4 and isinstance(runways["LAX"], int)  # a count stays a whole number
    assert "LAX, SNA" in caption


def test_explain_tables_split_pillars_and_metrics():
    result = {
        "period": PERIOD, "profile": "unmet_demand", "airport": {"iata": "SFO"},
        "score": 82.1, "national_rank": 6, "of_peer_airports": 228,
        "pillars": [
            {"pillar": "demand_size", "score": 96.9, "weight": 0.0, "weight_used": 0.0, "contribution": 0.0,
             "metrics": [{"label": "Departing passengers", "value": 26498215, "unit": "passengers",
                          "percentile": 97, "source": "BTS T-100"}]},
            {"pillar": "congestion", "score": 99.1, "weight": 0.4, "weight_used": 0.4, "contribution": 39.6,
             "metrics": [{"label": "Taxi-out", "value": 21.0, "unit": "minutes", "percentile": 99, "source": "BTS On-Time"},
                         {"label": "NAS delay", "value": 7.2, "unit": "minutes", "percentile": 98, "source": "BTS On-Time"}]},
        ],
    }
    (caption, pillars), (_caption, metrics) = result_tables("explain_score", result)

    assert list(pillars["Weight %"]) == [0, 40]
    assert list(pillars["Contribution"]) == [0.0, 39.6]
    assert len(metrics) == 3 and list(metrics["Pillar"]) == ["Demand size", "Congestion", "Congestion"]
    assert "SFO: score 82.1" in caption and "6 of 228" in caption


def test_route_tables_label_both_thresholds():
    result = {
        "period": PERIOD, "airport": {"iata": "ANC"},
        "shares": [{"service": "all", "threshold_km": 4000.0, "threshold_miles": 2485.0, "departing_flights": 87705,
                    "long_haul_flights": 36018, "long_haul_flights_pct": 41.1, "departing_passengers": 2794005,
                    "long_haul_passengers_pct": 20.7}],
        "top_long_haul_routes": [{"destination": "HKG", "service": "cargo", "distance_miles": 5081,
                                  "flights": 2102, "passengers": 0}],
    }
    (_caption, shares), (_routes_caption, routes) = result_tables("route_distance_breakdown", result)

    assert shares.loc[0, "Long-haul threshold"] == "2,485 mi / 4,000 km"
    assert shares.loc[0, "Long-haul % of flights"] == 41.1
    assert list(routes["Destination"]) == ["HKG"]


def test_methodology_table_shows_weights_in_percent():
    result = {"profiles": {"expansion": {"growth": 0.25, "congestion": 0.25},
                           "unmet_demand": {"growth": 0.2, "congestion": 0.4}}}
    [(_caption, table)] = result_tables("get_methodology", result)

    assert table.to_dict("records") == [
        {"Pillar": "Growth", "expansion %": 25, "unmet_demand %": 20},
        {"Pillar": "Congestion", "expansion %": 25, "unmet_demand %": 40},
    ]


def test_scope_sections_carry_the_live_figures():
    sections = scope_sections(PERIOD, 228, 100000)
    assert [name for name, _, _ in sections] == ["Data and period", "How the score works", "What the AI does", "Limits"]
    text = "\n".join(body for _, _, body in sections)
    assert PERIOD in text and "228 US airports with at least 100,000 departing passengers" in text


def test_report_turns_build_each_answers_tables_and_survive_a_bad_result():
    turns = [
        {"role": "user", "text": "New England?"},
        {"role": "assistant", "text": "BOS leads.", "unverified": [],
         "tool_calls": [{"name": "rank_airports", "arguments": "{}", "result": rank_result()},
                        {"name": "explain_score", "arguments": "{}", "result": {"unexpected": "shape"}}]},
        {"role": "user", "text": "Hi"},
        {"role": "assistant", "text": "I answer airport questions.", "unverified": [], "tool_calls": []},
    ]
    report = report_turns(turns)
    assert [turn["role"] for turn in report] == ["user", "assistant", "user", "assistant"]
    assert len(report[1]["tables"]) == 2  # the ranking and the airports left out; the bad result adds none
    assert report[1]["checked"] and not report[3]["checked"]  # no tools, so no number check to report


def ranking(*codes):
    """A rank_airports result with these airports in this order, all other fields as the tool gives them."""
    return {"ranking": [{"rank": rank, "iata": code, "name": code, "state": "MA", "score": 90.0 - rank,
                         "pillar_scores": {"demand_size": 50.0, "growth": 50.0, "capacity_pressure": 50.0,
                                           "congestion": None if code == "HVN" else 50.0},
                         "missing_pillars": ["congestion"] if code == "HVN" else []}
                        for rank, code in enumerate(codes, start=1)]}


def test_rank_change_reads_like_a_move():
    assert rank_change(3, 1) == "▲ 2" and rank_change(1, 2) == "▼ 1"
    assert rank_change(4, 4) == "–" and rank_change(None, 5) == "new"


def test_whatif_table_shows_each_move_against_the_profile_weights():
    base, new = ranking("BOS", "BGR", "HVN", "PWM"), ranking("BGR", "HVN", "BOS", "ACK")
    table = whatif_table(base, new)
    assert list(table["Airport"]) == ["BGR", "HVN", "BOS", "ACK"]
    assert list(table["Move"]) == ["▲ 1", "▲ 1", "▼ 2", "new"]
    assert table.loc[1, "Missing data"] == "Congestion" and pd.isna(table.loc[1, "Congestion"])


def test_each_opening_of_the_whatif_window_gets_a_new_round():
    state = {"history": ["kept"], "turns": ["kept"]}
    assert next_whatif_round(state) == 1 and next_whatif_round(state) == 2  # new widget keys each time
    assert state["history"] == ["kept"] and state["turns"] == ["kept"]  # the conversation is untouched


def test_the_whatif_window_says_what_each_pillar_and_profile_is():
    config = load_config()
    assert pillar_help(config, "congestion").startswith("Measures: Average taxi-out time")
    assert "NAS delay per arriving flight" in pillar_help(config, "congestion")
    help_text = profile_help(config)
    assert "**Expansion** (for questions about strong candidates for expansion): Demand size 25%, Growth 25%" in help_text
    assert "**Unmet demand** (for questions about unmet demand): Demand size 0%, Growth 20%" in help_text
    assert "100,000 departing passengers" in whatif_legend(100_000)
    assert "the 228 US airports with at least 100,000" in pillar_legend(228, 100_000)


def test_the_whatif_table_shows_five_columns_and_folds_the_pillar_scores():
    main, details = split_whatif(whatif_table(ranking("BOS", "BGR"), ranking("BGR", "BOS")))
    assert list(main.columns) == ["Rank", "Move", "Airport", "Name", "Score"]
    assert details.columns[0] == "Airport" and "Congestion" in details.columns
    assert details.columns[-1] == "Missing data" and "Score" not in details.columns


def test_the_default_weights_of_each_profile_add_up_to_100():
    config = load_config()
    assert profile_percents(config, "expansion") == {"demand_size": 25, "growth": 25,
                                                     "capacity_pressure": 25, "congestion": 25}
    assert profile_percents(config, "unmet_demand") == {"demand_size": 0, "growth": 20,
                                                        "capacity_pressure": 40, "congestion": 40}


def test_rebalance_keeps_the_weights_at_100_in_proportion():
    # growth moved from 25 to 50: the other three share the 50 left, equally since they were equal
    assert rebalance({"size": 25, "growth": 50, "capacity": 25, "congestion": 25}, "growth") == \
        {"size": 17, "growth": 50, "capacity": 17, "congestion": 16}
    # size moved from 0 to 20: the others keep their 20:40:40 ratio in the 80 left
    assert rebalance({"size": 20, "growth": 20, "capacity": 40, "congestion": 40}, "size") == \
        {"size": 20, "growth": 16, "capacity": 32, "congestion": 32}
    # the others were all 0 (size was at 100): they share what is left equally
    assert rebalance({"size": 60, "growth": 0, "capacity": 0, "congestion": 0}, "size") == \
        {"size": 60, "growth": 14, "capacity": 13, "congestion": 13}
    assert rebalance({"size": 100, "growth": 30, "capacity": 30, "congestion": 40}, "size") == \
        {"size": 100, "growth": 0, "capacity": 0, "congestion": 0}


def test_top_change_says_who_entered_and_who_left():
    base = ranking("BOS", "BGR", "HVN", "PWM")
    assert top_change(base, ranking("BOS", "BGR", "HVN")) == "The top 3 is the same as with the default weights: BOS, BGR, HVN."
    assert top_change(base, ranking("BGR", "HVN", "BOS")).startswith("The same top 3 in a new order: BGR, HVN, BOS")
    assert top_change(base, ranking("BGR", "PWM", "HVN")) == "Top 3 now: BGR, PWM, HVN. In: PWM. Out: BOS."


# ---- figures as HTML ----------------------------------------------------------------------

def test_cell_display_follows_the_pdf_rules():
    assert cell_display(20984982) == "20,984,982" and cell_display(58.66) == "58.7"
    assert cell_display(None) == "" and cell_display(float("nan")) == ""
    assert cell_display(True) == "Yes" and cell_display(pd.Series([False])[0]) == "No"  # numpy's bool too


def test_table_html_keeps_every_number_as_text_and_lines_the_digits_up():
    caption, ranking = result_tables("rank_airports", rank_result())[0]
    html = table_html(caption, ranking)
    assert '<th class="num">Departing passengers</th>' in html and '<td class="num">20,984,982</td>' in html
    assert '<span class="bar" style="--bar:75.5%">75.5</span>' in html  # the score: a bar behind its number
    assert '<span class="badge badge-amber">Congestion</span>' in html  # HVN's missing pillar
    assert "<th>Name</th>" in html and "<td>Tweed New Haven</td>" in html  # text stays left-aligned
    compare = table_html("", pd.DataFrame([{"Metric": "Taxi-out", "SFO": 24.7, "SFO percentile": 98}]))
    assert '<span class="bar" style="--bar:98.0%">98</span>' in compare  # an airport's percentile column too
    moves = table_html("", pd.DataFrame([{"Move": move} for move in ["▲ 2", "▼ 1", "new", "–"]]))
    assert '<span class="badge badge-green">▲ 2</span>' in moves and '<span class="badge badge-red">▼ 1</span>' in moves
    assert '<span class="badge badge-blue">new</span>' in moves and "<td>–</td>" in moves  # no change: plain
    assert "data-card-title" not in moves  # no caption, no empty title line
    odd = table_html("a <b>caption</b>", pd.DataFrame([{"Name": "<script>x</script>"}]))
    assert "<script>" not in odd and "&lt;b&gt;caption" in odd


def test_key_figures_come_from_the_last_result_that_has_some():
    explain = {"period": PERIOD, "profile": "unmet_demand", "airport": {"iata": "SFO"}, "score": 82.1,
               "national_rank": 6, "of_peer_airports": 228,
               "pillars": [{"pillar": "congestion", "contribution": 39.6}, {"pillar": "growth", "contribution": 6.6},
                           {"pillar": "demand_size", "contribution": None}]}
    calls = [{"name": "rank_airports", "result": rank_result(top=["BOS", "HVN", "PWM"], changes_tried=8,
                                                             top_unchanged_in=5)},
             {"name": "explain_score", "result": explain},
             {"name": "find_airports", "result": {"airports": []}},     # no cards: skipped
             {"name": "explain_score", "result": {"error": "Unknown airport"}}]
    heading, cards = key_figures(calls)
    assert heading == f"Key figures, computed in code · {PERIOD}"
    assert cards == [("SFO score", "82.1", "Unmet demand profile"), ("National rank", "6", "of 228"),
                     ("Largest contribution", "39.6", "Congestion")]
    _, cards = key_figures(calls[:1])
    assert cards[:2] == [("#1 BOS", "75.5", "score"), ("#2 HVN", "58.7", "score")]
    assert cards[-1] == ("Top 3 held", "5 of 8", "weight changes")
    assert key_figures([{"name": "explain_score", "result": {"score": 1}}]) is None  # a shape it does not expect
    assert key_figures(calls[2:]) is None
    html = figures_html(heading, cards)
    assert '<div class="metric-value">75.5<span class="metric-unit">score</span></div>' in html


EVEN = {"demand_size": 0.25, "growth": 0.25, "capacity_pressure": 0.25, "congestion": 0.25}


def explain_result(iata: str, score: float, national_rank: int | None, weights: dict = EVEN) -> dict:
    return {"period": PERIOD, "profile": "expansion", "airport": {"iata": iata}, "score": score,
            "national_rank": national_rank, "of_peer_airports": 228,
            "pillars": [{"pillar": pillar, "weight": weight, "contribution": 10.0} for pillar, weight in weights.items()]}


def test_key_figures_follow_who_the_answer_is_about():
    ranking = {"name": "rank_airports", "result": rank_result()}  # BOS first, HVN second
    bos = {"name": "explain_score", "result": explain_result("BOS", 75.5, 10)}
    hvn = {"name": "explain_score", "result": explain_result("HVN", 58.7, 67)}
    # A comparison: one card for each airport, in the order asked, not only the last one explained.
    _, cards = key_figures([ranking, bos, hvn])
    assert cards == [("BOS score", "75.5", "national rank 10 of 228"), ("HVN score", "58.7", "national rank 67 of 228")]
    # A ranking with its first airport explained: the top of the ranking.
    _, cards = key_figures([ranking, bos])
    assert cards[:2] == [("#1 BOS", "75.5", "score"), ("#2 HVN", "58.7", "score")]
    # One airport explained, and not the ranking's first: that airport.
    _, cards = key_figures([ranking, hvn])
    assert cards[0] == ("HVN score", "58.7", "Expansion profile")
    # The same airport explained twice is one airport.
    _, cards = key_figures([hvn, hvn])
    assert cards[0] == ("HVN score", "58.7", "Expansion profile")
    # One airport explained, with a ranking run after it for context: still that airport.
    _, cards = key_figures([hvn, ranking])
    assert cards[0] == ("HVN score", "58.7", "Expansion profile")


def test_key_figures_name_custom_weights_and_unranked_airports():
    growth_first = {"demand_size": 0.2, "growth": 0.4, "capacity_pressure": 0.2, "congestion": 0.2}
    custom = rank_result() | {"weights_used": growth_first}
    heading, cards = key_figures([{"name": "rank_airports", "result": custom}])
    assert heading == f"Key figures, computed in code · custom weights · {PERIOD}"
    heading, cards = key_figures([{"name": "explain_score", "result": explain_result("BNA", 76.7, 5, growth_first)}])
    assert cards[0] == ("BNA score", "76.7", "Custom weights") and "custom weights" not in heading
    _, cards = key_figures([{"name": "explain_score", "result": explain_result("AZO", 27.2, None)}])
    assert cards[1] == ("National rank", "Not ranked", "below the peer-set threshold")
    _, cards = key_figures([{"name": "explain_score", "result": explain_result("BNA", 74.7, 13)},
                            {"name": "explain_score", "result": explain_result("AZO", 27.2, None)}])
    assert cards[1] == ("AZO score", "27.2", "below the peer-set threshold")
