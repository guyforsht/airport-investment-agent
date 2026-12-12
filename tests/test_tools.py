"""Tests for agent/tools.py, on the real database. Skipped until  python -m ingest.build_db  has run."""
import json

import pytest

from ingest.common import DB_PATH

pytestmark = pytest.mark.skipif(not DB_PATH.exists(), reason="data/airports.db not built yet")


@pytest.fixture(scope="module")
def toolbox():
    from agent.tools import Toolbox
    return Toolbox()


def test_every_tool_has_a_schema(toolbox):
    assert {schema["function"]["name"] for schema in toolbox.schemas} == set(toolbox.functions)


def test_two_airports_come_with_their_differences(toolbox):
    result = toolbox.call("get_airport_metrics", json.dumps({"airports": ["lax", "SNA"]}))
    lax, sna = result["airports"]
    assert lax["iata"] == "LAX"
    taxi = "taxi_out_no_deicing_min"
    assert result["difference"]["values"][taxi] == round(lax["values"][taxi] - sna["values"][taxi], 1)


def test_new_england_ranking(toolbox):
    result = toolbox.call("rank_airports", {"region": "new_england"})
    assert result["ranking"][0]["iata"] == "BOS"
    assert all(row["in_peer_set"] for row in result["ranking"])
    assert result["sensitivity"]["changes_tried"] == 8
    assert sum(result["weights_used"].values()) == pytest.approx(1)


def test_every_result_is_strict_json(toolbox):
    """NaN is not valid JSON: a missing value must reach the model as null."""
    calls = {
        "find_airports": {"region": "new_england"},
        "get_airport_metrics": {"airports": ["HVN", "BOS"]},  # HVN has no On-Time data
        "rank_airports": {"region": "new_england"},
        "explain_score": {"airport": "HVN"},
        "route_distance_breakdown": {"airport": "ANC"},
        "get_methodology": {},
    }
    assert set(calls) == set(toolbox.functions)
    for name, arguments in calls.items():
        json.dumps(toolbox.call(name, arguments), allow_nan=False)  # raises ValueError on NaN


def test_the_period_backs_the_twelve_months_an_answer_mentions(toolbox):
    """The evals found the number check flagging "12 months" in most answers: no result held a 12."""
    from agent.guard import unverified_numbers
    assert toolbox.period.endswith("(12 months)")
    result = json.dumps(toolbox.call("get_methodology", {}))
    assert unverified_numbers("Over the latest 12 months, BOS led the region.", [result]) == []


def test_bad_calls_return_errors_the_model_can_read(toolbox):
    assert "No data for ['XYZ']" in toolbox.call("explain_score", {"airport": "XYZ"})["error"]
    assert "Unknown pillars" in toolbox.call("rank_airports", {"weights": {"price": 1}})["error"]
    assert "Unknown region" in toolbox.call("rank_airports", {"region": "mars"})["error"]
    assert "error" in toolbox.call("rank_airports", "not json")


def test_long_haul_flights_add_up_across_services(toolbox):
    shares = toolbox.call("route_distance_breakdown", {"airport": "ANC"})["shares"]
    at_4000_km = {row["service"]: row for row in shares if row["threshold_km"] == 4000}
    assert at_4000_km["all"]["long_haul_flights"] == (
        at_4000_km["passenger"]["long_haul_flights"] + at_4000_km["cargo"]["long_haul_flights"]
    )


def test_the_driving_pillar_follows_custom_weights(toolbox):
    heavy_congestion = {"demand_size": 1, "growth": 0, "capacity_pressure": 1, "congestion": 3}
    result = toolbox.call("rank_airports", {"states": ["FL"], "weights": heavy_congestion})
    first = result["ranking"][0]
    assert first["iata"] == "MCO"
    assert max(first["pillar_scores"], key=first["pillar_scores"].get) == "demand_size"  # highest pillar score
    assert first["largest_contribution"]["pillar"] == "congestion"  # but congestion adds the most points


def test_palm_beach_keeps_its_months_under_the_old_code(toolbox):
    # The On-Time data has PBI until July 2026 and DJT from August: both count as DJT.
    assert toolbox.metrics.at["DJT", "ontime_coverage_pct"] > 80
