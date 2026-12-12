"""Tests for core/scoring.py, on made-up airports (no database)."""
import math

import numpy as np
import pandas as pd
import pytest

from core.scoring import (
    breakdown, combine, largest_contribution, percentile_against, resolve_weights, score_airports, sensitivity,
    shifted_weights,
)

CONFIG = {
    "pillars": {"demand_size": ["passengers"], "capacity_pressure": ["load_factor_pct"]},
    "profiles": {"even": {"demand_size": 0.5, "capacity_pressure": 0.5}},
}


def test_percentile_is_the_share_of_peers_at_or_below():
    reference = pd.Series([10, 20, 30, 40])
    result = percentile_against(pd.Series([5, 20, 40, 100, np.nan]), reference)
    assert result.tolist()[:4] == [0, 50, 100, 100]
    assert math.isnan(result.iloc[4])  # missing stays missing, never 0


def test_weights_are_checked_and_scaled_to_one():
    # demand_size changed to 1.5, capacity_pressure keeps the profile's 0.5: 1.5 / 2 and 0.5 / 2.
    assert resolve_weights(CONFIG, "even", {"demand_size": 1.5}) == {"demand_size": 0.75, "capacity_pressure": 0.25}
    with pytest.raises(ValueError, match="Unknown pillars"):
        resolve_weights(CONFIG, "even", {"price": 1})
    with pytest.raises(ValueError, match="negative"):
        resolve_weights(CONFIG, "even", {"demand_size": -1})
    with pytest.raises(ValueError, match="above 0"):
        resolve_weights(CONFIG, "even", {"demand_size": 0, "capacity_pressure": 0})


def test_a_missing_pillar_is_left_out_and_flagged():
    pillars = pd.DataFrame({"demand_size": [80, 60], "capacity_pressure": [40, np.nan]}, index=["AAA", "BBB"])
    result = combine(pillars, {"demand_size": 0.5, "capacity_pressure": 0.5})
    assert result.at["AAA", "score"] == 60
    assert result.at["BBB", "score"] == 60  # its one pillar, at full weight, not averaged with a zero
    assert result.at["BBB", "missing_pillars"] == ["capacity_pressure"]
    assert result.at["BBB", "low_confidence"] and not result.at["AAA", "low_confidence"]


def test_a_missing_pillar_with_weight_zero_is_not_flagged():
    pillars = pd.DataFrame({"demand_size": [80], "capacity_pressure": [np.nan]}, index=["AAA"])
    result = combine(pillars, {"demand_size": 1.0, "capacity_pressure": 0.0})
    assert not result.at["AAA", "low_confidence"]


def made_up_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "passengers": [500, 400, 300, 200, 50],
            "load_factor_pct": [70, 90, 80, 60, np.nan],
            "in_peer_set": [True, True, True, True, False],
        },
        index=["AAA", "BBB", "CCC", "DDD", "EEE"],
    )


def test_breakdown_contributions_add_up_to_the_score():
    metrics = made_up_metrics()
    weights = resolve_weights(CONFIG, "even")
    scored = score_airports(metrics, CONFIG, weights)
    for iata in metrics.index:
        parts = breakdown(scored, metrics, iata, CONFIG, weights)
        total = sum(p["contribution"] for p in parts["pillars"] if p["contribution"] is not None)
        assert total == pytest.approx(parts["score"])
    assert scored.index[0] == "BBB"  # (75 + 100) / 2 beats AAA's (100 + 50) / 2
    assert breakdown(scored, metrics, "EEE", CONFIG, weights)["missing_pillars"] == ["capacity_pressure"]


def test_shifted_weights_keep_the_total_at_one():
    moved = shifted_weights({"a": 0.25, "b": 0.25, "c": 0.5}, "a", 0.10)
    assert moved["a"] == pytest.approx(0.35)
    assert sum(moved.values()) == pytest.approx(1)
    assert moved["c"] / moved["b"] == pytest.approx(2)  # the others keep their proportions
    assert shifted_weights({"a": 0.0, "b": 1.0}, "a", -0.10) is None


def test_sensitivity_reports_each_change():
    metrics = made_up_metrics()
    weights = resolve_weights(CONFIG, "even")
    scored = score_airports(metrics, CONFIG, weights)
    result = sensitivity(scored, weights, ["AAA", "BBB", "CCC", "DDD"], step=0.10, top_n=1)
    assert result["top"] == ["BBB"]
    assert result["tried"] == 4  # two pillars, each moved up and down
    assert result["stays_in_top"]["BBB"] == result["held"]


def test_the_largest_contribution_follows_the_weights_not_the_highest_pillar():
    row = pd.Series({"weight_with_data": 1.0, "demand_size_score": 90.0, "capacity_pressure_score": 50.0})
    assert largest_contribution(row, {"demand_size": 0.2, "capacity_pressure": 0.8}) == {
        "pillar": "capacity_pressure", "points": pytest.approx(40)}
    missing = pd.Series({"weight_with_data": 0.2, "demand_size_score": 90.0, "capacity_pressure_score": np.nan})
    assert largest_contribution(missing, {"demand_size": 0.2, "capacity_pressure": 0.8}) == {
        "pillar": "demand_size", "points": pytest.approx(90)}  # its one pillar, at full weight


def test_the_largest_contribution_agrees_with_the_breakdown():
    metrics = made_up_metrics()
    weights = {"demand_size": 0.3, "capacity_pressure": 0.7}
    scored = score_airports(metrics, CONFIG, weights)
    for iata in metrics.index:
        parts = [p for p in breakdown(scored, metrics, iata, CONFIG, weights)["pillars"] if p["contribution"] is not None]
        top = max(parts, key=lambda p: p["contribution"])
        assert largest_contribution(scored.loc[iata], weights) == {"pillar": top["pillar"], "points": pytest.approx(top["contribution"])}
