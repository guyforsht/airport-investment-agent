"""Tests for agent/guard.py: which numbers in an answer pass the check."""
from agent.guard import find_numbers, unverified_numbers

EVIDENCE = ['{"passengers": 26498215, "taxi_out": 24.7, "growth": -4.9, "weight": 0.25, "difference": 1.9}']


def test_rounded_and_scaled_forms_pass():
    answer = "SFO had 26.5 million departing passengers (26,498,215), taxi-out of about 25 minutes, 24.7 exactly."
    assert unverified_numbers(answer, EVIDENCE) == []


def test_sign_and_percent_of_a_fraction_pass():
    assert unverified_numbers("Passengers are 4.9% below 2019. Growth weighs 25%.", EVIDENCE) == []


def test_invented_or_computed_numbers_fail():
    answer = "Taxi-out is 31 minutes, and 1.95 minutes longer than at SNA."
    assert unverified_numbers(answer, EVIDENCE) == ["31", "1.95"]


def test_small_counts_and_years_are_not_checked_but_larger_counts_are():
    assert unverified_numbers("The top 3 airports, ranked 1 to 5, in 2019 and 2026.", EVIDENCE) == []
    assert unverified_numbers("There are 11 airports.", EVIDENCE) == ["11"]
    assert unverified_numbers("A 3% rise.", EVIDENCE) == ["3%"]  # a unit makes it data


def test_numbers_inside_names_are_checked_like_any_number():
    """The data has no runway names, so "27L" can only come from memory: flagged, unless a tool
    result holds it. Small ones pass under the 0 to 10 rule, like "Terminal 4"."""
    assert unverified_numbers("Runway 27L and a Boeing 737.", EVIDENCE) == ["27", "737"]
    assert unverified_numbers("Runway 27L.", ['{"runway": "27L"}']) == []
    assert unverified_numbers("Terminal 4 is busy.", EVIDENCE) == []


def test_number_parsing():
    numbers = {n.text: n for n in find_numbers("2.8M passengers, 4,000 km, 12.5%")}
    assert numbers["2.8M"].value == 2_800_000 and numbers["2.8M"].tolerance == 50_000
    assert numbers["4,000"].value == 4000 and numbers["4,000"].plain_whole
    assert numbers["12.5%"].tolerance == 0.05
