"""The eval checks themselves: if they pass a wrong answer, the pass rate means nothing.
No model and no database."""
import json

import pytest

from agent.agent import CHECK_NOTE, FIX_REQUEST, OUT_OF_CALLS
from agent.tools import Toolbox
from evals.run_evals import called_with, check_turn, load_cases, matches, measures, summary


def call(name, **arguments):
    return {"name": name, "arguments": json.dumps(arguments), "result": {}}


def test_the_real_cases_load_and_name_real_tools():
    cases = load_cases()
    assert len(cases) >= 10
    for case in cases:
        for turn in case["turns"]:
            assert turn["question"]
            expect = turn.get("expect") or {}
            for name in [*(expect.get("tools") or {}), *(expect.get("tools_any") or [])]:
                assert hasattr(Toolbox, name) and not name.startswith("_"), name


def test_a_misspelled_check_is_refused_not_skipped(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text("- id: a\n  turns:\n    - question: hi\n      expect: {mention: [BOS]}\n")
    with pytest.raises(ValueError, match="unknown checks"):
        load_cases(path)


def test_case_ids_must_be_unique(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text("- id: a\n  turns: [{question: hi}]\n- id: a\n  turns: [{question: hey}]\n")
    with pytest.raises(ValueError, match="unique"):
        load_cases(path)


def test_matching_arguments():
    assert matches("*", "anything") and not matches("*", None)
    assert matches(["LAX", "SNA"], ["sna", "lax", "bur"])  # the listed items, any order, any case
    assert not matches(["LAX", "SNA"], ["LAX"])
    assert not matches(["LAX"], "LAX")
    assert matches("new_england", "New_England")
    assert matches(3, 3) and not matches(3, "3")


def test_called_with_reads_the_json_arguments():
    calls = [call("find_airports", region="new_england"), call("rank_airports", region="new_england", profile="expansion")]
    assert called_with(calls, "rank_airports", {"region": "new_england", "profile": "expansion"})
    assert called_with(calls, "rank_airports", {})
    assert not called_with(calls, "rank_airports", {"profile": "unmet_demand"})
    assert not called_with(calls, "explain_score", {})
    assert not called_with([{"name": "rank_airports", "arguments": "not json", "result": {}}], "rank_airports", {"region": "*"})


def test_check_turn_passes_a_good_answer():
    expect = {"tools": {"get_airport_metrics": {"airports": ["LAX", "SNA"]}},
              "mentions": ["LAX", "SNA"], "mentions_any": ["congestion", "taxi"], "not_mentions": ["live"]}
    calls = [call("get_airport_metrics", airports=["LAX", "SNA"])]
    assert check_turn(expect, "LAX has longer taxi-out times than SNA.", calls, []) == []


def test_check_turn_names_every_failure():
    expect = {"tools": {"rank_airports": {"region": "new_england"}}, "mentions": ["BOS"],
              "mentions_any": ["forecast"], "not_mentions": ["99"]}
    failures = check_turn(expect, "PVD scores 99.", [call("find_airports")], ["99"])
    assert len(failures) == 5
    assert any("numbers not in any tool result: 99" in f for f in failures)
    assert any("expected a call to rank_airports" in f for f in failures)
    assert any("'BOS'" in f for f in failures)


def test_check_turn_always_checks_numbers_and_the_call_limit():
    assert check_turn({}, OUT_OF_CALLS, [], []) == ["did not finish within the model-call limit"]
    assert check_turn({}, "It is 31%.", [], ["31%"]) == ["numbers not in any tool result: 31%"]


def test_no_tools_and_tools_any():
    assert check_turn({"no_tools": True}, "I only cover airports.", [], []) == []
    assert check_turn({"no_tools": True}, "x", [call("find_airports")], []) == ["expected no tool calls, got ['find_airports']"]
    assert check_turn({"tools_any": ["explain_score", "rank_airports"]}, "x", [call("rank_airports")], []) == []
    assert check_turn({"tools_any": ["explain_score"]}, "x", [], []) == ["expected a call to one of ['explain_score']"]


def test_measures_count_model_calls_extra_calls_and_number_fixes():
    new_messages = [
        {"role": "assistant", "tool_calls": [{}]}, {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": "It is 31%."},
        {"role": "user", "content": FIX_REQUEST.format(numbers="31%, 2.5 million")},
        {"role": "assistant", "content": "It is 30%."},
    ]
    calls = [call("rank_airports"), {"name": "find_airports", "arguments": "{}", "result": {"error": "x"}}]
    m = measures(new_messages, calls, 12.34, ideal=1)
    assert m == {"seconds": 12.3, "tool_calls": 2, "extra_calls": 1, "model_calls": 3, "number_fix": True,
                 "flagged_numbers": ["31%", "2.5 million"], "tool_errors": 1}
    assert measures([], [], 1.0, ideal=None)["extra_calls"] is None


def test_a_case_passes_only_when_every_turn_passes():
    def turn(case, passed, extra=0):
        return {"case": case, "repeat": 1, "passed": passed, "error": False,
                "measures": {"tool_calls": 1 + extra, "extra_calls": extra, "number_fix": False,
                             "model_calls": 2, "seconds": 10.0}}
    s = summary([turn("a", True), turn("a", False), turn("b", True, extra=1)])
    assert (s["case_runs_passed"], s["case_runs"]) == (1, 2)
    assert (s["turns_passed"], s["turns"]) == (2, 3)
    assert (s["extra_calls"], s["turns_with_extra_calls"]) == (1, 1)
