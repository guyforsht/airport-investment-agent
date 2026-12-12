"""Tests for agent/agent.py, with a scripted model and fake tools: no API key, no database."""
import json

from agent.agent import CHECK_NOTE, OUT_OF_CALLS, ask


class ScriptedLLM:
    """Returns the given messages in order, and records what it was sent."""

    def __init__(self, *replies: dict):
        self.replies = list(replies)
        self.received: list[list[dict]] = []

    def complete(self, messages, tools):
        self.received.append(messages)
        return self.replies.pop(0)


class FakeToolbox:
    schemas: list[dict] = []

    def call(self, name, arguments):
        return {"period": "September 2025 to August 2026", "taxi_out_min": 24.7, "asked": json.loads(arguments)}


def tool_call(name: str, arguments: dict, call_id: str = "call_1") -> dict:
    return {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    ]}


def text(content: str) -> dict:
    return {"role": "assistant", "content": content}


def test_tool_result_goes_back_to_the_model_and_the_answer_passes():
    llm = ScriptedLLM(tool_call("get_airport_metrics", {"airports": ["SFO"]}), text("SFO taxi-out: 24.7 minutes."))
    reply = ask("How long is taxi-out at SFO?", [], llm, FakeToolbox())
    assert reply.text == "SFO taxi-out: 24.7 minutes."
    assert reply.unverified == []
    assert reply.tool_calls[0]["name"] == "get_airport_metrics"
    tool_message = llm.received[1][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "call_1"
    assert llm.received[0][0]["role"] == "system"


def test_an_invented_number_gets_one_fix():
    llm = ScriptedLLM(
        tool_call("get_airport_metrics", {"airports": ["SFO"]}),
        text("SFO taxi-out: 31 minutes."),
        text("SFO taxi-out: 24.7 minutes."),
    )
    reply = ask("Taxi-out at SFO?", [], llm, FakeToolbox())
    assert reply.text == "SFO taxi-out: 24.7 minutes."
    assert reply.unverified == []
    fix_request = llm.received[2][-1]
    assert fix_request["role"] == "user" and fix_request["content"].startswith(CHECK_NOTE) and "31" in fix_request["content"]


def test_a_number_that_stays_wrong_is_flagged_in_the_answer():
    llm = ScriptedLLM(
        tool_call("get_airport_metrics", {"airports": ["SFO"]}),
        text("SFO taxi-out: 31 minutes."),
        text("SFO taxi-out: still 31 minutes."),  # the fix request names 31, but that does not make it evidence
    )
    reply = ask("Taxi-out at SFO?", [], llm, FakeToolbox())
    assert reply.unverified == ["31"]
    assert "Warning" in reply.text and "31" in reply.text


def test_a_follow_up_can_use_earlier_tool_results():
    first = ask("Taxi-out at SFO?", [], ScriptedLLM(
        tool_call("get_airport_metrics", {"airports": ["SFO"]}), text("24.7 minutes.")), FakeToolbox())
    second = ask("Say that again?", first.messages, ScriptedLLM(text("It was 24.7 minutes.")), FakeToolbox())
    assert second.unverified == []
    assert [m["role"] for m in second.messages].count("user") == 2


def test_a_model_that_never_stops_calling_tools_is_cut_off():
    llm = ScriptedLLM(*[tool_call("find_airports", {}, f"call_{i}") for i in range(10)])
    reply = ask("Loop forever", [], llm, FakeToolbox())
    assert reply.text == OUT_OF_CALLS
