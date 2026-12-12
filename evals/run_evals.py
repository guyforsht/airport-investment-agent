"""Runs the test conversations in evals/cases.yaml against the real model, and reports what passed.

    python -m evals.run_evals                                   # every case, once
    python -m evals.run_evals --case anchorage_long_haul        # one case (repeat --case for more)
    python -m evals.run_evals --repeat 3 --label baseline       # each case 3 times; label the results file

Every turn has hard checks, which fail it, and soft measures, which are only reported:
tool calls, extra calls above the ideal, model calls, whether the number
check had to ask for a fix, and seconds. A case passes when all its turns pass.

The results, answers included, are saved to evals/results/, to compare runs before and
after a change.
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import yaml
from openai import OpenAIError

from agent.agent import CHECK_NOTE, FIX_REQUEST, OUT_OF_CALLS, ask
from agent.llm import LLM
from agent.tools import Toolbox

CASES_PATH = Path(__file__).with_name("cases.yaml")
RESULTS_DIR = Path(__file__).with_name("results")
CHECKS = {"tools", "tools_any", "no_tools", "mentions", "mentions_any", "not_mentions"}


# ---- the cases --------------------------------------------------------------------------

def load_cases(path: Path = CASES_PATH) -> list[dict]:
    """Read the cases, and refuse a misspelled check: it would be skipped, and the turn would pass."""
    cases = yaml.safe_load(path.read_text())
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Case ids must be unique: {ids}")
    for case in cases:
        for turn in case["turns"]:
            unknown = set(turn.get("expect") or {}) - CHECKS
            if unknown:
                raise ValueError(f"{case['id']}: unknown checks {sorted(unknown)}. Known: {sorted(CHECKS)}")
    return cases


# ---- hard checks ------------------------------------------------------------------------

def arguments_of(call: dict) -> dict:
    """A tool call's arguments as a dict. The model sends them as a JSON string."""
    arguments = call["arguments"]
    if isinstance(arguments, dict):
        return arguments
    try:
        return json.loads(arguments or "{}")
    except ValueError:
        return {}


def same(a, b) -> bool:
    """Are two argument values equal? Text is compared without case, so "lax" matches "LAX"."""
    return a.lower() == b.lower() if isinstance(a, str) and isinstance(b, str) else a == b


def matches(expected, actual) -> bool:
    """Does an argument the model sent match what the case expects?"""
    if expected == "*":
        return actual is not None
    if isinstance(expected, list):
        return isinstance(actual, list) and all(any(same(e, a) for a in actual) for e in expected)
    return same(expected, actual)


def called_with(tool_calls: list[dict], name: str, expected: dict) -> bool:
    """Was `name` called at least once with every expected argument?"""
    return any(
        call["name"] == name and all(matches(value, arguments_of(call).get(key)) for key, value in expected.items())
        for call in tool_calls
    )


def check_turn(expect: dict, text: str, tool_calls: list[dict], unverified: list[str]) -> list[str]:
    """The hard checks for one turn. Returns what failed; an empty list means the turn passed."""
    failures = []
    answer = text.lower()
    names = [call["name"] for call in tool_calls]

    if text == OUT_OF_CALLS:
        failures.append("did not finish within the model-call limit")
    if unverified:
        failures.append(f"numbers not in any tool result: {', '.join(unverified)}")

    for name, arguments in (expect.get("tools") or {}).items():
        if not called_with(tool_calls, name, arguments or {}):
            wanted = f" with {json.dumps(arguments)}" if arguments else ""
            failures.append(f"expected a call to {name}{wanted}")
    if expect.get("tools_any") and not set(expect["tools_any"]) & set(names):
        failures.append(f"expected a call to one of {expect['tools_any']}")
    if expect.get("no_tools") and names:
        failures.append(f"expected no tool calls, got {names}")

    for word in expect.get("mentions") or []:
        if str(word).lower() not in answer:
            failures.append(f"answer does not mention {word!r}")
    if expect.get("mentions_any") and not any(str(w).lower() in answer for w in expect["mentions_any"]):
        failures.append(f"answer mentions none of {expect['mentions_any']}")
    for word in expect.get("not_mentions") or []:
        if str(word).lower() in answer:
            failures.append(f"answer mentions {word!r}")
    return failures


# ---- soft measures ----------------------------------------------------------------------

# Reads the numbers back out of agent.FIX_REQUEST, built from the template so the two stay in step.
FLAGGED = re.compile(re.escape(FIX_REQUEST).replace(re.escape("{numbers}"), "(.*?)"), re.DOTALL)


def measures(new_messages: list[dict], tool_calls: list[dict], seconds: float, ideal: int | None) -> dict:
    """What a turn cost, from the messages it added after the question. Reported, never failed."""
    fix_requests = [message["content"] for message in new_messages
                    if message["role"] == "user" and (message.get("content") or "").startswith(CHECK_NOTE)]
    flagged = [number for request in fix_requests if (found := FLAGGED.fullmatch(request))
               for number in found.group(1).split(", ")]
    return {
        "seconds": round(seconds, 1),
        "tool_calls": len(tool_calls),
        "extra_calls": None if ideal is None else max(0, len(tool_calls) - ideal),
        "model_calls": sum(message["role"] == "assistant" for message in new_messages),
        "number_fix": bool(fix_requests),
        "flagged_numbers": flagged,  # what the number check sent back for a fix
        "tool_errors": sum("error" in call["result"] for call in tool_calls),
    }


# ---- running ----------------------------------------------------------------------------

def run_case(case: dict, llm, toolbox) -> list[dict]:
    """Ask every turn of one case in order, in one conversation. Returns a result per turn."""
    history: list[dict] = []
    results = []
    for number, turn in enumerate(case["turns"], start=1):
        result = {"case": case["id"], "turn": number, "question": turn["question"]}
        start = time.monotonic()
        try:
            reply = ask(turn["question"], history, llm, toolbox)
        except OpenAIError as error:  # after the SDK's own retries
            result.update(passed=False, error=True, failures=[f"model call failed: {error}"])
            results.append(result)
            break  # the later turns depend on this one
        new_messages = reply.messages[len(history) + 1:]  # everything after the question
        failures = check_turn(turn.get("expect") or {}, reply.text, reply.tool_calls, reply.unverified)
        result.update(
            passed=not failures, error=False, failures=failures,
            measures=measures(new_messages, reply.tool_calls, time.monotonic() - start, turn.get("ideal_tool_calls")),
            tools=[f"{call['name']} {call['arguments']}" for call in reply.tool_calls],
            answer=reply.text,
        )
        results.append(result)
        history = reply.messages
    return results


def print_turn(result: dict, total_turns: int) -> None:
    """Print one turn: PASS, FAIL or ERROR, its soft measures, the tools it called, and what failed."""
    status = "ERROR" if result["error"] else ("PASS" if result["passed"] else "FAIL")
    line = f"[{status}] {result['case']} {result['turn']}/{total_turns}"
    if "measures" in result:
        m = result["measures"]
        extra = "" if m["extra_calls"] is None else f", {m['extra_calls']} extra"
        fix = f", number fix for {', '.join(m['flagged_numbers'])}" if m["number_fix"] else ""
        line += f"  {m['seconds']}s, {m['model_calls']} model calls, {m['tool_calls']} tool calls{extra}{fix}"
    print(line, flush=True)
    for tool in result.get("tools", []):
        print(f"         tool: {tool}", flush=True)
    for failure in result["failures"]:
        print(f"         - {failure}", flush=True)


def summary(results: list[dict]) -> dict:
    """Add up a whole run: cases and turns passed, errors, and the totals of the soft measures."""
    runs: dict[tuple, bool] = {}  # (case, repeat) -> did every turn pass
    for r in results:
        key = (r["case"], r["repeat"])
        runs[key] = runs.get(key, True) and r["passed"]
    measured = [r["measures"] for r in results if "measures" in r]
    return {
        "case_runs_passed": sum(runs.values()), "case_runs": len(runs),
        "turns_passed": sum(r["passed"] for r in results), "turns": len(results),
        "errors": sum(r["error"] for r in results),
        "tool_calls": sum(m["tool_calls"] for m in measured),
        "extra_calls": sum(m["extra_calls"] or 0 for m in measured),
        "turns_with_extra_calls": sum(bool(m["extra_calls"]) for m in measured),
        "number_fixes": sum(m["number_fix"] for m in measured),
        "model_calls": sum(m["model_calls"] for m in measured),
        "seconds": round(sum(m["seconds"] for m in measured), 1),
    }


def print_summary(s: dict, results: list[dict]) -> None:
    """Print the totals at the end of a run, and the cases that failed."""
    rate = 100 * s["case_runs_passed"] / s["case_runs"] if s["case_runs"] else 0
    print(f"\nCases passed: {s['case_runs_passed']}/{s['case_runs']} ({rate:.0f}%). "
          f"Turns passed: {s['turns_passed']}/{s['turns']}. Errors (model calls that failed): {s['errors']}.")
    print(f"Tool calls: {s['tool_calls']}, of which extra: {s['extra_calls']} (in {s['turns_with_extra_calls']} turns). "
          f"Number fixes: {s['number_fixes']}. Model calls: {s['model_calls']}. Time: {s['seconds'] / 60:.1f} min.")
    failed = sorted({r["case"] for r in results if not r["passed"]})
    if failed:
        print("Failed cases: " + ", ".join(failed))


def main() -> None:
    """Read the command-line options, run the chosen cases, print the results and save them to evals/results/."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append", help="run only this case id (can repeat)")
    parser.add_argument("--repeat", type=int, default=1, help="run each case this many times")
    parser.add_argument("--label", default="", help="a word for the results file name, e.g. baseline")
    args = parser.parse_args()

    cases = load_cases()
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"unknown case ids: {sorted(unknown)}")
        cases = [case for case in cases if case["id"] in args.case]

    toolbox, llm = Toolbox(), LLM()
    print(f"Model {llm.model}. {len(cases)} cases, {args.repeat} run(s) each.\n", flush=True)
    results = []
    for repeat in range(1, args.repeat + 1):
        for case in cases:
            for result in run_case(case, llm, toolbox):
                result["repeat"] = repeat
                results.append(result)
                print_turn(result, len(case["turns"]))

    s = summary(results)
    print_summary(s, results)
    RESULTS_DIR.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y-%m-%d_%H%M") + (f"_{args.label}" if args.label else "") + ".json"
    path = RESULTS_DIR / name
    path.write_text(json.dumps({"model": llm.model, "label": args.label, "summary": s, "turns": results}, indent=2))
    print(f"Saved: {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


if __name__ == "__main__":
    main()
