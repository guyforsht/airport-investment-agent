"""The tool-use loop: takes the conversation, returns the answer and the tool results behind it.

    the user's question
      -> the model asks for tools -> the code runs them -> the results go back to the model
      -> ... until the model answers in text
      -> the number check (agent/guard.py): every number in the answer must come from a tool
         result. If one does not, the model gets one chance to fix the answer. If it still
         does not pass, the answer is shown with a warning that names those numbers.

The agent knows nothing about the UI: the CLI, the Streamlit app and the evals all call ask().
"""
import json
from dataclasses import dataclass

from agent.guard import unverified_numbers
from agent.prompts import SYSTEM_PROMPT

MAX_MODEL_CALLS = 6  # to answer one question; the fix after a failed check gets 3 more
FIX_MODEL_CALLS = 3
CHECK_NOTE = "[number check]"  # marks our own note to the model, so its numbers are not counted as evidence
FIX_REQUEST = (
    CHECK_NOTE + " These numbers in your answer are not in any tool result: {numbers}. "
    "Rewrite the answer using only numbers from the tool results (call a tool if you need one), "
    "or leave those numbers out. Do not mention this check."
)
WARNING = "\n\n> Warning: these numbers could not be checked against the data: {numbers}."
OUT_OF_CALLS = "I could not finish this answer within the limit of model calls. Please ask a narrower question."
# Sent with the last allowed call only, and not kept in the conversation. Gemini sometimes calls a
# tool even when told not to by the API (tool_choice), or when sent no tools; this note works.
ANSWER_NOW = {"role": "user", "content": (
    "[call limit] No more tool calls. Answer now from the tool results above, and say what you could not look up."
)}


@dataclass
class Reply:
    text: str               # the answer to show
    tool_calls: list[dict]  # {"name", "arguments", "result"} for every tool call, for the UI and the evals
    unverified: list[str]   # numbers the check could not find in the tool results; empty when it passed
    messages: list[dict]    # the whole conversation after this turn: pass it to the next ask()


def evidence(messages: list[dict]) -> list[str]:
    """The texts the answer's numbers may come from: tool results, the user's messages, the system prompt."""
    texts = [SYSTEM_PROMPT]
    for message in messages:
        content = message.get("content") or ""
        if message["role"] == "tool" or (message["role"] == "user" and not content.startswith(CHECK_NOTE)):
            texts.append(content)
    return texts


def run_until_answer(messages: list[dict], llm, toolbox, tool_calls: list[dict], max_calls: int) -> str:
    """Call the model, run the tools it asks for, and repeat until it answers in text.

    Appends every message to `messages` and every tool call to `tool_calls`. The last allowed call
    may not use tools, so the model answers from the results it has instead of running out of calls.
    """
    for call_number in range(1, max_calls + 1):
        last = call_number == max_calls
        conversation = [{"role": "system", "content": SYSTEM_PROMPT}, *messages, *([ANSWER_NOW] if last else [])]
        message = llm.complete(conversation, toolbox.schemas, answer_only=last)
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or ""
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or "{}"
            result = toolbox.call(name, arguments)
            tool_calls.append({"name": name, "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": json.dumps(result)})
    return OUT_OF_CALLS


def ask(question: str, history: list[dict], llm, toolbox) -> Reply:
    """Answer one question, given the conversation so far (an empty list for a new one)."""
    messages = [*history, {"role": "user", "content": question}]
    tool_calls: list[dict] = []
    text = run_until_answer(messages, llm, toolbox, tool_calls, MAX_MODEL_CALLS)

    unverified = unverified_numbers(text, evidence(messages))
    if unverified:
        messages.append({"role": "user", "content": FIX_REQUEST.format(numbers=", ".join(unverified))})
        text = run_until_answer(messages, llm, toolbox, tool_calls, FIX_MODEL_CALLS)
        unverified = unverified_numbers(text, evidence(messages))
        if unverified:
            text += WARNING.format(numbers=", ".join(unverified))
    return Reply(text=text, tool_calls=tool_calls, unverified=unverified, messages=messages)
