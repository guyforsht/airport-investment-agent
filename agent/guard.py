"""Checks that every number in the final answer appears in the conversation's tool results.

The model may round a number or write it in millions, but it may not compute or invent one.
A number in the answer passes if some number in the evidence (the tool results, the user's
messages and the system prompt) rounds to it at the precision the answer shows:
"26.5 million" passes for 26,498,215, "about 25%" passes for 24.7, "31%" does not.

Not checked: whole numbers from 0 to 10 written without a unit or decimals ("the top 3",
"rank 2"), and years. These are counts and dates in the text, not data, and checking them
would mostly raise false alarms. Numbers written as words ("three") are not checked either.
"""
import re
from dataclasses import dataclass

NUMBER = re.compile(
    r"(?<![\w.])"                                          # not the middle of a word or a longer number
    r"(?P<digits>\d{1,3}(?:,\d{3})+|\d+)(?P<decimals>\.\d+)?"  # 26,498,215 or 26498215, then .5
    r"(?:\s*(?P<suffix>%|percent\b|million\b|billion\b|thousand\b|[kKMB]\b))?"
)
SCALE = {"thousand": 1e3, "k": 1e3, "K": 1e3, "million": 1e6, "M": 1e6, "billion": 1e9, "B": 1e9}


@dataclass(frozen=True)
class Number:
    text: str          # as written in the answer
    value: float       # scaled: "26.5 million" -> 26,500,000
    tolerance: float   # half of the last digit shown, scaled: "26.5 million" -> 50,000
    plain_whole: bool  # no decimals and no unit, such as "3" or "2019"


def find_numbers(text: str) -> list[Number]:
    """Every number in a text, without its sign: "-4.9%" and "4.9% below" are the same number."""
    numbers = []
    for match in NUMBER.finditer(text):
        decimals = match["decimals"] or ""
        suffix = match["suffix"] or ""
        scale = SCALE.get(suffix, 1.0)
        places = len(decimals) - 1 if decimals else 0
        numbers.append(Number(
            text=match.group(0).strip(),
            value=float(match["digits"].replace(",", "") + decimals) * scale,
            tolerance=0.5 * 10 ** -places * scale,
            plain_whole=not decimals and not suffix,
        ))
    return numbers


def is_exempt(number: Number) -> bool:
    """Small counts and years are not checked (see the module docstring)."""
    if not number.plain_whole:
        return False
    return number.value <= 10 or (1990 <= number.value <= 2039 and len(number.text) == 4)


def evidence_values(texts: list[str]) -> list[float]:
    """Every number the answer may use."""
    values = set()
    for text in texts:
        for number in find_numbers(text):
            values.add(number.value)
            if number.value <= 1:
                values.add(number.value * 100)  # a weight of 0.25 may be written as 25%
    return sorted(values)


def unverified_numbers(answer: str, evidence: list[str]) -> list[str]:
    """The numbers in the answer that no number in the evidence rounds to. Empty means the answer passes."""
    allowed = evidence_values(evidence)
    unverified = []
    for number in find_numbers(answer):
        if is_exempt(number):
            continue
        # The tiny extra allows for floating-point error at the exact edge of the tolerance.
        if not any(abs(number.value - value) <= number.tolerance + 1e-9 * max(1.0, value) for value in allowed):
            unverified.append(number.text)
    return unverified
