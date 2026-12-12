"""The PDF report: text made drawable, cells formatted like the app, and a whole report rendered."""
from datetime import datetime

import numpy as np
import pandas as pd

from report import answer_html, build_pdf, cell_text, column_widths, conversation_pdf, latin1

SCOPE = [("Data and period", "- **Period:** September 2025 to August 2026 (12 months).")]
ANSWER = (
    "**BOS** leads, and passengers are −4.9% below 2019 at SFO (≥ 3 airports compared).\n"
    "The reasons:\n"
    "- congestion\n"
    "- growth\n\n"
    "| **Metric** | LAX | SNA |\n|---|---:|---:|\n| **Taxi-out** *(min)* | 18.2 | 16.3 |\n"
)


def test_latin1_keeps_the_minus_sign_and_maps_what_it_can():
    assert latin1("−4.9% ≥ 3 – it’s “ok” 🙂") == "-4.9% >= 3 - it's \"ok\" ?"


def test_cells_are_formatted_like_the_app():
    assert cell_text(np.int64(20984982)) == "20,984,982" and cell_text(190107) == "190,107"
    assert cell_text(np.float64(75.46)) == "75.5" and cell_text(2.0) == "2.0"
    assert cell_text(None) == "" and cell_text(np.nan) == "" and cell_text(pd.NA) == ""
    assert cell_text(True) == "Yes" and cell_text("BOS") == "BOS"


def test_answer_html_is_what_fpdf2_can_draw():
    html = answer_html(ANSWER)
    assert "<strong>BOS</strong>" in html                 # bold stays in the text
    assert "<td align=\"left\">Taxi-out (min)</td>" in html  # but not inside a table cell
    assert "<ul>" in html                                  # a list right after a line of text is a list
    assert 'align="right"' in html and 'width="' in html   # the Markdown's alignment, and sized columns
    assert "-4.9%" in html


def test_column_widths_follow_the_content():
    widths = column_widths(["Rank", "Name"], [["1", "Boston Logan International Airport"], ["10", "X"]])
    assert widths[1] > widths[0]
    assert column_widths(["A"], [["x" * 200]]) == column_widths(["A"], [["x" * 26]])  # long text wraps instead


def test_a_whole_report_renders():
    table = pd.DataFrame([{"Airport": "BOS", "Passengers": 20984982, "Score": 75.5, "Missing": None},
                          {"Airport": "HVN", "Passengers": 726028, "Score": 58.7, "Missing": "Congestion"}],
                         dtype=object)
    turns = [
        {"role": "user", "text": "Which airports in New England are strong candidates?"},
        {"role": "assistant", "text": ANSWER, "unverified": [], "checked": True,
         "tables": [("Ranking, expansion profile", table)]},
        {"role": "user", "text": "And the unmet demand at SFO?"},
        {"role": "assistant", "text": "SFO scores 82.1.", "unverified": ["31"], "checked": True, "tables": []},
    ]
    pdf = build_pdf(turns, SCOPE, "September 2025 to August 2026", datetime(2026, 12, 12, 18, 0))
    assert pdf.pages_count == 3  # the cover with the scope, then a page per question
    pdf.set_compression(False)   # so the text can be found in the file
    raw = bytes(pdf.output())
    assert raw.startswith(b"%PDF")
    assert b"Number check passed" in raw and b"could not be matched to the data: 31" in raw
    assert conversation_pdf(turns, SCOPE, "the period").startswith(b"%PDF")
