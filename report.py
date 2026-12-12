"""The conversation as a PDF report for the client.

app.py calls conversation_pdf() when the "Download as PDF" button is pressed. The report has
the scope and assumptions, then each question, its answer, the number check, and the tables the
tools returned: the same content as the chat, in a file a client can keep and forward.

How it is drawn: fpdf2 writes the PDF in plain Python. The answers are Markdown (headings, lists,
tables), so they go Markdown -> HTML -> fpdf2's write_html, which draws a subset of HTML. The
tool tables go through fpdf2's table(). No browser and no system library is needed.

This module knows nothing of Streamlit: app.py hands it the turns with their tables built.
"""
import numbers
import re
from datetime import datetime

import markdown
import pandas as pd
from fpdf import FPDF
from fpdf.fonts import FontFace, TextStyle

FONT = "helvetica"  # one of the fonts built into every PDF reader, so no font file ships with the app
INK = (20, 33, 61)
ACCENT = (10, 108, 255)
MUTED = (100, 110, 130)
HEADER_FILL = (228, 235, 246)

# The built-in fonts cover Latin-1 only. These are the characters the model writes most often
# outside it (the minus sign matters: "−4.9" must stay negative). Anything else becomes "?".
LATIN_1 = str.maketrans({
    "–": "-", "—": "-", "−": "-",      # en dash, em dash, minus sign
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "•": "-", "…": "...", "→": "->",   # bullet, ellipsis, arrow
    "≤": "<=", "≥": ">=", "≈": "~", "×": "x", " ": " ", " ": " ",
})

Tables = list[tuple[str, pd.DataFrame]]  # (caption, table), as app.result_tables returns them

# fpdf2 draws a table cell as plain text: bold, italics or code inside one stops it with an error.
CELL = re.compile(r"<(t[dh])(\s[^>]*)?>(.*?)</\1>", re.DOTALL)  # <td ...> or <th ...>, not <thead>
INLINE_TAG = re.compile(r"</?(?:strong|em|b|i|code|a|span)\b[^>]*>")
TABLE = re.compile(r"<table>.*?</table>", re.DOTALL)
ROW = re.compile(r"<tr>.*?</tr>", re.DOTALL)
# A list straight after a line of text: Streamlit shows it as a list, Python-Markdown wants a blank line first.
LIST_AFTER_TEXT = re.compile(r"^(?!\s*(?:[-*+]|\d+\.)\s)(\S.*)\n(?=\s*(?:[-*+]|\d+\.)\s)", re.MULTILINE)


def latin1(text: str) -> str:
    """The text with every character the built-in fonts can draw; unknown ones become '?'."""
    return text.translate(LATIN_1).encode("latin-1", "replace").decode("latin-1")


def cell_text(value) -> str:
    """A table cell as the app shows it: thousands separators, one decimal, empty when missing."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        return f"{value:,.1f}"
    return latin1(str(value))


def column_widths(header: list[str], rows: list[list[str]]) -> list[float]:
    """Relative column widths from the content: room for the header's longest word, so it never
    breaks inside (bold letters are wider), and for the longest cell up to 26 characters,
    beyond which it wraps. The 3 is the cell's padding."""
    return [max(1.35 * max((len(word) for word in title.split()), default=1),
                1.1 * min(max((len(row[i]) for row in rows if i < len(row)), default=1), 26)) + 3
            for i, title in enumerate(header)]


def plain_cells(html: str) -> str:
    """The HTML tables as fpdf2 can draw them: no inline tags in a cell, cells aligned left
    (right where the Markdown said so) rather than justified, and columns sized to their content."""
    def cell(match: re.Match, width: str = "") -> str:
        align = "right" if "text-align: right" in (match[2] or "") else "left"
        return f'<{match[1]} align="{align}"{width}>{INLINE_TAG.sub("", match[3])}</{match[1]}>'

    def table(match: re.Match) -> str:
        html_table = CELL.sub(cell, match[0])
        rows = [[re.sub(r"<[^>]+>", "", c[3]).strip() for c in CELL.finditer(row)] for row in ROW.findall(html_table)]
        if not rows:
            return html_table
        widths = column_widths(rows[0], rows[1:])
        shares = iter(f' width="{100 * w / sum(widths):.0f}%"' for w in widths)
        first_row = ROW.search(html_table)[0]
        sized = CELL.sub(lambda c: c[0].replace(f"<{c[1]} ", f"<{c[1]}{next(shares, '')} ", 1), first_row)
        return html_table.replace(first_row, sized, 1)

    return TABLE.sub(table, html)


def answer_html(text: str) -> str:
    """An answer's Markdown as the HTML fpdf2 draws. Characters are made Latin-1 first."""
    text = LIST_AFTER_TEXT.sub(r"\1\n\n", latin1(text))
    return plain_cells(markdown.markdown(text, extensions=["tables", "sane_lists"]))


class Report(FPDF):
    """A4 pages with a footer: the title and the page number."""

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font(FONT, size=8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"Airport Investment Agent  |  page {self.page_no()} of {{nb}}", align="C")


def write_markdown(pdf: FPDF, text: str) -> None:
    pdf.set_text_color(*INK)
    pdf.write_html(
        answer_html(text),
        font_family=FONT,
        ul_bullet_char="-",
        li_prefix_color=MUTED,
        table_line_separators=True,
        tag_styles={
            "h1": TextStyle(font_family=FONT, font_style="B", font_size_pt=14, color=INK, t_margin=4, b_margin=2),
            "h2": TextStyle(font_family=FONT, font_style="B", font_size_pt=12.5, color=INK, t_margin=4, b_margin=2),
            "h3": TextStyle(font_family=FONT, font_style="B", font_size_pt=11, color=INK, t_margin=3, b_margin=1),
            "h4": TextStyle(font_family=FONT, font_style="B", font_size_pt=10, color=INK, t_margin=3, b_margin=1),
        },
    )


def write_table(pdf: FPDF, caption: str, table: pd.DataFrame) -> None:
    pdf.set_font(FONT, "I", 8.5)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 4.5, latin1(caption), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    header = [latin1(str(column)) for column in table.columns]
    rows = [[cell_text(value) for value in values] for values in table.itertuples(index=False)]
    widths = column_widths(header, rows)
    # A Helvetica character is about 0.18 mm wide per point of font size: a wide table gets a
    # smaller font, so that its words fit their columns instead of breaking (6 pt at the least).
    pdf.set_font(FONT, size=max(6.0, min(7.5, pdf.epw / (0.18 * sum(widths)))))
    pdf.set_text_color(*INK)
    heading = FontFace(emphasis="BOLD", fill_color=HEADER_FILL, color=INK)
    with pdf.table(headings_style=heading, line_height=4.2, padding=1.2, text_align="LEFT",
                   borders_layout="HORIZONTAL_LINES", col_widths=widths) as grid:
        for row in [header] + rows:
            grid.row(row)
    pdf.ln(3)


def heading(pdf: FPDF, text: str, size: float = 13, color=INK) -> None:
    pdf.set_font(FONT, "B", size)
    pdf.set_text_color(*color)
    pdf.multi_cell(0, size * 0.5, latin1(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def build_pdf(turns: list[dict], scope: list[tuple[str, str]], period: str, created: datetime) -> FPDF:
    """The report as an FPDF object. turns: {"role", "text"}, and for the assistant also
    "unverified" (numbers the check could not find), "checked" (the answer used tools, so the
    check ran) and "tables" (caption, DataFrame).
    scope: (title, Markdown) sections, as in the app's sidebar."""
    pdf = Report(format="A4")
    pdf.set_title("Airport Investment Agent: conversation report")
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    heading(pdf, "Airport Investment Agent", size=20, color=ACCENT)
    pdf.set_font(FONT, size=10)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 5, latin1(
        f"Conversation report, created {created:%d %B %Y at %H:%M}. Data period: {period}. "
        "Every number was computed in code from public BTS and OurAirports data, and the numbers "
        "in each answer were checked against the tool results."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    heading(pdf, "Scope and assumptions")
    for title, text in scope:
        pdf.set_font(FONT, "B", 10)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5, latin1(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(FONT, size=9.5)
        write_markdown(pdf, text)
        pdf.ln(1)

    number = 0
    for turn in turns:
        if turn["role"] == "user":
            number += 1
            pdf.add_page()
            heading(pdf, f"Question {number}", size=11, color=ACCENT)
            pdf.set_font(FONT, "B", 12)
            pdf.set_text_color(*INK)
            pdf.multi_cell(0, 6, latin1(turn["text"]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
            continue

        pdf.set_font(FONT, size=10)
        write_markdown(pdf, turn["text"])
        pdf.ln(2)
        pdf.set_font(FONT, "B", 9)
        if turn.get("unverified"):
            pdf.set_text_color(190, 60, 0)
            pdf.multi_cell(0, 5, latin1("Number check: these numbers could not be matched to the data: "
                                        + ", ".join(turn["unverified"])), new_x="LMARGIN", new_y="NEXT")
        elif turn.get("checked"):  # an answer built on tool results, all of whose numbers were found
            pdf.set_text_color(20, 130, 70)
            pdf.multi_cell(0, 5, "Number check passed: every number in this answer appears in the data "
                                 "the tools returned.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        if turn.get("tables"):
            heading(pdf, "The data behind this answer", size=11)
            for caption, table in turn["tables"]:
                write_table(pdf, caption, table)
    return pdf


def conversation_pdf(turns: list[dict], scope: list[tuple[str, str]], period: str,
                     created: datetime | None = None) -> bytes:
    """The report as PDF bytes, ready for a download button."""
    return bytes(build_pdf(turns, scope, period, created or datetime.now()).output())
