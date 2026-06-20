"""
Report export -- markdown and PDF.

Both exports are triggered only by an explicit Streamlit download button
click (browser-native download, no server-side file write, no email/send
action). This is the human-in-the-loop checkpoint for this agent: the
pipeline never auto-saves or auto-sends anything on its own.
"""
from __future__ import annotations

import re

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _sanitize_for_pdf(text: str) -> str:
    # fpdf2's core fonts are latin-1 only; swap a few common unicode
    # punctuation/symbols for ASCII so report generation never crashes on
    # currency signs, smart quotes, or emoji-free bullets.
    replacements = {
        "₹": "Rs.", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "ignore").decode("latin-1")


def markdown_to_pdf_bytes(markdown_text: str, title: str = "Competitive Analysis Briefing") -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    for raw_line in markdown_text.splitlines():
        line = _sanitize_for_pdf(raw_line.rstrip())
        stripped = line.strip()

        if not stripped:
            pdf.ln(3)
            continue

        cell_kwargs = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        if stripped.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 9, re.sub(r"^#\s*", "", stripped), **cell_kwargs)
        elif stripped.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.ln(2)
            pdf.multi_cell(0, 8, re.sub(r"^##\s*", "", stripped), **cell_kwargs)
        elif stripped.startswith("**") and stripped.endswith("**"):
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(0, 7, stripped.strip("*"), **cell_kwargs)
        elif stripped.startswith("- "):
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, f"  -  {stripped[2:]}", **cell_kwargs)
        elif stripped.startswith("*") and stripped.endswith("*"):
            pdf.set_font("Helvetica", "I", 9)
            pdf.multi_cell(0, 6, stripped.strip("*"), **cell_kwargs)
        elif stripped.startswith("---"):
            pdf.ln(2)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, stripped, **cell_kwargs)

    return bytes(pdf.output())
