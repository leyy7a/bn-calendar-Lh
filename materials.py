"""
materials.py - Read the student's study materials.

Kept deliberately simple: each material file is one concept, and its page count
is used as a rough "volume" (how much there is to study).  Difficulty comes from
the student's own easy/hard rating in the settings file.

Volume factor (used only when splitting hours across concepts) is RELATIVE to
the other materials of the same exam:
    factor = pages / median pages of that exam's materials, clipped to [0.67, 1.5]
So a 60-page deck next to two 30-page decks gets 1.5, the 30-page ones 1.0.
Unknown page counts get 1.0.
"""

import os

import statistics

MIN_FACTOR, MAX_FACTOR = 0.67, 1.5


def page_count(path):
    if not path or not os.path.exists(path):
        return None
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            return len(PdfReader(path).pages)
        except Exception:
            return None
    return None


def volume_factor(pages, median):
    if not pages or not median:
        return 1.0
    return round(min(max(pages / median, MIN_FACTOR), MAX_FACTOR), 2)


def concept_volumes(exam):
    """{concept_name: (pages, factor)} for one exam."""
    pages = {c["name"]: c.get("pages") or page_count(c.get("file")) for c in exam["concepts"]}
    known = [p for p in pages.values() if p]
    median = statistics.median(known) if known else None
    return {name: (p, volume_factor(p, median)) for name, p in pages.items()}


def make_sample_pdfs(folder, specs):
    """Create small placeholder PDFs so the demo runs without real course material."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    os.makedirs(folder, exist_ok=True)
    for filename, title, pages in specs:
        path = os.path.join(folder, filename)
        c = canvas.Canvas(path, pagesize=letter)
        for p in range(1, pages + 1):
            c.setFont("Helvetica-Bold", 20)
            c.drawString(72, 700, title)
            c.setFont("Helvetica", 12)
            c.drawString(72, 670, f"Placeholder study material - page {p} of {pages}")
            c.showPage()
        c.save()
