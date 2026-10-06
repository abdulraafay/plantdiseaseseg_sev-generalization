#!/usr/bin/env python
"""Build the dissertation as a Word document in LJMU's required format.

Formatting follows LJMU's *Policy and Guidance for the Presentation and Deposit
of Research Theses*:

* A4; binding-edge margin >= 40 mm, other margins >= 15 mm
* main text 1.5-spaced; 12 pt Times New Roman (the policy allows any readable
  font at an equivalent size)
* one Arabic page-number sequence from the title page (= page 1); the number is
  hidden on the title page
* required front matter: title page, declaration, abstract (~300 words),
  list of contents

Content lives as Markdown under ``docs/thesis/`` so it stays diff-able and can
be reviewed in git. This script only turns it into Word.

    uv run --with python-docx python scripts/15_build_thesis_docx.py

Output: ``docs/thesis/LJMU_MSc_Thesis.docx``. Open it in Word and update the
Contents / List of Figures fields (Ctrl+A, then F9) to paginate them.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "docs" / "thesis"

FONT = "Times New Roman"
BODY_PT = 12
BINDING_MM = 40          # binding edge
OTHER_MM = 20            # other margins (policy minimum 15 mm)

# Front-matter / metadata for the title page and declaration.
META = dict(
    title="Cross-Crop Generalisation of Deep Segmentation for "
          "Plant-Disease Localisation and Severity Estimation",
    author="Syed Abdul Raafay",
    degree="Master of Science",
    school="School of Computer Science and Mathematics",
    university="Liverpool John Moores University",
    month_year="December 2026",
)


# --------------------------------------------------------------------------- #
# low-level Word helpers
# --------------------------------------------------------------------------- #

def set_margins(section) -> None:
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Mm(BINDING_MM)
    section.right_margin = Mm(OTHER_MM)
    section.top_margin = Mm(OTHER_MM)
    section.bottom_margin = Mm(OTHER_MM)


def set_base_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(BODY_PT)
    # East-Asian font mapping, so Word does not silently substitute.
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), FONT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)


def _field(paragraph, instr: str, placeholder: str = "") -> None:
    """Insert a Word field (PAGE, TOC, ...) into a paragraph."""
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText"); instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t"); text.text = placeholder
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr_el, sep, text, end):
        run._r.append(el)


def add_footer_page_numbers(section) -> None:
    """Arabic page numbers on every page except the title page."""
    section.different_first_page_header_footer = True
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(p, "PAGE", "1")
    # first_page_footer is left empty on purpose -> number hidden on the title page


def add_toc(doc: Document, title: str, instr: str) -> None:
    doc.add_heading(title, level=1)
    p = doc.add_paragraph()
    _field(p, instr, "Right-click here and choose 'Update Field' to build this list.")


def add_page_break(doc: Document) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# --------------------------------------------------------------------------- #
# inline markdown -> runs
# --------------------------------------------------------------------------- #

_INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")


def add_runs(par, text: str) -> None:
    for tok in _INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            par.add_run(tok[1:-1]).italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"
        else:
            par.add_run(tok)


# --------------------------------------------------------------------------- #
# block markdown -> document
# --------------------------------------------------------------------------- #

def add_table(doc: Document, block: list[str]) -> None:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in block]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
    if not rows:
        return
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.autofit = True
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            if j >= len(t.columns):
                continue
            para = t.cell(i, j).paragraphs[0]
            para.paragraph_format.line_spacing = 1.0
            add_runs(para, cell)
            for r in para.runs:
                r.font.size = Pt(9)
                if i == 0:
                    r.bold = True
    doc.add_paragraph()


def add_markdown(doc: Document, text: str) -> None:
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i]); i += 1
            add_table(doc, block)
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            doc.add_heading(m.group(2), level=len(m.group(1)))
            i += 1
            continue

        img = re.match(r"^!\[(.*?)\]\((.*?)\)", s)
        if img:
            path = (SRC / img.group(2)).resolve()
            if path.exists():
                doc.add_picture(str(path), width=Mm(150))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                if img.group(1):
                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = cap.add_run(img.group(1)); r.italic = True; r.font.size = Pt(10)
            else:
                doc.add_paragraph(f"[missing figure: {img.group(2)}]")
            i += 1
            continue

        if re.match(r"^[-*]\s+", s):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, re.sub(r"^[-*]\s+", "", s))
            i += 1
            continue

        if re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\d+\.\s+", "", s))
            i += 1
            continue

        if not s:
            i += 1
            continue

        p = doc.add_paragraph()
        add_runs(p, s)
        i += 1


# --------------------------------------------------------------------------- #
# front matter
# --------------------------------------------------------------------------- #

def add_title_page(doc: Document) -> None:
    def line(text, size=14, bold=False, space=6):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
        return p

    for _ in range(3):
        doc.add_paragraph()
    line(META["title"], size=20, bold=True, space=18)
    doc.add_paragraph()
    line(META["author"], size=16, space=24)
    doc.add_paragraph()
    line(f"A thesis submitted in partial fulfilment of the requirements of "
         f"{META['university']} for the degree of {META['degree']}",
         size=12, space=12)
    doc.add_paragraph()
    line(META["school"], size=12, space=4)
    line(META["university"], size=12, space=4)
    doc.add_paragraph()
    line(META["month_year"], size=12)
    add_page_break(doc)


def add_declaration(doc: Document) -> None:
    doc.add_heading("Declaration", level=1)
    doc.add_paragraph(
        "I declare that no portion of the work referred to in this thesis has "
        "been submitted in support of an application for another degree or "
        "qualification at this or any other university or other institute of "
        "learning."
    )
    doc.add_paragraph(
        "The work presented in this thesis is my own. Where I have consulted "
        "the work of others, it is clearly attributed. The experimental code, "
        "configuration files and result records that support every number in "
        "this thesis are archived with the project repository."
    )
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run("Signed: ").bold = True
    p.add_run("________________________")
    p = doc.add_paragraph()
    p.add_run("Date: ").bold = True
    p.add_run("________________________")
    add_page_break(doc)


CAPTION_RE = re.compile(r"^!\[((?:Figure|Table)\s[^\]]*)\]")


def collect_captions(src: Path) -> tuple[list[str], list[str]]:
    """Figure and table captions, in document order, from the chapter sources."""
    figs: list[str] = []
    tabs: list[str] = []
    for ch in sorted(src.glob("ch*.md")):
        for line in ch.read_text(encoding="utf-8").splitlines():
            m = CAPTION_RE.match(line.strip())
            if m:
                (figs if m.group(1).startswith("Figure") else tabs).append(m.group(1))
    return figs, tabs


def add_front_matter(doc: Document, figs: list[str], tabs: list[str]) -> None:
    doc.add_heading("Abstract", level=1)
    abstract = SRC / "abstract.md"
    if abstract.exists():
        add_markdown(doc, abstract.read_text(encoding="utf-8"))
    add_page_break(doc)

    add_toc(doc, "Table of Contents", r'TOC \o "1-3" \h \z \u')
    add_page_break(doc)

    # Captions carry their numbers in the text, so these are collected rather
    # than driven by a Word "SEQ" field. Page numbers are added once the
    # document is paginated.
    doc.add_heading("List of Figures", level=1)
    for c in figs:
        doc.add_paragraph(c, style="List Bullet")
    doc.add_paragraph()
    doc.add_heading("List of Tables", level=1)
    for c in tabs:
        doc.add_paragraph(c, style="List Bullet")
    add_page_break(doc)

    abbr = SRC / "abbreviations.md"
    if abbr.exists():
        doc.add_heading("List of Abbreviations", level=1)
        add_markdown(doc, abbr.read_text(encoding="utf-8"))
    add_page_break(doc)


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out) if args.out else src / "LJMU_MSc_Thesis.docx"

    doc = Document()
    set_base_style(doc)
    set_margins(doc.sections[0])
    add_footer_page_numbers(doc.sections[0])

    chapters = sorted(p for p in src.glob("ch*.md"))
    figs, tabs = collect_captions(src)

    add_title_page(doc)
    add_declaration(doc)
    add_front_matter(doc, figs, tabs)

    for ch in chapters:
        add_markdown(doc, ch.read_text(encoding="utf-8"))
        add_page_break(doc)

    refs = src / "references.md"
    if refs.exists():
        add_markdown(doc, refs.read_text(encoding="utf-8"))

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    print(f"wrote {out}")
    print(f"  chapters: {len(chapters)}  paragraphs: {len(doc.paragraphs)}  "
          f"~{words} words in body paragraphs")


if __name__ == "__main__":
    main()
