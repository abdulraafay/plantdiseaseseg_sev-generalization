#!/usr/bin/env python
"""Build the dissertation as a Word document in the required LJMU format.

Formatting follows the programme's *Thesis+Report Template Final* and the
*Final Thesis Report structure* slides:

* A4; 2.5 cm margins on all sides
* body text 1.5-spaced, justified, 12 pt Times New Roman; chapter headings
  centred
* front matter in the required order: title page, declaration,
  acknowledgements, abstract, contents, list of tables, list of figures,
  list of abbreviations
* table caption above the table, figure caption below the figure
* references, then appendices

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
from docx.shared import Cm, Mm, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "docs" / "thesis"

FONT = "Times New Roman"
BODY_PT = 12
MARGIN_MM = 25.0         # 2.5 cm on all sides (Thesis-Formating p1/p17)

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
    section.left_margin = Mm(MARGIN_MM)
    section.right_margin = Mm(MARGIN_MM)
    section.top_margin = Mm(MARGIN_MM)
    section.bottom_margin = Mm(MARGIN_MM)


def _pin_font(rpr) -> None:
    """Pin the Latin font on a style and drop any theme-font override.

    python-docx builds on Word's own template, whose heading styles point at the
    theme's *major* font (``majorHAnsi``). Word gives a theme attribute
    precedence over an explicit ``w:ascii``, so a style that carries both renders
    in the theme font -- Calibri Light, or Aptos Display in newer Office --
    rather than the one requested. That is neither Times New Roman nor Arial, the
    only two fonts the LJMU guidance permits (slide 17), so the theme attributes
    are removed and the explicit font is set on all four scripts.
    """
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        attr = qn("w:" + a)
        if rf.get(attr) is not None:
            del rf.attrib[attr]
    for a in ("ascii", "hAnsi", "eastAsia", "cs"):
        rf.set(qn("w:" + a), FONT)


def _blacken(rpr) -> None:
    """Replace the built-in heading colour (theme accent blue) with black.

    The programme template leaves heading colour unset, so it inherits black
    from Normal; Word's built-in heading styles are blue instead.
    """
    col = rpr.find(qn("w:color"))
    if col is None:
        return
    for a in ("themeColor", "themeShade", "themeTint"):
        attr = qn("w:" + a)
        if col.get(attr) is not None:
            del col.attrib[attr]
    col.set(qn("w:val"), "000000")


def set_base_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(BODY_PT)
    _pin_font(normal.element.get_or_add_rPr())
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY   # body text justified (slide 17)

    # Chapter headings centred, matching the template's Heading 1 style.
    for lvl in (1, 2, 3, 4):
        try:
            h = doc.styles[f"Heading {lvl}"]
        except KeyError:
            continue
        h.font.name = FONT
        h.font.size = Pt(16 if lvl == 1 else BODY_PT)
        _pin_font(h.element.get_or_add_rPr())
        _blacken(h.element.get_or_add_rPr())
        if lvl == 1:
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Every other style that inherited the theme font (Heading 5-9, Title,
    # Subtitle, the accent table styles, ...) is pinned too, so nothing in the
    # document can silently fall back to the theme font. Heading-like styles
    # also lose Word's built-in blue, so no heading renders in a colour the
    # programme template does not use.
    heading_like = re.compile(r"^(Heading \d|Title$|Subtitle$)")
    for s in doc.styles:
        rpr = s.element.find(qn("w:rPr"))
        if rpr is None:
            continue
        rf = rpr.find(qn("w:rFonts"))
        if rf is not None and any(
                rf.get(qn("w:" + a)) is not None
                for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme")):
            _pin_font(rpr)
        if heading_like.match(s.name):
            _blacken(rpr)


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
# headings
# --------------------------------------------------------------------------- #

CHAPTER_RE = re.compile(r"^Chapter\s+(\d+)\s*[\u2014\u2013-]\s*(.+)$", re.I)
SECTION_RE = re.compile(r"^(\d+(?:\.\d+)+)\s+(.*)$")

# Tab stop where the heading text starts, measured from the left margin
# (Thesis-Formating p17: 1.27 cm for levels 2, 1.90 cm for level 3).
SECTION_TAB_CM = {2: 1.27, 3: 1.90, 4: 1.90}


def add_chapter_heading(doc: Document, text: str, break_before: bool = False) -> None:
    """'CHAPTER n' and the title on two centred 16 pt bold lines (Body template)."""
    m = CHAPTER_RE.match(text.strip())
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.page_break_before = break_before
    pf.space_before = Pt(0)
    pf.space_after = Pt(18)
    pf.line_spacing = 1.5
    first = f"CHAPTER {m.group(1)}" if m else text.strip().upper()
    r = p.add_run(first)
    r.bold = True
    r.font.size = Pt(16)
    if m:
        r.add_break()
        r2 = p.add_run(m.group(2).strip().upper())
        r2.bold = True
        r2.font.size = Pt(16)


def add_section_heading(doc: Document, text: str, level: int) -> None:
    """Numbered heading with the title at the template's tab stop."""
    m = SECTION_RE.match(text.strip())
    p = doc.add_paragraph(style=f"Heading {level}")
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.5
    if not m:
        r = p.add_run(text.strip())
        r.bold = True
        return
    num, title = m.group(1), m.group(2)
    tab_cm = SECTION_TAB_CM.get(level)
    if tab_cm:
        pf.tab_stops.add_tab_stop(Cm(tab_cm))
    r = p.add_run(num)
    r.bold = True
    if tab_cm:
        r.add_tab()
        r2 = p.add_run(title)
        r2.bold = True
    else:
        p.add_run(" " + title).bold = True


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
            txt = tok[1:-1]
            r = par.add_run(txt)
            r.font.name = FONT
            if len(txt) == 1 and txt.isalpha():
                r.italic = True
        else:
            par.add_run(tok)


# --------------------------------------------------------------------------- #
# block markdown -> document
# --------------------------------------------------------------------------- #

def _table_cells(line: str) -> list[str]:
    """Split one markdown table row into cells.

    A cell may contain a literal pipe written as ``\\|`` (e.g. an absolute-value
    notation such as ``\\|severity error\\|``); splitting on every ``|`` would
    shatter that cell into extra columns, so only unescaped pipes separate cells.
    """
    line = line.strip().strip("|")
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line)]


def add_table(doc: Document, block: list[str]) -> None:
    rows = [_table_cells(ln) for ln in block]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        # Almost always an unescaped '|' inside a cell (write '\\|' for a
        # literal pipe); the surplus cells would be silently dropped.
        print(f"[warn] table rows have inconsistent column counts {sorted(widths)} -- "
              f"check for an unescaped '|' in: {rows[0][0][:40]!r}")
    if not rows:
        return
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.autofit = True
    # The experiment register is wider than the other tables: fix its columns so
    # the rows stay short instead of wrapping into a second page.
    register = rows[0][0].strip() == "ID"
    if register:
        t.autofit = False
        widths = [Cm(1.2), Cm(5.3), Cm(3.0), Cm(4.1), Cm(2.3)]
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            if j >= len(t.columns):
                continue
            para = t.cell(i, j).paragraphs[0]
            para.paragraph_format.line_spacing = 1.0
            para.paragraph_format.keep_together = True
            if i < len(rows) - 1:
                para.paragraph_format.keep_with_next = True
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_runs(para, cell)
            for r in para.runs:
                r.font.size = Pt(8 if register else 9)
                if i == 0:
                    r.bold = True
    if register:
        for row in t.rows:
            for j, cell in enumerate(row.cells):
                cell.width = widths[j]
        # Repeat the header if the table ever spills, and keep rows intact.
        trPr = t.rows[0]._tr.get_or_add_trPr()
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        trPr.append(header)
        for row in t.rows:
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
    doc.add_paragraph()


def _new_numbered_list(doc: Document) -> int:
    """Create a fresh decimal list definition that restarts at 1.

    Word's built-in List Number style shares one numbering sequence across the
    whole document, so a second numbered list continues 7, 8, ... instead of
    restarting. A new w:num with a startOverride gives each list its own count.
    """
    numbering = doc.part.numbering_part.element
    nums = numbering.findall(qn("w:num"))
    new_id = max((int(n.get(qn("w:numId"))) for n in nums), default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(new_id))
    abs_id = OxmlElement("w:abstractNumId")
    abs_id.set(qn("w:val"), "7")  # the abstract definition used by List Number
    num.append(abs_id)
    override = OxmlElement("w:lvlOverride")
    override.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:startOverride")
    start.set(qn("w:val"), "1")
    override.append(start)
    num.append(override)
    numbering.append(num)
    return new_id


def _apply_num_id(paragraph, num_id: int) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId")
    numId.set(qn("w:val"), str(num_id))
    numPr.append(ilvl)
    numPr.append(numId)
    pPr.append(numPr)


def _add_md(doc: Document, text: str, chapter_break: bool = False) -> None:
    """Render markdown, joining consecutive source lines into one paragraph.

    Markdown paragraphs wrap across lines; each block must become a *single*
    Word paragraph, otherwise every line is a "last line" and justification
    never applies.
    """
    lines = text.splitlines()
    n = len(lines)
    i = 0
    para: list[str] = []
    item: list[str] | None = None
    item_style = "List Bullet"
    current_num_id: int | None = None
    prev_ordered = False

    def flush_para() -> None:
        if para:
            text = " ".join(para)
            p = doc.add_paragraph()
            add_runs(p, text)
            if TABLE_CAP_RE.match(text):
                # Table titles share the figure-title look: Times New Roman
                # 12 pt italic, centred (slide 17 gives 12 pt; no caption rule
                # exists, so figure and table titles are kept identical).
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                for r in p.runs:
                    r.italic = True
                    r.font.size = Pt(BODY_PT)
            para.clear()

    def flush_item() -> None:
        nonlocal item
        if item:
            p = doc.add_paragraph(style=item_style)
            if item_style == "List Number" and current_num_id is not None:
                _apply_num_id(p, current_num_id)
            add_runs(p, " ".join(item))
            item = None

    while i < n:
        raw = lines[i]
        s = raw.strip()
        indented = raw[:1] in (" ", "\t")

        if s == "<!-- pagebreak -->":
            flush_para(); flush_item()
            add_page_break(doc)
            prev_ordered = False
            i += 1
            continue

        if s.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            flush_para(); flush_item()
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i]); i += 1
            add_table(doc, block)
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush_para(); flush_item()
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and CHAPTER_RE.match(text):
                add_chapter_heading(doc, text, break_before=chapter_break)
            elif level >= 2:
                add_section_heading(doc, text, level)
            else:
                doc.add_heading(text, level=level)
            i += 1
            continue

        img = re.match(r"^!\[(.*?)\]\((.*?)\)", s)
        if img:
            flush_para(); flush_item()
            path = (SRC / img.group(2)).resolve()
            if path.exists():
                # Figure caption sits BELOW the figure (Final-check-points p4;
                # suggestions slide). Tables keep their caption above.
                doc.add_picture(str(path), width=Mm(150))
                shot = doc.inline_shapes[-1]
                # Portrait panels can exceed the text area and push their
                # caption onto the next page.  Cap the height and keep the
                # figure with its caption.
                max_h = Mm(185)
                if shot.height > max_h:
                    ratio = max_h / shot.height
                    shot.height = max_h
                    shot.width = int(shot.width * ratio)
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.paragraphs[-1].paragraph_format.keep_with_next = True
                if img.group(1):
                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cap.paragraph_format.keep_with_next = False
                    r = cap.add_run(img.group(1)); r.italic = True; r.font.size = Pt(BODY_PT)
            else:
                doc.add_paragraph(f"[missing figure: {img.group(2)}]")
            i += 1
            continue

        mb = re.match(r"^[-*]\s+(.*)$", s)
        mn = re.match(r"^\d+\.\s+(.*)$", s)
        if mb or mn:
            flush_para(); flush_item()
            item = [(mb or mn).group(1)]
            item_style = "List Bullet" if mb else "List Number"
            if mn and not prev_ordered:
                current_num_id = _new_numbered_list(doc)
            prev_ordered = bool(mn)
            i += 1
            continue

        if not s:
            flush_para(); flush_item()
            prev_ordered = False
            i += 1
            continue

        # an indented line directly after a list item continues that item
        if item is not None and indented:
            item.append(s)
            i += 1
            continue

        flush_item()
        prev_ordered = False
        para.append(s)
        i += 1

    flush_para(); flush_item()


# --------------------------------------------------------------------------- #
# section filtering (full vs supervisor profile)
# --------------------------------------------------------------------------- #

_HEAD_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_SEC_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)")


def _blocks(text: str) -> list[tuple[int, str | None, list[str]]]:
    """Split markdown into (level, heading, body-lines) blocks."""
    blocks: list[tuple[int, str | None, list[str]]] = []
    cur: list | None = None
    for line in text.splitlines():
        m = _HEAD_RE.match(line)
        if m:
            if cur is not None:
                blocks.append(tuple(cur))  # type: ignore[arg-type]
            cur = [len(m.group(1)), m.group(2).strip(), []]
        elif cur is None:
            cur = [0, None, [line]]
        else:
            cur[2].append(line)
    if cur is not None:
        blocks.append(tuple(cur))  # type: ignore[arg-type]
    return blocks


def _section_number(heading: str | None) -> str | None:
    if not heading:
        return None
    m = _SEC_NUM_RE.match(heading)
    return m.group(1) if m else None


def _included(num: str | None, include: set[str]) -> bool:
    """True if the section number, or a chapter prefix of it, is in ``include``."""
    if num is None:
        return False
    if num in include:
        return True
    parts = num.split(".")
    return any(".".join(parts[:k]) in include for k in range(1, len(parts)))


def add_markdown(doc: Document, text: str, include: set[str] | None = None,
                 chapter_break: bool = False) -> None:
    """Render markdown. With ``include`` set, keep every heading but only the
    body of sections whose number is listed (used for the supervisor profile)."""
    if include is None:
        _add_md(doc, text, chapter_break=chapter_break)
        return
    for level, heading, body in _blocks(text):
        if heading is not None:
            doc.add_heading(heading, level=level)
        if level == 1 or _included(_section_number(heading), include):
            _add_md(doc, "\n".join(body))


def load_include(src: Path) -> set[str]:
    """Section numbers to include in the supervisor build.

    One per line in ``supervisor_include.txt`` (``#`` starts a comment); a
    prefix such as ``4`` includes every section of that chapter. An empty or
    missing file falls back to including the whole results/discussion block.
    """
    path = src / "supervisor_include.txt"
    if not path.exists():
        return {"4", "5", "6", "1.3", "1.4"}
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.add(s)
    return out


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
    p = doc.add_paragraph(
        "The work presented in this thesis is my own. Where I have consulted "
        "the work of others, it is clearly attributed. The experimental code, "
        "configuration files and result records that support every number in "
        "this thesis are available at "
        "https://doi.org/10.5281/zenodo.25042368 (archived from "
        "https://github.com/abdulraafay/plantdiseaseseg_sev-generalization). "
        "The PlantSeg v7 dataset is available at "
        "https://doi.org/10.5281/zenodo.17719108. "
        "Both resources were accessed on 10 December 2026."
    )
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph()
    p = doc.add_paragraph()
    r = p.add_run("Statement on the use of AI")
    r.bold = True
    r.font.size = Pt(11)
    p = doc.add_paragraph()
    r = p.add_run(
        "Generative AI tools were used as support tools during this project, "
        "not as substitutes for the author's work. The tool used was Claude "
        "(Anthropic), accessed through its web interface. Where Gen AI output "
        "was used, I applied my own intelligence and experience, checked it "
        "against the data and primary sources, and only then used it. Its use "
        "was confined to language editing and grammar checking; exploratory "
        "literature searches; exploring appropriate statistical tests and "
        "debugging analysis code; and checking formatting and consistency. "
        "No confidential, personal or unpublished third-party data were "
        "entered into any AI tool. AI tools did not generate the experimental "
        "data, results or conclusions. No part of this thesis copies Gen AI "
        "output without acknowledgement. The author designed the study, ran "
        "the experiments, analysed the data, interpreted the results and wrote "
        "the thesis, and remains responsible for all content."
    )
    r.font.size = Pt(11)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run("Signed: ").bold = True
    p.add_run("________________________")
    p = doc.add_paragraph()
    p.add_run("Date: ").bold = True
    p.add_run("________________________")
    add_page_break(doc)


CAPTION_RE = re.compile(r"^!\[((?:Figure|Table)\s[^\]]*)\]")
TABLE_CAP_RE = re.compile(r"^(Table (?:\d+|[A-Z])\.\d+ — .+)$")


def collect_captions(src: Path, include: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Figure and table captions, in document order, from the chapter sources.

    With ``include`` set, captions in sections that are not part of the build
    are skipped, so the lists match the document.
    """
    figs: list[str] = []
    tabs: list[str] = []
    for ch in sorted(src.glob("ch*.md")) + sorted(src.glob("appendix*.md")):
        sec: str | None = None
        for line in ch.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            mh = _HEAD_RE.match(s)
            if mh:
                sec = _section_number(mh.group(2).strip())
                continue
            if include is not None and sec is not None and not _included(sec, include):
                continue
            m = CAPTION_RE.match(s)
            if m:
                (figs if m.group(1).startswith("Figure") else tabs).append(m.group(1))
                continue
            mt = TABLE_CAP_RE.match(s)
            if mt:
                tabs.append(mt.group(1))
    return figs, tabs


def add_front_matter(doc: Document, figs: list[str], tabs: list[str]) -> None:
    # Section order per the structure slides: Declaration, Acknowledgements,
    # Abstract, Contents, List of Tables, List of Figures, List of Abbreviations.
    ack = SRC / "acknowledgements.md"
    if ack.exists():
        doc.add_heading("Acknowledgements", level=1)
        add_markdown(doc, ack.read_text(encoding="utf-8"))
    add_page_break(doc)

    doc.add_heading("Abstract", level=1)
    abstract = SRC / "abstract.md"
    if abstract.exists():
        add_markdown(doc, abstract.read_text(encoding="utf-8"))
    kw = SRC / "keywords.md"
    if kw.exists():
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        r = p.add_run("Keywords: ")
        r.bold = True
        p.add_run(kw.read_text(encoding="utf-8").strip())
    add_page_break(doc)

    add_toc(doc, "Table of Contents", r'TOC \o "1-3" \h \z \u')
    add_page_break(doc)

    doc.add_heading("List of Tables", level=1)
    if tabs:
        for c in tabs:
            doc.add_paragraph(c, style="List Bullet")
    else:
        doc.add_paragraph("No numbered tables.")
    doc.add_paragraph()

    doc.add_heading("List of Figures", level=1)
    if figs:
        for c in figs:
            doc.add_paragraph(c, style="List Bullet")
    else:
        doc.add_paragraph("No numbered figures.")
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
    ap.add_argument("--profile", choices=["full", "supervisor"], default="full",
                    help="full = complete thesis; supervisor = full layout and all "
                         "headings, but only the sections listed in "
                         "supervisor_include.txt")
    args = ap.parse_args()
    src = Path(args.src)
    if args.out:
        out = Path(args.out)
    elif args.profile == "supervisor":
        out = src / "LJMU_MSc_Thesis_supervisor.docx"
    else:
        out = src / "LJMU_MSc_Thesis.docx"

    include = load_include(src) if args.profile == "supervisor" else None

    doc = Document()
    set_base_style(doc)
    set_margins(doc.sections[0])
    add_footer_page_numbers(doc.sections[0])

    chapters = sorted(p for p in src.glob("ch*.md"))
    figs, tabs = collect_captions(src, include)

    add_title_page(doc)
    ded = src / "dedication.md"
    if ded.exists():
        # The title page already ends with a page break; a second one here
        # produced the blank page 2.
        doc.add_heading("Dedication", level=1)
        add_markdown(doc, ded.read_text(encoding="utf-8"))
    add_declaration(doc)
    add_front_matter(doc, figs, tabs)

    for idx, ch in enumerate(chapters):
        add_markdown(doc, ch.read_text(encoding="utf-8"), include,
                     chapter_break=(idx > 0))

    refs = src / "references.md"
    if refs.exists():
        add_markdown(doc, refs.read_text(encoding="utf-8"))
    add_page_break(doc)

    appendix = src / "appendix.md"
    if appendix.exists():
        add_markdown(doc, appendix.read_text(encoding="utf-8"))

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    print(f"wrote {out}  (profile: {args.profile})")
    print(f"  chapters: {len(chapters)}  paragraphs: {len(doc.paragraphs)}  "
          f"~{words} words in body paragraphs")


if __name__ == "__main__":
    main()
