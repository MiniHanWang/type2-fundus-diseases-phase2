"""
build_report_phase2.py

Build a manuscript-style Word report for Phase 2 by reusing the text produced
by generate_writing.py and embedding available figures and tables.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from generate_writing import generate

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "outputs"

REPORT_NAME = "Phase2_Fundus_DL_Report.docx"

TOP_LEVEL_HEADINGS = {
    "ABSTRACT",
    "INTRODUCTION",
    "METHODS",
    "RESULTS",
    "DISCUSSION",
    "LIMITATIONS",
    "CONCLUSION",
    "FIGURE LEGENDS",
    "TABLE NOTES",
}

FIGURE_SPECS = [
    ("fig1_dataset_summary.png", "Figure 1. Dataset composition and task prevalence across the train, validation, and test partitions."),
    ("fig2_roc_curves.png", "Figure 2. Receiver operating characteristic curves for all evaluated backbones across the available prediction tasks."),
    ("fig_training_curves.png", "Figure S1. Training curves summarising optimisation dynamics and validation AUC trajectories."),
    ("fig4_region_masking.png", "Figure 3. Region masking experiment showing performance changes after masking anatomically defined retinal regions."),
    ("fig5_calibration.png", "Figure 4. Calibration curves for the available evaluated tasks."),
]

TABLE_SPECS = [
    ("table1_dataset_summary.csv", "Table 1. Dataset summary by split."),
    ("table2_model_performance.csv", "Table 2. Test-set model performance by backbone and task."),
    ("table_masking_experiment.csv", "Table 3. Region masking experiment results."),
]


def set_default_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    normal.font.size = Pt(11)

    for style_name, size in [("Title", 18), ("Heading 1", 16), ("Heading 2", 13)]:
        style = doc.styles[style_name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        style.font.size = Pt(size)
        style.font.bold = True


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def configure_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    header = section.header
    header_p = header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    header_p.text = "Phase 2 Manuscript Report: Fundus-Based Deep Learning for Systemic Abnormality Prediction"

    footer = section.footer
    footer_p = footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_p.add_run("Page ")
    add_page_number(footer_p)


def add_cover_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Phase 2 Manuscript Report")
    r.bold = True
    r.font.size = Pt(20)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Fundus-Based Deep Learning for Systemic Abnormality Prediction in Type 2 Diabetes")
    r.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Zhuhai People's Hospital MMC\nApril 2026").italic = True

    doc.add_page_break()


def split_manuscript_sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    current_title: str | None = None
    current_blocks: list[str] = []

    for raw_block in text.split("\n\n"):
        block = raw_block.strip()
        if not block:
            continue

        if block in TOP_LEVEL_HEADINGS:
            if current_title is not None:
                sections.append((current_title, current_blocks))
            current_title = block
            current_blocks = []
            continue

        if current_title is None:
            current_title = "FRONT MATTER"
        current_blocks.append(block)

    if current_title is not None:
        sections.append((current_title, current_blocks))

    return sections


def add_body_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.first_line_indent = Inches(0.3)
    paragraph.add_run(text)


def add_section_title(doc: Document, title: str, level: int = 1) -> None:
    doc.add_heading(title, level=level)


def add_manuscript_text(doc: Document, text: str) -> None:
    for title, blocks in split_manuscript_sections(text):
        if title == "FRONT MATTER":
            for idx, block in enumerate(blocks):
                paragraph = doc.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                run = paragraph.add_run(block)
                if idx == 0:
                    run.bold = True
                    run.font.size = Pt(15)
                else:
                    run.font.size = Pt(12)
            continue

        add_section_title(doc, title.title() if title != "FIGURE LEGENDS" else "Figure Legends", level=1)

        for block in blocks:
            if title in {"FIGURE LEGENDS", "TABLE NOTES"}:
                add_body_paragraph(doc, block)
            else:
                add_body_paragraph(doc, block)


def add_figure_section(doc: Document) -> None:
    doc.add_heading("Figures", level=1)
    for filename, caption in FIGURE_SPECS:
        path = OUT / "figures" / filename
        if not path.exists():
            continue
        doc.add_picture(str(path), width=Inches(6.2))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(caption)
        run.italic = True
        p.paragraph_format.space_after = Pt(10)


def format_cell_value(value) -> str:
    if pd.isna(value):
        return "N/A"
    if isinstance(value, float):
        if math.isnan(value):
            return "N/A"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def add_table_from_csv(doc: Document, csv_path: Path, title: str) -> None:
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    p = doc.add_paragraph()
    r = p.add_run(title)
    r.bold = True
    p.paragraph_format.space_after = Pt(6)

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    header_cells = table.rows[0].cells
    for idx, col in enumerate(df.columns):
        header_cells[idx].text = str(col)

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row.tolist()):
            cells[idx].text = format_cell_value(value)

    doc.add_paragraph("")


def add_tables_section(doc: Document) -> None:
    doc.add_heading("Tables", level=1)
    for filename, title in TABLE_SPECS:
        add_table_from_csv(doc, OUT / "tables" / filename, title)


def build_report(output_path: str | None = None) -> Path:
    output = Path(output_path) if output_path else OUT / REPORT_NAME
    output.parent.mkdir(parents=True, exist_ok=True)

    manuscript_text = generate(out_txt=str(OUT / "scientific_writing_phase2.txt"))

    doc = Document()
    set_default_style(doc)
    configure_header_footer(doc)
    add_cover_page(doc)
    add_manuscript_text(doc, manuscript_text)

    doc.add_section(WD_SECTION.NEW_PAGE)
    add_figure_section(doc)
    add_tables_section(doc)

    doc.save(str(output))
    print(f"Saved report -> {output}")
    return output


if __name__ == "__main__":
    build_report()
