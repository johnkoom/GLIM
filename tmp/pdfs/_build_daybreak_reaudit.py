from __future__ import annotations

from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    PageBreak,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE_MD = ROOT / "GLIM_DAYBREAK_총감사_재감사_2026-08-22.md"
SOURCE_PDF = ROOT / "output" / "pdf" / "GLIM1_총감사_개정판_2026-08-18.pdf"
ADDENDUM_PDF = ROOT / "tmp" / "pdfs" / "GLIM_DAYBREAK_재감사_부록.pdf"
OUTPUT_PDF = ROOT / "output" / "pdf" / "GLIM1_총감사_개정판_v3_DAYBREAK_2026-08-22.pdf"


def font_path(*names: str) -> Path:
    fonts = Path("C:/Windows/Fonts")
    for name in names:
        path = fonts / name
        if path.exists():
            return path
    raise FileNotFoundError(names)


pdfmetrics.registerFont(TTFont("Korean", str(font_path("malgun.ttf", "gulim.ttc"))))
pdfmetrics.registerFont(TTFont("KoreanBold", str(font_path("malgunbd.ttf", "malgun.ttf"))))
# A Korean-capable font is mandatory even inside code blocks because the audit
# uses Korean labels in several equations/contracts. Consolas has no Hangul.
pdfmetrics.registerFont(TTFont("Mono", str(font_path("malgun.ttf"))))


PAGE_W, PAGE_H = A4
NAVY = colors.HexColor("#18263D")
BLUE = colors.HexColor("#2D66B3")
CYAN = colors.HexColor("#16A0A9")
PALE = colors.HexColor("#EEF3F8")
RED = colors.HexColor("#B63A3A")
INK = colors.HexColor("#202832")
MUTED = colors.HexColor("#637083")


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="TitleKR", fontName="KoreanBold", fontSize=23, leading=30,
    textColor=colors.white, alignment=TA_LEFT, spaceAfter=9,
))
styles.add(ParagraphStyle(
    name="SubtitleKR", fontName="Korean", fontSize=10.5, leading=16,
    textColor=colors.HexColor("#D8E6F4"), alignment=TA_LEFT,
))
styles.add(ParagraphStyle(
    name="H1KR", fontName="KoreanBold", fontSize=16, leading=22,
    textColor=NAVY, spaceBefore=10, spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="H2KR", fontName="KoreanBold", fontSize=12.2, leading=17,
    textColor=BLUE, spaceBefore=8, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="BodyKR", fontName="Korean", fontSize=8.8, leading=13.2,
    textColor=INK, spaceAfter=4.5,
))
styles.add(ParagraphStyle(
    name="BulletKR", fontName="Korean", fontSize=8.6, leading=12.8,
    textColor=INK, leftIndent=11, firstLineIndent=-7, bulletIndent=3,
    spaceAfter=2.4,
))
styles.add(ParagraphStyle(
    name="QuoteKR", fontName="KoreanBold", fontSize=9.2, leading=14,
    textColor=NAVY, leftIndent=12, rightIndent=12, borderColor=CYAN,
    borderWidth=0, borderPadding=6, backColor=PALE, spaceBefore=5, spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="CodeKR", fontName="Mono", fontSize=7.4, leading=10.4,
    textColor=colors.HexColor("#EAF2FA"), backColor=NAVY,
    borderPadding=7, leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="SmallKR", fontName="Korean", fontSize=7.2, leading=10.5,
    textColor=MUTED,
))


def esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def inline(text: str) -> str:
    text = esc(text)
    text = re.sub(r"`([^`]+)`", r'<font name="Mono" color="#2D66B3">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r'<b>\1</b>', text)
    url_re = r"(https?://[^\s<]+)"
    text = re.sub(url_re, r'<link href="\1" color="#2D66B3">\1</link>', text)
    return text


def parse_table(lines: list[str]) -> Table:
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows.append([Paragraph(inline(c), styles["SmallKR"]) for c in cells])
    cols = len(rows[0])
    widths = [(PAGE_W - 34 * mm) / cols] * cols
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "KoreanBold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CAD4DF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, 12 * mm, stroke=0, fill=1)
    canvas.setFont("Korean", 7.5)
    canvas.setFillColor(colors.HexColor("#D7E2ED"))
    canvas.drawString(17 * mm, 5.1 * mm, "GLIM1 총감사 · Daybreak 재감사 부록")
    canvas.drawRightString(PAGE_W - 17 * mm, 5.1 * mm, f"ADDENDUM {doc.page}")
    canvas.restoreState()


class AddendumDoc(BaseDocTemplate):
    def __init__(self, path: Path):
        super().__init__(
            str(path), pagesize=A4,
            leftMargin=17 * mm, rightMargin=17 * mm,
            topMargin=16 * mm, bottomMargin=18 * mm,
        )
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="main")
        self.addPageTemplates(PageTemplate(id="body", frames=[frame], onPage=footer))


def title_page() -> list:
    box = Table([[Paragraph("GLIM1 총감사", styles["TitleKR"]),
                  Paragraph("DAYBREAK<br/>RE-AUDIT", ParagraphStyle(
                      "Tag", parent=styles["TitleKR"], fontSize=12, leading=15,
                      textColor=colors.HexColor("#75D4DA"), alignment=TA_CENTER,
                  ))]], colWidths=[125 * mm, 45 * mm])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (0, 0), 11 * mm),
        ("RIGHTPADDING", (-1, 0), (-1, 0), 7 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 16 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16 * mm),
        ("BOX", (0, 0), (-1, -1), 0, NAVY),
    ]))
    callout = Table([[Paragraph(
        "핵심 정정: GLIM58은 정보 손실 코드가 아니다. 충돌 없는 구조 주소이며, "
        "제약은 정보량이 아니라 선형 입력 자유도에 있다.",
        ParagraphStyle("Call", parent=styles["QuoteKR"], fontSize=12, leading=18,
                       textColor=colors.white, backColor=BLUE, borderPadding=12),
    )]], colWidths=[170 * mm])
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BLUE),
        ("BOX", (0, 0), (-1, -1), 0, BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 8 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8 * mm),
    ]))
    return [
        Spacer(1, 12 * mm), box, Spacer(1, 12 * mm), callout, Spacer(1, 12 * mm),
        Paragraph("기존 23쪽 총감사를 원문 보존한 뒤, 코드·원시결과·판정문을 다시 대조해 "
                  "잘못된 인과와 아직 비어 있는 실험 칸을 분리했다.", styles["BodyKR"]),
        Spacer(1, 5 * mm),
        Paragraph("작성일 2026-08-22 · 증거 인덱스 834건 · GLIM61-148 후속 반영", styles["SmallKR"]),
        PageBreak(),
    ]


def markdown_story(text: str) -> list:
    story = []
    lines = text.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []
    while i < len(lines):
        line = lines[i]
        if line.startswith("# GLIM1 총감사"):
            i += 1
            continue
        if line.startswith("작성일:") or line.startswith("범위:") or line.startswith("목적:"):
            i += 1
            continue
        if line.startswith("```"):
            if in_code:
                story.append(Paragraph("<br/>".join(esc(x) for x in code_lines), styles["CodeKR"]))
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            story.append(KeepTogether([parse_table(table_lines), Spacer(1, 4 * mm)]))
            continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["H1KR"]))
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["H2KR"]))
        elif line.startswith("> "):
            quote = [line[2:]]
            i += 1
            while i < len(lines) and lines[i].startswith("> "):
                quote.append(lines[i][2:])
                i += 1
            story.append(Paragraph(inline(" ".join(quote)), styles["QuoteKR"]))
            continue
        elif re.match(r"^\d+\. ", line):
            story.append(Paragraph("• " + inline(re.sub(r"^\d+\. ", "", line)), styles["BulletKR"]))
        elif line.startswith("- "):
            story.append(Paragraph("• " + inline(line[2:]), styles["BulletKR"]))
        elif line.strip():
            story.append(Paragraph(inline(line.strip()), styles["BodyKR"]))
        else:
            story.append(Spacer(1, 1.5 * mm))
        i += 1
    return story


def build() -> None:
    ADDENDUM_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    text = SOURCE_MD.read_text(encoding="utf-8")
    doc = AddendumDoc(ADDENDUM_PDF)
    story = title_page() + markdown_story(text)
    doc.build(story)

    writer = PdfWriter()
    for page in PdfReader(str(SOURCE_PDF)).pages:
        writer.add_page(page)
    for page in PdfReader(str(ADDENDUM_PDF)).pages:
        writer.add_page(page)
    with OUTPUT_PDF.open("wb") as fh:
        writer.write(fh)

    reader = PdfReader(str(OUTPUT_PDF))
    if len(reader.pages) <= len(PdfReader(str(SOURCE_PDF)).pages):
        raise RuntimeError("addendum pages were not appended")
    print(f"OUTPUT={OUTPUT_PDF}")
    print(f"PAGES={len(reader.pages)}")


if __name__ == "__main__":
    build()
