from __future__ import annotations

import io
import math
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(r"C:\Users\kenlu\OneDrive\바탕 화면\글림파일들")
ORIGINAL = Path(r"C:\Users\kenlu\OneDrive\바탕 화면\GLIM1 총감사 — ㅣ=1, ㅇ=0에서 언어모델까지.pdf")
TMP = ROOT / "tmp" / "pdfs" / "glim1_revision"
OUT = ROOT / "output" / "pdf" / "GLIM1_총감사_개정판_2026-08-18.pdf"
TMP.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)

REVISION_NOTE = TMP / "revision_note.pdf"
ADDENDUM = TMP / "inductive_addendum.pdf"
MERGED_RAW = TMP / "merged_raw.pdf"

FONT = r"C:\Windows\Fonts\malgun.ttf"
FONT_BOLD = r"C:\Windows\Fonts\malgunbd.ttf"
pdfmetrics.registerFont(TTFont("Malgun", FONT))
pdfmetrics.registerFont(TTFont("Malgun-Bold", FONT_BOLD))

TEAL = colors.HexColor("#008C86")
DARK = colors.HexColor("#183238")
INK = colors.HexColor("#26383D")
MUTED = colors.HexColor("#617377")
PALE = colors.HexColor("#F2F7F6")
PALE_BLUE = colors.HexColor("#EDF3F6")
PALE_RED = colors.HexColor("#FFF2EF")
RED = colors.HexColor("#D9533F")
GREEN = colors.HexColor("#267A63")
AMBER = colors.HexColor("#B7791F")
GRID = colors.HexColor("#D6E0E1")
WHITE = colors.white

PAGE_W, PAGE_H = A4
LEFT = 17 * mm
RIGHT = 17 * mm
TOP = 18 * mm
BOTTOM = 18 * mm
CONTENT_W = PAGE_W - LEFT - RIGHT


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Malgun-Bold",
            fontSize=24,
            leading=31,
            textColor=DARK,
            alignment=TA_LEFT,
            wordWrap="CJK",
            spaceAfter=9,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName="Malgun",
            fontSize=10.2,
            leading=16,
            textColor=MUTED,
            wordWrap="CJK",
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName="Malgun-Bold",
            fontSize=17,
            leading=23,
            textColor=DARK,
            wordWrap="CJK",
            spaceBefore=5,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Malgun-Bold",
            fontSize=12.4,
            leading=18,
            textColor=DARK,
            wordWrap="CJK",
            spaceBefore=7,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Malgun",
            fontSize=9.1,
            leading=15.2,
            textColor=INK,
            wordWrap="CJK",
            spaceAfter=5,
        ),
        "body_small": ParagraphStyle(
            "body_small",
            parent=base["BodyText"],
            fontName="Malgun",
            fontSize=8.0,
            leading=12.2,
            textColor=INK,
            wordWrap="CJK",
        ),
        "table": ParagraphStyle(
            "table",
            parent=base["BodyText"],
            fontName="Malgun",
            fontSize=7.65,
            leading=11.0,
            textColor=INK,
            wordWrap="CJK",
        ),
        "table_bold": ParagraphStyle(
            "table_bold",
            parent=base["BodyText"],
            fontName="Malgun-Bold",
            fontSize=7.65,
            leading=11.0,
            textColor=DARK,
            wordWrap="CJK",
        ),
        "quote": ParagraphStyle(
            "quote",
            parent=base["BodyText"],
            fontName="Malgun-Bold",
            fontSize=11.0,
            leading=18,
            textColor=DARK,
            wordWrap="CJK",
            leftIndent=7,
            rightIndent=7,
        ),
        "mono": ParagraphStyle(
            "mono",
            parent=base["Code"],
            fontName="Malgun",
            fontSize=8.2,
            leading=13,
            textColor=DARK,
            wordWrap="CJK",
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["BodyText"],
            fontName="Malgun",
            fontSize=7.4,
            leading=10,
            textColor=MUTED,
            wordWrap="CJK",
        ),
        "center": ParagraphStyle(
            "center",
            parent=base["BodyText"],
            fontName="Malgun",
            fontSize=8.2,
            leading=12,
            textColor=INK,
            alignment=TA_CENTER,
            wordWrap="CJK",
        ),
    }


S = _styles()


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, S[style])


def section_kicker(number: str, title: str) -> Table:
    data = [[P(number, "table_bold"), P(title, "table_bold")]]
    t = Table(data, colWidths=[18 * mm, CONTENT_W - 18 * mm], rowHeights=[8 * mm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (0, 0), WHITE),
                ("BACKGROUND", (1, 0), (1, 0), PALE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("BOX", (0, 0), (-1, -1), 0.45, GRID),
            ]
        )
    )
    return t


def callout(title: str, body: str, tone: str = "teal") -> Table:
    if tone == "red":
        bg, edge, title_color = PALE_RED, RED, RED
    elif tone == "amber":
        bg, edge, title_color = colors.HexColor("#FFF8E9"), AMBER, AMBER
    elif tone == "blue":
        bg, edge, title_color = PALE_BLUE, colors.HexColor("#527A8A"), DARK
    else:
        bg, edge, title_color = PALE, TEAL, DARK
    title_p = Paragraph(f"<font color='{title_color.hexval()}'><b>{title}</b></font>", S["body"])
    body_p = P(body, "body")
    t = Table([[title_p], [body_p]], colWidths=[CONTENT_W - 4 * mm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                ("BOX", (0, 0), (-1, -1), 0.35, edge),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return t


def equation_box(lines: list[str]) -> Table:
    rows = [[P(line, "mono")] for line in lines]
    t = Table(rows, colWidths=[CONTENT_W - 4 * mm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7F9FA")),
                ("BOX", (0, 0), (-1, -1), 0.5, GRID),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def data_table(headers: list[str], rows: list[list[str]], widths: list[float]) -> Table:
    data = [[P(h, "table_bold") for h in headers]]
    for row in rows:
        data.append([P(str(v), "table") for v in row])
    t = Table(data, colWidths=widths, repeatRows=1, splitByRow=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F8FAFA")))
    t.setStyle(TableStyle(style))
    return t


def pipeline_diagram() -> Drawing:
    d = Drawing(CONTENT_W, 78)
    labels = [
        ("GLIM58", "구조 주소"),
        ("E phi(x)", "연속 사영"),
        ("S_t", "동적 관계 기억"),
        ("S_t q_t", "문맥 선택 읽기"),
        ("softmax", "음절 공동 출력"),
    ]
    box_w = 83
    gap = (CONTENT_W - box_w * len(labels)) / (len(labels) - 1)
    y = 21
    for i, (top, bottom) in enumerate(labels):
        x = i * (box_w + gap)
        fill = PALE if i not in (2, 3) else PALE_BLUE
        stroke = TEAL if i != 4 else DARK
        d.add(Rect(x, y, box_w, 43, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=1.1))
        d.add(String(x + box_w / 2, y + 27, top, fontName="Malgun-Bold", fontSize=8.5, textAnchor="middle", fillColor=DARK))
        d.add(String(x + box_w / 2, y + 12, bottom, fontName="Malgun", fontSize=6.9, textAnchor="middle", fillColor=MUTED))
        if i < len(labels) - 1:
            x1 = x + box_w + 3
            x2 = x + box_w + gap - 3
            d.add(Line(x1, y + 21, x2, y + 21, strokeColor=MUTED, strokeWidth=1))
            d.add(Line(x2 - 4, y + 24, x2, y + 21, strokeColor=MUTED, strokeWidth=1))
            d.add(Line(x2 - 4, y + 18, x2, y + 21, strokeColor=MUTED, strokeWidth=1))
    return d


def slope_chart() -> Drawing:
    d = Drawing(CONTENT_W, 146)
    values = [("Transformer", 0.196, TEAL), ("mLSTM", 0.118, colors.HexColor("#4D8294")), ("RWKV", 0.115, colors.HexColor("#8AA5AD")), ("HGRN", 0.102, colors.HexColor("#AABAC0"))]
    left = 75
    max_w = CONTENT_W - left - 45
    scale = max_w / 0.21
    d.add(String(0, 131, "Scaling slope magnitude - BPC per data doubling", fontName="Malgun-Bold", fontSize=9, fillColor=DARK))
    d.add(String(CONTENT_W - 2, 131, "larger is better", fontName="Malgun", fontSize=6.8, textAnchor="end", fillColor=MUTED))
    for i, (name, value, color) in enumerate(values):
        y = 103 - i * 25
        d.add(String(0, y + 3, name, fontName="Malgun", fontSize=8, fillColor=INK))
        d.add(Rect(left, y, max_w, 11, fillColor=colors.HexColor("#EEF2F3"), strokeColor=None))
        d.add(Rect(left, y, value * scale, 11, fillColor=color, strokeColor=None))
        d.add(String(left + value * scale + 5, y + 2, f"{value:.3f}", fontName="Malgun-Bold", fontSize=7.5, fillColor=DARK))
    d.add(Line(left, 4, left + max_w, 4, strokeColor=GRID, strokeWidth=0.6))
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20):
        x = left + tick * scale
        d.add(Line(x, 4, x, 8, strokeColor=GRID, strokeWidth=0.6))
        d.add(String(x, -5, f"{tick:.2f}", fontName="Malgun", fontSize=6.3, textAnchor="middle", fillColor=MUTED))
    return d


def _header_footer(canvas_obj: canvas.Canvas, doc: SimpleDocTemplate) -> None:
    canvas_obj.saveState()
    canvas_obj.setStrokeColor(GRID)
    canvas_obj.setLineWidth(0.45)
    canvas_obj.line(LEFT, PAGE_H - 12 * mm, PAGE_W - RIGHT, PAGE_H - 12 * mm)
    canvas_obj.setFont("Malgun-Bold", 7.3)
    canvas_obj.setFillColor(TEAL)
    canvas_obj.drawString(LEFT, PAGE_H - 9.2 * mm, "GLIM1 총감사 개정판")
    canvas_obj.setFont("Malgun", 7.1)
    canvas_obj.setFillColor(MUTED)
    canvas_obj.drawRightString(PAGE_W - RIGHT, PAGE_H - 9.2 * mm, "확장 귀납분석 - 2026-08-18")
    canvas_obj.restoreState()


def build_revision_note() -> None:
    doc = SimpleDocTemplate(
        str(REVISION_NOTE),
        pagesize=A4,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=15 * mm,
        bottomMargin=14 * mm,
        title="GLIM1 총감사 개정 안내",
        author="GLIM project audit",
    )
    story = [
        section_kicker("REV 1", "2026-08-18 개정 안내"),
        Spacer(1, 7 * mm),
        P("GLIM1 총감사 - 원문 이후의 실험이 바꾼 것", "title"),
        P(
            "원감사 11쪽은 2026-08-13 당시 증거를 보존하기 위해 그대로 둔다. 아래 판정은 이후 GLIM61-127과 GLIM3 622-632 결과를 반영한 <b>우선 정정표</b>다. 논문 인용 시 원감사의 제안보다 이 표와 뒤의 확장 귀납분석을 우선한다.",
            "subtitle",
        ),
        data_table(
            ["원감사 항목", "2026-08-18 판정", "논문용 경계"],
            [
                ["1. log decay", "확인", "61의 3시드 +0.0347/+0.0306/+0.0270 BPC, 104의 450M에서도 +0.0377. 시간축 로그 배치는 재현됨."],
                ["2. 자소 one-hot 교체", "대조군으로 유지", "고정 GLIM 기하의 천장을 진단하는 control이다. GLIM 본체 처방으로 자동 승격하지 않는다."],
                ["3. 학습 잔차로 탈출", "118 어림 FAIL", "50/100/200M 3점 slope -0.1206으로 gate -0.137 미달. 탈출 자유도 가설은 남지만 118 레시피는 닫힘."],
                ["4. 프레임 압축", "입력 효율 보조", "상수 비트 제거는 가능하지만 rank를 올리지 않는다. 독립 bit/BCE와 자소 분해 출력은 실패. 최종 joint softmax 유지."],
                ["5. 꼬리로 전선 이동", "보조 평가", "rare/OOV는 GLIM 구조의 고유 장점 후보지만 BPC와 scaling을 대신하지 못한다."],
                ["AREM / exact memory", "본체에서 강등", "exact memory는 cache로 유효하나 shuffled control에서 GLIM 소유권이 사라짐. 본체 엔진이 아니라 보조 확률기."],
            ],
            [34 * mm, 30 * mm, CONTENT_W - 64 * mm],
        ),
        Spacer(1, 5 * mm),
        callout(
            "현재 기본 가설",
            "mLSTM은 아직 GLIM58을 특별히 읽는 것으로 입증되지 않았다. 현재 기본값은 <b>GLIM 입력에서도 잘 작동한 더 좋은 일반 몸통</b>이다. GLIM 고유성은 true phi 대 matched-shuffled phi의 같은 시드 interaction으로만 판정한다.",
            "blue",
        ),
        Spacer(1, 4 * mm),
        P(
            "다음 순서: 126 log-memory-lifetime 단독 판정 -> 127 phi-to-K 단독 판정 -> 이긴 항만 H768 + dropout 0 + LR 8e-4와 결합 -> head 수는 시간칸 해상도로 별도 판정 -> 50M PASS 뒤 scaling curve.",
            "body_small",
        ),
    ]
    doc.build(story)


def build_addendum() -> None:
    doc = SimpleDocTemplate(
        str(ADDENDUM),
        pagesize=A4,
        leftMargin=LEFT,
        rightMargin=RIGHT,
        topMargin=18 * mm,
        bottomMargin=16 * mm,
        title="GLIM1 총감사 확장 귀납분석",
        author="GLIM project audit",
    )
    story = []

    story += [
        section_kicker("06", "확장 귀납분석"),
        Spacer(1, 8 * mm),
        P("RWKV에서 mLSTM까지", "title"),
        P("600개 실험에서 GLIM에 맞는 연산의 일반형을 역으로 도출한다", "subtitle"),
        callout(
            "핵심 결론",
            "GLIM의 성능을 만든 것은 고정 해밍거리나 이진화 자체가 아니었다. <b>고정 글자 코드를 문맥에 따라 다시 해석하는 연산의 관계 차수, 기억 용량, 시간척도 범위</b>가 커질수록 성능이 올랐다.",
        ),
        Spacer(1, 6 * mm),
        pipeline_diagram(),
        Spacer(1, 5 * mm),
        P("이 보고서가 부르는 일반형은 <b>동적 문맥 관계 리프트</b>다. phi(x)는 의미 그 자체가 아니라 충돌 없는 구조 입력이다. 의미는 관측 문맥 속에서 phi(x)와 과거 상태가 상호작용할 때 생긴다."),
        P("특정 구현명을 정답으로 선언하지 않는다. RWKV는 저차 근사, mLSTM은 관계 차수를 한 단계 올린 근사다. Transformer를 아직 못 이긴 원인은 고정 크기 상태로 관계를 계속 압축한다는 데 있다."),
        Spacer(1, 5 * mm),
        callout(
            "확정하지 않는 주장",
            "mLSTM이 GLIM 구조를 특별히 읽었다 / 의미 이해가 해결됐다 / BPC 1.5 경로가 확보됐다 / 50M 절편 이득이 scaling 기울기로 이어진다는 주장은 아직 성립하지 않는다.",
            "red",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("07", "인과 대조가 남긴 증거"),
        Spacer(1, 6 * mm),
        P("600개를 세지 않고, 원인을 분리한 판만 센다", "h1"),
        P("실험들은 독립 표본이 아니라 앞 결과를 보고 다음 실험을 만든 적응적 계보다. PASS 개수의 다수결이 아니라 같은 시험지에서 한 요소만 바꾼 대조, 여러 시드 재현, 규모 반복을 우선했다."),
        data_table(
            ["인과 대조", "관측", "남는 원리"],
            [
                ["GLIM30 입력", "GLIM 8.74 / matched 8.38 / standard 8.37 / random 8.30 PPL", "RWKV 성공을 고정 GLIM 기하의 우월성으로 귀속할 수 없음"],
                ["GLIM31 LIF 제거", "full71 8.73 -> 8.58, bits58 8.74 -> 8.57", "spike 장식보다 연속 사영과 언어 몸통이 중요"],
                ["GLIM61 log tau", "3시드 +0.0347/+0.0306/+0.0270 BPC", "시간축의 조건수와 대역 배치가 실제 성능 변수"],
                ["GLIM105 T128 -> T256", "+0.1592 BPC, back CE +0.1300", "읽을 수 있는 문맥 길이 자체가 병목"],
                ["Mixer 50M", "HAWK +0.0034 / HGRN +0.0543 / mLSTM +0.0860 / Hyena -0.0577", "선택 가능한 관계 기억이 단순 합성곱보다 강함"],
                ["mLSTM 위치별", "front 약 +0.046 / back 약 +0.071 CE", "이득이 문맥이 쌓이는 뒤쪽에서 커짐"],
                ["GLIM122/123", "H768x12 3.0563 / H512x24 3.0584", "같은 규모에서는 폭/깊이보다 총 관계 용량이 우선"],
                ["GLIM622-632", "exact memory는 양성, quotient/shuffle은 동률 또는 부분축만 생존", "AREM은 cache, GLIM 고유 신호는 종성/길이의 작은 부분축"],
            ],
            [34 * mm, 54 * mm, CONTENT_W - 88 * mm],
        ),
        Spacer(1, 5 * mm),
        callout(
            "GLIM substrate의 정확한 지위",
            "phi는 11,172음절에서 injective지만 자소 one-hot의 선형 사영이며 centered rank 약 37, effective rank 약 20이다. 식별에는 충분하지만 정적 의미공간은 아니다.",
            "blue",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("08", "RWKV가 먹힌 이유"),
        Spacer(1, 6 * mm),
        P("충돌 없는 입력을 저비용 시간 통계로 재조직했다", "h1"),
        equation_box(
            [
                "e_t = LN(W phi(x_t) + b)",
                "N_t = lambda * N_(t-1) + exp(k_t) * v_t",
                "D_t = lambda * D_(t-1) + exp(k_t)",
                "u_t = r_t * N_t / D_t",
            ]
        ),
        Spacer(1, 5 * mm),
        P("이 상태는 글자 단위 한국어에서 조사, 어미, 띄어쓰기, 근거리 반복 같은 조건부 통계를 싸게 누적한다. GLIM58이 의미를 준 게 아니라 몸통이 말뭉치에서 의미와 문법을 다시 만들었다."),
        P("그러나 채널별 numerator/denominator는 과거를 분리형 벡터 통계로 압축한다. 여러 사건과 역할이 같은 채널에 겹치면 누가 무엇을 했는지 분리해서 다시 고르기 어렵다. 이게 초기 성능과 scaling wall을 동시에 설명한다."),
        P("시간축도 그냥 길면 되는 게 아니다", "h2"),
        data_table(
            ["항목", "direct decay", "log tau"],
            [
                ["BPC", "3.4411", "3.4064"],
                ["median half-life", "약 1.10", "약 13.67"],
                ["5-50 token lane", "약 1%", "약 39.5%"],
                ["450M 재검정", "3.0559", "3.0182"],
            ],
            [55 * mm, 51 * mm, 51 * mm],
        ),
        Spacer(1, 5 * mm),
        callout(
            "귀납 법칙",
            "망각값 하나를 잘 찾는 문제가 아니다. log2(time scale)가 짧은 문법, 중거리 결합, 긴 주제를 동시에 덮어야 한다. GLIM61은 특히 비어 있던 중거리 lane을 복원해 이겼다.",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("09", "mLSTM이 더 좋아진 이유"),
        Spacer(1, 6 * mm),
        P("기억 상태의 관계 차수가 벡터에서 행렬로 올라갔다", "h1"),
        equation_box(
            [
                "C_t = f_t C_(t-1) + i_t k_t v_t^T",
                "n_t = f_t n_(t-1) + i_t k_t",
                "h_t = q_t^T C_t / max(|q_t^T n_t|, eps)",
                "     = sum_i alpha_(t,i) (q_t^T k_i) v_i",
            ]
        ),
        Spacer(1, 5 * mm),
        P("RWKV의 벡터 기억은 특징별 통계를 남긴다. mLSTM의 C_t는 관측된 key-value 결합을 외적으로 쓴다. 현재 q_t가 과거 key와 맞는 관계를 선택하므로, 같은 단어가 여러 역할로 나타날 때 평균보다 덜 섞인다."),
        data_table(
            ["몸통", "50M BPC", "RWKV 대비", "해석"],
            [
                ["RWKV", "3.4090", "기준", "감쇠 가중 벡터 기억"],
                ["HAWK", "3.4056", "+0.0034", "일반 gated recurrence만으로는 미미"],
                ["HGRN", "3.3547", "+0.0543", "선택적/계층 벡터 기억"],
                ["mLSTM", "3.3229", "+0.0860", "질의 가능한 행렬 연관기억"],
                ["Hyena", "3.4667", "-0.0577", "정적 long convolution은 이 판에서 불리"],
            ],
            [36 * mm, 29 * mm, 30 * mm, CONTENT_W - 95 * mm],
        ),
        Spacer(1, 5 * mm),
        callout(
            "중요한 한계",
            "mLSTM은 RWKV보다 약 18% 많은 파라미터였고 RareBPC는 13.56 -> 13.70으로 오히려 나빠졌다. 따라서 +0.086 전체를 GLIM 구조 해독으로 부르면 틀린다.",
            "red",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("10", "절편은 좋아졌지만 기울기는 남았다"),
        Spacer(1, 6 * mm),
        P("관계 상태가 고정 크기로 압축되는 한 자동으로 1.5가 되지 않는다", "h1"),
        slope_chart(),
        Spacer(1, 5 * mm),
        P("50/100/200M에서 mLSTM slope는 -0.118 BPC/doubling으로 RWKV -0.115보다 조금 낫지만 Transformer -0.196과는 멀다. HGRN은 50M 절편을 고쳤어도 slope -0.102로 오히려 약해졌다."),
        data_table(
            ["실험", "결과", "엄격한 해석"],
            [
                ["GLIM119 depth", "6L ls0 3.2219 -> 12L ls0 약 3.1301", "같은 loss 조건에서 깊이 양성"],
                ["GLIM116 -> 120", "2.3961 -> 2.1099", "깊이 + label smoothing 제거가 함께 바뀌어 전부를 깊이로 귀속 금지"],
                ["GLIM122 width", "H768x12 3.0563, +0.0738", "50M 절편 PASS"],
                ["GLIM123 depth", "H512x24 3.0584", "폭과 사실상 동률, 더 느림"],
                ["GLIM124 dropout", "dropout0 3.09225, +0.03784", "단독 PASS"],
                ["GLIM125 LR", "4e-4 악화, 1.6e-3 무득점", "8e-4 유지"],
            ],
            [36 * mm, 55 * mm, CONTENT_W - 91 * mm],
        ),
        Spacer(1, 5 * mm),
        callout(
            "용량과 데이터의 계약",
            "50M에서 파라미터를 약 2배 늘려도 이득은 약 0.07 BPC였다. 더 큰 몸이 scaling 기울기를 바꾼다는 증거는 아직 없다. 50M PASS 뒤 반드시 100/200/400M curve를 다시 재야 한다.",
            "amber",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("11", "BPC와 의미가 갈라지는 자리"),
        Spacer(1, 6 * mm),
        P("BPC는 의미를 포함하지만 의미 전체는 아니다", "h1"),
        P("BPC는 다음 음절 분포를 압축하는 점수라 문법, 상투 결합, 지역 일관성에 매우 민감하다. 주제 유지, 역할 결합, 사실성, 장거리 사건 추적은 평균 BPC에서 희석될 수 있다."),
        data_table(
            ["현상", "관측", "판정"],
            [
                ["120 의미 순위", "coherent 대 corrupted 60쌍에서 95%", "의미 신호가 0은 아님"],
                ["greedy 반복", "norep4로 반복률 0까지 감소", "출력기 문제로 해결 가능"],
                ["주제 이탈", "모든 decode에서 남음", "학습 분포/기억 문제"],
                ["한국의 수도는", "corpus2 exact prefix 0회", "보지 못한 사실은 loss나 decoder로 생성 불가"],
                ["RareBPC", "mLSTM 50M에서 RWKV보다 악화", "전체 BPC 상승이 꼬리 일반화를 보장하지 않음"],
            ],
            [37 * mm, 56 * mm, CONTENT_W - 93 * mm],
        ),
        Spacer(1, 6 * mm),
        callout(
            "평가 분리",
            "반복률은 decoder 평가, BPC는 압축 평가, 의미는 교란 순위/역할 결합/지시대명사/긴 주제 유지, GLIM 고유성은 rare/OOV와 true-vs-shuffle로 따로 잰다.",
        ),
        P("출력은 음절 전체 공동 경쟁으로 유지한다", "h2"),
        P("독립 bit BCE와 초/중/종 분해 출력은 이미 크게 졌다. GLIM 구조는 입력 prior 또는 작은 zero-init residual로만 시험하고 최종 예측은 2,561-way joint softmax를 유지해야 한다."),
        PageBreak(),
    ]

    story += [
        section_kicker("12", "GLIM 문맥 연산의 일반형"),
        Spacer(1, 6 * mm),
        P("특정 알고리즘 이름보다 필요한 수학적 제약", "h1"),
        equation_box(
            [
                "e_t = E_theta phi(x_t) + r_theta(x_t)",
                "S_t = F_(tau,t)(S_(t-1)) + sum_(j=1..R) g_(t,j) a_(t,j) b_(t,j)^T",
                "h_t = Psi_theta(e_t, S_t q_t)",
                "p(x_(t+1) | x_(<=t)) = softmax(W_o h_t)",
            ]
        ),
        Spacer(1, 6 * mm),
        data_table(
            ["필요조건", "실험에서 나온 이유"],
            [
                ["동적 쓰기", "정적 고차 lift와 비트 유사도식은 반복 실패. 관측 문맥이 state를 써야 함"],
                ["질의 선택 읽기", "벡터 평균보다 mLSTM 행렬 기억이 강했고 뒤 문맥 이득이 더 큼"],
                ["log time scale", "61의 3시드와 104의 450M에서 재현"],
                ["관계 rank R 확장", "고정 크기 압축 상태는 Transformer보다 scaling slope가 약함"],
                ["표현 탈출 자유도", "고정 rank는 천장. 단, 118 구현은 FAIL이므로 새 메커니즘이 필요"],
                ["joint output", "factorized/bit output 실패. 음절 공동 경쟁이 필요"],
                ["GLIM ownership", "true 구조가 matched shuffle을 같은 시드로 이겨야 함"],
            ],
            [49 * mm, CONTENT_W - 49 * mm],
        ),
        Spacer(1, 6 * mm),
        callout(
            "한 문장",
            "GLIM에 맞는 수학은 비트를 더 기발하게 섞는 식이 아니라, 낮은 차원의 구조 주소를 여러 시간척도의 고차 관계 상태로 동적으로 들어 올리고 현재 문맥으로 선택해 읽는 식이다.",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("13", "죽은 레시피와 살아남은 보조기"),
        Spacer(1, 6 * mm),
        P("AREM은 본체가 아니라 cache다", "h1"),
        data_table(
            ["계열", "결과", "현재 지위"],
            [
                ["GLIM622 exact log memory", "3.3022", "외부 cache로 유효"],
                ["T quotient", "3.3076", "exact보다 약함"],
                ["shuffled T", "3.3076", "GLIM quotient 소유권 없음"],
                ["GLIM623 log residual", "generic 결합 양성", "GLIM 전용 아님"],
                ["GLIM624-629", "복잡한 구조식 대부분 shuffle/단순축과 동률", "정적 수학 lift 종료"],
                ["GLIM630/632", "종성 길이/역할별 길이 작은 신호", "부분 형태축 보조기 후보"],
            ],
            [42 * mm, 52 * mm, CONTENT_W - 94 * mm],
        ),
        Spacer(1, 6 * mm),
        P("118 residual-unfreeze도 닫힌 레시피다", "h2"),
        P("50M에서는 B 3.16753 대 R 3.16563, 100M에서는 3.04045 대 3.03034, 200M에서는 2.93807 대 2.92440으로 작은 절편 이득이 있었다. 그러나 3점 slope는 R -0.1206으로 gate -0.137 미달이었다. 이 결과를 작은 양성으로 승격하면 안 된다."),
        callout(
            "남는 가설과 죽은 구현을 분리",
            "고정 rank에서 탈출할 자유도가 필요하다는 가설은 남는다. 하지만 lambda(N) 저랭크 residual이라는 118 구현은 재사용하지 않는다. 다음 시도는 관계 state의 쓰기/읽기 구조 안에서 새로 검정해야 한다.",
            "red",
        ),
        Spacer(1, 6 * mm),
        P("exact memory가 큰 BPC를 주더라도 full GLIM address는 token ID와 동형이다. 따라서 OOV/quotient 구간에서 matched control을 이기지 못하면 GLIM 발명으로 세지 않는다.", "body_small"),
        PageBreak(),
    ]

    story += [
        section_kicker("14", "126과 127이 채우는 빈칸"),
        Spacer(1, 6 * mm),
        P("126 - 행렬 기억의 시간척도 분해", "h1"),
        P("mLSTM은 관계 state를 행렬로 올렸지만 forget gate는 층마다 8개 head에만 붙고 기본 bias 3-6은 기억 수명 tau 약 21-404의 긴 쪽에서 시작한다. 126은 gate를 뜯지 않고 tau를 2부터 window까지 로그로 배치해 단기/중기 lane을 복원한다."),
        equation_box(
            [
                "현재 126: f = 1 - 1/tau,  b = logit(f) = log(tau - 1)",
                "정확한 half-life H 이식: f = 2^(-1/H),  b = logit(2^(-1/H))",
            ]
        ),
        P("따라서 126의 tau는 정확한 반감기가 아니라 기억 수명이다. 돌아가는 판은 그대로 두고, FAIL 뒤 같은 질문을 보정할 때만 정확한 H 식을 쓴다. 12층 x 8 head는 96개 gate지만 각 층에 같은 8개 시간이 반복된다."),
        P("127 - 구조 주소를 연관기억 key에 직결", "h1"),
        equation_box(
            [
                "k_t = K_h h_t + alpha K_phi phi(x_t)",
                "K_phi at step 0 = 0  ->  baseline identity",
            ]
        ),
        P("기존 mLSTM은 phi를 입력 사영에서 한 번 쓴 뒤 k(h_t)를 C에 기록한다. 127은 원래 구조 주소를 key 쓰기 위치에만 zero-init residual로 다시 공급한다. 62 F와 118의 일반 표현 잔차가 실패했어도 질문이 다른 이유다."),
        callout(
            "판정 계약",
            "126과 127은 동시에 넣지 않는다. 127 PASS 뒤에는 true phi-to-K 대 matched-shuffled phi-to-K를 같은 시드로 붙인다. 그래야 추가 token branch가 아니라 GLIM 구조가 이겼다고 말할 수 있다.",
            "amber",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("15", "다음 실험의 순서와 귀속"),
        Spacer(1, 6 * mm),
        P("양념을 합치기 전에 원인을 닫는다", "h1"),
        data_table(
            ["순서", "시험", "다음 조건"],
            [
                ["1", "126 H512x12 log memory lifetime", "단독 gate 0.020"],
                ["2", "127 H512x12 phi-to-K", "126과 분리, 단독 gate 0.020"],
                ["3", "승자 + H768 + dropout0 + LR 8e-4", "확인된 절편 양념만 결합"],
                ["4", "head 8 -> 16", "시간칸 해상도 별도. head dimension 변화도 함께 기록"],
                ["5", "100/200/400M slope", "50M PASS 뒤에만 장기판"],
            ],
            [18 * mm, 70 * mm, CONTENT_W - 88 * mm],
        ),
        Spacer(1, 7 * mm),
        P("mLSTM이 GLIM을 읽는지 판정하는 2 x 4", "h2"),
        data_table(
            ["몸통", "GLIM58", "matched random58", "자소 one-hot68", "learned low-rank code"],
            [
                ["RWKV", "측정", "측정", "측정", "측정"],
                ["mLSTM", "측정", "측정", "측정", "측정"],
            ],
            [27 * mm, 31 * mm, 40 * mm, 35 * mm, CONTENT_W - 133 * mm],
        ),
        Spacer(1, 5 * mm),
        equation_box(
            [
                "I_GLIM = [L(RWKV, phi) - L(mLSTM, phi)]",
                "         - [L(RWKV, shuffle) - L(mLSTM, shuffle)]",
            ]
        ),
        P("I_GLIM이 여러 시드와 rare/OOV에서 양수여야 mLSTM-GLIM 상호작용을 주장한다. 0이면 mLSTM은 좋은 일반 몸통일 뿐이다. 현재 기본 가설은 후자다."),
        callout(
            "정직한 구멍",
            "126, 127, head 수가 모두 이겨도 scaling slope가 자동으로 살아나지 않을 수 있다. 그것은 다음 알파벳을 마구 찾으라는 신호가 아니라, 고정 크기 관계 state 자체가 병목이라는 반증이다.",
            "red",
        ),
        PageBreak(),
    ]

    story += [
        section_kicker("16", "논문용 결론과 주장 경계"),
        Spacer(1, 6 * mm),
        P("현재 확정 가능한 문장", "h1"),
        data_table(
            ["등급", "문장"],
            [
                ["확정", "GLIM58은 11,172음절에서 injective지만 자소 one-hot의 저랭크 선형 사영이다."],
                ["확정", "고정 GLIM 기하는 작은 데이터 prior가 될 수 있으나 규모에서 Transformer보다 약한 slope를 보였다."],
                ["확정", "RWKV log time scale은 여러 시드와 450M에서 BPC를 개선했다."],
                ["확정", "같은 GLIM 입력에서 mLSTM은 RWKV보다 강했고 이득은 문맥 뒤쪽에서 커졌다."],
                ["확정", "mLSTM slope는 Transformer slope를 이기지 못했다."],
                ["미확정", "mLSTM이 GLIM58 구조를 matched random code보다 특별히 잘 활용한다."],
                ["미확정", "126/127이 절편 또는 slope를 개선한다."],
                ["기각", "118 residual-unfreeze가 scaling gate를 해결했다."],
                ["기각", "AREM의 full address 이득이 GLIM 고유 의미 엔진이다."],
            ],
            [27 * mm, CONTENT_W - 27 * mm],
        ),
        Spacer(1, 7 * mm),
        callout(
            "최종 귀납",
            "RWKV는 GLIM의 첫 성공 엔진이 아니라 <b>동적 문맥 관계 리프트의 첫 저차 근사</b>였다. mLSTM은 행렬 연관기억으로 관계 차수를 올려 더 좋아졌다. 다음 진전은 비트를 더 복잡하게 섞는 데 있지 않고, 구조 주소가 여러 시간척도의 관계 memory에 어떻게 쓰이고 현재 질의로 어떻게 선택되는지를 고치는 데 있다.",
        ),
        Spacer(1, 7 * mm),
        P("주요 근거", "h2"),
        P("GLIM1 총감사 원본; GLIM30/31 결과; glim_61_decay_reparam_ab_results.json; glim_62_3seed_freeze.json; glim_104_scale_ab_results.json; glim_105_bptt_results.json; glim_107_b512_slope_results.json; glim_109/111/113/114/115 mixer 결과; glim_118_residual_lambda_slope_results.json; glim_119/120/122/123/124/125 결과; GLIM3_622-632 결과; GLIM_126_FGATE_LOGTAU_50M_LOCAL.py; GLIM_127_PHI_TO_K_50M_LOCAL.py", "body_small"),
        Spacer(1, 4 * mm),
        P("외부 원문: RWKV - arXiv:2305.13048; xLSTM - arXiv:2405.04517; official xLSTM implementation - github.com/NX-AI/xlstm", "body_small"),
        Spacer(1, 7 * mm),
        HRFlowable(width="100%", thickness=0.6, color=GRID),
        Spacer(1, 3 * mm),
        P("작성 기준: 저장된 코드, JSON, 로그, 체크포인트 메타데이터와 같은 시험지 대조를 우선했다. 실험 결과가 없는 설계는 결과로 쓰지 않았고, 미확정 귀속은 matched control 전까지 보류했다.", "caption"),
    ]

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)


def _overlay(page_no: int, total: int, width: float, height: float, cover: bool) -> PdfReader:
    bio = io.BytesIO()
    c = canvas.Canvas(bio, pagesize=(width, height))
    if cover:
        c.setFillColor(TEAL)
        c.roundRect(width - 138, height - 48, 105, 20, 6, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont("Malgun-Bold", 7.5)
        c.drawCentredString(width - 85.5, height - 41, "REVISED 2026-08-18")
    c.setStrokeColor(colors.HexColor("#D8E0E1"))
    c.setLineWidth(0.35)
    c.line(34, 23, width - 34, 23)
    c.setFillColor(colors.HexColor("#7A8B8F"))
    c.setFont("Malgun", 6.5)
    c.drawString(34, 12.5, "GLIM1 총감사 개정판")
    c.drawRightString(width - 34, 12.5, f"{page_no} / {total}")
    c.save()
    bio.seek(0)
    return PdfReader(bio)


def merge_final() -> None:
    original = PdfReader(str(ORIGINAL))
    revision = PdfReader(str(REVISION_NOTE))
    addendum = PdfReader(str(ADDENDUM))

    ordered = [original.pages[0], *revision.pages, *original.pages[1:], *addendum.pages]
    writer = PdfWriter()
    total = len(ordered)
    for i, page in enumerate(ordered, 1):
        w = float(page.mediabox.width)
        h = float(page.mediabox.height)
        overlay_reader = _overlay(i, total, w, h, cover=(i == 1))
        page.merge_page(overlay_reader.pages[0])
        writer.add_page(page)

    writer.add_metadata(
        {
            "/Title": "GLIM1 총감사 개정판 - ㅣ=1, ㅇ=0에서 동적 문맥 관계 리프트까지",
            "/Author": "GLIM project audit",
            "/Subject": "GLIM1-127 및 GLIM3 622-632 귀납분석",
            "/Keywords": "GLIM, Hangul, binary code, RWKV, mLSTM, scaling, audit",
            "/Creator": "Codex PDF revision workflow",
        }
    )
    writer.add_outline_item("표지", 0)
    writer.add_outline_item("2026-08-18 개정 안내", 1)
    writer.add_outline_item("원감사 본문", 2)
    writer.add_outline_item("확장 귀납분석", 12)

    with MERGED_RAW.open("wb") as f:
        writer.write(f)
    MERGED_RAW.replace(OUT)


def main() -> None:
    if not ORIGINAL.exists():
        raise FileNotFoundError(ORIGINAL)
    build_revision_note()
    build_addendum()
    merge_final()
    reader = PdfReader(str(OUT))
    print(f"OUTPUT={OUT}")
    print(f"PAGES={len(reader.pages)}")
    print(f"SIZE={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
