from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    PageBreak,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output" / "pdf" / "hangul_is_binary_arxiv_sample_ko.pdf"
FONT_DIR = Path(r"C:\Windows\Fonts")


def register_fonts():
    pdfmetrics.registerFont(TTFont("Malgun", str(FONT_DIR / "malgun.ttf")))
    pdfmetrics.registerFont(TTFont("MalgunBold", str(FONT_DIR / "malgunbd.ttf")))
    pdfmetrics.registerFontFamily("Malgun", normal="Malgun", bold="MalgunBold")


register_fonts()

styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="PaperTitle",
        parent=styles["Title"],
        fontName="MalgunBold",
        fontSize=24,
        leading=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#15253D"),
        spaceAfter=8 * mm,
    )
)
styles.add(
    ParagraphStyle(
        name="Author",
        parent=styles["Normal"],
        fontName="Malgun",
        fontSize=10,
        leading=15,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=8 * mm,
    )
)
styles.add(
    ParagraphStyle(
        name="Abstract",
        parent=styles["BodyText"],
        fontName="Malgun",
        fontSize=9.5,
        leading=15,
        alignment=TA_JUSTIFY,
        leftIndent=8 * mm,
        rightIndent=8 * mm,
        spaceBefore=3 * mm,
        spaceAfter=3 * mm,
    )
)
styles.add(
    ParagraphStyle(
        name="BodyKo",
        parent=styles["BodyText"],
        fontName="Malgun",
        fontSize=9.7,
        leading=16,
        alignment=TA_JUSTIFY,
        spaceAfter=3.5 * mm,
        textColor=colors.HexColor("#202938"),
    )
)
styles.add(
    ParagraphStyle(
        name="SectionKo",
        parent=styles["Heading1"],
        fontName="MalgunBold",
        fontSize=14,
        leading=19,
        spaceBefore=6 * mm,
        spaceAfter=3 * mm,
        textColor=colors.HexColor("#163A5F"),
    )
)
styles.add(
    ParagraphStyle(
        name="SubsectionKo",
        parent=styles["Heading2"],
        fontName="MalgunBold",
        fontSize=11,
        leading=16,
        spaceBefore=4 * mm,
        spaceAfter=2 * mm,
        textColor=colors.HexColor("#275D7A"),
    )
)
styles.add(
    ParagraphStyle(
        name="SmallKo",
        parent=styles["Normal"],
        fontName="Malgun",
        fontSize=8.3,
        leading=12,
        textColor=colors.HexColor("#52606D"),
    )
)
styles.add(
    ParagraphStyle(
        name="EquationKo",
        parent=styles["Normal"],
        fontName="MalgunBold",
        fontSize=10.5,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F2937"),
        spaceBefore=2 * mm,
        spaceAfter=3 * mm,
    )
)
styles.add(
    ParagraphStyle(
        name="BulletKo",
        parent=styles["BodyText"],
        fontName="Malgun",
        fontSize=9.5,
        leading=15,
        leftIndent=6 * mm,
        firstLineIndent=-4 * mm,
        spaceAfter=1.5 * mm,
        textColor=colors.HexColor("#202938"),
    )
)


def P(text, style="BodyKo"):
    return Paragraph(text, styles[style])


def bullet(text):
    return P("- " + text, "BulletKo")


def section(title):
    return P(title, "SectionKo")


def subsection(title):
    return P(title, "SubsectionKo")


def add_page_number(canvas, doc):
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#D9E2EC"))
    canvas.setLineWidth(0.4)
    canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
    canvas.setFont("Malgun", 8)
    canvas.setFillColor(colors.HexColor("#708090"))
    canvas.drawString(18 * mm, 9 * mm, "hangul is binary;  |  GLIM concept paper sample")
    canvas.drawRightString(width - 18 * mm, 9 * mm, str(doc.page))
    canvas.restoreState()


class PaperDocTemplate(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        frame = Frame(
            20 * mm,
            19 * mm,
            A4[0] - 40 * mm,
            A4[1] - 37 * mm,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates([PageTemplate(id="paper", frames=frame, onPage=add_page_number)])


def build_generation_table():
    data = [
        [P("세대", "SmallKo"), P("중심 구성", "SmallKo"), P("해결하려는 문제", "SmallKo")],
        [P("GLIM1", "SmallKo"), P("GLIM + MLP + RWKV", "SmallKo"), P("구조 표현을 학습형 언어모델에 연결", "SmallKo")],
        [P("GLIM2", "SmallKo"), P("구조 필터와 중간 해석기", "SmallKo"), P("성분 경계와 문맥 표현을 분리", "SmallKo")],
        [P("GLIM3", "SmallKo"), P("이진 프레임과 결정론적 연산", "SmallKo"), P("RWKV와 MLP 없이 구조를 직접 계산", "SmallKo")],
    ]
    table = Table(data, colWidths=[25 * mm, 58 * mm, 77 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F0F6")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C7D3")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    return table


def build_status_table():
    data = [
        [P("검증 예시", "SmallKo"), P("관찰값", "SmallKo"), P("의미", "SmallKo")],
        [P("114D 관계 사건 선택", "SmallKo"), P("8-way 27.604%", "SmallKo"), P("명목 chance 12.5%, matched control p95 11.458%보다 높음", "SmallKo")],
        [P("글몸 역복원", "SmallKo"), P("inverse mismatch 0", "SmallKo"), P("선택된 주소에서 원래 프레임을 exact replay", "SmallKo")],
        [P("자연 scanner", "SmallKo"), P("미완료", "SmallKo"), P("관계 읽기와 자연 문장 자동 쓰기는 별도 과제", "SmallKo")],
    ]
    table = Table(data, colWidths=[39 * mm, 35 * mm, 86 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FCEEDC")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6B98C")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def build_story():
    story = []
    story += [
        P("hangul is binary;", "PaperTitle"),
        P("JOHNKOOM<br/>Independent Researcher<br/>Republic of Korea<br/>2026년 7월 24일", "Author"),
    ]

    abstract = P(
        "<b>초록</b><br/>한글은 단순한 문자 목록이 아니라 초성, 중성, 종성이 결합하는 구조적 체계다. 본 논문은 이 구조를 기하학적 이진 프레임으로 표현하는 GLIM(Geometric Linguistic Integer Mapping)을 소개한다. GLIM은 한글 음절을 자모 성분과 기하학적 원자 신호로 분해하고, 이를 가역적인 고정 프레임으로 직렬화한다. 이 표현은 저장과 복호화에만 쓰이지 않고 거리 계산, 관계 선택, 주소 복원, 문맥 처리의 계산 단위가 된다. 본 논문은 GLIM으로 제작한 언어모델 계열의 동작 원리를 설명한다. 초기 GLIM1은 GLIM 표현에 맞춘 MLP와 RWKV 문맥 모듈을 사용했고, GLIM3은 RWKV와 MLP에 의존하지 않는 이진, 결정론적 계산 경로를 탐색한다. 이 글은 특정 실험의 승패보다 GLIM의 표현 원리, 언어모델 동작 구조, 세대별 발전 방향, 그리고 이진 언어 컴퓨팅으로 확장하기 위한 남은 문제를 하나의 체계로 정리한다.",
        "Abstract",
    )
    story += [
        Table([[abstract]], colWidths=[170 * mm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F7FA")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#A8BDCC")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])),
        Spacer(1, 3 * mm),
        P("<b>주제어.</b> 한글 구조, 이진 표현, GLIM, 언어모델, 결정론적 계산, 가역 프레임", "SmallKo"),
        section("1. 서론"),
        P("현대 언어모델은 문자를 토큰으로 바꾸고 토큰을 임베딩 벡터로 바꾼 뒤, 학습된 실수 연산으로 문맥을 처리한다. 이 방식은 규모를 키우기 쉽지만 한글 음절 내부에 이미 존재하는 구조를 입력 단계에서 평탄화한다. 가와 각은 서로 다른 문자이지만, 두 음절이 어떤 초성, 중성, 종성 성분을 공유하는지는 기본 처리 경로에서 직접 드러나지 않는다."),
        P("GLIM은 이 문제를 다른 출발점에서 본다. 한글을 먼저 음절 성분으로 분해하고, 성분의 기하학적 규칙을 이진 신호로 표현한다. 여기서 이진성은 단순한 압축 기법이 아니다. 이진 신호는 음절을 저장하는 주소이면서 성분의 비교와 관계 선택에 사용할 수 있는 계산 재료다."),
        P("이 논문은 실험 결과를 주인공으로 세우는 논문이 아니다. GLIM을 독립적인 언어 컴퓨팅 원리로 소개하고, 한글 구조가 어떻게 프레임이 되고, 프레임이 어떻게 언어모델의 입력과 계산 단위가 되며, GLIM1에서 GLIM3으로 설계가 어떻게 이동했는지를 설명한다."),
        section("2. GLIM의 기본 원리"),
        subsection("2.1 한글 음절의 구조"),
        P("현대 한글 음절은 일반적으로 초성, 중성, 종성의 세 성분으로 설명할 수 있다. 종성이 없는 음절도 있으므로 하나의 음절은 다음 구조로 표현할 수 있다."),
        P("s = (c, v, f),     f in {empty, final-consonant structure}", "EquationKo"),
        P("GLIM은 세 성분을 서로 섞인 문자열로 취급하지 않고 독립된 구조 영역으로 나눈다. 각 영역에는 성분의 길이, 실제 비트 슬롯, 존재 여부, 복합성, 방향과 같은 정보가 들어갈 수 있다."),
        subsection("2.2 기하학적 이진 원자"),
        P("GLIM의 기초 신호는 한글 자모의 선과 원, 그리고 방향 관계에서 출발한다. 구현에서는 이를 X, Y, O와 같은 이진 원자로 표현하고, 모음의 방향 및 성분 위치를 별도 구조 신호로 유지한다. 기호 이름 자체보다 중요한 것은 한글 음절을 불투명한 문자 ID가 아니라 조립 규칙을 가진 이진 구조 프레임으로 보는 관점이다."),
        bullet("가역성: 프레임에서 원래 음절을 복원할 수 있어야 한다."),
        bullet("구조성: 초성, 중성, 종성의 경계가 보존되어야 한다."),
        bullet("계산성: 프레임을 비교와 관계 연산에 직접 사용할 수 있어야 한다."),
        section("3. GLIM 프레임"),
        P("현재 GLIM의 대표적인 canonical 표현은 고정 슬롯과 길이 접두부를 결합한 58비트 프레임이다."),
        P("Frame(s) = [Lc | C | Lv | V | Lf | F]", "EquationKo"),
        P("C, V, F는 각각 초성, 중성, 종성의 고정 슬롯이고, Lc, Lv, Lf는 각 슬롯에서 실제로 사용된 비트 길이를 나타낸다. 고정 슬롯은 프레임의 위치를 안정시키고, 길이 정보는 패딩 비트와 실제 신호를 구분한다."),
        P("이 방식의 목적은 단순히 58비트로 줄이는 것이 아니다. 고정된 경계가 있으므로 서로 다른 음절이 같은 문자열로 붕괴하는 충돌을 막을 수 있다. 동시에 프레임 전체를 하나의 정수 주소처럼 저장하고, 필요할 때 원래 음절로 역복원할 수 있다."),
        section("4. GLIM 언어모델의 동작 원리"),
        Table([[P("텍스트 -> 음절 분해 -> GLIM 프레임 생성 -> 구조 비트 및 관계 신호 처리 -> 문맥 결합 -> 다음 프레임 또는 다음 음절 예측 -> GLIM 역복원", "EquationKo")]], colWidths=[170 * mm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF5F2")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#9BBCAF")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])),
        subsection("4.1 입력 단계"),
        P("입력 문장은 음절 단위로 읽히고 각 음절은 초성, 중성, 종성 성분으로 분해된다. 그 결과는 단순한 vocabulary index가 아니라 GLIM 프레임과 구조 부가 정보의 묶음이 된다. 비한글 문자와 공백은 별도의 문자 부류와 경계 신호로 처리할 수 있다."),
        subsection("4.2 문맥 단계"),
        P("GLIM1에서는 프레임에서 얻은 표현을 MLP로 투사하고, GLIM에 맞게 개발한 RWKV 문맥 모듈로 순서 정보를 결합했다. 이 경로는 기존 언어모델 학습법과 GLIM 구조를 연결하는 실험적 다리였다."),
        P("GLIM3에서는 질문을 바꾼다. 구조를 신경망이 학습해서 재발견하게 하는 대신, 이미 프레임에 드러난 이진 관계를 직접 비교, 선택, 복원하는 계산 경로를 설계한다."),
        P("sim(a, b) = popcount(XNOR(a, b))", "EquationKo"),
        P("이 연산은 두 구조 프레임이 얼마나 가까운지 비교하고 여러 후보 중 하나를 선택하거나, 선택된 구조 주소를 다시 복원하는 데 사용할 수 있다. 이때 계산 경로는 학습된 실수 상태를 반드시 거치지 않는다."),
        subsection("4.3 출력과 복원"),
        P("GLIM1과 같은 학습형 언어모델에서는 다음 음절의 확률 분포를 출력한다. GLIM3의 이진 경로에서는 선택된 프레임이나 주소를 exact replay하여 원래 글몸을 복원한다. 예측은 불확실성을 가진 언어모델 문제이고, 복원은 가역 주소와 결정론적 연산의 문제다."),
        section("5. GLIM 세대의 발전"),
        build_generation_table(),
        Spacer(1, 3 * mm),
        P("GLIM1은 GLIM을 언어모델에 넣을 수 있는가를 묻는 세대다. MLP와 RWKV는 GLIM 구조를 문맥 예측으로 연결했다. GLIM2는 구조 필터와 중간 해석기를 통해 모델이 한글 성분을 실제로 읽는지 분리해서 살폈다. GLIM3는 구조를 신경망이 재발견하게 하는 대신 이미 프레임에 드러난 이진 관계를 직접 계산한다."),
        section("6. GLIM은 단순한 토크나이저가 아니다"),
        bullet("표현과 계산의 결합: 프레임이 저장 형식인 동시에 비교 연산의 입력이다."),
        bullet("가역 주소: 구조 프레임과 원래 음절의 대응을 역복원할 수 있다."),
        bullet("결정론: 같은 프레임과 같은 연산 조건은 같은 실행 경로를 만든다."),
        bullet("감사 가능성: packed 연산과 기준 연산의 일치 여부를 bit-exact하게 검사할 수 있다."),
        bullet("구조적 확장성: 음절 구조, 관계 신호, 전문가 분기, 하드웨어 실행으로 확장할 수 있다."),
        P("토크나이저가 무엇을 몇 조각으로 나눌지를 정한다면, GLIM은 그 조각이 어떤 구조를 가지며 그 구조로 무엇을 계산할지까지 정의한다."),
        section("7. 현재 검증과 주장 범위"),
        P("GLIM3의 현재 검증은 완성된 자연어 이해를 주장하는 단계가 아니다. 중요한 검증 방향은 구조 프레임에서 관계 사건을 읽고, 선택된 참여자의 원래 58비트 글몸 주소를 역복원할 수 있는지 확인하는 것이다."),
        build_status_table(),
        Spacer(1, 3 * mm),
        P("반면 자연 문장에서 사건을 자동으로 찾아 쓰는 문제, 참여자 관계를 새로 합성하는 문제, 일반 의미 이해와 자유 생성은 별도의 연구 과제로 남아 있다. 이 경계는 약점의 숨김이 아니라 GLIM의 현재 작동 범위를 정확히 정의하기 위한 것이다."),
        section("8. 발전 방향"),
        bullet("이진 언어모델: 프레임 입력, 문맥 상태, 출력까지 이진 연산으로 연결한다."),
        bullet("결정론적 전문가 분업: 글몸 구조 비트로 전문가를 고정 배차하고 학습 라우터 없이 희소 계산을 수행한다."),
        bullet("자연 문장 연결: 구조 프레임에서 사건 경계와 역할 범위를 안정적으로 읽는다."),
        bullet("전용 하드웨어: XNOR, popcount, packed lookup을 FPGA, ASIC, 뉴로모픽 구조에 매핑한다."),
        P("장기적으로 GLIM1의 학습형 문맥 모델과 GLIM3의 결정론적 이진 기질은 경쟁 관계로만 볼 필요가 없다. 학습이 강한 영역과 결정론이 강한 영역을 분리하고, 어떤 계산을 학습에 맡기고 어떤 계산을 이진 규칙에 맡길지 명시하는 혼합 구조가 가능하다."),
        section("9. 결론"),
        P("GLIM은 한글을 토큰 ID의 집합으로 보는 대신 구조를 가진 이진 프레임의 체계로 본다. 이 프레임은 음절을 저장하고 복원하는 주소이며, 동시에 구조 비교와 관계 선택을 수행하는 계산 단위다."),
        P("GLIM1은 MLP와 RWKV를 사용해 이 표현을 학습형 언어모델로 연결했다. GLIM2는 구조 필터와 해석기를 통해 한글 성분이 모델 안에서 어떻게 읽히는지 분리했다. GLIM3은 RWKV와 MLP 없이 이진 프레임과 결정론적 연산만으로 언어 계산을 구성하려 한다."),
        P("따라서 hangul is binary; 는 단순한 구호가 아니다. 이 문장은 한글의 표현 원리, 언어모델의 계산 단위, 그리고 향후 이진 언어 컴퓨팅으로의 발전 방향을 하나의 설계 원리로 묶는 출발점이다."),
        Spacer(1, 6 * mm),
        Table([[P("제출본 보완 항목", "SmallKo"), P("관련 선행연구 인용, 저자 정보, 세대별 정량 비교표, 도식과 참고문헌을 추가해야 한다.", "SmallKo")]], colWidths=[38 * mm, 132 * mm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8E8")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D9B96E")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])),
    ]
    return story


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = PaperDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        title="hangul is binary;",
        author="JOHNKOOM",
        subject="GLIM concept paper sample",
        creator="ReportLab",
    )
    doc.build(build_story())
    print(OUTPUT)


if __name__ == "__main__":
    main()
