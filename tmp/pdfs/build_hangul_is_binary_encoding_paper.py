from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output" / "pdf" / "hangul_is_binary_encoding_paper_ko.pdf"


class FrameDiagram(Flowable):
    def __init__(self, width=164 * mm, height=29 * mm):
        super().__init__()
        self.width = width
        self.height = height

    def draw(self):
        segments = [
            ("초성 길이", 5, colors.HexColor("#D8E8F3")),
            ("초성 슬롯", 16, colors.HexColor("#AFCFE3")),
            ("중성 길이", 4, colors.HexColor("#E7E2C9")),
            ("중성 슬롯", 10, colors.HexColor("#D6CF9E")),
            ("종성 길이", 5, colors.HexColor("#E7D9D2")),
            ("종성 슬롯", 18, colors.HexColor("#D4B8AA")),
        ]
        total = sum(bits for _, bits, _ in segments)
        x = 0
        y = self.height - 15 * mm
        for label, bits, fill in segments:
            w = self.width * bits / total
            self.canv.setFillColor(fill)
            self.canv.setStrokeColor(colors.HexColor("#274C5E"))
            self.canv.rect(x, y, w, 9 * mm, fill=1, stroke=1)
            self.canv.setFillColor(colors.HexColor("#152A36"))
            self.canv.setFont("Malgun", 7.5)
            self.canv.drawCentredString(x + w / 2, y + 5.5 * mm, label)
            self.canv.setFont("Courier", 7)
            self.canv.drawCentredString(x + w / 2, y + 2.2 * mm, f"{bits} bit")
            x += w
        self.canv.setFillColor(colors.HexColor("#53636B"))
        self.canv.setFont("Malgun", 8)
        self.canv.drawString(0, y - 5 * mm, "그림 1. 길이 필드와 고정 슬롯으로 이루어진 58비트 GLIM 음절 프레임")


def p(text, style):
    return Paragraph(text, style)


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#AEBBC1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#274C5E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7F9F9")),
    ]
    t.setStyle(TableStyle(commands))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#9DAEB5"))
    canvas.line(doc.leftMargin, A4[1] - 15 * mm, A4[0] - doc.rightMargin, A4[1] - 15 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#52636B"))
    canvas.drawString(doc.leftMargin, A4[1] - 11.5 * mm, "hangul is binary; | GLIM geometric binary representation")
    canvas.drawRightString(A4[0] - doc.rightMargin, 11 * mm, str(doc.page))
    canvas.restoreState()


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("Malgun", r"C:\Windows\Fonts\malgun.ttf"))
    pdfmetrics.registerFont(TTFont("MalgunBold", r"C:\Windows\Fonts\malgunbd.ttf"))

    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Malgun", fontSize=9.4,
                          leading=16, alignment=TA_JUSTIFY, spaceAfter=7)
    title = ParagraphStyle("Title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=27,
                           leading=31, alignment=TA_CENTER, textColor=colors.HexColor("#173747"), spaceAfter=8)
    subtitle = ParagraphStyle("Subtitle", parent=body, fontSize=10.5, leading=15, alignment=TA_CENTER,
                              textColor=colors.HexColor("#52636B"), spaceAfter=13)
    heading = ParagraphStyle("Heading", parent=styles["Heading2"], fontName="MalgunBold", fontSize=13,
                             leading=19, textColor=colors.HexColor("#173747"), spaceBefore=12, spaceAfter=6)
    subheading = ParagraphStyle("Subheading", parent=styles["Heading3"], fontName="MalgunBold", fontSize=10.5,
                                leading=15, textColor=colors.HexColor("#254F63"), spaceBefore=8, spaceAfter=4)
    small = ParagraphStyle("Small", parent=body, fontSize=8.4, leading=12.5)
    mono = ParagraphStyle("Mono", parent=body, fontName="Courier", fontSize=8.3, leading=12,
                          backColor=colors.HexColor("#F0F4F5"), borderColor=colors.HexColor("#C3D0D5"),
                          borderWidth=0.4, borderPadding=7, spaceBefore=3, spaceAfter=9, alignment=TA_LEFT)
    table_head = ParagraphStyle("TH", parent=small, fontName="MalgunBold", textColor=colors.white, alignment=TA_CENTER)
    table_cell = ParagraphStyle("TC", parent=small, alignment=TA_CENTER)
    left_cell = ParagraphStyle("LC", parent=small, alignment=TA_LEFT)

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=23 * mm, leftMargin=23 * mm,
                            topMargin=23 * mm, bottomMargin=19 * mm, title="hangul is binary;",
                            author="JOHNKOOM")
    story = []
    story += [
        Spacer(1, 9 * mm),
        p("hangul is binary;", title),
        p("한글의 형상-방향 정보를 가역 이진 프레임으로 옮기는 GLIM 방법", subtitle),
        p("JOHNKOOM | Independent Researcher | Republic of Korea | July 2026", subtitle),
        Spacer(1, 3 * mm),
        p("<b>초록</b>  한글 음절은 초성, 중성, 종성의 조합으로 이루어지며, 자소의 형상은 선분과 원형, 그리고 선분의 방향 및 획의 위치로 기술할 수 있다. 본 논문은 이 형상 정보를 컴퓨터 내부에서 사용할 수 있는 이진 표현으로 옮기는 GLIM(Geometric Linguistic Integer Mapping)을 제안한다. GLIM은 선분을 1, 원형 또는 빈 성분을 0에 대응시키고, 수평 선분과 수직 선분을 각각 X=10, Y=11로 구별한다. 모음의 상, 하, 좌, 우 방향은 별도 제어 비트로 기록한다. 자소별 가변 길이 비트열은 길이 필드와 고정 슬롯을 갖는 58비트 음절 프레임에 직렬화된다. 2026-06-19 전수 검증에서 완성형 한글 11,172개 음절은 충돌 없이 인코드되었고, 모든 프레임이 원래 음절로 복호되었다. 본 논문은 언어모델 성능이나 의미 이해를 주장하지 않는다. 대신 한글 자형의 구조 관계를 보존하면서 가역적이고 비트 연산 친화적인 계산 단위를 정의하는 것을 목표로 한다.", body),
        p("<b>주제어</b>  한글, 이진 인코딩, 가역 표현, 자소 형상, 구조적 컴퓨팅, GLIM", small),
        p("1. 서론", heading),
        p("현대 컴퓨터에서 한글은 대개 유니코드 코드 포인트나 어휘 사전의 정수 ID로 전달된다. 이 표기는 문자 식별에는 충분하지만, ㄱ과 ㅋ의 가획 관계나 ㅏ와 ㅓ의 방향 대칭 같은 자형 관계를 표현 자체에 보존하지 않는다. 코드 포인트가 잘못되었다는 뜻은 아니다. 코드 포인트는 문자를 식별하는 데 적합한 주소이며, GLIM이 묻는 질문은 다른 층에 있다. 이 식별자를 계산 가능한 구조로도 쓸 수 있는가가 질문이다.", body),
        p("본 논문은 한글 자소의 형상-방향 정보를 규칙으로 비트화하고, 그 결과를 음절 단위의 고정 길이 프레임으로 만드는 방법을 기술한다. 목표는 문자 입력 장치나 압축 코드를 만드는 일이 아니라, 가역적 구조 표현을 정보 처리의 기본 단위로 정의하는 일이다.", body),
        p("2. 설계 원리", heading),
        p("2.1 최소 형상 단위", subheading),
        p("GLIM은 한글 자소를 선분과 원형의 조합으로 다룬다. 선분은 이진값 1, 원형 또는 빈 성분은 이진값 0에 대응한다. 같은 선분이라도 방향은 계산에서 구분되므로, 수평 선분은 X=10, 수직 선분은 Y=11로 둔다. 원형 또는 빈 성분은 O=0으로 둔다. 이 규칙은 글자를 그림처럼 보관하려는 것이 아니라, 형상의 구성 관계를 비트열로 옮겨 이후 비교와 선택의 입력으로 쓰려는 것이다.", body),
        p("2.2 모음의 방향 채널", subheading),
        table([[p(x, table_head) for x in ["방향", "상 (ㅗ)", "하 (ㅜ)", "좌 (ㅓ)", "우 (ㅏ)"]],
               [p(x, table_cell) for x in ["비트", "00", "01", "10", "11"]]], [25*mm, 31*mm, 31*mm, 31*mm, 31*mm]),
        Spacer(1, 4),
        p("따라서 ㅏ는 <font name='Courier'>Y + DIR_RIGHT = 1111</font>, ㅓ는 <font name='Courier'>Y + DIR_LEFT = 1110</font>으로 표현된다. ㅗ와 ㅜ도 수평축 X는 공유하고 방향 비트만 다르다. 이 대응은 모음의 대칭 관계를 임의의 문자 번호가 아니라 명시적인 필드 차이로 남긴다.", body),
        KeepTogether([
            p("2.3 자소 패턴의 예", subheading),
            table([[p(x, table_head) for x in ["자소", "형상 규칙", "payload"]]] +
                  [[p(a, table_cell), p(b, left_cell), p(c, table_cell)] for a,b,c in [
                      ("ㄱ", "X + Y", "1011"), ("ㅋ", "X + X + Y", "101011"), ("ㅇ", "O", "0"), ("ㅎ", "Y + X + O", "11100"),
                      ("ㅏ", "Y + DIR_RIGHT", "1111"), ("ㅓ", "Y + DIR_LEFT", "1110"), ("ㅗ", "X + DIR_UP", "1000"), ("ㅜ", "X + DIR_DOWN", "1001")]], [28*mm, 80*mm, 48*mm]),
        ]),
        p("3. 58비트 가역 음절 프레임", heading),
        p("완성형 한글 음절은 유니코드 분해식으로 초성, 중성, 종성으로 나눈다. 각 성분 payload는 길이가 다르므로, GLIM은 구분자 대신 길이 필드와 고정 슬롯을 사용한다.", body),
        FrameDiagram(),
        p("길이 필드는 슬롯 안에서 실제로 사용한 payload의 끝을 지정하며, 남는 자리는 패딩으로 채운다. 따라서 <font name='Courier'>1111</font>이 초성 ㅅ인지 중성 ㅏ인지는 payload만으로 정하지 않는다. 초성/중성/종성 슬롯이라는 문맥과 길이 필드가 함께 해석한다. 이 경계 규칙이 가변 길이 자소 패턴을 고정 길이 음절 프레임 안에서 충돌 없이 다루게 한다.", body),
        PageBreak(),
        p("4. 컴퓨팅에서의 사용", heading),
        p("GLIM 프레임은 텍스트의 대체 표시 형식이 아니라 계산용 자료형이다. 고정 길이이므로 비트 병렬 비교가 가능하고, 같은 필드끼리의 XOR, XNOR, popcount, 마스크, 필드별 거리 계산을 적용할 수 있다.", body),
        p("similarity(a, b) = popcount(XNOR(a, b))", mono),
        p("이 값만으로 언어적 유사성이나 의미를 판정할 수는 없다. 다만 이 연산은 자형-방향 규칙에 의해 구성된 프레임의 일치 정도를 빠르게 계산한다. 응용 계층에서는 구조 기반 색인, 자소 단위 분석, 유사 패턴 검색, 하드웨어 친화적 전처리, 또는 학습 시스템의 입력 표현으로 사용할 수 있다. 의미 관계나 문장 이해는 이 프레임 위에 별도로 학습되거나 설계되어야 한다.", body),
        p("5. 전수 검증", heading),
        p("참조 구현은 U+AC00부터 U+D7A3까지의 완성형 한글 전 범위를 순회했다. 검증일은 2026-06-19이며, 이 검증은 표현의 전단사성과 복호 가능성을 보이는 것으로 한정한다.", body),
        table([[p(x, table_head) for x in ["항목", "결과"]]] +
              [[p(a, left_cell), p(b, table_cell)] for a,b in [
                  ("대상 음절", "11,172"), ("프레임 길이", "58비트"), ("고유 부호 수", "11,172"), ("충돌 수", "0"),
                  ("복호 실패 수", "0"), ("초성/중성/종성 최대 payload 길이", "16 / 10 / 18")]], [98*mm, 58*mm]),
        Spacer(1, 5),
        p("예시 가, 각, 봄, 힣은 인코드-복호 왕복을 통과했다. 동일 payload가 서로 다른 성분 위치에 나타나는 경우도 슬롯 문맥과 길이 필드로 해소됨을 확인했다. 압축률, 암호학적 보안, 언어모델 성능, 의미적 유사도는 여기서 검증한 종점이 아니다.", body),
        p("6. 논의와 한계", heading),
        p("GLIM의 기여는 새 문자 집합을 제안하는 데 있지 않다. 유니코드와 호환되는 한글 음절을 내부 계산에서 사용할 수 있는 구조 보존형 이진 프레임으로 옮기는 데 있다. 결과적으로 한글의 조합 원리, 자음의 가획, 모음의 방향성은 문자 ID 바깥의 주석이 아니라 프레임 생성 규칙에 들어간다.", body),
        p("반대로 형상적 근접성은 의미적 근접성과 다르다. 예컨대 비트 거리가 가깝다고 단어의 의미가 가깝다는 결론은 나오지 않는다. 또한 본 프레임은 고정 슬롯 패딩을 사용하므로 가변 길이 압축보다 저장 효율이 좋다는 주장을 하지 않는다. 보안 관점에서도 이진화는 암호화가 아니며, 매핑 규칙의 비공개는 암호학적 안전성을 보장하지 않는다.", body),
        p("7. 결론", heading),
        p("본 논문은 한글 자소의 선분, 원형, 방향 정보를 비트 규칙으로 대응하고, 초성-중성-종성 payload를 58비트 고정 프레임에 담는 GLIM 방법을 제시했다. 전수 검증에서 11,172개 완성형 한글 음절에 대해 충돌 없는 1:1 인코딩과 복호를 확인했다. GLIM은 한글을 단순한 코드 포인트 목록이 아니라, 가역적이고 연산 가능한 구조 프레임으로 취급하는 하나의 계산 규약이다.", body),
        PageBreak(),
        p("참고문헌", heading),
        p("1. The Unicode Consortium. <i>The Unicode Standard</i>, Hangul Syllables block and Hangul composition rules.<br/>2. 훈민정음 해례. 제자해 및 합자해.<br/>3. GLIM 한글 구조 비트 인코딩 특허 명세서 초안. 출원 완료 문서, 2026.", small),
    ]
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
