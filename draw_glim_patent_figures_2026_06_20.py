from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties


OUT_DIR = Path(r"C:\Users\kenlu\OneDrive\바탕 화면\특허\글림_청구항기준_도면_2026-06-20")
FONT_PATH = Path(r"C:\Windows\Fonts\malgun.ttf")
FONT_BOLD_PATH = Path(r"C:\Windows\Fonts\malgunbd.ttf")

FONT = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else None
FONT_BOLD = FontProperties(fname=str(FONT_BOLD_PATH)) if FONT_BOLD_PATH.exists() else FONT


def setup_ax(title, width=14, height=8):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96, title, ha="center", va="top", fontsize=18, fontproperties=FONT_BOLD)
    return fig, ax


def txt(ax, x, y, s, size=12, ha="center", va="center", bold=False, **kwargs):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        ha=ha,
        va=va,
        fontproperties=FONT_BOLD if bold else FONT,
        **kwargs,
    )


def box(ax, x, y, w, h, label="", size=12, lw=1.6, fill="#ffffff", bold=False):
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=1.2",
        linewidth=lw,
        edgecolor="black",
        facecolor=fill,
    )
    ax.add_patch(rect)
    if label:
        txt(ax, x + w / 2, y + h / 2, label, size=size, bold=bold)
    return rect


def arrow(ax, x1, y1, x2, y2, lw=1.5):
    arr = patches.FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=lw,
        color="black",
    )
    ax.add_patch(arr)
    return arr


def ref(ax, x, y, num, x2=None, y2=None):
    txt(ax, x, y, str(num), size=10, ha="center", va="center", bold=True)
    if x2 is not None and y2 is not None:
        start = (x + 1.3, y - 0.35)
        kink1 = (x + 2.0, y - 0.95)
        kink2 = (x2 - 0.45, y2 + 1.15)
        end = (x2, y2)
        path = patches.Path(
            [start, kink1, kink2, end],
            [
                patches.Path.MOVETO,
                patches.Path.CURVE3,
                patches.Path.CURVE3,
                patches.Path.LINETO,
            ],
        )
        ax.add_patch(patches.PathPatch(path, fill=False, linewidth=1.0, edgecolor="black"))


def line(ax, x1, y1, x2, y2, lw=1.5):
    ax.plot([x1, x2], [y1, y2], color="black", linewidth=lw)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    svg = OUT_DIR / f"{name}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(svg)


def fig1_system():
    fig, ax = setup_ax("도 1  한글 음절 부호화 및 복호화 시스템 개요")
    box(ax, 5, 58, 18, 16, "한글 음절\n입력부", bold=True)
    box(ax, 30, 58, 18, 16, "부호화부", bold=True)
    box(ax, 55, 58, 18, 16, "고정 길이\n비트 구조", bold=True)
    box(ax, 80, 58, 15, 16, "저장·전송부", size=11, bold=True)
    ref(ax, 3.5, 76.5, 100, 5, 74)
    ref(ax, 28.5, 76.5, 200, 30, 74)
    ref(ax, 53.5, 76.5, 300, 55, 74)
    ref(ax, 78.5, 76.5, 400, 80, 74)
    arrow(ax, 23, 66, 30, 66)
    arrow(ax, 48, 66, 55, 66)
    arrow(ax, 73, 66, 80, 66)

    box(ax, 55, 24, 18, 16, "복호화부", bold=True)
    box(ax, 30, 24, 18, 16, "한글 음절\n복원부", bold=True)
    ref(ax, 53.5, 42.5, 500, 55, 40)
    ref(ax, 28.5, 42.5, 600, 30, 40)
    arrow(ax, 80, 58, 68, 40)
    arrow(ax, 55, 32, 48, 32)
    txt(ax, 64, 48, "길이 정보 + 배치 정보", size=11)
    save(fig, "도1_부호화_복호화_시스템_개요")


def fig2_primitives():
    fig, ax = setup_ax("도 2  선분 요소 및 원형 요소의 기본 이진값 대응 규칙")
    box(ax, 10, 55, 25, 22, "선분 요소\nㅣ", size=18, bold=True)
    txt(ax, 22.5, 46, "이진값 1", size=18, bold=True)
    arrow(ax, 22.5, 55, 22.5, 49)

    circ = patches.Circle((65, 66), 9, fill=False, linewidth=2.0, edgecolor="black")
    ax.add_patch(circ)
    txt(ax, 65, 66, "ㅇ", size=22, bold=True)
    txt(ax, 65, 46, "이진값 0", size=18, bold=True)
    arrow(ax, 65, 57, 65, 49)

    box(ax, 10, 18, 80, 12, "기본 원리: 한글 자소의 선분성은 1로, 원형성은 0으로 대응", size=13, bold=True)
    save(fig, "도2_선분_원형_기본_대응")


def fig3_direction_rules():
    fig, ax = setup_ax("도 3  수직 선분, 수평 선분 및 모음 방향성의 비트 규칙")
    box(ax, 8, 58, 20, 16, "수직 선분\nㅣ = 11", size=15, bold=True)
    box(ax, 30, 58, 20, 16, "수평 선분\nㅡ = 10", size=15, bold=True)
    box(ax, 52, 58, 20, 16, "원형 요소\nㅇ = 0", size=15, bold=True)

    center_x, center_y = 50, 32
    box(ax, 40, 24, 20, 16, "모음\n방향성", bold=True)
    arrow(ax, center_x, 40, center_x, 49)
    arrow(ax, center_x, 24, center_x, 10)
    arrow(ax, 40, center_y, 25, center_y)
    arrow(ax, 60, center_y, 75, center_y)
    txt(ax, 50, 52, "상 00", size=13, bold=True)
    txt(ax, 50, 7, "하 01", size=13, bold=True)
    txt(ax, 21, 32, "좌 10", size=13, bold=True)
    txt(ax, 79, 32, "우 11", size=13, bold=True)
    txt(ax, 50, 88, "선분 방향 기호와 모음 방향 비트는 역할에 따라 해석됨", size=12)
    save(fig, "도3_선분방향_모음방향_비트규칙")


def fig4_consonants():
    fig, ax = setup_ax("도 4  자음 자소의 구성 비트열 생성 예")
    rows = [
        ("ㄱ", "수평 + 수직", "X + Y", "10 11", "1011"),
        ("ㅋ", "수평 + 수평 + 수직", "X + X + Y", "10 10 11", "101011"),
        ("ㄲ", "ㄱ 구성 비트열 반복", "(X+Y) + (X+Y)", "1011 1011", "10111011"),
        ("ㅅ", "수직 + 수직", "Y + Y", "11 11", "1111"),
        ("ㅇ", "원형 요소", "O", "0", "0"),
    ]
    xs = [5, 18, 43, 62, 78]
    ws = [10, 22, 16, 13, 17]
    headers = ["자음", "형상 요소", "기호 조합", "분리 표기", "구성 비트열"]
    for x, w, h in zip(xs, ws, headers):
        box(ax, x, 76, w, 8, h, size=11, fill="#eeeeee", bold=True)
    y = 66
    for row in rows:
        for x, w, val in zip(xs, ws, row):
            box(ax, x, y, w, 8, val, size=10)
        y -= 10
    txt(ax, 50, 14, "쌍자음은 대응 기본 자음의 구성 비트열을 반복하여 생성될 수 있음", size=12)
    save(fig, "도4_자음_구성비트열_예")


def fig5_vowels():
    fig, ax = setup_ax("도 5  모음 자소의 구성 비트열 생성 예")
    rows = [
        ("ㅏ", "수직 선분 + 우방향", "Y + DIR_우", "11 + 11", "1111"),
        ("ㅓ", "수직 선분 + 좌방향", "Y + DIR_좌", "11 + 10", "1110"),
        ("ㅗ", "수평 선분 + 상방향", "X + DIR_상", "10 + 00", "1000"),
        ("ㅜ", "수평 선분 + 하방향", "X + DIR_하", "10 + 01", "1001"),
        ("ㅘ", "ㅗ + ㅏ", "(X+DIR_상)+(Y+DIR_우)", "1000 + 1111", "10001111"),
    ]
    xs = [5, 16, 42, 63, 80]
    ws = [9, 23, 19, 15, 15]
    headers = ["모음", "구성", "기호 조합", "분리 표기", "구성 비트열"]
    for x, w, h in zip(xs, ws, headers):
        box(ax, x, 76, w, 8, h, size=11, fill="#eeeeee", bold=True)
    y = 66
    for row in rows:
        for x, w, val in zip(xs, ws, row):
            box(ax, x, y, w, 8, val, size=10)
        y -= 10
    txt(ax, 50, 14, "동일한 비트값도 기호 역할과 배치 영역에 따라 해석됨", size=12)
    save(fig, "도5_모음_구성비트열_예")


def fig6_frame():
    fig, ax = setup_ax("도 6  길이 영역 및 저장 영역을 포함하는 58비트 구조")
    fields = [
        ("초성 길이\n5", 5),
        ("초성 저장\n16", 16),
        ("중성 길이\n4", 4),
        ("중성 저장\n10", 10),
        ("종성 길이\n5", 5),
        ("종성 저장\n18", 18),
    ]
    total = sum(w for _, w in fields)
    x0, y, h, width_total = 5, 45, 20, 90
    cur = x0
    for label, bits in fields:
        w = width_total * bits / total
        ax.add_patch(patches.Rectangle((cur, y), w, h, fill=False, edgecolor="black", linewidth=1.6))
        txt(ax, cur + w / 2, y + h / 2, label, size=10, bold=True)
        cur += w
    txt(ax, 50, 70, "[초성 영역]        [중성 영역]        [종성 영역]", size=13, bold=True)
    txt(ax, 50, 34, "총 58비트 = 5 + 16 + 4 + 10 + 5 + 18", size=13, bold=True)
    txt(ax, 50, 24, "각 저장 영역의 앞부분인 상위 비트 위치부터 자소 구성 비트열을 기록", size=11)
    save(fig, "도6_58비트_구조")


def fig7_example():
    fig, ax = setup_ax("도 7  한글 음절의 부호화 예")
    box(ax, 5, 65, 15, 12, "예: 가", size=18, bold=True)
    arrow(ax, 20, 71, 28, 71)
    box(ax, 28, 65, 22, 12, "초성 ㄱ\n중성 ㅏ\n종성 없음", size=12, bold=True)
    arrow(ax, 50, 71, 58, 71)
    box(ax, 58, 65, 37, 12, "ㄱ = 1011\nㅏ = 1111\n종성 길이 = 0", size=12, bold=True)

    rows = [
        ("초성 길이", "00100"),
        ("초성 저장", "1011000000000000"),
        ("중성 길이", "0100"),
        ("중성 저장", "1111000000"),
        ("종성 길이", "00000"),
        ("종성 저장", "000000000000000000"),
    ]
    y = 52
    for name, val in rows:
        box(ax, 14, y, 22, 7, name, size=11, fill="#eeeeee", bold=True)
        box(ax, 36, y, 50, 7, val, size=10)
        y -= 8
    txt(ax, 50, 2.5, "길이 정보와 저장 영역을 결합하여 고정 길이 비트 구조를 생성", size=12)
    save(fig, "도7_한글음절_부호화_예")


def fig8_encode_flow():
    fig, ax = setup_ax("도 8  부호화 절차 흐름도")
    steps = [
        "S110  한글 음절 입력",
        "S120  초성·중성·종성 상태 분해",
        "S130  자소 대응 규칙 선택",
        "S140  선분=1, 원형=0 및 방향 규칙 반영",
        "S150  자소 구성 비트열 생성",
        "S160  실제 비트 길이 산출",
        "S170  고정 길이 비트 구조로 직렬화",
    ]
    y = 82
    prev = None
    for step in steps:
        box(ax, 24, y, 52, 8, step, size=11, bold=True)
        if prev is not None:
            arrow(ax, 50, prev, 50, y + 8)
        prev = y
        y -= 11
    txt(ax, 50, 6, "저장 영역 앞부분부터 기록하고 남는 영역은 채움 비트로 채움", size=11)
    save(fig, "도8_부호화_절차")


def fig9_decode_flow():
    fig, ax = setup_ax("도 9  복호화 절차 흐름도")
    steps = [
        "S210  고정 길이 비트 구조 입력",
        "S220  길이 정보 및 배치 정보 판독",
        "S230  저장 영역 앞부분에서 길이만큼 추출",
        "S240  초성·중성·종성 역대응표 선택",
        "S250  자소 구성 비트열을 자소 정보로 복원",
        "S260  초성·중성·종성 결합",
        "S270  한글 음절 생성",
    ]
    y = 82
    prev = None
    for step in steps:
        box(ax, 24, y, 52, 8, step, size=11, bold=True)
        if prev is not None:
            arrow(ax, 50, prev, 50, y + 8)
        prev = y
        y -= 11
    txt(ax, 50, 6, "동일 비트열이라도 배치 정보에 따라 서로 다른 역대응표를 선택", size=11)
    save(fig, "도9_복호화_절차")


def main():
    for fn in [
        fig1_system,
        fig2_primitives,
        fig3_direction_rules,
        fig4_consonants,
        fig5_vowels,
        fig6_frame,
        fig7_example,
        fig8_encode_flow,
        fig9_decode_flow,
    ]:
        fn()


if __name__ == "__main__":
    main()
