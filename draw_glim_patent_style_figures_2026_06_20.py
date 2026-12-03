from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties


OUT_DIR = Path(r"C:\Users\kenlu\OneDrive\바탕 화면\특허\글림_청구항기준_특허식_도면_2026-06-20")
FONT_PATH = Path(r"C:\Windows\Fonts\malgun.ttf")
BOLD_FONT_PATH = Path(r"C:\Windows\Fonts\malgunbd.ttf")

FONT = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else None
BOLD_FONT = FontProperties(fname=str(BOLD_FONT_PATH)) if BOLD_FONT_PATH.exists() else FONT

# Patent drawing layout rules used for every figure:
# - Keep figure groups centered on the A4 sheet center line.
# - Use generous inner margins inside any enclosing reference box.
# - Align arrows to the exact center axis of the target value or block.
# - Separate geometric source elements from mapping arrows unless intentionally identical.
# - Keep leader lines short, S-shaped, and outside the main functional flow where possible.
PAGE_CENTER_X = 105
MIN_GROUP_INNER_MARGIN = 12
VALUE_BOX_W = 24
VALUE_BOX_H = 18


def new_sheet():
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.set_xlim(0, 210)
    ax.set_ylim(0, 297)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, value, size=9.5, ha="center", va="center", weight="normal"):
    font = BOLD_FONT if weight == "bold" else FONT
    ax.text(
        x,
        y,
        value,
        fontsize=size,
        ha=ha,
        va=va,
        fontproperties=font,
        fontweight=weight,
        color="black",
    )


def lead_line(ax, x1, y1, x2, y2, amplitude=1.15):
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        return

    nx = -dy / length
    ny = dx / length
    xs = []
    ys = []
    for i in range(36):
        t = i / 35
        # One gentle S-shaped wave, like ordinary patent leader lines.
        offset = amplitude * math.sin(2 * math.pi * t)
        xs.append(x1 + dx * t + nx * offset)
        ys.append(y1 + dy * t + ny * offset)
    ax.plot(xs, ys, color="black", linewidth=0.72)


def block(ax, x, y, w, h, label, number):
    rect = patches.Rectangle((x, y), w, h, fill=False, edgecolor="black", linewidth=1.05)
    ax.add_patch(rect)
    text(ax, x + w / 2, y + h / 2, label, size=9.5)
    text(ax, x + w + 14, y + h + 4, str(number), size=8.5, ha="left")
    lead_line(ax, x + w + 12, y + h + 2.0, x + w, y + h - 1.0)
    return rect


def ref_number(ax, x, y, number, target_x, target_y, ha="left"):
    text(ax, x, y, str(number), size=8.5, ha=ha)
    start_x = x - 2 if ha == "left" else x + 2
    lead_line(ax, start_x, y - 1.5, target_x, target_y)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        patches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="->",
            mutation_scale=9,
            linewidth=0.9,
            color="black",
            shrinkA=0,
            shrinkB=0,
        )
    )


def connector(ax, points):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color="black", linewidth=0.9)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    svg = OUT_DIR / f"{name}.svg"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(svg, facecolor="white")
    plt.close(fig)
    print(png)
    print(svg)


def fig1_system():
    fig, ax = new_sheet()

    # Forward path
    block(ax, 19, 205, 28, 16, "입력부", 100)
    block(ax, 60, 205, 32, 16, "부호화부", 110)
    block(ax, 105, 205, 32, 16, "비트 구조", 120)
    block(ax, 150, 205, 38, 16, "저장·전송부", 130)
    block(ax, 77, 246, 58, 18, "대응규칙\n저장소", 160)

    arrow(ax, 47, 213, 60, 213)
    arrow(ax, 92, 213, 105, 213)
    arrow(ax, 137, 213, 150, 213)
    connector(ax, [(169, 205), (169, 161), (137, 161)])
    arrow(ax, 169, 161, 137, 161)

    # Reverse path
    block(ax, 105, 153, 32, 16, "복호화부", 140)
    block(ax, 60, 153, 32, 16, "복원부", 150)

    arrow(ax, 105, 161, 92, 161)
    connector(ax, [(98, 246), (98, 234), (76, 234), (76, 221)])
    text(ax, 87, 239, "대응 규칙", size=7.5)
    arrow(ax, 76, 233, 76, 221)
    connector(ax, [(135, 254), (194, 254), (194, 145), (121, 145), (121, 153)])
    text(ax, 197, 199, "역대응 규칙", size=7.5, ha="left")
    arrow(ax, 121, 145, 121, 153)

    text(ax, 105, 73, "도 1", size=10)

    save(fig, "도1_시스템_블록도")


def fig2_basic_mapping():
    fig, ax = new_sheet()

    ax.add_patch(patches.Rectangle((26, 148), 158, 104, fill=False, edgecolor="black", linewidth=0.85))
    ref_number(ax, 186, 257, 240, 184, 252)

    # First geometric element and its binary value
    ax.plot([65, 65], [204, 232], color="black", linewidth=1.8)
    ref_number(ax, 44, 238, 200, 65, 226)

    ax.add_patch(patches.Rectangle((53, 160), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 65, 169, "1", size=11)
    ref_number(ax, 82, 183, 220, 77, 178)
    arrow(ax, 65, 198, 65, 180)

    # Second geometric element and its binary value
    ax.add_patch(patches.Circle((145, 218), 14, fill=False, edgecolor="black", linewidth=1.2))
    ref_number(ax, 164, 238, 210, 153, 229)

    ax.add_patch(patches.Rectangle((133, 160), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 145, 169, "0", size=11)
    ref_number(ax, 162, 183, 230, 157, 178)
    arrow(ax, 145, 198, 145, 180)

    text(ax, 105, 73, "도 2", size=10)

    save(fig, "도2_기본_이진값_대응도")


def fig3_direction_rules():
    fig, ax = new_sheet()

    ax.add_patch(patches.Rectangle((24, 48), 162, 220, fill=False, edgecolor="black", linewidth=0.85))
    ref_number(ax, 188, 273, 300, 186, 268)

    # Directional line elements
    ax.plot([55, 55], [220, 246], color="black", linewidth=1.8)
    ref_number(ax, 37, 252, 310, 55, 241)

    ax.add_patch(patches.Rectangle((43, 177), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 55, 186, "11", size=10.5)
    ref_number(ax, 72, 200, 330, 67, 195)
    arrow(ax, 55, 218, 55, 197)

    ax.plot([132, 164], [233, 233], color="black", linewidth=1.8)
    ref_number(ax, 170, 252, 320, 158, 233)

    ax.add_patch(patches.Rectangle((136, 177), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 148, 186, "10", size=10.5)
    ref_number(ax, 165, 200, 340, 160, 195)
    arrow(ax, 148, 220, 148, 197)

    # Vowel direction values
    ax.add_patch(patches.Circle((105, 119), 4.0, fill=False, edgecolor="black", linewidth=1.05))
    ref_number(ax, 119, 128, 350, 109, 122)

    ax.add_patch(patches.Rectangle((93, 151), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 105, 160, "00", size=10.5)
    ref_number(ax, 122, 174, 360, 117, 169)
    arrow(ax, 105, 123, 105, 151)

    ax.add_patch(patches.Rectangle((93, 68), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 105, 77, "01", size=10.5)
    ref_number(ax, 122, 91, 370, 117, 86)
    arrow(ax, 105, 115, 105, 86)

    ax.add_patch(patches.Rectangle((48, 110), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 60, 119, "10", size=10.5)
    ref_number(ax, 41, 134, 380, 48, 128, ha="right")
    arrow(ax, 101, 119, 72, 119)

    ax.add_patch(patches.Rectangle((138, 110), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 150, 119, "11", size=10.5)
    ref_number(ax, 169, 134, 390, 162, 128)
    arrow(ax, 109, 119, 138, 119)

    text(ax, PAGE_CENTER_X, 35, "도 3", size=10)

    save(fig, "도3_방향_비트값_규칙도")


def fig4_consonant_examples():
    fig, ax = new_sheet()

    ax.add_patch(patches.Rectangle((18, 55), 174, 205, fill=False, edgecolor="black", linewidth=0.85))
    ref_number(ax, 194, 265, 400, 192, 260)

    rows = [
        (215, "ㄱ", "X + Y", "1011", 410, 420),
        (160, "ㄲ", "1011 + 1011", "10111011", 430, 440),
        (105, "ㅋ", "X + X + Y", "101011", 450, 460),
    ]

    for y, consonant, construction, bits, consonant_ref, bits_ref in rows:
        ax.add_patch(patches.Rectangle((38, y - 9), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, 50, y, consonant, size=11)
        ref_number(ax, 28, y + 16, consonant_ref, 38, y + 9, ha="right")

        ax.add_patch(patches.Rectangle((80, y - 9), 42, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, 101, y, construction, size=8.2)

        bit_x = 136
        bit_w = 42
        ax.add_patch(patches.Rectangle((bit_x, y - 9), bit_w, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, bit_x + bit_w / 2, y, bits, size=8.2)
        ref_number(ax, bit_x + bit_w + 5, y + 16, bits_ref, bit_x + bit_w, y + 9)

        arrow(ax, 62, y, 80, y)
        arrow(ax, 122, y, bit_x, y)

    text(ax, PAGE_CENTER_X, 40, "도 4", size=10)

    save(fig, "도4_자음_구성비트열_예")


def fig5_vowel_examples():
    fig, ax = new_sheet()

    ax.add_patch(patches.Rectangle((18, 55), 174, 205, fill=False, edgecolor="black", linewidth=0.85))
    ref_number(ax, 194, 265, 500, 192, 260)

    rows = [
        (225, "ㅏ", "Y+우", "1111", 510, 520),
        (180, "ㅓ", "Y+좌", "1110", 530, 540),
        (135, "ㅗ", "X+상", "1000", 550, 560),
        (90, "ㅘ", "1000+1111", "10001111", 570, 580),
    ]

    for y, vowel, construction, bits, vowel_ref, bits_ref in rows:
        ax.add_patch(patches.Rectangle((36, y - 9), VALUE_BOX_W, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, 48, y, vowel, size=11)
        ref_number(ax, 28, y + 16, vowel_ref, 36, y + 9, ha="right")

        ax.add_patch(patches.Rectangle((78, y - 9), 46, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, 101, y, construction, size=8.2)

        ax.add_patch(patches.Rectangle((136, y - 9), 42, VALUE_BOX_H, fill=False, edgecolor="black", linewidth=1.05))
        text(ax, 157, y, bits, size=8.2)
        ref_number(ax, 183, y + 16, bits_ref, 178, y + 9)

        arrow(ax, 60, y, 78, y)
        arrow(ax, 124, y, 136, y)

    text(ax, PAGE_CENTER_X, 40, "도 5", size=10)

    save(fig, "도5_모음_구성비트열_예")


def fig6_bit_structure():
    fig, ax = new_sheet()

    x0 = 22
    y = 150
    h = 24
    total_w = 166
    unit = total_w / 58
    fields = [
        ("5", 5, 610),
        ("16", 16, 620),
        ("4", 4, 630),
        ("10", 10, 640),
        ("5", 5, 650),
        ("18", 18, 660),
    ]

    ax.add_patch(patches.Rectangle((x0, y), total_w, h, fill=False, edgecolor="black", linewidth=1.05))
    ref_number(ax, 190, y + h + 25, 120, x0 + total_w, y + h)

    group_spans = [
        ("초성 영역", 0, 21),
        ("중성 영역", 21, 35),
        ("종성 영역", 35, 58),
    ]
    for label, start, end in group_spans:
        gx1 = x0 + start * unit
        gx2 = x0 + end * unit
        gy = y + h + 12
        ax.plot([gx1, gx2], [gy, gy], color="black", linewidth=0.75)
        ax.plot([gx1, gx1], [gy, gy - 3], color="black", linewidth=0.75)
        ax.plot([gx2, gx2], [gy, gy - 3], color="black", linewidth=0.75)
        text(ax, (gx1 + gx2) / 2, gy + 6, label, size=8.0)

    cur = x0
    centers = []
    for label, bits, ref in fields:
        w = bits * unit
        if cur != x0:
            ax.plot([cur, cur], [y, y + h], color="black", linewidth=1.05)
        text(ax, cur + w / 2, y + h / 2, label, size=9.0)
        centers.append((cur + w / 2, bits, ref))
        cur += w

    top_offsets = [-12, -4, 4, -8, 5, 12]
    for (cx, bits, ref), dx in zip(centers, top_offsets):
        if ref == 620:
            ref_number(ax, cx + 17, y + h + 32, ref, cx, y + h)
        else:
            ref_number(ax, cx + dx, y - 17 if ref in (640, 650, 660) else y + h + 32, ref, cx, y if ref in (640, 650, 660) else y + h)

    text(ax, PAGE_CENTER_X, y - 38, "도 6", size=10)

    save(fig, "도6_58비트_구조")


def fig7_syllable_example_field():
    fig, ax = new_sheet()

    # Example flow: a syllable is decomposed, mapped, and then written into the fixed frame.
    ax.add_patch(patches.Rectangle((24, 222), 36, 20, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 42, 232, "각", size=12, weight="bold")
    ref_number(ax, 68, 247, 710, 60, 241, ha="right")

    ax.add_patch(patches.Rectangle((82, 221), 44, 22, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 104, 237, "ㄱ", size=10.5, weight="bold")
    text(ax, 104, 232, "ㅏ", size=10.5, weight="bold")
    text(ax, 104, 226.5, "ㄱ", size=10.5, weight="bold")
    ref_number(ax, 134, 247, 720, 126, 241, ha="right")

    ax.add_patch(patches.Rectangle((148, 221), 38, 22, fill=False, edgecolor="black", linewidth=1.05))
    text(ax, 161.5, 237.5, "ㄱ", size=9.2, ha="right", weight="bold")
    text(ax, 164, 237.5, " = 1011", size=8.4, ha="left")
    text(ax, 161.5, 232, "ㅏ", size=9.2, ha="right", weight="bold")
    text(ax, 164, 232, " = 1111", size=8.4, ha="left")
    text(ax, 161.5, 226.5, "ㄱ", size=9.2, ha="right", weight="bold")
    text(ax, 164, 226.5, " = 1011", size=8.4, ha="left")
    ref_number(ax, 194, 247, 730, 186, 241, ha="right")
    arrow(ax, 60, 232, 82, 232)
    arrow(ax, 126, 232, 148, 232)

    x0 = 22
    y = 145
    h = 24
    total_w = 166
    unit = total_w / 58

    ax.add_patch(patches.Rectangle((4, 88), 202, 188, fill=False, edgecolor="black", linewidth=0.85))
    ref_number(ax, 208, 281, 700, 206, 276, ha="right")
    connector(ax, [(167, 221), (167, 193), (PAGE_CENTER_X, 193)])
    arrow(ax, PAGE_CENTER_X, 193, PAGE_CENTER_X, y + h)

    fields = [
        ("초성\n길이", "00100", 5, 610),
        ("초성 저장 영역", "1011000000000000", 16, 620),
        ("중성\n길이", "0100", 4, 630),
        ("중성 저장 영역", "1111000000", 10, 640),
        ("종성\n길이", "00100", 5, 650),
        ("종성 저장 영역", "101100000000000000", 18, 660),
    ]

    ax.add_patch(patches.Rectangle((x0, y), total_w, h, fill=False, edgecolor="black", linewidth=1.05))
    cur = x0
    centers = []
    for _label, value, bits, ref in fields:
        w = bits * unit
        if cur != x0:
            ax.plot([cur, cur], [y, y + h], color="black", linewidth=1.05)
        text(ax, cur + w / 2, y + h / 2, value, size=5.8)
        centers.append((cur + w / 2, cur, w, ref))
        cur += w

    # Staggered leader labels keep the crowded 58-bit frame readable.
    for cx, left, w, ref in centers:
        if ref in (610, 630, 650):
            ref_number(ax, cx - 3, y - 17, ref, cx, y)
        else:
            ref_number(ax, cx + 7, y - 17, ref, cx, y)

    text(ax, PAGE_CENTER_X, 74, "도 7", size=10)

    save(fig, "도7_음절_예시_필드")


def fig8_encoding_flow():
    fig, ax = new_sheet()

    x = 49
    w = 112
    h = 15
    code_w = 25
    y0 = 244
    gap = 8

    steps = [
        ("S110", "한글 음절 입력"),
        ("S120", "기본 대응 규칙 적용"),
        ("S130", "초성·중성·종성 판별"),
        ("S140", "초성 구성 비트열 생성"),
        ("S150", "중성 구성 비트열 생성"),
        ("S160", "종성 구성 비트열 생성\n또는 길이 0 기록"),
        ("S170", "길이 산출, 저장 영역 기록"),
        ("S180", "58비트 구조 출력"),
    ]

    y_positions = []
    for idx, (code, label) in enumerate(steps):
        y = y0 - idx * (h + gap)
        y_positions.append(y)
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor="black", linewidth=1.05))
        ax.plot([x + code_w, x + code_w], [y, y + h], color="black", linewidth=0.85)
        text(ax, x + code_w / 2, y + h / 2, code, size=8.3, weight="bold")
        text(ax, x + code_w + (w - code_w) / 2, y + h / 2, label, size=8.1)

    for current_y, next_y in zip(y_positions, y_positions[1:]):
        arrow(ax, PAGE_CENTER_X, current_y, PAGE_CENTER_X, next_y + h)

    text(ax, PAGE_CENTER_X, 48, "도 8", size=10)

    save(fig, "도8_부호화_절차")


def fig9_decoding_flow():
    fig, ax = new_sheet()

    x = 49
    w = 112
    h = 15
    code_w = 25
    y0 = 224
    gap = 15

    steps = [
        ("S210", "58비트 구조 입력"),
        ("S220", "길이 정보 판독"),
        ("S230", "저장 영역 유효 비트 추출"),
        ("S240", "역대응 규칙으로 자소 복원"),
        ("S250", "자소 결합 및 음절 생성"),
    ]

    y_positions = []
    for idx, (code, label) in enumerate(steps):
        y = y0 - idx * (h + gap)
        y_positions.append(y)
        ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor="black", linewidth=1.05))
        ax.plot([x + code_w, x + code_w], [y, y + h], color="black", linewidth=0.85)
        text(ax, x + code_w / 2, y + h / 2, code, size=8.3, weight="bold")
        text(ax, x + code_w + (w - code_w) / 2, y + h / 2, label, size=8.1)

    for current_y, next_y in zip(y_positions, y_positions[1:]):
        arrow(ax, PAGE_CENTER_X, current_y, PAGE_CENTER_X, next_y + h)

    text(ax, PAGE_CENTER_X, 74, "도 9", size=10)

    save(fig, "도9_복호화_절차")


if __name__ == "__main__":
    fig1_system()
    fig2_basic_mapping()
    fig3_direction_rules()
    fig4_consonant_examples()
    fig5_vowel_examples()
    fig6_bit_structure()
    fig7_syllable_example_field()
    fig8_encoding_flow()
    fig9_decoding_flow()
