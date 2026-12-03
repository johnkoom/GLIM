#!/usr/bin/env python3
"""Render the GLIM3 117-120 research map with the Eldorado endpoint."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1800, 1120
OUT_WORKSPACE = Path("GLIM3_의미연결_연구지도_120_엘도라도.png")
OUT_DESKTOP = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면"
    r"\GLIM3_의미연결_연구지도_120_엘도라도.png"
)

FONT = r"C:\Windows\Fonts\malgun.ttf"
BOLD = r"C:\Windows\Fonts\malgunbd.ttf"

BG = "#F5F7FB"
INK = "#142033"
MUTED = "#5B687B"
LINE = "#8794A8"
GREEN = "#DDF4E4"
GREEN_EDGE = "#2D8A4B"
RED = "#FDE2DF"
RED_EDGE = "#C94A42"
GOLD = "#FFF0B8"
GOLD_EDGE = "#B77A00"
GRAY = "#E9EDF3"
BLUE = "#E2ECFF"
WHITE = "#FFFFFF"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else FONT, size)


def wrapped(draw: ImageDraw.ImageDraw, text: str, max_width: int, fnt) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for char in paragraph:
            trial = current + char
            if draw.textlength(trial, font=fnt) <= max_width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = char
        if current:
            lines.append(current)
    return lines


def box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    body: str,
    fill: str,
    edge: str,
    title_size: int = 28,
    body_size: int = 22,
    edge_width: int = 3,
) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(
        xy, radius=20, fill=fill, outline=edge, width=edge_width
    )
    title_font = font(title_size, True)
    body_font = font(body_size)
    title_lines = wrapped(draw, title, x2 - x1 - 34, title_font)
    body_lines = wrapped(draw, body, x2 - x1 - 34, body_font)
    y = y1 + 18
    for line in title_lines:
        width = draw.textlength(line, font=title_font)
        draw.text(((x1 + x2 - width) / 2, y), line, font=title_font, fill=INK)
        y += title_size + 8
    y += 6
    for line in body_lines:
        width = draw.textlength(line, font=body_font)
        draw.text(((x1 + x2 - width) / 2, y), line, font=body_font, fill=INK)
        y += body_size + 8


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = LINE,
    width: int = 5,
) -> None:
    draw.line([start, end], fill=color, width=width)
    ex, ey = end
    sx, sy = start
    if abs(ex - sx) >= abs(ey - sy):
        direction = 1 if ex > sx else -1
        points = [(ex, ey), (ex - 16 * direction, ey - 10), (ex - 16 * direction, ey + 10)]
    else:
        direction = 1 if ey > sy else -1
        points = [(ex, ey), (ex - 10, ey - 16 * direction), (ex + 10, ey - 16 * direction)]
    draw.polygon(points, fill=color)


def lock(draw: ImageDraw.ImageDraw, center: tuple[int, int]) -> None:
    cx, cy = center
    draw.arc((cx - 24, cy - 38, cx + 24, cy + 10), 180, 360, fill=GOLD_EDGE, width=7)
    draw.rounded_rectangle(
        (cx - 34, cy - 5, cx + 34, cy + 52),
        radius=8,
        fill=GOLD_EDGE,
        outline=GOLD_EDGE,
    )
    draw.ellipse((cx - 6, cy + 14, cx + 6, cy + 26), fill=WHITE)
    draw.rectangle((cx - 3, cy + 23, cx + 3, cy + 37), fill=WHITE)


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    draw.text((65, 46), "GLIM3 의미 연결 연구 지도", font=font(46, True), fill=INK)
    draw.text(
        (65, 108),
        "현재 좌표: 120 판정 완료 · 반복공증 계열 종료 · 엘도라도 관문은 잠김",
        font=font(24),
        fill=MUTED,
    )
    draw.line((65, 150, WIDTH - 65, 150), fill="#CBD3DF", width=2)

    draw.text((65, 183), "세 층 주력 경로", font=font(27, True), fill=INK)
    main_y1, main_y2 = 230, 460
    write_xy = (65, main_y1, 405, main_y2)
    read_xy = (495, main_y1, 835, main_y2)
    cash_xy = (925, main_y1, 1265, main_y2)
    eld_xy = (1355, 195, 1735, 475)

    box(
        draw,
        write_xy,
        "① 쓰기 — 현재 병목",
        "자연문에서 같은 절의\n주어·목적어·술어 주소를 쓴다\n\n117~120: 아직 PASS 없음",
        RED,
        RED_EDGE,
    )
    box(
        draw,
        read_xy,
        "② 알아보기 — 눈은 생존",
        "114D 정제 사건판 PASS\n참여자 글몸 서명 arbitration\n\n자연 사건판은 아직 미개방",
        GREEN,
        GREEN_EDGE,
    )
    box(
        draw,
        cash_xy,
        "③ 환류 — 미개방",
        "동결 101 BPC·결합·생성\nfinite replay 후 erase\n\n쓰기 PASS 뒤에만 개방",
        GRAY,
        LINE,
    )
    box(
        draw,
        eld_xy,
        "엘도라도",
        "자연문 의미 연결이\nBPC·결합·자유생성에\n실제로 밥값 하는 곳\n\n현재: 문 잠김",
        GOLD,
        GOLD_EDGE,
        title_size=35,
        body_size=24,
        edge_width=5,
    )
    lock(draw, (1545, 410))
    arrow(draw, (405, 335), (495, 335))
    arrow(draw, (835, 335), (925, 335))
    arrow(draw, (1265, 335), (1355, 335), color=GOLD_EDGE)

    draw.text((65, 500), "쓰기층에서 확인한 갈림길", font=font(27, True), fill=INK)
    branch_y1, branch_y2 = 555, 795
    widths = [
        (65, 340),
        (375, 650),
        (685, 960),
        (995, 1270),
        (1305, 1580),
    ]
    branch_data = [
        (
            "117A~E · FAIL",
            "가위질 규칙 정교화 5판\n자연문 사건 분절 실패\nE: 후보 1,366 / S=0",
        ),
        (
            "117G · 기저율 진단",
            "명시 SOP 19.63%\n생략주어 OP 13.35%\n담화 이월을 주력으로 기각",
        ),
        (
            "118A · FAIL",
            "술어 먼저 장부 열기\n정확 사건 13/90\n정밀도 14.44%",
        ),
        (
            "119 · FAIL",
            "반복사례 절대 도장\n공증 56.25%\n미공증 55.47%",
        ),
        (
            "120 · NO-GO",
            "역할 방향 순도\n0.75: 65.85%\n0.90: 68.75%\n0.95: 58.33%",
        ),
    ]
    for (x1, x2), (title, body) in zip(widths, branch_data):
        box(
            draw,
            (x1, branch_y1, x2, branch_y2),
            title,
            body,
            RED if "FAIL" in title or "NO-GO" in title else BLUE,
            RED_EDGE if "FAIL" in title or "NO-GO" in title else LINE,
            title_size=25,
            body_size=20,
        )
    for index in range(len(widths) - 1):
        arrow(draw, (widths[index][1], 675), (widths[index + 1][0], 675), width=4)

    arrow(draw, (1442, branch_y2), (1442, 865), color=RED_EDGE)
    bridge_xy = (865, 865, 1580, 1035)
    box(
        draw,
        bridge_xy,
        "다음에 엘도라도로 이어질 유일한 다리",
        "빈도 문턱이나 글몸 기하가 아니라 ‘어느 절이 어느 참가자를 소유하는가’를 직접 나타내는 새 쓰기 원리\n"
        "→ 독립 쓰기 PASS → 114D 자연판 → 101 환류 → 엘도라도 문 열기",
        WHITE,
        GOLD_EDGE,
        title_size=27,
        body_size=22,
        edge_width=4,
    )
    arrow(draw, (1580, 950), (1690, 475), color=GOLD_EDGE, width=5)

    box(
        draw,
        (65, 865, 805, 1035),
        "현재 가장 잘하는 것",
        "정제된 사건장부 안에서 참여자 명사 글몸의 충돌 서명으로 관계를 알아보는 114D\n"
        "현재 못하는 것: 자연문에서 그 장부를 정확히 쓰기",
        GREEN,
        GREEN_EDGE,
        title_size=27,
        body_size=22,
    )

    draw.text(
        (65, 1070),
        "색: 초록=생존 증거 · 빨강=실패/종료 · 회색=미개방 · 금색=원천 목표와 관문",
        font=font(20),
        fill=MUTED,
    )

    image.save(OUT_WORKSPACE, format="PNG", optimize=True, dpi=(150, 150))
    image.save(OUT_DESKTOP, format="PNG", optimize=True, dpi=(150, 150))
    print(OUT_WORKSPACE.resolve())
    print(OUT_DESKTOP.resolve())


if __name__ == "__main__":
    main()
