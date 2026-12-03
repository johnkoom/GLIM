#!/usr/bin/env python3
"""Render the GLIM3 121A finite-cash-in branch map."""

from pathlib import Path

from PIL import Image, ImageDraw

from GLIM3_120_RESEARCH_MAP import (
    BG,
    GOLD,
    GOLD_EDGE,
    GRAY,
    GREEN,
    GREEN_EDGE,
    INK,
    LINE,
    MUTED,
    RED,
    RED_EDGE,
    WHITE,
    arrow,
    box,
    font,
    lock,
)


WIDTH, HEIGHT = 1800, 1120
OUT_WORKSPACE = Path("GLIM3_의미연결_연구지도_121A_유한환류.png")
OUT_DESKTOP = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면"
    r"\GLIM3_의미연결_연구지도_121A_유한환류.png"
)
AMBER = "#FFF0CF"
AMBER_EDGE = "#B87800"
BLUE = "#E2ECFF"


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    draw.text((65, 42), "GLIM3 의미 연결 연구 지도", font=font(46, True), fill=INK)
    draw.text(
        (65, 104),
        "현재 좌표: 121A 완료 · 114D→동결 101 확률 환류 확인 · exact 출력 관문 실패",
        font=font(24),
        fill=MUTED,
    )
    draw.line((65, 148, WIDTH - 65, 148), fill="#CBD3DF", width=2)

    draw.text((65, 180), "세 층 경로", font=font(27, True), fill=INK)
    write_xy = (65, 225, 390, 455)
    read_xy = (455, 225, 780, 455)
    cash_xy = (845, 190, 1245, 490)
    eld_xy = (1320, 190, 1735, 490)

    box(
        draw,
        write_xy,
        "① 쓰기 — 미검증",
        "자연문 훑개는 이번 판에 없음\n\n121A는 정제 114D 사건판만 사용",
        GRAY,
        LINE,
    )
    box(
        draw,
        read_xy,
        "② 알아보기 — PASS",
        "114D 선택 정확 재현\n318/1,152 = 27.604%\npacked XNOR 불일치 0",
        GREEN,
        GREEN_EDGE,
    )
    box(
        draw,
        cash_xy,
        "③ 환류 — 반쪽 PASS",
        "확률/BPC: PASS\nexact 답: FAIL\n자유생성: 미개방\n\nordinary 101: bit-exact 보존",
        AMBER,
        AMBER_EDGE,
        title_size=30,
        body_size=23,
        edge_width=4,
    )
    box(
        draw,
        eld_xy,
        "엘도라도",
        "자연문 쓰기 + 관계 read\n+BPC·결합·자유생성\n공동 승격\n\n현재: 문 잠김",
        GOLD,
        GOLD_EDGE,
        title_size=35,
        body_size=24,
        edge_width=5,
    )
    lock(draw, (1528, 430))
    arrow(draw, (390, 340), (455, 340))
    arrow(draw, (780, 340), (845, 340))
    arrow(draw, (1245, 340), (1320, 340), color=GOLD_EDGE)

    draw.text((65, 530), "121A가 갈라낸 원인", font=font(27, True), fill=INK)
    prob_xy = (65, 585, 560, 825)
    exact_xy = (650, 585, 1145, 825)
    guard_xy = (1235, 585, 1735, 825)

    box(
        draw,
        prob_xy,
        "확률층 — 맞는 모자",
        "기본 BPC 9.37894\n114D aligned 9.00279\n최강 뒤섞기 9.15558\n\ncomponent CI [+0.08430, +0.31053]",
        GREEN,
        GREEN_EDGE,
        title_size=28,
        body_size=22,
    )
    box(
        draw,
        exact_xy,
        "출력층 — 끈이 짧음",
        "두 글자 exact\n기본 0% · aligned 0%\nORACLE도 0%\n\n고정 1/4 soft 환류 원리 기각",
        RED,
        RED_EDGE,
        title_size=28,
        body_size=22,
    )
    box(
        draw,
        guard_xy,
        "보존층 — 흠집 없음",
        "ordinary BPC delta 0\nlogit error 0\nargmax mismatch 0\n모델 digest 전후 exact",
        GREEN,
        GREEN_EDGE,
        title_size=28,
        body_size=22,
    )
    arrow(draw, (1045, 490), (310, 585), color=GREEN_EDGE, width=4)
    arrow(draw, (1045, 490), (897, 585), color=RED_EDGE, width=4)
    arrow(draw, (1045, 490), (1485, 585), color=GREEN_EDGE, width=4)

    draw.text((65, 870), "새 원리만 허용되는 다음 갈림길", font=font(27, True), fill=INK)
    direct_xy = (65, 920, 770, 1045)
    learn_xy = (835, 920, 1540, 1045)
    box(
        draw,
        direct_xy,
        "A · 활성 질의에서 정확 주소 직접 출력",
        "trigger-only 구조 출력 · ordinary 101 완전 보존",
        WHITE,
        AMBER_EDGE,
        title_size=25,
        body_size=21,
    )
    box(
        draw,
        learn_xy,
        "B · 101이 replay를 쓰도록 별도 학습",
        "단순 연결이 아닌 새 학습 원리 · 독립 판으로 분리",
        BLUE,
        LINE,
        title_size=25,
        body_size=21,
    )
    arrow(draw, (897, 825), (415, 920), color=AMBER_EDGE, width=4)
    arrow(draw, (897, 825), (1187, 920), color=LINE, width=4)

    draw.text(
        (65, 1080),
        "등록 최종판정: 114D_FROZEN_101_FINITE_CASHIN_FAIL · 확률 환류 증거는 생존, exact/free 승격은 금지",
        font=font(20),
        fill=MUTED,
    )

    image.save(OUT_WORKSPACE, format="PNG", optimize=True, dpi=(150, 150))
    image.save(OUT_DESKTOP, format="PNG", optimize=True, dpi=(150, 150))
    print(OUT_WORKSPACE.resolve())
    print(OUT_DESKTOP.resolve())


if __name__ == "__main__":
    main()
