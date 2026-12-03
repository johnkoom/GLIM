#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 371R — 212A 본체를 그대로 쓰는 16비트 고차문맥 손직접발동."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import GLIM3_212A_TARGETED_SPARSE_TRANSITION_LEARNING as tm
from glim_encoder import decode_syllable, encode_syllable


실험 = "GLIM3_371R_HAND"
결과경로 = Path("glim3_371r_relation_signature_high_order_hand_results.json")

서명 = {
    "A": "1111111100000000",
    "A′": "1111110000000011",
    "B": "0000000011111111",
    "B′": "0000001111111100",
    "X": "1100110011001100",
    "C": "1010101010101010",
    "D": "0101010101010101",
    "H": "1111111111111111",
}
후보글자 = {"C": "봄", "D": "눈", "H": "별"}


def 서명기둥(값: str) -> int:
    """각 관계비트의 0선/1선 중 하나만 켠다."""
    if len(값) != 16 or set(값) - {"0", "1"}:
        raise ValueError("16비트 이진서명이 아님")
    기둥 = 0
    for 번호, 비트 in enumerate(값):
        기둥 |= 1 << (2 * 번호 + int(비트))
    if 기둥.bit_count() != 16:
        raise AssertionError("이중선 활성기둥 수 오류")
    return 기둥


def 감각활성(이름: str) -> int:
    return tm.columns_to_slot0_active(서명기둥(서명[이름]))


def 후보점수(모델: tm.SparseTransitionModel, 활성: int) -> dict[str, int]:
    _가지, _겹침, 승자 = 모델.predict_snapshot(활성)
    예측기둥 = {번호 for 번호, 값 in enumerate(승자) if 값 is not None}
    return {
        이름: sum(int(기둥 in 예측기둥) for 기둥 in tm.iter_set_bits(서명기둥(서명[이름])))
        for 이름 in 후보글자
    }


def 고르기(점수: dict[str, int]) -> str | None:
    최고 = max(점수.values())
    승자 = [이름 for 이름, 값 in 점수.items() if 값 == 최고]
    return 승자[0] if 최고 >= tm.FIRE_THRESHOLD and len(승자) == 1 else None


def 주소왕복(이름: str) -> dict[str, object]:
    글자 = 후보글자[이름]
    주소 = encode_syllable(글자)
    if 주소 is None or len(주소) != 58:
        raise AssertionError("58비트 주소 인코딩 실패")
    복원 = decode_syllable(주소)
    return {
        "name": 이름,
        "character": 글자,
        "address": 주소,
        "decoded": 복원,
        "roundtrip": 복원 == 글자,
    }


def 학습() -> tm.SparseTransitionModel:
    모델 = tm.SparseTransitionModel(0x37100001, "371R_주력")
    for _바퀴 in range(2):
        for 시작, 끝 in (("A", "C"), ("B", "D")):
            활성 = 감각활성(시작)
            활성, _꾸러미, _감점, _접촉 = 모델.train_transition(
                활성, 서명기둥(서명["X"]), allow_negative=True
            )
            _끝활성, _꾸러미, _감점, _접촉 = 모델.train_transition(
                활성, 서명기둥(서명[끝]), allow_negative=True
            )
    return 모델


def 문맥시험(모델: tm.SparseTransitionModel, 시작: str, 회전: bool = False) -> tuple[dict[str, int], str | None]:
    활성 = 모델.infer_next(감각활성(시작), 서명기둥(서명["X"]))
    if 회전:
        회전활성 = 0
        for 세포 in tm.iter_set_bits(활성):
            기둥, 칸 = divmod(세포, tm.CELLS_PER_COLUMN)
            회전활성 |= 1 << (기둥 * tm.CELLS_PER_COLUMN + (칸 + 1) % tm.CELLS_PER_COLUMN)
        활성 = 회전활성
    점수 = 후보점수(모델, 활성)
    return 점수, 고르기(점수)


def 실행() -> dict[str, object]:
    모델 = 학습()
    시험전 = 모델.model_sha256()

    정렬 = {}
    정렬정답 = 0
    for 시작, 정답 in (("A′", "C"), ("B′", "D")):
        점수, 선택 = 문맥시험(모델, 시작)
        정렬[시작] = {"scores": 점수, "choice": 선택, "target": 정답}
        정렬정답 += int(선택 == 정답)

    현재점수 = 후보점수(모델, 감각활성("X"))
    현재선택 = 고르기(현재점수)
    현재정답 = sum(int(현재선택 == 정답) for 정답 in ("C", "D"))

    회전 = {}
    회전정답 = 0
    for 시작, 정답 in (("A′", "C"), ("B′", "D")):
        점수, 선택 = 문맥시험(모델, 시작, 회전=True)
        회전[시작] = {"scores": 점수, "choice": 선택, "target": 정답}
        회전정답 += int(선택 == 정답)

    소유권교환 = {}
    교환정답 = 0
    for 표면, 실제입력, 정답 in (("A′", "B′", "C"), ("B′", "A′", "D")):
        점수, 선택 = 문맥시험(모델, 실제입력)
        소유권교환[표면] = {
            "input_signature_owner": 실제입력,
            "scores": 점수,
            "choice": 선택,
            "target": 정답,
        }
        교환정답 += int(선택 == 정답)

    주소 = {이름: 주소왕복(이름) for 이름 in 후보글자}
    시험후 = 모델.model_sha256()
    관문 = {
        "aligned_2_of_2": 정렬정답 == 2,
        "x_only_le_1_of_2": 현재정답 <= 1,
        "cell_owner_rotation_le_1_of_2": 회전정답 <= 1,
        "signature_owner_swap_le_1_of_2": 교환정답 <= 1,
        "test_write_zero": 시험전 == 시험후,
        "all_addresses_roundtrip": all(행["roundtrip"] for 행 in 주소.values()),
        "all_candidates_unmasked": sorted(후보글자) == ["C", "D", "H"],
        "a_aprime_overlap_12": sum(a == b for a, b in zip(서명["A"], 서명["A′"])) == 12,
        "b_bprime_overlap_12": sum(a == b for a, b in zip(서명["B"], 서명["B′"])) == 12,
        "a_b_overlap_0": sum(a == b for a, b in zip(서명["A"], 서명["B"])) == 0,
    }
    통과 = all(관문.values())
    결과 = {
        "experiment": 실험,
        "verdict": "GLIM3_371R_HAND_DIRECT_TRIGGER_PASS" if 통과 else "GLIM3_371R_HAND_DIRECT_TRIGGER_FAIL",
        "claim_boundary": "unseen_high_order_context_selects_observed_successor_address",
        "signatures": 서명,
        "aligned": {"correct": 정렬정답, "rows": 정렬},
        "x_only": {"correct": 현재정답, "scores": 현재점수, "choice": 현재선택},
        "cell_owner_rotation": {"correct": 회전정답, "rows": 회전},
        "signature_owner_swap": {"correct": 교환정답, "rows": 소유권교환},
        "addresses": 주소,
        "model_sha_before_test": 시험전,
        "model_sha_after_test": 시험후,
        "gates": 관문,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    결과경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "[VERDICT]",
        결과["verdict"],
        f"aligned={정렬정답}/2",
        f"x_only={현재정답}/2",
        f"cell_rotate={회전정답}/2",
        f"signature_swap={교환정답}/2",
    )
    print(f"[RESULTS] {결과경로.resolve()}")
    return 결과


if __name__ == "__main__":
    결과 = 실행()
    raise SystemExit(0 if 결과["verdict"].endswith("PASS") else 2)
