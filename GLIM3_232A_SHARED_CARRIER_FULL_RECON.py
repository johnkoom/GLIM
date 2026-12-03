#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 232A: 225A 고정 공유운반대를 전체 자연자료에서 무채점 재감사한다.

230A가 간접결합의 1% 기저율이 전체판에 선형으로 외삽되지 않음을 보였기 때문에,
225A의 식과 대조군은 그대로 두고 훈련표본만 100%로 교정한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import numpy as np


실험명 = "GLIM3_232A_SHARED_CARRIER_FULL_RECON"
카드이름 = "GLIM3_232A_공유운반대_전체자연직접발동_개발카드.md"
감사이름 = "GLIM3_232_225A전체자료_재개봉감사.md"
영수증이름 = "GLIM3_232A_SHARED_CARRIER_FULL_RECON.json"
방향영수증 = {
    "R": "GLIM3_232A_SHARED_CARRIER_FULL_R.json",
    "W": "GLIM3_232A_SHARED_CARRIER_FULL_W.json",
}


def 공간절약후보_동치힙(
    docs_ids: list[np.ndarray], vocabulary: int
) -> list[dict[int, int]]:
    """209의 Space-Saving을 같은 순서·동점규칙으로 고정크기 힙 실행한다.

    원본은 새 특징마다 최대 16칸을 선형 탐색한다. 여기서는 `(횟수, 특징)` 최소힙을
    쓰고 낡은 항목을 지연 제거한다. 최종 후보를 고른 뒤 두 번째 통과에서 정확
    횟수를 다시 세는 계약까지 원본과 같다.
    """

    k = int(v225.v209.PROFILE_K)
    features = np.full((vocabulary, k), -1, dtype=np.int32)
    counts = np.zeros((vocabulary, k), dtype=np.int64)
    sizes = np.zeros(vocabulary, dtype=np.int16)
    positions: list[dict[int, int]] = [dict() for _ in range(vocabulary)]

    def key(center: int, index: int) -> tuple[int, int]:
        return int(counts[center, index]), int(features[center, index])

    def swap(center: int, left: int, right: int, row: dict[int, int]) -> None:
        left_feature = int(features[center, left])
        right_feature = int(features[center, right])
        features[center, left], features[center, right] = (
            right_feature,
            left_feature,
        )
        left_count = int(counts[center, left])
        counts[center, left] = counts[center, right]
        counts[center, right] = left_count
        row[right_feature] = left
        row[left_feature] = right

    def sift_up(center: int, index: int, row: dict[int, int]) -> None:
        while index:
            parent = (index - 1) // 2
            if key(center, parent) <= key(center, index):
                break
            swap(center, parent, index, row)
            index = parent

    def sift_down(center: int, index: int, size: int, row: dict[int, int]) -> None:
        while True:
            left = index * 2 + 1
            if left >= size:
                return
            right = left + 1
            child = left
            if right < size and key(center, right) < key(center, left):
                child = right
            if key(center, index) <= key(center, child):
                return
            swap(center, index, child, row)
            index = child

    for center, feature in v225.v209.iter_profile_observations(docs_ids, vocabulary):
        row = positions[center]
        index = row.get(feature)
        size = int(sizes[center])
        if index is not None:
            counts[center, index] += 1
            # 최소힙에서 키 증가는 아래로만 움직인다.
            sift_down(center, index, size, row)
        elif size < k:
            features[center, size] = feature
            counts[center, size] = 1
            row[feature] = size
            sizes[center] = size + 1
            sift_up(center, size, row)
        else:
            minimum = int(counts[center, 0])
            victim = int(features[center, 0])
            del row[victim]
            features[center, 0] = feature
            counts[center, 0] = minimum + 1
            row[feature] = 0
            sift_down(center, 0, size, row)

    counts.fill(0)
    for center, feature in v225.v209.iter_profile_observations(docs_ids, vocabulary):
        index = positions[center].get(feature)
        if index is not None:
            counts[center, index] += 1
    return [
        {
            int(features[center, index]): int(counts[center, index])
            for index in range(int(sizes[center]))
        }
        for center in range(vocabulary)
    ]


def 전체자료재감사(root: Path) -> Mapping[str, Any]:
    card = root / 카드이름
    audit = root / 감사이름
    if not card.is_file() or not audit.is_file():
        raise v225.개발오류("NOT_TESTED_INPUT 232A 카드/재개봉감사 없음")

    old_divisor = v225.정찰훈련나눗수
    old_limit = v225.시간상한초
    old_space_saving = v225.v209.space_saving_candidates
    try:
        v225.정찰훈련나눗수 = 1
        v225.시간상한초 = 1_200.0
        v225.v209.space_saving_candidates = 공간절약후보_동치힙
        result = dict(v225.직접발동정찰(root))
    finally:
        v225.정찰훈련나눗수 = old_divisor
        v225.시간상한초 = old_limit
        v225.v209.space_saving_candidates = old_space_saving

    sampling = result.get("sampling", {})
    if int(sampling.get("divisor", -1)) != 1:
        raise v225.개발오류(f"FULL_SAMPLE divisor 위반={sampling}")
    if int(sampling.get("recon_train_rows", -1)) != int(
        sampling.get("selected_train_rows_full", -2)
    ):
        raise v225.개발오류(f"FULL_SAMPLE 행수 불일치={sampling}")
    if result.get("answer_fields_used") != 0 or result.get("performance_opened"):
        raise v225.개발오류("FULL_RECON 정답/성능 조기개봉")

    both = bool(
        result.get("cross_direction_direct_activation", {}).get(
            "both_directions_pass", False
        )
    )
    integrity = bool(
        result.get("cross_direction_direct_activation", {}).get(
            "matched_controls_pass", False
        )
    ) and bool(
        result.get("cross_direction_direct_activation", {}).get(
            "support0_manifest_contract_pass", False
        )
    )
    passed = both and integrity
    result["experiment"] = 실험명
    result["verdict"] = (
        "GLIM3_232A_FULL_NATURAL_DIRECT_PATH_PASS__PERFORMANCE_CLOSED"
        if passed
        else "GLIM3_232A_CLOSE_SHARED_CARRIER_FULL_NATURAL"
    )
    result["branch_status"] = (
        "READY_FOR_SEPARATE_LOW_SEAL_DEVELOPMENT_SCORE"
        if passed
        else "PERMANENTLY_CLOSE_208_RAW4_CARRIER_X_221B_FIELD"
    )
    result["reopen_contract"] = {
        "reason": "230A disproved linear extrapolation of sparse indirect activation",
        "algorithm_changes_from_225A": 0,
        "sampling_change_only": "1 percent to 100 percent",
        "execution_only_change": "linear min scan to exact-equivalent bounded lazy heap",
        "intermediate_sample_ladder": False,
        "performance_opened": False,
    }
    result["provenance_232A"] = {
        "wrapper_sha256": v225.파일SHA(Path(__file__).resolve()),
        "dependency_225A_sha256": v225.파일SHA(Path(v225.__file__).resolve()),
        "card_sha256": v225.파일SHA(card),
        "reopen_audit_sha256": v225.파일SHA(audit),
    }
    return result


def 한방향재감사(root: Path, direction: str) -> Mapping[str, Any]:
    if direction not in 방향영수증:
        raise v225.개발오류(f"FULL_DIRECTION 알 수 없는 방향={direction}")
    card = root / 카드이름
    audit = root / 감사이름
    if not card.is_file() or not audit.is_file():
        raise v225.개발오류("NOT_TESTED_INPUT 232A 카드/재개봉감사 없음")

    old_limit = v225.시간상한초
    old_space_saving = v225.v209.space_saving_candidates
    try:
        v225.시간상한초 = 1_200.0
        v225.v209.space_saving_candidates = 공간절약후보_동치힙
        guard = v225.스모크지킴이()
        source_questions, manifest_audit = v225.매니페스트열기(root)
        questions = [
            v225.정답가린문항(question, index)
            for index, question in enumerate(source_questions)
        ]
        if len(questions) != 4096 or any(
            "answer" in question or "answer_position" in question
            for question in questions
        ):
            raise v225.개발오류("FULL_DIRECTION 정답가림 계약 위반")
        guard.check(f"FULL_{direction}_MANIFEST")

        codec, codec_receipt = v225.v221.frozen.load_codec(root, guard)
        valid_chars = set(codec.chars[1:])
        rows, provenance = v225.v221.계보읽기(guard)
        full_rows, sampling = v225.훈련행비율(rows, 1, "recon")
        representation_rows, write_rows, split_audit = v225.표현장절반나누기(
            full_rows
        )
        if direction == "R":
            profile_rows, field_rows = representation_rows, write_rows
            direction_key = "R_representation__W_field"
            stage = "FULL_R_TO_W"
        else:
            profile_rows, field_rows = write_rows, representation_rows
            direction_key = "W_representation__R_field"
            stage = "FULL_W_TO_R"

        (
            profile_docs,
            _profile_edges,
            _profile_frequency_exact,
            _profile_indegree,
            profile_frequency,
            profile_audit,
        ) = v225.자연표본읽기(profile_rows, valid_chars, guard)
        (
            _field_profile_docs,
            field_edges,
            field_frequency,
            field_indegree,
            _field_profile_frequency,
            field_audit,
        ) = v225.자연표본읽기(field_rows, valid_chars, guard)
        guard.check(f"{stage}_HALVES_READY")
        value = v225.한절방향실행(
            stage,
            profile_docs,
            profile_frequency,
            field_edges,
            field_frequency,
            field_indegree,
            questions,
            guard,
        )

        activation = value["direct_activation"]
        fraction_ok = float(activation["minimum_fraction"]) >= 0.30
        cues_ok = int(activation["unique_cues_changed_against_all"]) >= 128
        representation = value["carrier_audit"]["representation_controls"]
        degree = value["degree_preserving_shuffle"]
        integrity_failures = []
        if any(representation["carrier_multiset_mismatches"]):
            integrity_failures.append("representation_multiset")
        if any(representation["fixed_points"]):
            integrity_failures.append("representation_fixed_points")
        if degree["outgoing_weight_mismatches"] or degree["incoming_weight_mismatches"]:
            integrity_failures.append("degree_margins")
        if value["query_coverage"]["fixed_questions"] != 4096:
            integrity_failures.append("fixed_questions")
        support0_ok = all(
            item == 0 for item in manifest_audit["support0_contract"].values()
        )
        passed = fraction_ok and cues_ok and not integrity_failures and support0_ok
        result = {
            "experiment": f"{실험명}_{direction}",
            "direction": direction,
            "direction_key": direction_key,
            "verdict": (
                f"GLIM3_232A_FULL_{direction}_DIRECT_PATH_PASS"
                if passed
                else f"GLIM3_232A_FULL_{direction}_DIRECT_PATH_FAIL"
            ),
            "performance_opened": False,
            "answer_fields_used": 0,
            "gate": {
                "structure_difference_minimum": float(
                    activation["minimum_fraction"]
                ),
                "structure_difference_ge_030": fraction_ok,
                "unique_cues_changed_against_all": int(
                    activation["unique_cues_changed_against_all"]
                ),
                "unique_cues_ge_128": cues_ok,
                "support0_pass": support0_ok,
                "integrity_failures": integrity_failures,
                "pass": passed,
            },
            "sampling": {**sampling, "RW_split": split_audit},
            "natural_sample": {
                "profile": profile_audit,
                "field": field_audit,
            },
            "direction_result": value,
            "input": {
                "manifest": manifest_audit,
                "codec": codec_receipt,
                "provenance": provenance,
            },
            "resource": guard.receipt(),
            "provenance_232A": {
                "wrapper_sha256": v225.파일SHA(Path(__file__).resolve()),
                "dependency_225A_sha256": v225.파일SHA(Path(v225.__file__).resolve()),
                "card_sha256": v225.파일SHA(card),
                "reopen_audit_sha256": v225.파일SHA(audit),
            },
        }
        v225.원자JSON(root / 방향영수증[direction], result)
        return result
    finally:
        v225.시간상한초 = old_limit
        v225.v209.space_saving_candidates = old_space_saving


def 방향영수증합치기(root: Path) -> Mapping[str, Any]:
    parts = {}
    for direction, filename in 방향영수증.items():
        path = root / filename
        if not path.is_file():
            raise v225.개발오류(f"FULL_ASSEMBLE 방향 영수증 없음={filename}")
        part = json.loads(path.read_text(encoding="utf-8"))
        if part.get("direction") != direction:
            raise v225.개발오류(f"FULL_ASSEMBLE 방향 불일치={filename}")
        if part.get("answer_fields_used") != 0 or part.get("performance_opened"):
            raise v225.개발오류(f"FULL_ASSEMBLE 조기개봉={filename}")
        if part.get("provenance_232A", {}).get("wrapper_sha256") != v225.파일SHA(
            Path(__file__).resolve()
        ):
            raise v225.개발오류(f"FULL_ASSEMBLE 실행기 SHA 불일치={filename}")
        parts[direction] = part
    same_manifest = (
        parts["R"]["input"]["manifest"]["manifest_sha256"]
        == parts["W"]["input"]["manifest"]["manifest_sha256"]
    )
    both_pass = all(bool(part["gate"]["pass"]) for part in parts.values())
    passed = same_manifest and both_pass
    result = {
        "experiment": 실험명,
        "verdict": (
            "GLIM3_232A_FULL_NATURAL_DIRECT_PATH_PASS__PERFORMANCE_CLOSED"
            if passed
            else "GLIM3_232A_CLOSE_SHARED_CARRIER_FULL_NATURAL"
        ),
        "branch_status": (
            "READY_FOR_SEPARATE_LOW_SEAL_DEVELOPMENT_SCORE"
            if passed
            else "PERMANENTLY_CLOSE_208_RAW4_CARRIER_X_221B_FIELD"
        ),
        "performance_opened": False,
        "answer_fields_used": 0,
        "same_manifest": same_manifest,
        "directions": {
            part["direction_key"]: part["direction_result"]
            for part in parts.values()
        },
        "direction_gate": {
            part["direction_key"]: part["gate"] for part in parts.values()
        },
        "resources": {direction: part["resource"] for direction, part in parts.items()},
        "reopen_contract": {
            "reason": "230A disproved linear extrapolation of sparse indirect activation",
            "algorithm_changes_from_225A": 0,
            "sampling_change_only": "1 percent to 100 percent",
            "execution_only_change": "exact-equivalent fixed-array indexed heap and staged directions",
            "intermediate_sample_ladder": False,
            "performance_opened": False,
        },
        "provenance_232A": parts["R"]["provenance_232A"],
    }
    v225.원자JSON(root / 영수증이름, result)
    return result


def 자기시험() -> Mapping[str, Any]:
    base = v225.자기시험()
    rng = np.random.default_rng(232_2026)
    equivalence_cases = []
    for vocabulary, documents, length in ((7, 5, 31), (29, 11, 73)):
        docs = [
            rng.integers(0, vocabulary, size=length, dtype=np.int32)
            for _ in range(documents)
        ]
        expected = v225.v209.space_saving_candidates(docs, vocabulary)
        actual = 공간절약후보_동치힙(docs, vocabulary)
        equivalence_cases.append(expected == actual)
    if not all(equivalence_cases):
        raise v225.개발오류(
            f"FAST_SPACE_SAVING 원본 비동치 cases={equivalence_cases}"
        )
    return {
        "dependency_self_test": base,
        "space_saving_exact_equivalence": equivalence_cases,
        "full_divisor": 1,
        "answers_allowed": False,
        "status": "SELF_TEST_PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--recon", action="store_true")
    parser.add_argument("--direction", choices=sorted(방향영수증))
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False, sort_keys=True))
        return
    if args.direction:
        result = 한방향재감사(args.root, args.direction)
        print(
            json.dumps(
                {
                    "verdict": result["verdict"],
                    "receipt": str(args.root / 방향영수증[args.direction]),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    if args.assemble:
        result = 방향영수증합치기(args.root)
        print(
            json.dumps(
                {"verdict": result["verdict"], "receipt": str(args.root / 영수증이름)},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    if not args.recon:
        parser.error("--self-test 또는 --recon 필요")
    result = 전체자료재감사(args.root)
    output = args.root / 영수증이름
    v225.원자JSON(output, result)
    print(
        json.dumps(
            {"verdict": result["verdict"], "receipt": str(output)},
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
