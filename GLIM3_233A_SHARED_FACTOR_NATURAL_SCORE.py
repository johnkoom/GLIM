#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 233A: 232A 공유운반대의 자연 의미 성능 개발채점.

`--cache-direction`은 정답을 읽지 않고 232A 점수배열을 방향별로 즉시 보존한다.
`--evaluate`만 기존 221B 정답을 열어 사전등록 성능관문을 계산한다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_232A_SHARED_CARRIER_FULL_RECON as v232


실험명 = "GLIM3_233A_SHARED_FACTOR_NATURAL_SCORE"
카드이름 = "GLIM3_233A_공유운반대_자연의미성능_개발카드.md"
결과이름 = "GLIM3_233A_SHARED_FACTOR_NATURAL_SCORE_RESULTS.json"
배열이름 = {
    "R": "GLIM3_233A_SHARED_FACTOR_SCORES_R.npz",
    "W": "GLIM3_233A_SHARED_FACTOR_SCORES_W.npz",
}
배열영수증이름 = {
    "R": "GLIM3_233A_SHARED_FACTOR_SCORES_R.json",
    "W": "GLIM3_233A_SHARED_FACTOR_SCORES_W.json",
}
부트씨앗 = 2_332_026
부트횟수 = 10_000
비정답대조 = (
    "random_carrier",
    "degree_preserving_shuffle",
    "frequency",
    "indegree",
    "recency",
    "representation_destination_shuffle_1",
    "representation_destination_shuffle_2",
    "representation_destination_shuffle_3",
    "representation_destination_shuffle_4",
)


def 파일SHA(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 배열캐시쓰기(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def 방향점수캐시(root: Path, direction: str) -> Mapping[str, Any]:
    if direction not in 배열이름:
        raise v225.개발오류(f"233A 알 수 없는 방향={direction}")
    card = root / 카드이름
    if not card.is_file():
        raise v225.개발오류("233A 카드 없음")

    captured: dict[str, np.ndarray] = {}
    original_audit = v225.배열감사

    def capture(value: np.ndarray) -> Mapping[str, Any]:
        audit = original_audit(value)
        captured[str(audit["sha256"])] = np.array(value, copy=True)
        return audit

    v225.배열감사 = capture
    try:
        direction_result = v232.한방향재감사(root, direction)
    finally:
        v225.배열감사 = original_audit
    if not direction_result["gate"]["pass"]:
        raise v225.개발오류(f"233A 직접발동 재현 FAIL direction={direction}")
    paths = direction_result["direction_result"]["score_paths"]
    arrays: dict[str, np.ndarray] = {}
    missing = []
    for name, audit in paths.items():
        digest = str(audit["sha256"])
        if digest not in captured:
            missing.append(name)
            continue
        value = captured[digest]
        if value.shape != (4096, 8) or not np.issubdtype(value.dtype, np.integer):
            raise v225.개발오류(f"233A 점수배열 계약 위반 {name}={value.shape}/{value.dtype}")
        arrays[name] = value
    if missing or set(arrays) != set(paths):
        raise v225.개발오류(f"233A 점수배열 포획 누락={missing}")

    npz_path = root / 배열이름[direction]
    배열캐시쓰기(npz_path, arrays)
    receipt = {
        "experiment": f"{실험명}_CACHE_{direction}",
        "direction": direction,
        "answer_fields_used": 0,
        "performance_opened": False,
        "direct_activation_pass": True,
        "npz": npz_path.name,
        "npz_sha256": 파일SHA(npz_path),
        "arrays": paths,
        "manifest_sha256": direction_result["input"]["manifest"]["manifest_sha256"],
        "source_sha256": 파일SHA(Path(__file__).resolve()),
        "card_sha256": 파일SHA(card),
        "dependency_232A_sha256": 파일SHA(Path(v232.__file__).resolve()),
        "resource": direction_result["resource"],
    }
    v225.원자JSON(root / 배열영수증이름[direction], receipt)
    return receipt


def 정확도(correct: np.ndarray, cues: Sequence[str]) -> Mapping[str, float]:
    micro = float(np.mean(correct))
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for index, cue in enumerate(cues):
        groups[cue].append(index)
    macro = float(
        np.mean([np.mean(correct[np.asarray(indices)]) for indices in groups.values()])
    )
    return {"micro": micro, "cue_macro": macro}


def 문서짝부트스트랩(
    main_correct: np.ndarray,
    control_correct: np.ndarray,
    records: Sequence[str],
) -> Mapping[str, float | int]:
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for index, record in enumerate(records):
        groups[record].append(index)
    deltas = np.asarray(
        [
            float(
                np.mean(main_correct[np.asarray(indices)])
                - np.mean(control_correct[np.asarray(indices)])
            )
            for indices in groups.values()
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(부트씨앗)
    samples = np.empty(부트횟수, dtype=np.float64)
    block = 256
    for start in range(0, 부트횟수, block):
        stop = min(부트횟수, start + block)
        indices = rng.integers(0, len(deltas), size=(stop - start, len(deltas)))
        samples[start:stop] = deltas[indices].mean(axis=1)
    return {
        "groups": len(groups),
        "draws": 부트횟수,
        "seed": 부트씨앗,
        "observed": float(deltas.mean()),
        "low_95": float(np.quantile(samples, 0.025)),
        "high_95": float(np.quantile(samples, 0.975)),
    }


def 배열열기(root: Path, direction: str) -> tuple[dict[str, np.ndarray], Mapping[str, Any]]:
    receipt_path = root / 배열영수증이름[direction]
    npz_path = root / 배열이름[direction]
    if not receipt_path.is_file() or not npz_path.is_file():
        raise v225.개발오류(f"233A 방향 캐시 없음={direction}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("npz_sha256") != 파일SHA(npz_path):
        raise v225.개발오류(f"233A npz SHA 불일치={direction}")
    if receipt.get("answer_fields_used") != 0 or receipt.get("performance_opened"):
        raise v225.개발오류(f"233A 캐시 조기개봉={direction}")
    with np.load(npz_path, allow_pickle=False) as loaded:
        arrays = {name: np.array(loaded[name], copy=True) for name in loaded.files}
    if set(arrays) != set(receipt["arrays"]):
        raise v225.개발오류(f"233A 캐시 배열목록 불일치={direction}")
    for name, value in arrays.items():
        expected = receipt["arrays"][name]
        if v225.배열감사(value)["sha256"] != expected["sha256"]:
            raise v225.개발오류(f"233A 배열 SHA 불일치={direction}/{name}")
    return arrays, receipt


def 성능평가(root: Path) -> Mapping[str, Any]:
    card = root / 카드이름
    source_questions, manifest_audit = v225.매니페스트열기(root)
    if len(source_questions) != 4096:
        raise v225.개발오류("233A 문항수 위반")
    gold = np.asarray([int(question["answer_position"]) for question in source_questions])
    if np.any(gold < 0) or np.any(gold >= 8):
        raise v225.개발오류("233A 정답위치 범위 위반")
    cues = [str(question["cue"]) for question in source_questions]
    records = [str(question["record_hash"]) for question in source_questions]

    directions: dict[str, Any] = {}
    for direction in ("R", "W"):
        arrays, cache_receipt = 배열열기(root, direction)
        if cache_receipt["manifest_sha256"] != manifest_audit["manifest_sha256"]:
            raise v225.개발오류(f"233A 매니페스트 SHA 불일치={direction}")
        correctness = {
            name: np.argmax(scores, axis=1) == gold for name, scores in arrays.items()
        }
        metrics = {name: 정확도(value, cues) for name, value in correctness.items()}
        strongest_micro = max(비정답대조, key=lambda name: metrics[name]["micro"])
        strongest_macro = max(
            비정답대조, key=lambda name: metrics[name]["cue_macro"]
        )
        main_micro_gap = metrics["shared_raw"]["micro"] - metrics[strongest_micro]["micro"]
        main_macro_gap = (
            metrics["shared_raw"]["cue_macro"]
            - metrics[strongest_macro]["cue_macro"]
        )
        raw_micro_gap = (
            metrics["raw_C2_upper_reference"]["micro"]
            - metrics[strongest_micro]["micro"]
        )
        raw_macro_gap = (
            metrics["raw_C2_upper_reference"]["cue_macro"]
            - metrics[strongest_macro]["cue_macro"]
        )
        bootstrap = 문서짝부트스트랩(
            correctness["shared_raw"], correctness[strongest_micro], records
        )
        checks = {
            "micro_gap_ge_5pct": main_micro_gap >= 0.05,
            "macro_gap_ge_5pct": main_macro_gap >= 0.05,
            "bootstrap_low_gt_0": float(bootstrap["low_95"]) > 0.0,
            "raw_micro_excess_positive": raw_micro_gap > 0.0,
            "raw_macro_excess_positive": raw_macro_gap > 0.0,
            "preserve_80pct_raw_micro_excess": (
                raw_micro_gap > 0.0 and main_micro_gap >= 0.8 * raw_micro_gap
            ),
            "preserve_80pct_raw_macro_excess": (
                raw_macro_gap > 0.0 and main_macro_gap >= 0.8 * raw_macro_gap
            ),
        }
        directions[direction] = {
            "metrics": metrics,
            "strongest_micro_control": strongest_micro,
            "strongest_macro_control": strongest_macro,
            "main_micro_gap": main_micro_gap,
            "main_macro_gap": main_macro_gap,
            "raw_micro_gap": raw_micro_gap,
            "raw_macro_gap": raw_macro_gap,
            "bootstrap": bootstrap,
            "checks": checks,
            "pass": all(checks.values()),
            "cache_receipt_sha256": 파일SHA(root / 배열영수증이름[direction]),
        }
    passed = all(value["pass"] for value in directions.values())
    result = {
        "experiment": 실험명,
        "verdict": (
            "GLIM3_233A_NATURAL_DEV_PASS__FRESH_REPLICATION_REQUIRED"
            if passed
            else "GLIM3_233A_CLOSE_SHARED_CARRIER_SEMANTIC_VALUE"
        ),
        "development_only": True,
        "fresh_replication_required": passed,
        "answer_fields_used": len(source_questions),
        "performance_opened": True,
        "manifest": manifest_audit,
        "directions": directions,
        "provenance": {
            "source_sha256": 파일SHA(Path(__file__).resolve()),
            "card_sha256": 파일SHA(card),
        },
    }
    v225.원자JSON(root / 결과이름, result)
    return result


def 자기시험() -> Mapping[str, Any]:
    scores = np.asarray([[9, 1, 0, 0, 0, 0, 0, 0], [0, 8, 1, 0, 0, 0, 0, 0]])
    gold = np.asarray([0, 1])
    correct = np.argmax(scores, axis=1) == gold
    metric = 정확도(correct, ["가", "나"])
    if metric != {"micro": 1.0, "cue_macro": 1.0}:
        raise v225.개발오류(f"233A 자기시험 정확도 실패={metric}")
    return {"metric": metric, "status": "SELF_TEST_PASS"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cache-direction", choices=sorted(배열이름))
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False, sort_keys=True))
        return
    if args.cache_direction:
        result = 방향점수캐시(args.root, args.cache_direction)
        print(
            json.dumps(
                {
                    "direction": args.cache_direction,
                    "receipt": str(args.root / 배열영수증이름[args.cache_direction]),
                    "status": "SCORE_CACHE_PASS__ANSWERS_CLOSED",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    if args.evaluate:
        result = 성능평가(args.root)
        print(
            json.dumps(
                {"verdict": result["verdict"], "receipt": str(args.root / 결과이름)},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return
    parser.error("--self-test, --cache-direction, --evaluate 중 하나 필요")


if __name__ == "__main__":
    main()
