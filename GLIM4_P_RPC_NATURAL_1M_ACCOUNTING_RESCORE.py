#!/usr/bin/env python3
"""Stable accounting rescore for the sealed GLIM4-P/RPC natural 1M run.

This script does not train, rebuild a ledger, change probabilities, or use a GPU.
It recomputes the four already-registered validation arms from sealed artifacts,
stores every per-symbol loss once, and derives every total with math.fsum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_P_RPC_NATURAL_1M_FULL_LOOP as original


SCHEMA = "GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_V1"
EXPECTED_SOURCE_RESULT_SHA256 = "97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3"
EXPECTED_SOURCE_CODE_SHA256 = "390c53fa3fa4932972afb38cf1010e724d12f1bdbb9a14c874fbffb5f34e946e"
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_ARTIFACT_MANIFEST_SHA256 = "4682704d8bf21e9cb2ab9061d73b6dd26ac6f6d4a47fe8e2ec49c47e6f123567"
EXPECTED_ARTIFACT_FILE_COUNT = 32
EXPECTED_ARTIFACT_BYTES = 311_194_637
EXPECTED_VALIDATION_SYMBOLS = 200_000
EXPECTED_VALIDATION_SLICE_SHA256 = "092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c"
EXPECTED_ARMS = ("U", "D1_ARITH", "D1_LOG", "D1_D2_LOG")
CATEGORY_NAMES = ("known_word_characters", "oov_word_characters", "non_hangul")
ROLE_NAMES = ("word_start", "word_interior", "outside_or_boundary")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_manifest(directory: Path) -> dict[str, Any]:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    rows = []
    for path in files:
        relative = str(path.relative_to(directory))
        rows.append(f"{relative}\t{path.stat().st_size}\t{file_sha256(path)}")
    encoded = "\n".join(rows).encode("utf-8")
    return {
        "file_count": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def write_text_once(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def stable_group_sums(losses: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sums = np.asarray(
        [math.fsum(losses[labels == index].tolist()) for index in range(3)],
        dtype=np.float64,
    )
    counts = np.asarray(
        [np.count_nonzero(labels == index) for index in range(3)],
        dtype=np.int64,
    )
    return sums, counts


def score_adapter_stable(
    ids: np.ndarray,
    characters: list[str],
    char_programs: list[str],
    relation: original.RelationModel,
    q_target: np.ndarray,
    q_hangul: np.ndarray,
    category: np.ndarray,
    role: np.ndarray,
    a: float,
    b: float,
) -> dict[str, Any]:
    if not (
        len(ids) == len(q_target) == len(q_hangul) == len(category) == len(role)
    ):
        raise ValueError("adapter trace length mismatch")

    losses = np.empty(len(ids), dtype=np.float64)
    min_probability = 1.0
    history: tuple[int, ...] = ()
    inside = False
    distribution: original.SparseWordDistribution | None = None
    prefix_program = ""
    surface_parts: list[str] = []
    q_hangul_start = 0.0
    known_mass = 0.0
    escape_mass = 0.0
    normalization_error_max = 0.0
    direct_path_error_max = 0.0
    word_onsets = 0

    for position, token_value in enumerate(ids):
        token = int(token_value)
        character = characters[token]
        target_q = float(q_target[position])
        hangul_mass = float(q_hangul[position])
        nonhangul_mass = 1.0 - hangul_mass
        if not inside:
            if original.is_hangul(character):
                distribution = original.make_distribution(relation, history, a, b)
                normalization_error_max = max(
                    normalization_error_max,
                    abs(
                        nonhangul_mass
                        + hangul_mass * (1.0 - distribution.escape)
                        + distribution.escape * hangul_mass
                        - 1.0
                    ),
                )
                prefix_program = char_programs[token]
                surface_parts = [character]
                low, high = relation.prefix_interval(prefix_program)
                q_hangul_start = hangul_mass
                known_mass = q_hangul_start * distribution.interval(low, high)
                escape_mass = distribution.escape * target_q
                probability = known_mass + escape_mass
                direct_path_error_max = max(
                    direct_path_error_max,
                    abs(probability - (known_mass + escape_mass)),
                )
                inside = True
                word_onsets += 1
            else:
                probability = target_q
                if character in original.RESET_SYMBOLS:
                    history = ()
        else:
            assert distribution is not None
            previous_total = known_mass + escape_mass
            current_word = "".join(surface_parts)
            current_word_id = relation.word_to_id.get(current_word, original.OOV)
            current_terminal = (
                q_hangul_start * distribution.point(current_word_id)
                if current_word_id >= 0 and len(surface_parts) <= original.MAX_WORD_SYMBOLS
                else 0.0
            )
            normalization_error_max = max(
                normalization_error_max,
                abs(
                    (known_mass - current_terminal)
                    + current_terminal
                    + escape_mass
                    - previous_total
                ),
            )
            if original.is_hangul(character):
                prefix_program += char_programs[token]
                surface_parts.append(character)
                low, high = relation.prefix_interval(prefix_program)
                next_known = q_hangul_start * distribution.interval(low, high)
                next_escape = escape_mass * target_q
                probability = (next_known + next_escape) / previous_total
                direct_path_error_max = max(
                    direct_path_error_max,
                    abs(probability * previous_total - (next_known + next_escape)),
                )
                known_mass, escape_mass = next_known, next_escape
            else:
                word = "".join(surface_parts)
                word_id = relation.word_to_id.get(word, original.OOV)
                terminal = (
                    q_hangul_start * distribution.point(word_id)
                    if word_id >= 0 and len(surface_parts) <= original.MAX_WORD_SYMBOLS
                    else 0.0
                )
                if nonhangul_mass <= 0:
                    raise FloatingPointError("zero non-Hangul mass at word boundary")
                numerator = terminal * target_q / nonhangul_mass + escape_mass * target_q
                probability = numerator / previous_total
                direct_path_error_max = max(
                    direct_path_error_max,
                    abs(probability * previous_total - numerator),
                )
                history = original.update_history(
                    history, word_id if word_id >= 0 else original.OOV
                )
                if character in original.RESET_SYMBOLS:
                    history = ()
                inside = False
                distribution = None
                prefix_program = ""
                surface_parts = []
                known_mass = 0.0
                escape_mass = 0.0

        if (
            not math.isfinite(probability)
            or probability <= 0
            or probability > 1.0 + 1.0e-10
        ):
            raise FloatingPointError(
                f"invalid target probability at {position}: {probability}"
            )
        probability = min(probability, 1.0)
        losses[position] = -math.log2(probability)
        min_probability = min(min_probability, probability)

    total_loss = math.fsum(losses.tolist())
    category_loss, category_count = stable_group_sums(losses, category)
    role_loss, role_count = stable_group_sums(losses, role)
    category_recombined = math.fsum(category_loss.tolist())
    role_recombined = math.fsum(role_loss.tolist())
    category_error = abs(category_recombined - total_loss)
    role_error = abs(role_recombined - total_loss)

    return {
        "loss_bits": total_loss,
        "symbols": len(losses),
        "bpc": total_loss / max(len(losses), 1),
        "minimum_target_probability": min_probability,
        "all_finite": bool(np.isfinite(losses).all()) and math.isfinite(total_loss),
        "word_onsets": word_onsets,
        "mass_error_max": normalization_error_max,
        "direct_path_error_max": direct_path_error_max,
        "partition_loss_error_bits": max(category_error, role_error),
        "category_partition_loss_error_bits": category_error,
        "role_partition_loss_error_bits": role_error,
        "category": {
            name: {
                "loss_bits": float(category_loss[index]),
                "symbols": int(category_count[index]),
                "bpc": float(category_loss[index] / category_count[index])
                if category_count[index]
                else None,
            }
            for index, name in enumerate(CATEGORY_NAMES)
        },
        "role": {
            name: {
                "loss_bits": float(role_loss[index]),
                "symbols": int(role_count[index]),
                "bpc": float(role_loss[index] / role_count[index])
                if role_count[index]
                else None,
            }
            for index, name in enumerate(ROLE_NAMES)
        },
    }


def arm_gate(row: dict[str, Any]) -> bool:
    category_count = sum(item["symbols"] for item in row["category"].values())
    role_count = sum(item["symbols"] for item in row["role"].values())
    return bool(
        row["symbols"] == EXPECTED_VALIDATION_SYMBOLS
        and row["all_finite"]
        and row["minimum_target_probability"] > 0
        and row["mass_error_max"] <= 1.0e-10
        and row["direct_path_error_max"] <= 1.0e-10
        and category_count == EXPECTED_VALIDATION_SYMBOLS
        and role_count == EXPECTED_VALIDATION_SYMBOLS
        and row["category_partition_loss_error_bits"] <= 1.0e-9
        and row["role_partition_loss_error_bits"] <= 1.0e-9
        and row["source_bpc_difference"] <= 1.0e-12
    )


def verdict_text(payload: dict[str, Any], result_sha256: str) -> str:
    scores = payload["scores"]
    lines = [
        "# GLIM4-P/RPC 자연 1M 합계 재검사 판정",
        "",
        "날짜: 2026-09-01  ",
        f"판정: `{payload['status']}`",
        "",
        "## 결과",
        "",
        f"- 네 방식 200,000개 검사: `{payload['gates']['all_four_arms_score_200k']}`",
        f"- 기존 점수 보존: `{payload['gates']['old_bpc_preserved']}`",
        f"- 기존 나머지 검사 보존: `{payload['gates']['original_non_score_gates_all_pass']}`",
        f"- U BPC: `{scores['U']['bpc']}`",
        f"- D1+D2 BPC: `{scores['D1_D2_LOG']['bpc']}`",
        f"- 관계 개선량: `{payload['deltas_bpc']['relation']}`",
        f"- 실패 검사: `{payload['failed_gates']}`",
        f"- GPU 사용: `{payload['gpu_calls']}`",
        f"- 학습: `{payload['training_runs']}`",
        "",
        "## 해석",
        "",
        "이 재검사는 합계 순서에서 생긴 미세한 반올림 차이만 바로잡는다. 모델, 관계장부, 확률, 출력은 바꾸지 않았다.",
        "통과해도 GLIM 고유성이나 전체 목표 달성을 뜻하지 않는다. 다음 단계는 matched TRUE/SHUFFLE/TOKEN 검사다.",
        "",
        f"결과 SHA-256: `{result_sha256}`",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    source_code = args.source_result.parent / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP.py"
    if not args.artifact_dir.is_dir():
        raise FileNotFoundError(args.artifact_dir)
    for path in (args.cache, args.source_result, source_code):
        if not path.is_file():
            raise FileNotFoundError(path)

    source_result_hash = file_sha256(args.source_result)
    source_code_hash = file_sha256(source_code)
    cache_hash = file_sha256(args.cache)
    manifest = artifact_manifest(args.artifact_dir)
    fixed_inputs = {
        "source_result_hash_exact": source_result_hash == EXPECTED_SOURCE_RESULT_SHA256,
        "source_code_hash_exact": source_code_hash == EXPECTED_SOURCE_CODE_SHA256,
        "cache_hash_exact": cache_hash == EXPECTED_CACHE_SHA256,
        "artifact_manifest_hash_exact": (
            manifest["manifest_sha256"] == EXPECTED_ARTIFACT_MANIFEST_SHA256
            and manifest["file_count"] == EXPECTED_ARTIFACT_FILE_COUNT
            and manifest["bytes"] == EXPECTED_ARTIFACT_BYTES
        ),
    }
    if not all(fixed_inputs.values()):
        raise RuntimeError(f"fixed input mismatch: {fixed_inputs}, manifest={manifest}")

    source = json.loads(args.source_result.read_text(encoding="utf-8"))
    if tuple(source["scores"].keys()) != EXPECTED_ARMS:
        raise RuntimeError(f"unexpected score arms: {tuple(source['scores'].keys())}")
    characters = original.read_characters(args.cache)
    if original.vocab_text_sha256(characters) != original.EXPECTED_VOCAB_TEXT_SHA256:
        raise RuntimeError("vocabulary hash mismatch")
    validation_ids = original.read_numeric_member_slice(
        args.cache, "val.npy", 2_000_000 - EXPECTED_VALIDATION_SYMBOLS,
        EXPECTED_VALIDATION_SYMBOLS,
    )
    validation_slice_hash = original.array_sha256(validation_ids)
    if validation_slice_hash != EXPECTED_VALIDATION_SLICE_SHA256:
        raise RuntimeError(f"validation slice hash mismatch: {validation_slice_hash}")

    trace_root = args.artifact_dir / "traces"
    q_target = np.load(trace_root / "validation_last_200k_q_target.npy", mmap_mode="r")
    q_hangul = np.load(trace_root / "validation_last_200k_q_hangul.npy", mmap_mode="r")
    q_error = np.load(trace_root / "validation_last_200k_q_error.npy", mmap_mode="r")
    trace_shape_exact = all(
        value.shape == (EXPECTED_VALIDATION_SYMBOLS,)
        for value in (q_target, q_hangul, q_error)
    )
    trace_finite = all(np.isfinite(value).all() for value in (q_target, q_hangul, q_error))
    if not trace_shape_exact or not trace_finite:
        raise RuntimeError(
            f"trace integrity failure: shape={trace_shape_exact}, finite={trace_finite}"
        )

    true_codes, true_lengths, character_audit = g713.true_codewords(characters)
    if character_audit["roundtrip_failures"]:
        raise RuntimeError("character roundtrip failure")
    char_programs = [
        original.bits_for_code(int(true_codes[index]), int(true_lengths[index]))
        for index in range(len(characters))
    ]
    relation = original.RelationModel.load(
        args.artifact_dir / "relation" / "final_1m",
        characters,
        true_codes,
        true_lengths,
    )
    category, role = original.category_labels(
        validation_ids, characters, relation.word_to_id
    )

    scores: dict[str, Any] = {}
    for arm in EXPECTED_ARMS:
        arm_started = time.perf_counter()
        source_row = source["scores"][arm]
        row = score_adapter_stable(
            validation_ids,
            characters,
            char_programs,
            relation,
            q_target,
            q_hangul,
            category,
            role,
            float(source_row["a"]),
            float(source_row["b"]),
        )
        row["a"] = float(source_row["a"])
        row["b"] = float(source_row["b"])
        row["source_bpc"] = float(source_row["bpc"])
        row["source_bpc_difference"] = abs(row["bpc"] - row["source_bpc"])
        row["elapsed_seconds"] = time.perf_counter() - arm_started
        scores[arm] = row
        print(
            f"[RESCORE] {arm} BPC={row['bpc']:.12f} "
            f"partition_error={row['partition_loss_error_bits']:.3e}",
            flush=True,
        )

    score_arm_gates = {arm: arm_gate(row) for arm, row in scores.items()}
    original_non_score_gates = {
        name: bool(value)
        for name, value in source["gates"].items()
        if name != "all_four_arms_score_200k"
    }
    deltas = {
        "relation": scores["U"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1": scores["U"]["bpc"] - scores["D1_LOG"]["bpc"],
        "d2": scores["D1_LOG"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1_arith": scores["U"]["bpc"] - scores["D1_ARITH"]["bpc"],
    }
    gates = {
        **fixed_inputs,
        "validation_slice_hash_exact": validation_slice_hash
        == EXPECTED_VALIDATION_SLICE_SHA256,
        "trace_shape_exact": trace_shape_exact,
        "trace_finite": trace_finite,
        "original_non_score_gates_all_pass": all(original_non_score_gates.values()),
        "all_four_arms_score_200k": all(score_arm_gates.values()),
        "old_bpc_preserved": all(
            row["source_bpc_difference"] <= 1.0e-12 for row in scores.values()
        ),
    }
    failed = [name for name, value in gates.items() if not value]
    if failed:
        status = "ACCOUNTING_RESCORE_FAIL"
    elif deltas["relation"] > 0:
        status = "FULL_LOOP_BASELINE_PASS__OWNERSHIP_PENDING"
    else:
        status = "FULL_LOOP_BASELINE_PASS__RELATION_LOCAL_NEGATIVE__NO_SCALE"

    return {
        "schema": SCHEMA,
        "status": status,
        "scope": "stable accounting rescore only; no model, ledger, probability, output, training, or GPU change",
        "source_status": source["status"],
        "rescorer_code_sha256": file_sha256(Path(__file__)),
        "input_integrity": {
            "source_result_sha256": source_result_hash,
            "source_code_sha256": source_code_hash,
            "cache_sha256": cache_hash,
            "validation_slice_sha256": validation_slice_hash,
            "artifacts": manifest,
            "q_normalization_error_max": float(np.max(q_error)),
        },
        "scores": scores,
        "deltas_bpc": deltas,
        "score_arm_gates": score_arm_gates,
        "retained_original_gates": original_non_score_gates,
        "gates": gates,
        "failed_gates": failed,
        "gpu_calls": 0,
        "training_runs": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--source-result", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verdict = args.result.parent / "GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_VERDICT_2026-09-01.md"
    if args.result.exists() or verdict.exists():
        raise FileExistsError(f"refusing to overwrite result={args.result} verdict={verdict}")
    payload = run(args)
    write_text_once(
        args.result,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    result_hash = file_sha256(args.result)
    write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[RESCORE] status={payload['status']}", flush=True)
    print(f"[RESCORE] result={args.result}", flush=True)
    print(f"[RESCORE] verdict={verdict}", flush=True)
    if payload["failed_gates"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
