#!/usr/bin/env python3
"""Matched 1M native-fallback ownership test for GLIM4-P/RPC."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import psutil

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE as stable
import GLIM4_P_RPC_NATURAL_1M_FULL_LOOP as original


SCHEMA = "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_V1"
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_SOURCE_RESULT_SHA256 = "97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3"
EXPECTED_RESCORE_RESULT_SHA256 = "7de8290c064ef119eb05c6a3f258c1dfa64b0e9090434a414e4ccd142b66cd75"
EXPECTED_RESCORE_CODE_SHA256 = "eb4f9b8c6c59dd8b0f0c900f754f53825410edca68dbbd009c8cde56217f28d4"
EXPECTED_RFL_RESULT_SHA256 = "050eb12bb0a10ea66beb4652fcfc3f87382fe1be8ce309a6c149febe363b092b"
EXPECTED_SOURCE_ARTIFACT_MANIFEST = "4682704d8bf21e9cb2ab9061d73b6dd26ac6f6d4a47fe8e2ec49c47e6f123567"
EXPECTED_VALIDATION_SHA256 = "092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c"
CONTROL_ARMS = ("SHUFFLED_GLIM", "TOKEN_FREQ", "JAMO_ORDER")
SHUFFLE_SEED = 4_013_371
OWNERSHIP_GATE_BPC = 0.01
FULL_TRAIN_SYMBOLS = 1_000_000
FULL_VALIDATION_SYMBOLS = 200_000
SMOKE_TRAIN_SYMBOLS = 20_000
SMOKE_VALIDATION_SYMBOLS = 2_000
FULL_TABLE_BITS = 24
SMOKE_TABLE_BITS = 18


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def lexical_key(value: str) -> tuple[int, ...]:
    return tuple(ord(character) for character in value)


def jamo_key(value: str) -> tuple[int, ...]:
    if len(value) == 1 and 0xAC00 <= ord(value) <= 0xD7A3:
        offset = ord(value) - 0xAC00
        return (0, offset // 588, (offset // 28) % 21, offset % 28)
    return (1,) + lexical_key(value)


def legal_characters(characters: list[str]) -> list[str]:
    return [chr(0xAC00 + index) for index in range(g714.LEGAL_HANGUL)] + characters[:13]


def build_control_codes(
    arm: str,
    canonical_codes: np.ndarray,
    canonical_lengths: np.ndarray,
    legal_chars: list[str],
    surface_counts: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    if arm not in CONTROL_ARMS:
        raise ValueError(arm)
    result = canonical_codes.copy()
    rng = np.random.default_rng(SHUFFLE_SEED)
    for length in sorted(set(int(value) for value in canonical_lengths[: g714.LEGAL_HANGUL])):
        indices = [
            index
            for index in range(g714.LEGAL_HANGUL)
            if int(canonical_lengths[index]) == length
        ]
        code_slots = sorted(indices, key=lambda index: int(canonical_codes[index]))
        if arm == "SHUFFLED_GLIM":
            target_characters = np.asarray(indices, dtype=np.int32)[
                rng.permutation(len(indices))
            ].tolist()
        elif arm == "TOKEN_FREQ":
            target_characters = sorted(
                indices,
                key=lambda index: (
                    -surface_counts.get(legal_chars[index], 0),
                    lexical_key(legal_chars[index]),
                ),
            )
        else:
            target_characters = sorted(
                indices, key=lambda index: jamo_key(legal_chars[index])
            )
        for character_index, code_index in zip(target_characters, code_slots):
            result[character_index] = canonical_codes[code_index]

    special_codes_fixed = bool(
        np.array_equal(
            result[g714.LEGAL_HANGUL :], canonical_codes[g714.LEGAL_HANGUL :]
        )
    )
    same_codebook = {
        (int(code), int(length))
        for code, length in zip(result.tolist(), canonical_lengths.tolist())
    } == {
        (int(code), int(length))
        for code, length in zip(
            canonical_codes.tolist(), canonical_lengths.tolist()
        )
    }
    moved = result != canonical_codes
    observed = np.asarray(
        [surface_counts.get(legal_chars[index], 0) > 0 for index in range(g714.LEGAL_HANGUL)],
        dtype=bool,
    )
    moved_observed = int(np.count_nonzero(moved[: g714.LEGAL_HANGUL] & observed))
    observed_count = int(np.count_nonzero(observed))
    audit = {
        "same_codeword_set": same_codebook,
        "same_character_lengths": True,
        "special_codes_fixed": special_codes_fixed,
        "moved_all_hangul": int(np.count_nonzero(moved[: g714.LEGAL_HANGUL])),
        "moved_observed_hangul": moved_observed,
        "observed_hangul": observed_count,
        "moved_observed_fraction": moved_observed / max(observed_count, 1),
        "codes_sha256": array_sha256(result),
    }
    return result, audit


def vocab_codes_from_legal(
    characters: list[str],
    legal_chars: list[str],
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lookup = {character: index for index, character in enumerate(legal_chars)}
    codes = np.empty(len(characters), dtype=np.uint64)
    lengths = np.empty(len(characters), dtype=np.uint8)
    for index, character in enumerate(characters):
        if character not in lookup:
            raise RuntimeError(f"vocabulary character outside legal set: {character!r}")
        legal_index = lookup[character]
        codes[index] = legal_codes[legal_index]
        lengths[index] = legal_lengths[legal_index]
    return codes, lengths


def score_gate(row: dict[str, Any], expected_symbols: int) -> bool:
    return bool(
        row["symbols"] == expected_symbols
        and row["all_finite"]
        and row["minimum_target_probability"] > 0
        and row["mass_error_max"] <= 1.0e-10
        and row["direct_path_error_max"] <= 1.0e-10
        and row["category_partition_loss_error_bits"] <= 1.0e-9
        and row["role_partition_loss_error_bits"] <= 1.0e-9
        and sum(value["symbols"] for value in row["category"].values())
        == expected_symbols
        and sum(value["symbols"] for value in row["role"].values())
        == expected_symbols
    )


def fixed_input_audit(args: argparse.Namespace) -> dict[str, Any]:
    rescore_code = args.rescore_result.parent / "GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE.py"
    manifest = stable.artifact_manifest(args.source_artifacts)
    audit = {
        "cache_sha256": file_sha256(args.cache),
        "source_result_sha256": file_sha256(args.source_result),
        "rescore_result_sha256": file_sha256(args.rescore_result),
        "rescore_code_sha256": file_sha256(rescore_code),
        "rfl_result_sha256": file_sha256(args.rfl_result),
        "source_artifact_manifest": manifest,
    }
    audit["all_exact"] = bool(
        audit["cache_sha256"] == EXPECTED_CACHE_SHA256
        and audit["source_result_sha256"] == EXPECTED_SOURCE_RESULT_SHA256
        and audit["rescore_result_sha256"] == EXPECTED_RESCORE_RESULT_SHA256
        and audit["rescore_code_sha256"] == EXPECTED_RESCORE_CODE_SHA256
        and audit["rfl_result_sha256"] == EXPECTED_RFL_RESULT_SHA256
        and manifest["manifest_sha256"] == EXPECTED_SOURCE_ARTIFACT_MANIFEST
        and manifest["file_count"] == 32
        and manifest["bytes"] == 311_194_637
    )
    return audit


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    original.set_num_threads(args.threads)
    args.artifact_dir.mkdir(parents=True, exist_ok=False)
    trace_directory = args.artifact_dir / "traces"

    input_audit = fixed_input_audit(args)
    if not input_audit["all_exact"]:
        raise RuntimeError(f"fixed input mismatch: {input_audit}")

    source = json.loads(args.source_result.read_text(encoding="utf-8"))
    rescore_result = json.loads(args.rescore_result.read_text(encoding="utf-8"))
    rfl_result = json.loads(args.rfl_result.read_text(encoding="utf-8"))
    characters = original.read_characters(args.cache)
    if original.vocab_text_sha256(characters) != original.EXPECTED_VOCAB_TEXT_SHA256:
        raise RuntimeError("vocabulary hash mismatch")

    train_symbols = SMOKE_TRAIN_SYMBOLS if args.smoke else FULL_TRAIN_SYMBOLS
    validation_symbols = SMOKE_VALIDATION_SYMBOLS if args.smoke else FULL_VALIDATION_SYMBOLS
    table_bits = SMOKE_TABLE_BITS if args.smoke else FULL_TABLE_BITS
    train_ids = original.read_numeric_member_slice(
        args.cache, "train.npy", 0, train_symbols
    )
    validation_ids = original.read_numeric_member_slice(
        args.cache, "val.npy", 2_000_000 - validation_symbols, validation_symbols
    )
    validation_hash = original.array_sha256(validation_ids)
    if not args.smoke and validation_hash != EXPECTED_VALIDATION_SHA256:
        raise RuntimeError(f"validation slice hash mismatch: {validation_hash}")

    counts = np.bincount(train_ids, minlength=len(characters))
    surface_counts = {
        character: int(counts[index]) for index, character in enumerate(characters)
    }
    canonical_codes, canonical_lengths, legal_audit = g714.legal_codewords()
    legal_chars = legal_characters(characters)
    if len(legal_chars) != len(canonical_codes):
        raise RuntimeError("legal character/code count mismatch")
    canonical_trie = g714.build_trie(canonical_codes, canonical_lengths)
    canonical_nodes = len(canonical_trie[0])
    canonical_vocab_codes, canonical_vocab_lengths, character_audit = g713.true_codewords(
        characters
    )
    if character_audit["roundtrip_failures"]:
        raise RuntimeError("canonical character roundtrip failure")
    canonical_train_bits = int(
        canonical_vocab_lengths[train_ids].astype(np.int64).sum()
    )

    true_codes, true_lengths, _ = g713.true_codewords(characters)
    char_programs = [
        original.bits_for_code(int(true_codes[index]), int(true_lengths[index]))
        for index in range(len(characters))
    ]
    relation = original.RelationModel.load(
        args.source_artifacts / "relation" / "final_1m",
        characters,
        true_codes,
        true_lengths,
    )
    category, role = original.category_labels(
        validation_ids, characters, relation.word_to_id
    )
    a = float(source["calibration"]["d1_d2_log_a"])
    b = float(source["calibration"]["d1_d2_log_b"])

    controls: dict[str, Any] = {}
    control_gates: dict[str, bool] = {}
    for arm in CONTROL_ARMS:
        arm_started = time.perf_counter()
        legal_codes, mapping_audit = build_control_codes(
            arm,
            canonical_codes,
            canonical_lengths,
            legal_chars,
            surface_counts,
        )
        vocab_codes, vocab_lengths = vocab_codes_from_legal(
            characters, legal_chars, legal_codes, canonical_lengths
        )
        train_bits = int(vocab_lengths[train_ids].astype(np.int64).sum())
        trie = g714.build_trie(legal_codes, canonical_lengths)
        token_terminals = g714.token_terminal_nodes(
            vocab_codes,
            vocab_lengths,
            legal_codes,
            canonical_lengths,
            trie[3],
        )
        matching = {
            **mapping_audit,
            "train_bits": train_bits,
            "canonical_train_bits": canonical_train_bits,
            "train_bits_exact": train_bits == canonical_train_bits,
            "trie_nodes": len(trie[0]),
            "canonical_trie_nodes": canonical_nodes,
            "trie_nodes_exact": len(trie[0]) == canonical_nodes,
        }
        matching["passed"] = bool(
            matching["same_codeword_set"]
            and matching["same_character_lengths"]
            and matching["special_codes_fixed"]
            and matching["moved_observed_fraction"] >= 0.90
            and matching["train_bits_exact"]
            and matching["trie_nodes_exact"]
        )
        if not matching["passed"]:
            raise RuntimeError(f"matched mapping failure {arm}: {matching}")

        fallback_report, q_trace = original.build_and_trace_fallback(
            train_ids,
            validation_ids,
            vocab_codes,
            vocab_lengths,
            token_terminals,
            trie,
            table_bits,
            None,
            trace_directory,
            arm.lower(),
        )
        score = stable.score_adapter_stable(
            validation_ids,
            characters,
            char_programs,
            relation,
            q_trace[0],
            q_trace[1],
            category,
            role,
            a,
            b,
        )
        q_gate = bool(
            fallback_report["score_symbols"] == validation_symbols
            and fallback_report["q_normalization_error_max"] <= 1.0e-10
            and fallback_report["q_target_min"] > 0
            and fallback_report["q_target_all_finite"]
        )
        score_ok = score_gate(score, validation_symbols)
        control_gates[arm] = matching["passed"] and q_gate and score_ok
        controls[arm] = {
            "matching": matching,
            "fallback": fallback_report,
            "score": score,
            "q_gate": q_gate,
            "score_gate": score_ok,
            "elapsed_seconds": time.perf_counter() - arm_started,
        }
        print(
            f"[OWNERSHIP-1M] {arm} "
            f"BPC={score['bpc']:.9f} "
            f"OOV={score['category']['oov_word_characters']['bpc']:.9f}",
            flush=True,
        )
        del q_trace, trie, token_terminals, vocab_codes, vocab_lengths, legal_codes
        gc.collect()

    implementation_pass = bool(
        input_audit["all_exact"]
        and legal_audit["prefix_free"]
        and all(control_gates.values())
    )
    ownership: dict[str, Any]
    if args.smoke:
        ownership = {"evaluated": False, "reason": "smoke_only"}
        status = "SMOKE_PASS" if implementation_pass else "FATAL_IMPLEMENTATION"
    else:
        true_score = rescore_result["scores"]["D1_D2_LOG"]
        true_oov = float(true_score["category"]["oov_word_characters"]["bpc"])
        control_oov = {
            arm: float(row["score"]["category"]["oov_word_characters"]["bpc"])
            for arm, row in controls.items()
        }
        best_control_arm = min(control_oov, key=control_oov.get)
        best_control_oov = control_oov[best_control_arm]
        gain = best_control_oov - true_oov
        ownership = {
            "evaluated": True,
            "true_oov_bpc": true_oov,
            "control_oov_bpc": control_oov,
            "best_control_arm": best_control_arm,
            "best_control_oov_bpc": best_control_oov,
            "true_gain_bpc_vs_best_control": gain,
            "gate_bpc": OWNERSHIP_GATE_BPC,
            "passed": gain >= OWNERSHIP_GATE_BPC,
        }
        if not implementation_pass:
            status = "FATAL_IMPLEMENTATION"
        elif ownership["passed"]:
            status = "LOCAL_PASS_NATIVE_Q_OWNERSHIP_1M"
        else:
            status = "LOCAL_FAIL_NATIVE_Q_OWNERSHIP_1M"

    cost = {
        "source": str(args.rfl_result),
        "true_over_shuffle": float(rfl_result["byte_ratios"]["true_over_shuffle"]),
        "true_over_token": float(rfl_result["byte_ratios"]["true_over_token"]),
        "true_smaller_than_shuffle": bool(
            rfl_result["byte_ratios"]["true_over_shuffle"] < 1.0
        ),
        "true_smaller_than_token": bool(
            rfl_result["byte_ratios"]["true_over_token"] < 1.0
        ),
        "note": "existing sealed RFL 1M exact codec result; not rerun",
    }
    return {
        "schema": SCHEMA,
        "status": status,
        "scope": "1M matched native fallback ownership only; relation ledger and known-word distribution fixed",
        "smoke": bool(args.smoke),
        "code_sha256": file_sha256(Path(__file__)),
        "configuration": {
            "train_symbols": train_symbols,
            "validation_symbols": validation_symbols,
            "table_bits": table_bits,
            "threads": args.threads,
            "shuffle_seed": SHUFFLE_SEED,
            "ownership_gate_bpc": OWNERSHIP_GATE_BPC,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "input_audit": input_audit,
        "validation_slice_sha256": validation_hash,
        "canonical": {
            "legal_codewords": len(canonical_codes),
            "trie_nodes": canonical_nodes,
            "train_bits": canonical_train_bits,
            "legal_prefix_free": bool(legal_audit["prefix_free"]),
        },
        "controls": controls,
        "control_gates": control_gates,
        "implementation_pass": implementation_pass,
        "ownership": ownership,
        "prior_evidence": {
            "relation_delta_bpc_generic": float(
                rescore_result["deltas_bpc"]["relation"]
            ),
            "known_word_representation_max_nll_error": float(
                source["representation_invariance"]["maximum_nll_error"]
            ),
            "known_word_representation_max_probability_error": float(
                source["representation_invariance"][
                    "maximum_leaf_probability_error"
                ]
            ),
        },
        "cost": cost,
        "gpu_calls": 0,
        "neural_training_runs": 0,
        "elapsed_seconds_worker": time.perf_counter() - started,
    }


def worker_entry(args: argparse.Namespace) -> int:
    try:
        payload = run_worker(args)
        exit_code = 0
    except BaseException as error:
        payload = {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION",
            "smoke": bool(args.smoke),
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
        exit_code = 1
        if not args.artifact_dir.exists():
            args.artifact_dir.mkdir(parents=True, exist_ok=False)
    stable.write_text_once(
        args.artifact_dir / "worker_result.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return exit_code


def artifact_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def worker_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        "--cache",
        str(args.cache),
        "--source-result",
        str(args.source_result),
        "--rescore-result",
        str(args.rescore_result),
        "--rfl-result",
        str(args.rfl_result),
        "--source-artifacts",
        str(args.source_artifacts),
        "--artifact-dir",
        str(args.artifact_dir),
        "--result",
        str(args.result),
        "--threads",
        str(args.threads),
        "--max-peak-working-set-bytes",
        str(args.max_peak_working_set_bytes),
        "--max-wall-seconds",
        str(args.max_wall_seconds),
        "--max-artifact-bytes",
        str(args.max_artifact_bytes),
    ]
    if args.smoke:
        command.append("--smoke")
    return command


def verdict_text(payload: dict[str, Any], result_hash: str) -> str:
    ownership = payload.get("ownership", {})
    cost = payload.get("cost", {})
    lines = [
        "# GLIM4-P/RPC 1M 글림 고유성 비교 판정",
        "",
        "날짜: 2026-09-01  ",
        f"판정: `{payload.get('status')}`",
        "",
        "## 결과",
        "",
        f"- 구현 검사: `{payload.get('implementation_pass')}`",
        f"- GLIM OOV 고유성: `{ownership.get('passed')}`",
        f"- TRUE OOV BPC: `{ownership.get('true_oov_bpc')}`",
        f"- 가장 강한 대조: `{ownership.get('best_control_arm')}`",
        f"- 가장 강한 대조 OOV BPC: `{ownership.get('best_control_oov_bpc')}`",
        f"- TRUE 이득: `{ownership.get('true_gain_bpc_vs_best_control')}`",
        f"- TRUE 저장량이 SHUFFLE보다 작음: `{cost.get('true_smaller_than_shuffle')}`",
        f"- TRUE 저장량이 TOKEN보다 작음: `{cost.get('true_smaller_than_token')}`",
        f"- 최대 메모리: `{payload.get('supervisor', {}).get('peak_working_set_bytes')}` B",
        f"- GPU 사용: `{payload.get('gpu_calls')}`",
        "",
        "## 경계",
        "",
        "관계장부의 품질 이득은 generic이다. 이번 검사는 처음 보는 단어의 글자 예측에서 canonical GLIM 구조만 따로 심판한다.",
        "한 규모 결과이므로 통과해도 다점 기울기나 Transformer 우위를 뜻하지 않는다.",
        "",
        f"결과 SHA-256: `{result_hash}`",
        "",
    ]
    return "\n".join(lines)


def supervise(args: argparse.Namespace) -> int:
    verdict = args.result.parent / (
        "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_SMOKE_VERDICT_2026-09-01.md"
        if args.smoke
        else "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_VERDICT_2026-09-01.md"
    )
    if args.result.exists() or args.artifact_dir.exists() or verdict.exists():
        raise FileExistsError(
            f"refusing overwrite result={args.result} artifacts={args.artifact_dir} verdict={verdict}"
        )

    started = time.perf_counter()
    process = subprocess.Popen(worker_command(args))
    ps_process = psutil.Process(process.pid)
    peak = 0
    stop_reason: str | None = None
    while process.poll() is None:
        rss = 0
        try:
            rss += ps_process.memory_info().rss
            for child in ps_process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        peak = max(peak, rss)
        elapsed = time.perf_counter() - started
        current_artifacts = artifact_bytes(args.artifact_dir)
        if rss > args.max_peak_working_set_bytes:
            stop_reason = "peak_working_set_limit"
        elif elapsed > args.max_wall_seconds:
            stop_reason = "wall_time_limit"
        elif current_artifacts > args.max_artifact_bytes:
            stop_reason = "artifact_limit"
        if stop_reason:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            break
        time.sleep(1.0)

    worker_exit = process.wait()
    elapsed = time.perf_counter() - started
    worker_result_path = args.artifact_dir / "worker_result.json"
    if worker_result_path.is_file():
        payload = json.loads(worker_result_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION",
            "error": "worker result missing",
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
    resource_gates = {
        "peak_working_set": peak <= args.max_peak_working_set_bytes,
        "wall_time": elapsed <= args.max_wall_seconds,
        "artifact_bytes": artifact_bytes(args.artifact_dir) <= args.max_artifact_bytes,
    }
    payload["supervisor"] = {
        "worker_exit_code": worker_exit,
        "stop_reason": stop_reason,
        "peak_working_set_bytes": peak,
        "elapsed_seconds": elapsed,
        "artifact_bytes": artifact_bytes(args.artifact_dir),
        "resource_gates": resource_gates,
    }
    if stop_reason or not all(resource_gates.values()):
        payload["status"] = "LOCAL_FAIL_RESOURCE"
    stable.write_text_once(
        args.result, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    result_hash = file_sha256(args.result)
    stable.write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[OWNERSHIP-1M] status={payload['status']}", flush=True)
    print(f"[OWNERSHIP-1M] result={args.result}", flush=True)
    print(f"[OWNERSHIP-1M] verdict={verdict}", flush=True)
    return 0 if payload["status"] not in ("FATAL_IMPLEMENTATION", "LOCAL_FAIL_RESOURCE") else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source-result", type=Path, required=True)
    parser.add_argument("--rescore-result", type=Path, required=True)
    parser.add_argument("--rfl-result", type=Path, required=True)
    parser.add_argument("--source-artifacts", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-peak-working-set-bytes", type=int, default=1_342_177_280)
    parser.add_argument("--max-wall-seconds", type=float, default=2_700.0)
    parser.add_argument("--max-artifact-bytes", type=int, default=67_108_864)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        raise SystemExit(worker_entry(args))
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
