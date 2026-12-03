#!/usr/bin/env python3
"""GLIM4-P/RPC natural 10M full-loop scale point."""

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
import GLIM4_P_RPC_NATURAL_1M_FULL_LOOP as base
import GLIM4_P_RPC_PACKED_RELATION_BUILDER as packed


SCHEMA = "GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_V1"
TRAIN_SYMBOLS = 10_000_000
VALIDATION_SYMBOLS = 200_000
TABLE_BITS = 25
BACKOFF_A = 0.47653364701522943
BACKOFF_B = 0.11786825462602575
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_TRAIN_SHA256 = "55f52571d442c9e2bd61087e12e4a982613a1decc906d9a619cac493e3b7a0c7"
EXPECTED_VALIDATION_SHA256 = "092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c"
EXPECTED_PACKED_CODE_SHA256 = "69711a64ad043c5e026a483750569abdfe24bb6dd9a2317376fb610f18eb300e"
EXPECTED_PACKED_SMOKE_SHA256 = "b0cc233004af7c2c238627f82a65ec1d1154758a54deece08f7cd13f2272c4be"
EXPECTED_1M_RESULT_SHA256 = "97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3"
EXPECTED_1M_RESCORE_SHA256 = "7de8290c064ef119eb05c6a3f258c1dfa64b0e9090434a414e4ccd142b66cd75"
EXPECTED_1M_OWNERSHIP_SHA256 = "36d3da56de552419ec13a516b56b9788f981d374d80cf8a3f8b8ce6150905d93"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text_once(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output exists: {temporary}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def artifact_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def fixed_paths(root: Path) -> dict[str, Path]:
    return {
        "packed_code": root / "GLIM4_P_RPC_PACKED_RELATION_BUILDER.py",
        "packed_smoke": root / "GLIM4_P_RPC_PACKED_RELATION_BUILDER_SMOKE_RESULT_20260901.json",
        "one_m_result": root / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json",
        "one_m_rescore": root / "GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_RESULT_20260901.json",
        "one_m_ownership": root / "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_RESULT_20260901.json",
    }


def fixed_input_audit(args: argparse.Namespace) -> dict[str, Any]:
    paths = fixed_paths(args.cache.parent)
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    hashes = {
        "cache": file_sha256(args.cache),
        **{name: file_sha256(path) for name, path in paths.items()},
    }
    expected = {
        "cache": EXPECTED_CACHE_SHA256,
        "packed_code": EXPECTED_PACKED_CODE_SHA256,
        "packed_smoke": EXPECTED_PACKED_SMOKE_SHA256,
        "one_m_result": EXPECTED_1M_RESULT_SHA256,
        "one_m_rescore": EXPECTED_1M_RESCORE_SHA256,
        "one_m_ownership": EXPECTED_1M_OWNERSHIP_SHA256,
    }
    exact = {name: hashes[name] == expected[name] for name in expected}
    return {"hashes": hashes, "expected": expected, "exact": exact, "all_exact": all(exact.values())}


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    base.set_num_threads(args.threads)
    args.artifact_dir.mkdir(parents=True, exist_ok=False)
    stage_seconds: dict[str, float] = {}

    print("[RPC-10M] verifying fixed inputs", flush=True)
    stage = time.perf_counter()
    input_audit = fixed_input_audit(args)
    if not input_audit["all_exact"]:
        raise RuntimeError(f"fixed input mismatch: {input_audit['exact']}")
    characters = base.read_characters(args.cache)
    if base.vocab_text_sha256(characters) != base.EXPECTED_VOCAB_TEXT_SHA256:
        raise RuntimeError("vocabulary hash mismatch")
    train_ids = base.read_numeric_member_slice(
        args.cache, "train.npy", 0, TRAIN_SYMBOLS
    )
    validation_ids = base.read_numeric_member_slice(
        args.cache, "val.npy", 2_000_000 - VALIDATION_SYMBOLS, VALIDATION_SYMBOLS
    )
    train_hash = base.array_sha256(train_ids)
    validation_hash = base.array_sha256(validation_ids)
    train_unk_symbols = int(np.count_nonzero(train_ids == 0))
    validation_unk_symbols = int(np.count_nonzero(validation_ids == 0))
    if train_hash != EXPECTED_TRAIN_SHA256 or validation_hash != EXPECTED_VALIDATION_SHA256:
        raise RuntimeError(
            f"slice hash mismatch train={train_hash} validation={validation_hash}"
        )
    stage_seconds["input"] = time.perf_counter() - stage

    true_codes, true_lengths, character_audit = g713.true_codewords(characters)
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    token_terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, trie[3]
    )
    char_programs = [
        base.bits_for_code(int(true_codes[index]), int(true_lengths[index]))
        for index in range(len(characters))
    ]
    legal_characters = [
        chr(0xAC00 + index) for index in range(g714.LEGAL_HANGUL)
    ] + characters[:13]
    if len(legal_characters) != len(legal_codes):
        raise RuntimeError("legal character/code count mismatch")

    relation_directory = args.artifact_dir / "relation" / "final_10m"
    print("[RPC-10M] building packed exact relation", flush=True)
    stage = time.perf_counter()
    relation_build = packed.build_relation_artifact(
        train_ids, characters, true_codes, true_lengths, relation_directory
    )
    stage_seconds["relation"] = time.perf_counter() - stage
    gc.collect()

    fallback_directory = args.artifact_dir / "fallback_final_10m"
    trace_directory = args.artifact_dir / "traces"
    print("[RPC-10M] building TRUE fallback and 200K trace", flush=True)
    stage = time.perf_counter()
    fallback_report, q_trace = base.build_and_trace_fallback(
        train_ids,
        validation_ids,
        true_codes,
        true_lengths,
        token_terminals,
        trie,
        TABLE_BITS,
        fallback_directory,
        trace_directory,
        "validation_last_200k",
    )
    stage_seconds["fallback"] = time.perf_counter() - stage
    del train_ids
    gc.collect()

    print("[RPC-10M] scoring four relation arms", flush=True)
    stage = time.perf_counter()
    relation = base.RelationModel.load(
        relation_directory, characters, true_codes, true_lengths
    )
    category, role = base.category_labels(
        validation_ids, characters, relation.word_to_id
    )
    arm_parameters = {
        "U": (0.0, 0.0),
        "D1_ARITH": (1.0, 0.0),
        "D1_LOG": (BACKOFF_A, 0.0),
        "D1_D2_LOG": (BACKOFF_A, BACKOFF_B),
    }
    scores: dict[str, Any] = {}
    for arm, (a, b) in arm_parameters.items():
        arm_started = time.perf_counter()
        row = stable.score_adapter_stable(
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
        row["a"] = a
        row["b"] = b
        row["elapsed_seconds"] = time.perf_counter() - arm_started
        scores[arm] = row
        print(f"[RPC-10M] {arm} BPC={row['bpc']:.9f}", flush=True)
    stage_seconds["scoring"] = time.perf_counter() - stage

    deltas = {
        "relation": scores["U"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1": scores["U"]["bpc"] - scores["D1_LOG"]["bpc"],
        "d2": scores["D1_LOG"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1_arith": scores["U"]["bpc"] - scores["D1_ARITH"]["bpc"],
    }

    print("[RPC-10M] checking representation, read speed, and legal generation", flush=True)
    stage = time.perf_counter()
    representation = base.representation_invariance_audit(
        validation_ids, characters, relation, BACKOFF_A, BACKOFF_B
    )
    read_benchmark = base.benchmark_relation_read(
        validation_ids, characters, relation, BACKOFF_A, BACKOFF_B
    )
    fallback = base.load_fallback(fallback_directory)
    greedy = base.generate_symbols(
        relation,
        characters,
        char_programs,
        legal_characters,
        legal_codes,
        legal_lengths,
        trie,
        fallback,
        BACKOFF_A,
        BACKOFF_B,
        True,
        base.SEED + 10,
    )
    sampled = base.generate_symbols(
        relation,
        characters,
        char_programs,
        legal_characters,
        legal_codes,
        legal_lengths,
        trie,
        fallback,
        BACKOFF_A,
        BACKOFF_B,
        False,
        base.SEED + 11,
    )
    stage_seconds["representation_read_generation"] = time.perf_counter() - stage

    score_gates = {
        arm: bool(
            row["symbols"] == VALIDATION_SYMBOLS
            and row["all_finite"]
            and row["minimum_target_probability"] > 0
            and row["mass_error_max"] <= 1.0e-10
            and row["direct_path_error_max"] <= 1.0e-10
            and row["category_partition_loss_error_bits"] <= 1.0e-9
            and row["role_partition_loss_error_bits"] <= 1.0e-9
            and sum(value["symbols"] for value in row["category"].values())
            == VALIDATION_SYMBOLS
            and sum(value["symbols"] for value in row["role"].values())
            == VALIDATION_SYMBOLS
        )
        for arm, row in scores.items()
    }
    gates = {
        "fixed_inputs": input_audit["all_exact"],
        "slice_hashes": train_hash == EXPECTED_TRAIN_SHA256
        and validation_hash == EXPECTED_VALIDATION_SHA256,
        "character_roundtrip": character_audit["roundtrip_failures"] == 0,
        "legal_prefix_free": bool(legal_audit["prefix_free"]),
        "word_program_roundtrip": relation_build["word_program_audit"][
            "word_program_roundtrip_failures"
        ]
        == 0,
        "relation_compose_2_3_5": relation_build["compose"]["all_exact"],
        "q_mass": fallback_report["q_normalization_error_max"] <= 1.0e-10,
        "q_target_positive_finite": fallback_report["q_target_min"] > 0
        and fallback_report["q_target_all_finite"],
        "all_four_arms_score_200k": all(score_gates.values()),
        "representation_probability": representation[
            "maximum_leaf_probability_error"
        ]
        <= 1.0e-12,
        "representation_nll": representation["maximum_nll_error"] <= 1.0e-12,
        "greedy_generation_legal": greedy["legal_rate"] == 1.0
        and greedy["mass_error_max"] <= 1.0e-10,
        "sampled_generation_legal": sampled["legal_rate"] == 1.0
        and sampled["mass_error_max"] <= 1.0e-10,
    }
    failed = [name for name, value in gates.items() if not value]
    if failed:
        status = "FATAL_IMPLEMENTATION"
    elif deltas["relation"] > 0:
        status = "FULL_LOOP_10M_PASS__MATCHED_OWNERSHIP_PENDING"
    else:
        status = "FULL_LOOP_10M_RELATION_LOCAL_NEGATIVE__NO_MATCHED_RUN"

    deployed_files = {
        str(path.relative_to(args.artifact_dir)): path.stat().st_size
        for path in args.artifact_dir.rglob("*")
        if path.is_file()
    }
    return {
        "schema": SCHEMA,
        "status": status,
        "scope": "natural 10M scale point with 1M-locked relation weights; matched ownership pending",
        "code_sha256": file_sha256(Path(__file__)),
        "configuration": {
            "train_symbols": TRAIN_SYMBOLS,
            "validation_symbols": VALIDATION_SYMBOLS,
            "table_bits": TABLE_BITS,
            "threads": args.threads,
            "backoff_a": BACKOFF_A,
            "backoff_b": BACKOFF_B,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "input_audit": input_audit,
        "provenance": {
            "train_sha256": train_hash,
            "validation_sha256": validation_hash,
            "vocabulary_text_sha256": base.vocab_text_sha256(characters),
            "train_unk_symbols": train_unk_symbols,
            "validation_unk_symbols": validation_unk_symbols,
        },
        "character_audit": character_audit,
        "legal_audit": legal_audit,
        "relation_build": relation_build,
        "fallback": fallback_report,
        "scores": scores,
        "deltas_bpc": deltas,
        "representation_invariance": representation,
        "read_benchmark": read_benchmark,
        "generation": {"greedy": greedy, "sampled": sampled},
        "score_arm_gates": score_gates,
        "gates": gates,
        "failed_gates": failed,
        "engineering": {
            "stage_seconds": stage_seconds,
            "deployed_files": deployed_files,
            "artifact_bytes_before_worker_result": sum(deployed_files.values()),
            "trainable_scalar_parameters": 2,
            "external_ledger_separate_from_parameters": True,
            "energy": None,
        },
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
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
        exit_code = 1
        if not args.artifact_dir.exists():
            args.artifact_dir.mkdir(parents=True, exist_ok=False)
    write_text_once(
        args.artifact_dir / "worker_result.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return exit_code


def worker_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        "--cache",
        str(args.cache),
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


def verdict_text(payload: dict[str, Any], result_hash: str) -> str:
    scores = payload.get("scores", {})
    deltas = payload.get("deltas_bpc", {})
    engineering = payload.get("engineering", {})
    supervisor = payload.get("supervisor", {})
    lines = [
        "# GLIM4-P/RPC 자연 10M full-loop 판정",
        "",
        "날짜: 2026-09-01  ",
        f"판정: `{payload.get('status')}`",
        "",
        "## 결과",
        "",
        f"- U BPC: `{scores.get('U', {}).get('bpc')}`",
        f"- D1+D2 BPC: `{scores.get('D1_D2_LOG', {}).get('bpc')}`",
        f"- relation 개선: `{deltas.get('relation')}`",
        f"- OOV BPC: `{scores.get('D1_D2_LOG', {}).get('category', {}).get('oov_word_characters', {}).get('bpc')}`",
        f"- 실패 검사: `{payload.get('failed_gates')}`",
        f"- 최대 메모리: `{supervisor.get('peak_working_set_bytes')}` B",
        f"- 산출물: `{supervisor.get('artifact_bytes')}` B",
        f"- 총 시간: `{supervisor.get('elapsed_seconds')}` s",
        f"- GPU: `{payload.get('gpu_calls')}`",
        "",
        "## 다음",
        "",
        "relation 개선이 양수이고 correctness가 통과한 경우에만 10M matched GLIM 고유성 검사를 연다.",
        "한 규모 양성은 50M·100M 기울기나 Transformer 승리를 뜻하지 않는다.",
        "",
        f"결과 SHA-256: `{result_hash}`",
        "",
    ]
    return "\n".join(lines)


def supervise(args: argparse.Namespace) -> int:
    verdict = args.result.parent / "GLIM4_P_RPC_NATURAL_10M_FULL_LOOP_VERDICT_2026-09-01.md"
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
        size = artifact_bytes(args.artifact_dir)
        if rss > args.max_peak_working_set_bytes:
            stop_reason = "peak_working_set_limit"
        elif elapsed > args.max_wall_seconds:
            stop_reason = "wall_time_limit"
        elif size > args.max_artifact_bytes:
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
    worker_result = args.artifact_dir / "worker_result.json"
    if worker_result.is_file():
        payload = json.loads(worker_result.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION",
            "error": "worker result missing",
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
    size = artifact_bytes(args.artifact_dir)
    resource_gates = {
        "peak_working_set": peak <= args.max_peak_working_set_bytes,
        "wall_time": elapsed <= args.max_wall_seconds,
        "artifact_bytes": size <= args.max_artifact_bytes,
    }
    payload["supervisor"] = {
        "worker_exit_code": worker_exit,
        "stop_reason": stop_reason,
        "peak_working_set_bytes": peak,
        "elapsed_seconds": elapsed,
        "artifact_bytes": size,
        "resource_gates": resource_gates,
    }
    if stop_reason or not all(resource_gates.values()):
        payload["status"] = "LOCAL_FAIL_RESOURCE"
    write_text_once(
        args.result, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    result_hash = file_sha256(args.result)
    write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[RPC-10M] status={payload['status']}", flush=True)
    print(f"[RPC-10M] result={args.result}", flush=True)
    print(f"[RPC-10M] verdict={verdict}", flush=True)
    return 0 if payload["status"] not in ("FATAL_IMPLEMENTATION", "LOCAL_FAIL_RESOURCE") else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-peak-working-set-bytes", type=int, default=1_610_612_736)
    parser.add_argument("--max-wall-seconds", type=float, default=10_800.0)
    parser.add_argument("--max-artifact-bytes", type=int, default=1_073_741_824)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        raise SystemExit(worker_entry(args))
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
