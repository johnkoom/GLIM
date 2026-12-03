#!/usr/bin/env python3
"""Matched 10M native-fallback ownership test for GLIM4-P/RPC."""

from __future__ import annotations

import argparse
import gc
import json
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
import GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M as common
import GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE as stable
import GLIM4_P_RPC_NATURAL_1M_FULL_LOOP as base


SCHEMA = "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_10M_V1"
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_SOURCE_RESULT_SHA256 = "1a54f19691915f67c92a5c29a8f4310e537066d3d568d3b4001f7269bfb64af6"
EXPECTED_SOURCE_CODE_SHA256 = "967c8134e79079e9fd8f350fdda77c3d65dcb6111aa61c71e1d34887868ab331"
EXPECTED_SOURCE_ARTIFACT_MANIFEST = "2497dca8c51bb1611c7ae4052544b76b7372a75399e5e105a66891ddb6a71caa"
EXPECTED_TRAIN_SHA256 = "55f52571d442c9e2bd61087e12e4a982613a1decc906d9a619cac493e3b7a0c7"
EXPECTED_VALIDATION_SHA256 = "092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c"
CONTROL_ARMS = common.CONTROL_ARMS
SHUFFLE_SEED = common.SHUFFLE_SEED
OWNERSHIP_GATE_BPC = common.OWNERSHIP_GATE_BPC
FULL_TRAIN_SYMBOLS = 10_000_000
FULL_VALIDATION_SYMBOLS = 200_000
SMOKE_TRAIN_SYMBOLS = 20_000
SMOKE_VALIDATION_SYMBOLS = 2_000
FULL_TABLE_BITS = 25
SMOKE_TABLE_BITS = 18


def fixed_input_audit(args: argparse.Namespace) -> dict[str, Any]:
    source_code = args.source_result.parent / "GLIM4_P_RPC_NATURAL_10M_FULL_LOOP.py"
    manifest = stable.artifact_manifest(args.source_artifacts)
    audit = {
        "cache_sha256": common.file_sha256(args.cache),
        "source_result_sha256": common.file_sha256(args.source_result),
        "source_code_sha256": common.file_sha256(source_code),
        "source_artifact_manifest": manifest,
    }
    audit["all_exact"] = bool(
        audit["cache_sha256"] == EXPECTED_CACHE_SHA256
        and audit["source_result_sha256"] == EXPECTED_SOURCE_RESULT_SHA256
        and audit["source_code_sha256"] == EXPECTED_SOURCE_CODE_SHA256
        and manifest["manifest_sha256"] == EXPECTED_SOURCE_ARTIFACT_MANIFEST
        and manifest["file_count"] == 20
        and manifest["bytes"] == 624_067_428
    )
    return audit


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    base.set_num_threads(args.threads)
    args.artifact_dir.mkdir(parents=True, exist_ok=False)
    trace_directory = args.artifact_dir / "traces"

    input_audit = fixed_input_audit(args)
    if not input_audit["all_exact"]:
        raise RuntimeError(f"fixed input mismatch: {input_audit}")
    source = json.loads(args.source_result.read_text(encoding="utf-8"))
    if source.get("status") != "FULL_LOOP_10M_PASS__MATCHED_OWNERSHIP_PENDING":
        raise RuntimeError(f"source status mismatch: {source.get('status')}")

    characters = base.read_characters(args.cache)
    if base.vocab_text_sha256(characters) != base.EXPECTED_VOCAB_TEXT_SHA256:
        raise RuntimeError("vocabulary hash mismatch")
    train_symbols = SMOKE_TRAIN_SYMBOLS if args.smoke else FULL_TRAIN_SYMBOLS
    validation_symbols = SMOKE_VALIDATION_SYMBOLS if args.smoke else FULL_VALIDATION_SYMBOLS
    table_bits = SMOKE_TABLE_BITS if args.smoke else FULL_TABLE_BITS
    train_ids = base.read_numeric_member_slice(args.cache, "train.npy", 0, train_symbols)
    validation_ids = base.read_numeric_member_slice(
        args.cache, "val.npy", 2_000_000 - validation_symbols, validation_symbols
    )
    train_hash = base.array_sha256(train_ids)
    validation_hash = base.array_sha256(validation_ids)
    if not args.smoke and (
        train_hash != EXPECTED_TRAIN_SHA256
        or validation_hash != EXPECTED_VALIDATION_SHA256
    ):
        raise RuntimeError(f"slice hash mismatch train={train_hash} val={validation_hash}")

    counts = np.bincount(train_ids, minlength=len(characters))
    surface_counts = {
        character: int(counts[index]) for index, character in enumerate(characters)
    }
    canonical_codes, canonical_lengths, legal_audit = g714.legal_codewords()
    legal_chars = common.legal_characters(characters)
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
        base.bits_for_code(int(true_codes[index]), int(true_lengths[index]))
        for index in range(len(characters))
    ]
    relation = base.RelationModel.load(
        args.source_artifacts / "relation" / "final_10m",
        characters,
        true_codes,
        true_lengths,
    )
    category, role = base.category_labels(
        validation_ids, characters, relation.word_to_id
    )
    a = float(source["configuration"]["backoff_a"])
    b = float(source["configuration"]["backoff_b"])

    controls: dict[str, Any] = {}
    control_gates: dict[str, bool] = {}
    for arm in CONTROL_ARMS:
        arm_started = time.perf_counter()
        legal_codes, mapping_audit = common.build_control_codes(
            arm,
            canonical_codes,
            canonical_lengths,
            legal_chars,
            surface_counts,
        )
        vocab_codes, vocab_lengths = common.vocab_codes_from_legal(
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
            "table_bits": table_bits,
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

        fallback_report, q_trace = base.build_and_trace_fallback(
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
        score_ok = common.score_gate(score, validation_symbols)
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
            f"[OWNERSHIP-10M] {arm} BPC={score['bpc']:.9f} "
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
    if args.smoke:
        ownership = {"evaluated": False, "reason": "smoke_only"}
        status = "SMOKE_PASS" if implementation_pass else "FATAL_IMPLEMENTATION"
    else:
        true_score = source["scores"]["D1_D2_LOG"]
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
            status = "LOCAL_PASS_NATIVE_Q_OWNERSHIP_10M"
        else:
            status = "LOCAL_FAIL_NATIVE_Q_OWNERSHIP_10M"

    return {
        "schema": SCHEMA,
        "status": status,
        "scope": "10M matched native fallback ownership; relation and read weights fixed",
        "smoke": bool(args.smoke),
        "code_sha256": common.file_sha256(Path(__file__)),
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
        "train_slice_sha256": train_hash,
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
            "relation_delta_bpc_generic": float(source["deltas_bpc"]["relation"]),
            "known_word_representation_max_nll_error": float(
                source["representation_invariance"]["maximum_nll_error"]
            ),
            "known_word_representation_max_probability_error": float(
                source["representation_invariance"]["maximum_leaf_probability_error"]
            ),
        },
        "cost": {
            "quality_judged_separately": True,
            "same_table_capacity": True,
            "same_codeword_set_and_lengths": True,
            "same_train_bit_count": True,
            "parameter_count_delta": 0,
            "control_elapsed_seconds": {
                arm: float(row["elapsed_seconds"]) for arm, row in controls.items()
            },
        },
        "power": {
            "gpu_calls": 0,
            "cpu_energy_joules": None,
            "status": "CPU_ENERGY_NOT_MEASURED_NO_METER",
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
    supervisor = payload.get("supervisor", {})
    lines = [
        "# GLIM4-P/RPC 10M 글림 고유성 비교 판정",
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
        f"- 표 용량과 코드 길이 동일: `{payload.get('cost', {}).get('same_table_capacity')}`",
        f"- 최대 메모리: `{supervisor.get('peak_working_set_bytes')}` B",
        f"- 총 시간: `{supervisor.get('elapsed_seconds')}` s",
        f"- GPU 사용: `{payload.get('gpu_calls')}`",
        f"- CPU 전력: `{payload.get('power', {}).get('status')}`",
        "",
        "## 경계",
        "",
        "품질, 시간, 메모리, 표 용량은 따로 기록했다. CPU 전력 우위는 계측하지 않았으므로 주장하지 않는다.",
        "한 규모 통과는 50M, 100M 또는 Transformer 우위를 뜻하지 않는다.",
        "",
        f"결과 SHA-256: `{result_hash}`",
        "",
    ]
    return "\n".join(lines)


def supervise(args: argparse.Namespace) -> int:
    verdict = args.result.parent / (
        "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_10M_SMOKE_VERDICT_2026-09-01.md"
        if args.smoke
        else "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_10M_VERDICT_2026-09-01.md"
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
    stable.write_text_once(args.result, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    result_hash = common.file_sha256(args.result)
    stable.write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[OWNERSHIP-10M] status={payload['status']}", flush=True)
    print(f"[OWNERSHIP-10M] result={args.result}", flush=True)
    print(f"[OWNERSHIP-10M] verdict={verdict}", flush=True)
    return 0 if payload["status"] not in ("FATAL_IMPLEMENTATION", "LOCAL_FAIL_RESOURCE") else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source-result", type=Path, required=True)
    parser.add_argument("--source-artifacts", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-peak-working-set-bytes", type=int, default=1_610_612_736)
    parser.add_argument("--max-wall-seconds", type=float, default=7_200.0)
    parser.add_argument("--max-artifact-bytes", type=int, default=134_217_728)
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
