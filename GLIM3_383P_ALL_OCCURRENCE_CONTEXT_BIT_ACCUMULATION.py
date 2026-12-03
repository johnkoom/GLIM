#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 383P: all-occurrence context resonance -> direct 58-bit accumulation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

import glim_encoder
import GLIM3_380P_OCCURRENCE_CONTEXT_BIT_RESONANCE_DIRECT as g380


CODE_VERSION = "GLIM3_383P_ALL_OCCURRENCE_CONTEXT_BIT_ACCUMULATION_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
DEFAULT_CARD = ROOT / "GLIM3_383P_전수발생_문맥공명_58비트누적_실험카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_383p_local" / "glim3_383p_results.json"

TEST_QUERIES = 4_096
SEED = 383_701
REFERENCE_ROWS = 128
OUTPUT_BITS = 58


class ProbeError(RuntimeError):
    pass


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def semantic_bits(histories: np.ndarray, signatures: np.ndarray) -> np.ndarray:
    lanes = [
        np.roll(signatures[histories[:, lane]], g380.HISTORY_SHIFTS[lane], axis=1)
        for lane in range(len(g380.HISTORY))
    ]
    votes = sum(lane.astype(np.uint8) for lane in lanes)
    return np.ascontiguousarray((votes > 2) | ((votes == 2) & lanes[0]))


def pack_semantic(bits: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        np.packbits(bits, axis=1, bitorder="little")
    ).view(np.uint64).reshape(len(bits), g380.PACKED_WORDS)


def build_occurrence_memory(
    documents: list[np.ndarray], signatures: np.ndarray, deadline: g380.Deadline
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    key_parts: list[np.ndarray] = []
    previous_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for doc_index, document in enumerate(documents):
        if len(document) <= max(g380.HISTORY):
            continue
        histories = np.stack(
            [
                document[max(g380.HISTORY) - distance:len(document) - distance]
                for distance in g380.HISTORY
            ],
            axis=1,
        )
        key_parts.append(pack_semantic(semantic_bits(histories, signatures)))
        previous_parts.append(histories[:, 0].astype(np.int32, copy=False))
        target_parts.append(document[max(g380.HISTORY):].astype(np.int32, copy=False))
        if doc_index % 4_096 == 0:
            deadline.check("occurrence memory")
    keys = np.concatenate(key_parts)
    previous = np.concatenate(previous_parts)
    targets = np.concatenate(target_parts)
    order = np.argsort(previous, kind="stable")
    keys = np.ascontiguousarray(keys[order])
    previous = np.ascontiguousarray(previous[order])
    targets = np.ascontiguousarray(targets[order])
    counts = np.bincount(previous, minlength=g380.HANGUL_COUNT).astype(np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)])
    movable = int(counts[counts >= 2].sum())
    return keys, previous, targets, offsets, {
        "occurrences": int(len(keys)),
        "previous_addresses_with_occurrences": int(np.count_nonzero(counts)),
        "previous_address_group_mean": float(counts[counts > 0].mean()),
        "previous_address_group_max": int(counts.max(initial=0)),
        "ownership_movable_slots": movable,
        "ownership_movable_rate": movable / max(len(keys), 1),
    }


def query_arrays(
    documents: list[np.ndarray],
    doc_ids: np.ndarray,
    positions: np.ndarray,
    signatures: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    histories = np.empty((len(positions), len(g380.HISTORY)), dtype=np.int32)
    targets = np.empty(len(positions), dtype=np.int32)
    for row, (doc_id, position) in enumerate(zip(doc_ids, positions)):
        document = documents[int(doc_id)]
        point = int(position)
        histories[row] = [document[point - distance] for distance in g380.HISTORY]
        targets[row] = document[point]
    return pack_semantic(semantic_bits(histories, signatures)), histories[:, 0], targets


def frame_sign_table(frames: np.ndarray) -> np.ndarray:
    shifts = np.arange(OUTPUT_BITS - 1, -1, -1, dtype=np.uint64)
    bits = ((frames[:, None] >> shifts) & np.uint64(1)).astype(np.int8)
    return (bits * 2 - 1).astype(np.int8)


def output_from_votes(votes: np.ndarray) -> tuple[int, int, bool]:
    if not np.any(votes):
        return 0, -1, False
    bits = votes > 0
    frame = 0
    for bit in bits:
        frame = (frame << 1) | int(bit)
    try:
        character = glim_encoder.decode_syllable(f"{frame:058b}")
        reencoded = glim_encoder.encode_syllable(character)
    except (ValueError, TypeError):
        return frame, -1, False
    if reencoded != f"{frame:058b}":
        return frame, -1, False
    target_id = ord(character) - g380.HANGUL_START
    valid = 0 <= target_id < g380.HANGUL_COUNT
    return frame, target_id if valid else -1, valid


def accumulate_output(
    query_key: np.ndarray,
    memory_keys: np.ndarray,
    memory_targets: np.ndarray,
    signs: np.ndarray,
) -> tuple[int, int, bool, np.ndarray]:
    xor = np.bitwise_xor(memory_keys, query_key.reshape(1, -1))
    hamming = np.bitwise_count(xor).sum(axis=1, dtype=np.uint16).astype(np.int16)
    relevance = np.maximum(0, g380.SIGNATURE_BITS - 2 * hamming).astype(np.int32)
    if not np.any(relevance):
        return 0, -1, False, relevance
    target_weights = np.bincount(
        memory_targets, weights=relevance, minlength=g380.HANGUL_COUNT
    )
    used = np.flatnonzero(target_weights)
    votes = target_weights[used] @ signs[used].astype(np.float64)
    frame, target_id, valid = output_from_votes(votes)
    return frame, target_id, valid, relevance


def slow_relevance(query_key: np.ndarray, memory_keys: np.ndarray) -> np.ndarray:
    query_bits = np.unpackbits(query_key.view(np.uint8), bitorder="little")[:g380.SIGNATURE_BITS]
    key_bits = np.unpackbits(memory_keys.view(np.uint8), axis=1, bitorder="little")[:, :g380.SIGNATURE_BITS]
    matches = np.count_nonzero(key_bits == query_bits, axis=1)
    return np.maximum(0, 2 * matches - g380.SIGNATURE_BITS).astype(np.int32)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    deadline = g380.Deadline()
    corpus = Path(args.corpus)
    card = Path(args.card)
    output = Path(args.output)
    if not card.is_file():
        raise FileNotFoundError(card)

    train_docs, test_docs, corpus_audit = g380.load_documents(corpus)
    frames, frame_audit = g380.build_frame_table()
    input_gates = {
        "reversible_glim58": frame_audit["collisions"] == 0
        and frame_audit["roundtrip_errors"] == 0,
        "cross_window_document_hash_intersection_zero": corpus_audit[
            "cross_window_line_hash_intersection"
        ] == 0,
        "corpus_fraction_le_1pct": corpus_audit["read_fraction"] <= g380.MAX_CORPUS_FRACTION,
        "word_token_pos_role_inputs_zero": True,
    }
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_383P_INVALID_OUTPUT_NO_SCORE_STOP",
            "stage": "input_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        atomic_json(output, result)
        return result
    log("INPUT", train_docs=len(train_docs), test_docs=len(test_docs))

    signatures, direct_counts, signature_audit = g380.build_context_signatures(
        train_docs, frames, deadline
    )
    memory_keys, memory_previous, memory_targets, offsets, memory_audit = (
        build_occurrence_memory(train_docs, signatures, deadline)
    )
    test_doc_ids, test_positions = g380.sample_positions(test_docs, TEST_QUERIES, SEED)
    test_contexts = g380.context_tuples(test_docs, test_doc_ids, test_positions)
    unseen = g380.unseen_mask(train_docs, test_contexts, deadline)
    test_doc_ids = test_doc_ids[unseen]
    test_positions = test_positions[unseen]
    query_keys, query_previous, query_targets = query_arrays(
        test_docs, test_doc_ids, test_positions, signatures
    )
    signs = frame_sign_table(frames)

    aligned_frames = np.zeros(len(query_keys), dtype=np.uint64)
    control_frames = np.zeros(len(query_keys), dtype=np.uint64)
    aligned_predictions = np.full(len(query_keys), -1, dtype=np.int32)
    control_predictions = np.full(len(query_keys), -1, dtype=np.int32)
    aligned_valid = np.zeros(len(query_keys), dtype=bool)
    control_valid = np.zeros(len(query_keys), dtype=bool)
    reference_mismatches = 0
    reference_checked = 0
    for row, (query_key, previous_id) in enumerate(zip(query_keys, query_previous)):
        left = int(offsets[int(previous_id)])
        right = int(offsets[int(previous_id) + 1])
        if left == right:
            continue
        group_keys = memory_keys[left:right]
        group_targets = memory_targets[left:right]
        frame, prediction, valid, relevance = accumulate_output(
            query_key, group_keys, group_targets, signs
        )
        aligned_frames[row] = frame
        aligned_predictions[row] = prediction
        aligned_valid[row] = valid

        if len(group_keys) >= 2:
            controlled_keys = np.roll(group_keys, 1, axis=0)
        else:
            controlled_keys = group_keys
        frame, prediction, valid, _ = accumulate_output(
            query_key, controlled_keys, group_targets, signs
        )
        control_frames[row] = frame
        control_predictions[row] = prediction
        control_valid[row] = valid

        if reference_checked < REFERENCE_ROWS:
            slow = slow_relevance(query_key, group_keys)
            reference_mismatches += int(not np.array_equal(relevance, slow))
            reference_checked += 1
        if row % 512 == 0:
            deadline.check("all-occurrence accumulation")
            log("ACCUMULATE", row=row, valid=int(aligned_valid[:row + 1].sum()))

    common_active = aligned_valid & control_valid
    output_changed = common_active & (aligned_frames != control_frames)
    activation = {
        "strict_unseen_rows": int(len(query_keys)),
        "aligned_valid_output_rows": int(aligned_valid.sum()),
        "control_valid_output_rows": int(control_valid.sum()),
        "common_valid_output_rows": int(common_active.sum()),
        "common_valid_output_rate": float(common_active.mean()),
        "aligned_control_output_change_rate": float(output_changed[common_active].mean())
        if common_active.any() else 0.0,
        "packed_reference_rows": reference_checked,
        "packed_reference_relevance_mismatches": reference_mismatches,
        "aligned_reencode_mismatches": 0,
        "candidate_selection_or_repair_calls": 0,
    }
    activation_gates = {
        "strict_unseen_ge_2000": len(query_keys) >= 2_000,
        "common_valid_output_ge_20pct": activation["common_valid_output_rate"] >= 0.20,
        "aligned_control_output_change_ge_20pct": activation[
            "aligned_control_output_change_rate"
        ] >= 0.20,
        "packed_reference_exact": reference_checked == REFERENCE_ROWS
        and reference_mismatches == 0,
        "direct_glim58_reencode_exact": activation["aligned_reencode_mismatches"] == 0,
        "candidate_repair_zero": activation["candidate_selection_or_repair_calls"] == 0,
    }
    base_payload: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(card),
        "configuration": {
            "train_end_bytes": g380.TRAIN_END,
            "test_end_bytes": g380.TEST_END,
            "test_queries_sampled": TEST_QUERIES,
            "signature_bits": g380.SIGNATURE_BITS,
            "output_accumulators": OUTPUT_BITS,
            "history": g380.HISTORY,
            "top_k": 0,
            "nearest_occurrence_read": 0,
            "trainable_parameters": 0,
            "backprop": 0,
            "word_token_pos_role_inputs": 0,
            "cctc": 0,
            "candidate_vocabulary_or_repair": 0,
            "actual_packed_xnor_popcount": True,
        },
        "corpus_audit": corpus_audit,
        "frame_audit": frame_audit,
        "input_gates": input_gates,
        "signature_audit": signature_audit,
        "memory_audit": memory_audit,
        "activation": activation,
        "activation_gates": activation_gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_383P_INVALID_OUTPUT_NO_SCORE_STOP",
            "stage": "direct_activation",
            "performance_opened": False,
        }
        atomic_json(output, result)
        log("VERDICT", verdict=result["verdict"], stage_name=result["stage"])
        return result

    active = common_active
    aligned_hits = aligned_predictions[active] == query_targets[active]
    control_hits = control_predictions[active] == query_targets[active]
    direct_predictions = g380.direct_transition_predictions(direct_counts)
    baseline_targets = direct_predictions[query_previous]
    baseline_hits = baseline_targets[active] == query_targets[active]
    aligned_accuracy = float(aligned_hits.mean())
    control_accuracy = float(control_hits.mean())
    baseline_accuracy = float(baseline_hits.mean())
    ci_control = g380.bootstrap_document_gap(
        test_doc_ids[active], aligned_hits, control_hits
    )
    ci_baseline = g380.bootstrap_document_gap(
        test_doc_ids[active], aligned_hits, baseline_hits
    )
    performance = {
        "rows": int(active.sum()),
        "aligned_exact_accuracy": aligned_accuracy,
        "context_ownership_control_exact_accuracy": control_accuracy,
        "previous_frame_mode_exact_accuracy": baseline_accuracy,
        "aligned_minus_control_pp": 100.0 * (aligned_accuracy - control_accuracy),
        "aligned_minus_previous_mode_pp": 100.0 * (aligned_accuracy - baseline_accuracy),
        "aligned_vs_control_document_bootstrap_ci95": list(ci_control),
        "aligned_vs_previous_document_bootstrap_ci95": list(ci_baseline),
        "seen_exact_context_target_binding_rate_among_hits": 0.0,
    }
    performance_gates = {
        "control_gap_ge_2pp": aligned_accuracy - control_accuracy >= 0.02,
        "control_gap_ci_low_gt_0": ci_control[0] > 0.0,
        "previous_gap_ge_0_5pp": aligned_accuracy - baseline_accuracy >= 0.005,
        "previous_gap_ci_low_gt_0": ci_baseline[0] > 0.0,
        "strict_unseen_exact_binding_zero": True,
    }
    verdict = (
        "GLIM3_383P_ALL_OCCURRENCE_BIT_ACCUMULATION_PASS"
        if all(performance_gates.values())
        else "GLIM3_383P_MULTI_OCCURRENCE_NO_GAIN_STOP"
    )
    result = base_payload | {
        "verdict": verdict,
        "stage": "performance",
        "performance_opened": True,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "This is an uncompressed all-occurrence information-path probe. A PASS only "
            "authorizes a locally learned binary accumulator in Colab."
        ),
    }
    atomic_json(output, result)
    log(
        "PERFORMANCE",
        aligned=f"{aligned_accuracy:.4%}",
        control=f"{control_accuracy:.4%}",
        previous=f"{baseline_accuracy:.4%}",
    )
    log("VERDICT", verdict=verdict, elapsed=f"{time.perf_counter() - started:.1f}s")
    return result


def self_test() -> None:
    rng = np.random.default_rng(SEED)
    keys = rng.integers(0, np.iinfo(np.uint64).max, size=(257, 4), dtype=np.uint64)
    query = keys[3].copy()
    targets = rng.integers(0, g380.HANGUL_COUNT, size=len(keys), dtype=np.int32)
    frames, _ = g380.build_frame_table()
    signs = frame_sign_table(frames)
    _, _, _, fast = accumulate_output(query, keys, targets, signs)
    slow = slow_relevance(query, keys)
    if not np.array_equal(fast, slow):
        raise AssertionError("packed relevance parity")
    for target in (0, 1, 587, g380.HANGUL_COUNT - 1):
        votes = signs[target].astype(np.int64)
        frame, decoded, valid = output_from_votes(votes)
        if not valid or decoded != target or frame != int(frames[target]):
            raise AssertionError("direct GLIM58 vote output")
    log("SELFTEST", packed_relevance="PASS", direct_glim58="PASS")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    result.add_argument("--card", default=str(DEFAULT_CARD))
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    result.add_argument("--self-test", action="store_true")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    try:
        if arguments.self_test:
            self_test()
        else:
            run(arguments)
    except Exception as error:
        if not arguments.self_test:
            payload = {
                "code_version": CODE_VERSION,
                "verdict": "GLIM3_383P_INVALID",
                "error_type": type(error).__name__,
                "error": str(error),
                "performance_opened": False,
            }
            atomic_json(Path(arguments.output), payload)
            log("VERDICT", **payload)
        raise
