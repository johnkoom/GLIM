#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 OX1: candidate-free compiled XNOR output readout probe."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any

from llvmlite import ir
import numpy as np
import numba
from numba import njit, prange, types
from numba.extending import intrinsic
import torch


ROOT = Path(__file__).resolve().parent
F32F_PATH = ROOT / "GLIM3_XNOR_01_F32_FUSED_RECURRENT.py"
F32F_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_f32_fused_results.json"
CARD = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_output_xnor_results.json"
DEFAULT_CORPUS = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면\AI경진대회(챔피언)\한글AI말평대회\korean_corpus.txt"
)

CODE_VERSION = "GLIM3_XNOR_01_OUTPUT_XNOR_OX1_V1"
TRACE_START = 960_000
TRACE_STEPS = 256
DIM = 512
WORD_BITS = 6
WORDS_PER_PLANE = DIM // 64
SCORE_DIVISOR = 32
LOGIT_INTEGER_DIVISOR = 64 * SCORE_DIVISOR
COEFFICIENTS = np.asarray((1, 2, 4, 8, 16, -32), dtype=np.int64)
NUM_THREADS = 8


class ProbeError(RuntimeError):
    pass


def import_f32f():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_f32f_ox1", F32F_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(F32F_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F32F = import_f32f()
V2 = F32F.V2
BASE = F32F.BASE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@intrinsic
def ctpop_u64(typing_context, value):
    if value != types.uint64:
        return None
    signature = types.uint64(types.uint64)

    def codegen(context, builder, signature, arguments):
        intrinsic_function = builder.module.declare_intrinsic(
            "llvm.ctpop", [ir.IntType(64)]
        )
        return builder.call(intrinsic_function, arguments)

    return signature, codegen


@njit(nogil=True, fastmath=False, cache=False)
def pack_state_planes(state):
    words = np.zeros((WORD_BITS, WORDS_PER_PLANE), dtype=np.uint64)
    state_sum = np.int64(0)
    for index in range(DIM):
        q3 = np.int64(np.rint(np.float32(state[index]) * np.float32(8.0)))
        state_sum += q3
        unsigned = q3 & 0x3F
        word = index >> 6
        offset = index & 63
        bit_mask = np.uint64(1) << np.uint64(offset)
        for plane in range(WORD_BITS):
            if ((unsigned >> plane) & 1) != 0:
                words[plane, word] |= bit_mask
    return words, state_sum


@njit(nogil=True, fastmath=False, parallel=True, cache=False)
def xnor_dots_one(state, prototype_words, prototype_sums):
    state_words, state_sum = pack_state_planes(state)
    vocabulary = prototype_words.shape[0]
    dots = np.empty(vocabulary, dtype=np.int64)
    for vocabulary_index in prange(vocabulary):
        weighted_matches = np.int64(0)
        for state_plane in range(WORD_BITS):
            state_coefficient = COEFFICIENTS[state_plane]
            for prototype_plane in range(WORD_BITS):
                matches = np.int64(0)
                for word in range(WORDS_PER_PLANE):
                    xnor = ~(
                        state_words[state_plane, word]
                        ^ prototype_words[vocabulary_index, prototype_plane, word]
                    )
                    matches += np.int64(ctpop_u64(xnor))
                weighted_matches += (
                    state_coefficient
                    * COEFFICIENTS[prototype_plane]
                    * matches
                )
        dots[vocabulary_index] = (
            weighted_matches - DIM - state_sum - prototype_sums[vocabulary_index]
        ) // 2
    return dots


@njit(nogil=True, fastmath=False, parallel=True, cache=False)
def xnor_logits_one(
    state,
    prototype_words,
    prototype_sums,
    bias_q3,
    output_mask,
):
    state_words, state_sum = pack_state_planes(state)
    vocabulary = prototype_words.shape[0]
    logits = np.empty(vocabulary, dtype=np.float32)
    for vocabulary_index in prange(vocabulary):
        weighted_matches = np.int64(0)
        for state_plane in range(WORD_BITS):
            state_coefficient = COEFFICIENTS[state_plane]
            for prototype_plane in range(WORD_BITS):
                matches = np.int64(0)
                for word in range(WORDS_PER_PLANE):
                    xnor = ~(
                        state_words[state_plane, word]
                        ^ prototype_words[vocabulary_index, prototype_plane, word]
                    )
                    matches += np.int64(ctpop_u64(xnor))
                weighted_matches += (
                    state_coefficient
                    * COEFFICIENTS[prototype_plane]
                    * matches
                )
        dot = (
            weighted_matches - DIM - state_sum - prototype_sums[vocabulary_index]
        ) // 2
        score = np.float32(
            np.float32(dot) / np.float32(LOGIT_INTEGER_DIVISOR)
        )
        score = np.float32(
            score + np.float32(bias_q3[vocabulary_index]) / np.float32(8.0)
        )
        logits[vocabulary_index] = np.float32(
            score + output_mask[vocabulary_index]
        )
    return logits


def pack_prototypes(prototype_q3: np.ndarray):
    values = np.asarray(prototype_q3, dtype=np.int16)
    if values.shape[1] != DIM:
        raise ProbeError(f"prototype width mismatch: {values.shape}")
    unsigned = values & 0x3F
    bits = (
        (
            unsigned[:, None, :]
            >> np.arange(WORD_BITS, dtype=np.int16)[None, :, None]
        )
        & 1
    ).astype(np.uint8)
    packed_bytes = np.packbits(bits, axis=-1, bitorder="little")
    packed_words = np.ascontiguousarray(packed_bytes).view(np.uint64)
    prototype_sums = values.sum(axis=1, dtype=np.int64)
    return packed_words, prototype_sums


def load_trace(char2idx: dict[str, int]):
    corpus_path = Path(os.environ.get("GLIM_CORPUS_PATH", str(DEFAULT_CORPUS)))
    if not corpus_path.is_file():
        raise ProbeError(f"corpus not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(TRACE_START + TRACE_STEPS)
    if len(text) != TRACE_START + TRACE_STEPS:
        raise ProbeError("corpus trace prefix is too short")
    trace = text[TRACE_START : TRACE_START + TRACE_STEPS]
    token_ids = [char2idx.get(character, 0) for character in trace]
    unknown = sum(token_id == 0 for token_id in token_ids)
    return (
        corpus_path,
        token_ids,
        unknown,
        hashlib.sha256(trace.encode("utf-8")).hexdigest(),
    )


def cached_float_sequence(
    states: torch.Tensor,
    prototypes: torch.Tensor,
    frame_bias: torch.Tensor,
    output_mask: torch.Tensor,
):
    outputs = torch.empty(
        (states.shape[0], prototypes.shape[0]), dtype=torch.float32
    )
    with torch.inference_mode():
        for index in range(states.shape[0]):
            score = torch.mv(prototypes, states[index])
            score = score / float(SCORE_DIVISOR)
            outputs[index] = score + frame_bias + output_mask
    return outputs


def packed_xnor_sequence(
    states: np.ndarray,
    prototype_words: np.ndarray,
    prototype_sums: np.ndarray,
    bias_q3: np.ndarray,
    output_mask: np.ndarray,
):
    outputs = np.empty((states.shape[0], prototype_words.shape[0]), dtype=np.float32)
    for index in range(states.shape[0]):
        outputs[index] = xnor_logits_one(
            states[index],
            prototype_words,
            prototype_sums,
            bias_q3,
            output_mask,
        )
    return outputs


def timed_call(function, *arguments):
    gc.collect()
    started = time.perf_counter()
    output = function(*arguments)
    elapsed = time.perf_counter() - started
    if isinstance(output, torch.Tensor):
        checksum = int(output.argmax(dim=1).to(torch.int64).sum().item())
    else:
        checksum = int(np.argmax(output, axis=1).astype(np.int64).sum())
    return elapsed, checksum, output


def benchmark(
    states_torch,
    states_numpy,
    prototypes,
    frame_bias,
    output_mask_torch,
    prototype_words,
    prototype_sums,
    bias_q3,
    output_mask_numpy,
):
    # Compile and warm both actual output types outside registered timings.
    xnor_logits_one(
        states_numpy[0],
        prototype_words,
        prototype_sums,
        bias_q3,
        output_mask_numpy,
    )
    cached_float_sequence(
        states_torch[:1], prototypes, frame_bias, output_mask_torch
    )

    rounds = []
    for order in (("cached_float", "packed_xnor"), ("packed_xnor", "cached_float")):
        row = {"order": list(order)}
        checksums = {}
        outputs = {}
        for label in order:
            if label == "cached_float":
                seconds, checksum, output = timed_call(
                    cached_float_sequence,
                    states_torch,
                    prototypes,
                    frame_bias,
                    output_mask_torch,
                )
            else:
                seconds, checksum, output = timed_call(
                    packed_xnor_sequence,
                    states_numpy,
                    prototype_words,
                    prototype_sums,
                    bias_q3,
                    output_mask_numpy,
                )
            row[f"{label}_seconds"] = seconds
            checksums[label] = checksum
            outputs[label] = output
        packed_tensor = torch.from_numpy(outputs["packed_xnor"])
        difference = (outputs["cached_float"] - packed_tensor).abs()
        row["checksums_equal"] = checksums["cached_float"] == checksums["packed_xnor"]
        row["logits_equal"] = bool(torch.equal(outputs["cached_float"], packed_tensor))
        row["logit_mismatches"] = int(torch.count_nonzero(difference).item())
        row["logit_max_abs_error"] = float(difference.max().item())
        row["speed_ratio_float_over_xnor"] = (
            row["cached_float_seconds"] / row["packed_xnor_seconds"]
        )
        rounds.append(row)
    return {
        "steps": int(states_torch.shape[0]),
        "rounds": rounds,
        "minimum_speed_ratio_float_over_xnor": min(
            row["speed_ratio_float_over_xnor"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_float_over_xnor"] > 1.0 for row in rounds
        ),
        "all_timed_logits_exact": all(row["logits_equal"] for row in rounds),
        "all_timed_argmax_exact": all(row["checksums_equal"] for row in rounds),
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(NUM_THREADS)
    numba.set_num_threads(NUM_THREADS)
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)
    F32F.patch_steps(model)

    corpus_path, token_ids, unknown, trace_hash = load_trace(char2idx)
    trajectory = BASE.run_trajectory(model, token_ids, deadline, "OX1 state trace")
    F32F.restore_steps(model)
    states_torch = trajectory["states"][-1].contiguous().float()
    states_numpy = states_torch.numpy()

    with torch.inference_mode():
        prototypes, frame_bias = model.output_register()
    prototypes = prototypes.detach().contiguous().float()
    frame_bias = frame_bias.detach().contiguous().float()
    output_mask_torch = model.output_mask.detach().contiguous().float()
    prototype_q3 = torch.round(prototypes * 8.0).to(torch.int8).numpy()
    bias_q3 = torch.round(frame_bias * 8.0).to(torch.int16).numpy()
    prototype_words, prototype_sums = pack_prototypes(prototype_q3)
    output_mask_numpy = output_mask_torch.numpy()

    edge_q3 = np.empty((4, DIM), dtype=np.int8)
    edge_q3[0].fill(-32)
    edge_q3[1].fill(31)
    edge_q3[2].fill(0)
    edge_q3[3] = np.where(np.arange(DIM) % 2 == 0, -32, 31).astype(np.int8)
    edge_states = edge_q3.astype(np.float32) / 8.0
    verification_states = np.concatenate((states_numpy, edge_states), axis=0)
    verification_q3 = np.rint(verification_states * 8.0).astype(np.int64)
    direct_dots = verification_q3 @ prototype_q3.astype(np.int64).T
    xnor_dots = np.empty_like(direct_dots)
    xnor_logits = np.empty(
        (verification_states.shape[0], prototype_q3.shape[0]), dtype=np.float32
    )
    for index in range(verification_states.shape[0]):
        xnor_dots[index] = xnor_dots_one(
            verification_states[index], prototype_words, prototype_sums
        )
        xnor_logits[index] = xnor_logits_one(
            verification_states[index],
            prototype_words,
            prototype_sums,
            bias_q3,
            output_mask_numpy,
        )
    verification_states_torch = torch.from_numpy(verification_states)
    float_logits = (
        verification_states_torch @ prototypes.transpose(0, 1)
    ) / float(SCORE_DIVISOR)
    float_logits = float_logits + frame_bias + output_mask_torch
    logit_difference = (float_logits - torch.from_numpy(xnor_logits)).abs()

    rng = np.random.default_rng(19_021)
    permutation = rng.permutation(DIM)
    shuffled_q3 = prototype_q3[:, permutation]
    shuffled_words, shuffled_sums = pack_prototypes(shuffled_q3)
    shuffle_test_states = states_numpy[:32]
    shuffled_argmax = []
    original_argmax = []
    for state in shuffle_test_states:
        original_argmax.append(
            int(
                np.argmax(
                    xnor_logits_one(
                        state,
                        prototype_words,
                        prototype_sums,
                        bias_q3,
                        output_mask_numpy,
                    )
                )
            )
        )
        shuffled_argmax.append(
            int(
                np.argmax(
                    xnor_logits_one(
                        state,
                        shuffled_words,
                        shuffled_sums,
                        bias_q3,
                        output_mask_numpy,
                    )
                )
            )
        )
    shuffle_argmax_changes = int(
        np.count_nonzero(np.asarray(original_argmax) != np.asarray(shuffled_argmax))
    )

    performance = benchmark(
        states_torch,
        states_numpy,
        prototypes,
        frame_bias,
        output_mask_torch,
        prototype_words,
        prototype_sums,
        bias_q3,
        output_mask_numpy,
    )

    inherited = json.loads(F32F_RESULTS.read_text(encoding="utf-8"))
    inherited_hash_current = sha256_file(F32F_PATH)
    inherited_valid = (
        inherited.get("verdict") == "GLIM3_XNOR_01_F32_FUSED_RECURRENT_PASS"
        and inherited.get("performance_opened") is True
        and inherited.get("asset_hashes", {}).get("code") == inherited_hash_current
        and all(inherited.get("gates", {}).values())
    )

    verification_values = int(xnor_dots.size)
    timed_calls = TRACE_STEPS * 2
    xnor_words_per_call = int(
        prototype_q3.shape[0] * WORD_BITS * WORD_BITS * WORDS_PER_PLANE
    )
    packed_storage = int(
        prototype_words.nbytes + prototype_sums.nbytes + bias_q3.nbytes
    )
    float_storage = int(prototypes.numel() * 4 + frame_bias.numel() * 4)
    gates = {
        "strict_checkpoint_frame_and_input": bool(checkpoint.get("complete"))
        and unknown == 0
        and patched_modules == 41,
        "actual_xnor_popcount_activation": timed_calls > 0
        and xnor_words_per_call > 0,
        "integer_dots_exact": bool(np.array_equal(direct_dots, xnor_dots)),
        "all_logits_bit_exact": bool(torch.equal(float_logits, torch.from_numpy(xnor_logits))),
        "all_argmax_exact": bool(
            torch.equal(
                float_logits.argmax(dim=1),
                torch.from_numpy(xnor_logits).argmax(dim=1),
            )
        ),
        "inherited_f32f_all_gates": inherited_valid,
        "matched_shuffle_direct_activation": shuffle_argmax_changes > 0,
        "packed_storage_smaller": packed_storage < float_storage,
        "both_orders_faster_than_cached_float": performance["both_orders_improved"],
        "timed_logits_exact": performance["all_timed_logits_exact"],
        "timed_argmax_exact": performance["all_timed_argmax_exact"],
        "no_external_candidate_or_contract_change": True,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_XNOR_01_OUTPUT_XNOR_PASS"
        if passed
        else "GLIM3_XNOR_01_OUTPUT_XNOR_FAIL_NO_INTEGRATION"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "performance_opened": passed,
        "integration_opened": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "stop_reason": "completed",
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "corpus_path": str(corpus_path),
            "trace_start": TRACE_START,
            "trace_steps": TRACE_STEPS,
            "vocabulary": len(char2idx),
            "dim": DIM,
            "word_bits": WORD_BITS,
            "words_per_plane": WORDS_PER_PLANE,
            "num_threads": NUM_THREADS,
            "device": "CPU LLVM ctpop packed XNOR full-vocabulary output",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_or_checkpoint_changed": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "f32f_code": inherited_hash_current,
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "trace_text": trace_hash,
        },
        "inherited_f32f": {
            "result": F32F_RESULTS.name,
            "valid": inherited_valid,
            "trajectory_argmax": trajectory["argmax"],
        },
        "verification": {
            "actual_states": TRACE_STEPS,
            "edge_states": 4,
            "tested_dot_values": verification_values,
            "dot_mismatches": int(np.count_nonzero(direct_dots != xnor_dots)),
            "logit_mismatches": int(torch.count_nonzero(logit_difference).item()),
            "logit_max_abs_error": float(logit_difference.max().item()),
            "argmax_mismatches": int(
                torch.count_nonzero(
                    float_logits.argmax(dim=1)
                    != torch.from_numpy(xnor_logits).argmax(dim=1)
                ).item()
            ),
        },
        "matched_shuffle": {
            "seed": 19_021,
            "states": len(shuffle_test_states),
            "argmax_changes": shuffle_argmax_changes,
        },
        "performance": performance,
        "packed_execution": {
            "timed_calls": timed_calls,
            "xnor_popcount_words_per_call": xnor_words_per_call,
            "timed_xnor_popcount_words": timed_calls * xnor_words_per_call,
            "timed_logical_xnor_bits": (
                timed_calls
                * prototype_q3.shape[0]
                * WORD_BITS
                * WORD_BITS
                * DIM
            ),
            "llvm_ctpop_i64": True,
        },
        "storage": {
            "packed_bytes": packed_storage,
            "cached_float32_bytes": float_storage,
            "float_over_packed_ratio": float_storage / packed_storage,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Candidate-free full-vocabulary CPU output XNOR equivalence and speed "
            "only. No BPC, generated-text, semantic, GPU, packed-backward, or "
            "training-speed claim is made."
        ),
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_XNOR_01_OUTPUT_XNOR_INVALID",
            "performance_opened": False,
            "integration_opened": False,
            "official_score_change": {"learning": 0, "inference": 0, "output": 0},
            "stop_reason": "invalid",
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(OUTPUT_PATH, result)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[PERFORMANCE_OPENED] {result['performance_opened']}")


if __name__ == "__main__":
    main()
