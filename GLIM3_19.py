#!/usr/bin/env python3
"""GLIM3_19: packed six-bit bit-sliced readout reference and cost audit."""

import json
import os
import time

import numpy as np
import torch

import GLIM3_14_COLAB as g14
import GLIM3_16 as g16
import GLIM3_18 as g18


CODE_VERSION = "GLIM3_19"
INTEGER_RESULT_PATH = os.environ.get(
    "GLIM3_18_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_18_integer_readout_results.json"),
)
RESULTS_PATH = os.environ.get(
    "GLIM3_19_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_19_packed_readout_results.json"),
)
VERIFY_STATES = 32
BENCHMARK_STATES = 16
WORD_COEFFICIENTS = np.asarray([1, 2, 4, 8, 16, -32], dtype=np.int64)


def round_divide_even_numpy(values, divisor):
    values = np.asarray(values, dtype=np.int64)
    absolute = np.abs(values)
    quotient = absolute // divisor
    remainder = absolute - quotient * divisor
    half = divisor // 2
    increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
    rounded = quotient + increment.astype(np.int64)
    return np.where(values < 0, -rounded, rounded)


def pack_bitplanes(values_q3):
    values = np.asarray(values_q3, dtype=np.int16)
    unsigned = values & 0x3F
    planes = []
    for bit in range(6):
        bits = ((unsigned >> bit) & 1).astype(np.uint8)
        packed_bytes = np.packbits(bits, axis=-1, bitorder="little")
        planes.append(packed_bytes.view(np.uint64))
    return np.stack(planes, axis=0)


class PackedBitSliceReadout:
    def __init__(self, model):
        with torch.inference_mode():
            prototypes, frame_bias = model.output_register()
        prototype_q3 = (
            torch.round(prototypes.float() * 8).to(torch.int8).cpu().numpy()
        )
        self.prototype_planes = pack_bitplanes(prototype_q3).copy()
        self.bias_q3 = (
            torch.round(frame_bias.float() * 8).to(torch.int32).cpu().numpy()
        )
        self.vocab_size = prototype_q3.shape[0]
        self.dim = prototype_q3.shape[1]
        self.words_per_plane = self.dim // 64
        self.score_divisor_q = int(g14.power_of_two_divisor(model.dim))

    def dot(self, state_q3):
        state_planes = pack_bitplanes(np.asarray(state_q3, dtype=np.int8))
        if state_planes.ndim == 3:
            if state_planes.shape[1] != 1:
                raise ValueError("packed reference accepts one state at a time")
            state_planes = state_planes[:, 0, :]
        if state_planes.shape != (6, self.words_per_plane):
            raise AssertionError(f"unexpected packed state shape: {state_planes.shape}")
        accumulator = np.zeros(self.vocab_size, dtype=np.int64)
        for state_bit, state_coefficient in enumerate(WORD_COEFFICIENTS):
            state_words = state_planes[state_bit][None, :]
            for prototype_bit, prototype_coefficient in enumerate(WORD_COEFFICIENTS):
                intersections = np.bitwise_and(
                    self.prototype_planes[prototype_bit], state_words
                )
                counts = np.bitwise_count(intersections).sum(axis=-1, dtype=np.int64)
                accumulator += (
                    int(state_coefficient)
                    * int(prototype_coefficient)
                    * counts
                )
        return accumulator

    def scores_q6(self, state):
        state_q3 = (
            torch.round(state.detach().float() * 8).to(torch.int8).cpu().numpy()[0]
        )
        dot = self.dot(state_q3)
        scores = (
            round_divide_even_numpy(dot, self.score_divisor_q)
            + self.bias_q3.astype(np.int64) * 8
        ).astype(np.int32)
        scores[0] = np.iinfo(np.int32).min // 4
        return scores


def collect_teacher_states(model, data, count):
    recurrent = None
    states = []
    with torch.inference_mode():
        for token_id in data.val_ids[:count]:
            token = torch.tensor([int(token_id)], device=g14.DEVICE)
            with g14.autocast_ctx():
                recurrent, state = g18.core_step(model, token, recurrent)
            states.append(state.detach().clone())
    return states


def run_q6_path(model, integer_readout, packed_readout, prompt, data, config, packed):
    prompt_ids = [data.char2idx.get(char, 0) for char in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AssertionError(f"prompt contains checkpoint OOV: {prompt!r}")
    seed = g16.prompt_seed(model, prompt_ids, config["phase_bits"], 0)
    weight_lut = g16.make_weight_lut(config["mass_bits"])
    recurrent = None
    generated_ids = []
    generated_chars = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            token = torch.tensor([token_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                recurrent, state = g18.core_step(model, token, recurrent)
        for step in range(g14.GEN_MAX_NEW_TOKENS):
            if packed:
                scores_np = packed_readout.scores_q6(state)
                scores_q6 = torch.as_tensor(
                    scores_np, device=g14.DEVICE, dtype=torch.int32
                ).unsqueeze(0)
            else:
                scores_q6 = integer_readout.scores_q6(state)
            next_id, _ = g18.choice_from_q6(
                integer_readout, scores_q6, config, seed, step, weight_lut
            )
            generated_ids.append(next_id)
            generated_chars.append(data.idx2char.get(next_id, ""))
            token = torch.tensor([next_id], device=g14.DEVICE)
            with g14.autocast_ctx():
                recurrent, state = g18.core_step(model, token, recurrent)
    continuation = "".join(generated_chars)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "text": prompt + continuation,
        "ids": generated_ids,
        "metrics": g14._trajectory_text_metrics(continuation, generated_ids),
    }


def benchmark(states, integer_readout, packed_readout):
    selected = states[:BENCHMARK_STATES]
    for state in selected[:2]:
        integer_readout.scores_q6(state)
        packed_readout.scores_q6(state)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    for state in selected:
        integer_readout.scores_q6(state)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    integer_seconds = time.perf_counter() - started

    started = time.perf_counter()
    for state in selected:
        packed_readout.scores_q6(state)
    packed_seconds = time.perf_counter() - started
    return {
        "states": len(selected),
        "cuda_int8_ms_per_state": 1000 * integer_seconds / max(len(selected), 1),
        "numpy_packed_reference_ms_per_state": 1000 * packed_seconds / max(len(selected), 1),
    }


def main():
    if not os.path.exists(INTEGER_RESULT_PATH):
        raise FileNotFoundError(f"GLIM3_18 result not found: {INTEGER_RESULT_PATH}")
    with open(INTEGER_RESULT_PATH, "r", encoding="utf-8") as result_file:
        integer_result = json.load(result_file)
    if integer_result.get("verdict") != "INTEGER_Q6_READOUT_PASS":
        raise AssertionError("19 requires the passing GLIM3_18 integer readout")
    config = g18.selected_config(integer_result["configuration"]["name"])

    print(f"[DEVICE] {g14.DEVICE} | AMP={g14.USE_AMP} dtype={g14.AMP_DTYPE}")
    print(f"[MODE] packed 6-bit bit-sliced readout reference | rotor={config['name']}")
    data = g14.load_data()
    model, probe, source_result = g14.load_frozen_source(data)
    del probe
    digest_before = g14._module_digest(model)
    integer_readout = g18.IntegerQ6Readout(model)
    packed_readout = PackedBitSliceReadout(model)
    states = collect_teacher_states(model, data, VERIFY_STATES)

    max_dot_error = 0
    max_score_error = 0
    for state in states:
        integer_scores = integer_readout.scores_q6(state)[0].cpu().numpy()
        packed_scores = packed_readout.scores_q6(state)
        max_score_error = max(
            max_score_error,
            int(np.max(np.abs(integer_scores[1:].astype(np.int64) - packed_scores[1:].astype(np.int64)))),
        )
        state_q3 = torch.round(state.detach().float() * 8).to(torch.int8)
        padded = torch.zeros(
            17, state_q3.size(1), device=g14.DEVICE, dtype=torch.int8
        )
        padded[0] = state_q3[0]
        cuda_dot = torch._int_mm(padded, integer_readout.prototype_q3_t)[
            0, : packed_readout.vocab_size
        ].cpu().numpy()
        packed_dot = packed_readout.dot(state_q3.cpu().numpy()[0])
        max_dot_error = max(
            max_dot_error,
            int(np.max(np.abs(cuda_dot.astype(np.int64) - packed_dot))),
        )
    print(
        f"[19-EXACT] states={len(states)} dot-max-error={max_dot_error} "
        f"q6-max-error={max_score_error}"
    )

    int_runs = []
    packed_runs = []
    replay_equal = True
    for prompt in g14.PROMPTS:
        int_run = run_q6_path(
            model, integer_readout, packed_readout, prompt, data, config, packed=False
        )
        packed_run = run_q6_path(
            model, integer_readout, packed_readout, prompt, data, config, packed=True
        )
        int_runs.append(int_run)
        packed_runs.append(packed_run)
        replay_equal = replay_equal and int_run["ids"] == packed_run["ids"]
        print(f"[19-GEN/packed] {packed_run['text']}")

    performance = benchmark(states, integer_readout, packed_readout)
    repeat4 = g14._mean_or_zero(
        [run["metrics"]["repeat4"] for run in packed_runs]
    )
    cycle = g14._mean_or_zero(
        [run["metrics"]["suffix_cycle_ratio"] for run in packed_runs]
    )
    unique = g14._mean_or_zero(
        [run["metrics"]["unique_char_ratio"] for run in packed_runs]
    )
    cross6 = g14.pairwise_ngram_jaccard(
        [run["continuation"] for run in packed_runs], width=6
    )
    if g14._module_digest(model) != digest_before:
        raise AssertionError("19 mutated the frozen source model")

    packed_words_per_token = (
        6 * 6 * packed_readout.vocab_size * packed_readout.words_per_plane
    )
    gates = {
        "dot_exact": max_dot_error == 0,
        "q6_exact": max_score_error == 0,
        "trajectory_replay": replay_equal,
        "repeat4": repeat4 <= 0.10,
        "cycle": cycle <= 0.20,
        "unique": unique >= 0.30,
        "cross6": cross6 <= 0.10,
    }
    passed = all(gates.values())
    verdict = "PACKED_BITSLICE_REFERENCE_PASS" if passed else "PACKED_BITSLICE_REFERENCE_FAIL"
    next_step = (
        "GLIM3_20: continue teacher training and generate through the packed rotor path"
        if passed
        else "repair packed algebra before any scale claim"
    )
    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": g14.SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "integer_source": INTEGER_RESULT_PATH,
        "configuration": config,
        "verification": {
            "states": len(states),
            "dot_max_error": max_dot_error,
            "q6_max_error": max_score_error,
            "trajectory_replay": replay_equal,
        },
        "generation": {
            "repeat4": repeat4,
            "cycle": cycle,
            "unique": unique,
            "cross6": cross6,
        },
        "performance": performance,
        "packed_cost": {
            "bitplanes": 36,
            "uint64_words_per_plane": packed_readout.words_per_plane,
            "packed_and_popcount_words_per_token": packed_words_per_token,
            "prototype_bytes": int(packed_readout.prototype_planes.nbytes),
        },
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "packed_binary_executed": True,
            "packed_xnor_executed": 0,
            "kernel": "NumPy uint64 AND + bitwise_count reference",
            "speed_superiority_claimed": False,
        },
        "runs": {"int8": int_runs, "packed": packed_runs},
    }
    g14._atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 19 - PACKED BIT-SLICED READOUT VERDICT")
    print("=" * 118)
    print(
        f"dot-error={max_dot_error} q6-error={max_score_error} replay={replay_equal} | "
        f"repeat4={repeat4:.4f} cycle={cycle:.4f} unique={unique:.4f} cross6={cross6:.4f}"
    )
    print(
        f"CUDA int8={performance['cuda_int8_ms_per_state']:.3f} ms/state | "
        f"packed NumPy reference={performance['numpy_packed_reference_ms_per_state']:.3f} ms/state"
    )
    print(
        f"packed AND+popcount executed={packed_words_per_token:,} uint64 words/token | "
        "packed-XNOR executed=0 | speed superiority not claimed"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
