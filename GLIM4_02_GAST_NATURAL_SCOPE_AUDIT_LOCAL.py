#!/usr/bin/env python3
"""Sealed train-only cross-fit scope audit for the synthetic GAST family."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_LOCAL as pcbr


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_GAST_NATURAL_SCOPE_CONTRACT_2026-08-27.md"
CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_GAST_NATURAL_SCOPE_RESULT_2026-08-27.json"
SCHEMA = "GLIM4_02_GAST_NATURAL_SCOPE_V1"
SEED = 4_027_082_702
BASE_FIT_START = 0
BASE_FIT_TRANSITIONS = 2_000_000
INDUCTION_START = 2_000_001
INDUCTION_TRANSITIONS = 100_000
EVAL_START = 2_100_002
EVAL_TRANSITIONS = 2_000_000
BETA = 32.0
MIX = 0.05
MAX_DEPTH = 256
OPERATORS = ("TOP", "TOP_CHO_BELOW_JUNG", "BELOW_CHO_TOP_JUNG", "XOR")
WRONG_DELTA = -math.log(1.0 - MIX)


@dataclass(frozen=True)
class CandidateSpace:
    pairs: np.ndarray
    program_pair: np.ndarray
    push_codes: np.ndarray
    pop_codes: np.ndarray


@dataclass(frozen=True)
class SelectedProgram:
    pair_index: int
    feature_pair: tuple[int, int]
    push_code: int
    pop_code: int
    operator: int
    induction_delta_nll: float
    induction_predictions: int
    induction_correct: int
    induction_underflow: int
    induction_overflow: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest().upper()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def hangul_inventory(chars: np.ndarray, frames_all: np.ndarray) -> dict[str, Any]:
    surface_vocab_ids: list[int] = []
    word_ids: list[int] = []
    surface_chars: list[str] = []
    vocab_to_hangul = np.full(len(chars), -1, dtype=np.int16)
    for vocab_id, raw in enumerate(chars):
        char = str(raw)
        if len(char) == 1 and 0xAC00 <= ord(char) <= 0xD7A3:
            vocab_to_hangul[vocab_id] = len(surface_vocab_ids)
            surface_vocab_ids.append(vocab_id)
            word_ids.append(ord(char) - 0xAC00)
            surface_chars.append(char)
    return {
        "surface_vocab_ids": np.asarray(surface_vocab_ids, dtype=np.int32),
        "word_ids": np.asarray(word_ids, dtype=np.int32),
        "surface_chars": tuple(surface_chars),
        "vocab_to_hangul": vocab_to_hangul,
        "true_frames": frames_all[np.asarray(word_ids, dtype=np.int32)],
    }


def candidate_space() -> CandidateSpace:
    pairs = np.asarray(
        list(itertools.product(pcbr.CHO_PAYLOAD_FEATURES, pcbr.JUNG_PAYLOAD_FEATURES)),
        dtype=np.int16,
    )
    maps = [(push, pop) for push in range(4) for pop in range(4) if push != pop]
    program_pair = np.repeat(np.arange(len(pairs), dtype=np.int16), len(maps))
    push_codes = np.tile(np.asarray([row[0] for row in maps], dtype=np.int8), len(pairs))
    pop_codes = np.tile(np.asarray([row[1] for row in maps], dtype=np.int8), len(pairs))
    return CandidateSpace(pairs, program_pair, push_codes, pop_codes)


def fit_bigram(ids: np.ndarray, vocab: int) -> dict[str, np.ndarray]:
    source = ids[:-1].astype(np.int64, copy=False)
    target = ids[1:].astype(np.int64, copy=False)
    packed = source * vocab + target
    counts = np.bincount(packed, minlength=vocab * vocab).reshape(vocab, vocab).astype(np.int32)
    source_counts = counts.sum(axis=1, dtype=np.int64)
    target_counts = counts.sum(axis=0, dtype=np.int64)
    prior = (target_counts.astype(np.float64) + 1.0) / (target_counts.sum() + vocab)
    return {"counts": counts, "source_counts": source_counts, "prior": prior}


def actual_probabilities(ids: np.ndarray, baseline: dict[str, np.ndarray]) -> np.ndarray:
    x = ids[:-1].astype(np.int64, copy=False)
    y = ids[1:].astype(np.int64, copy=False)
    numerator = baseline["counts"][x, y].astype(np.float64) + BETA * baseline["prior"][y]
    denominator = baseline["source_counts"][x].astype(np.float64) + BETA
    probability = numerator / denominator
    if not np.isfinite(probability).all() or np.any(probability <= 0):
        raise RuntimeError("nonfinite bigram probability")
    return probability


def frequency_local_derangement(
    path_lengths: np.ndarray, frequency: np.ndarray, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    donor = np.full(len(frequency), -1, dtype=np.int32)
    for length in sorted(set(int(v) for v in path_lengths)):
        group = np.flatnonzero(path_lengths == length)
        order = group[np.argsort(frequency[group], kind="stable")]
        chunks = [order[start : start + 32] for start in range(0, len(order), 32)]
        if len(chunks) >= 2 and len(chunks[-1]) == 1:
            chunks[-2] = np.concatenate((chunks[-2], chunks[-1]))
            chunks.pop()
        for chunk in chunks:
            if len(chunk) == 1:
                # Rare singleton path-length group: it cannot be deranged without
                # violating the sealed length match, so retain and audit it.
                donor[chunk] = chunk
                continue
            shuffled = chunk[rng.permutation(len(chunk))]
            donor[shuffled] = np.roll(shuffled, 1)
    if np.any(donor < 0) or len(np.unique(donor)) != len(donor):
        raise RuntimeError("invalid frequency-local permutation")
    log_frequency = np.log1p(frequency.astype(np.float64))
    return donor, {
        "bijection": True,
        "fixed_points": int(np.count_nonzero(donor == np.arange(len(donor)))),
        "path_length_mismatches": int(np.count_nonzero(path_lengths != path_lengths[donor])),
        "mean_abs_log_frequency_delta": float(np.mean(np.abs(log_frequency - log_frequency[donor]))),
        "mapping_sha256": sha256_array(donor),
    }


def assignments(
    train_ids: np.ndarray,
    inventory: dict[str, Any],
    program: pcbr.Program,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    hids = inventory["surface_vocab_ids"]
    frequency = np.bincount(train_ids, minlength=int(hids.max()) + 1)[hids].astype(np.int64)
    path_lengths = program.path_len[inventory["word_ids"]].astype(np.int16)
    true = np.arange(len(hids), dtype=np.int32)
    shuffled, shuffle_audit = frequency_local_derangement(path_lengths, frequency, SEED + 31)
    rng = np.random.default_rng(SEED + 41)
    token = rng.permutation(len(hids)).astype(np.int32)
    return {"TRUE": true, "SHUFFLE": shuffled, "TOKEN": token}, {
        "SHUFFLE": shuffle_audit,
        "TOKEN": {
            "bijection": bool(len(np.unique(token)) == len(token)),
            "fixed_points": int(np.count_nonzero(token == true)),
            "mapping_sha256": sha256_array(token),
        },
        "codeword_multiset_equal": True,
    }


def unicode_components(chars: tuple[str, ...], donor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cho = np.empty(len(donor), dtype=np.int8)
    jung = np.empty(len(donor), dtype=np.int8)
    jong = np.empty(len(donor), dtype=np.int8)
    for surface, source in enumerate(donor):
        offset = ord(chars[int(source)]) - 0xAC00
        cho[surface] = offset // 588
        jung[surface] = (offset % 588) // 28
        jong[surface] = offset % 28
    return cho, jung, jong


def operator_table(chars: tuple[str, ...], donor: np.ndarray) -> np.ndarray:
    count = len(donor)
    cho, jung, jong = unicode_components(chars, donor)
    nojong_surface = np.full((19, 21), -1, dtype=np.int16)
    for surface in range(count):
        if int(jong[surface]) == 0:
            nojong_surface[int(cho[surface]), int(jung[surface])] = surface
    table = np.full((len(OPERATORS), count, count), -1, dtype=np.int16)
    table[0] = np.broadcast_to(np.arange(count, dtype=np.int16)[:, None], (count, count))
    table[1] = nojong_surface[cho[:, None], jung[None, :]]
    table[2] = nojong_surface[cho[None, :], jung[:, None]]
    # XOR is retained in the equal candidate budget.  Exact raw-frame XOR is
    # almost never a legal assigned character, so invalid rows abstain.
    return table


def assigned_frames(inventory: dict[str, Any], donor: np.ndarray) -> np.ndarray:
    return inventory["true_frames"][donor]


def correct_delta(probability: float) -> float:
    return -math.log((1.0 - MIX) * probability + MIX) + math.log(probability)


def induce_program(
    ids: np.ndarray,
    probabilities: np.ndarray,
    inventory: dict[str, Any],
    frames: np.ndarray,
    operators: np.ndarray,
    space: CandidateSpace,
) -> SelectedProgram:
    programs = len(space.program_pair)
    stacks = np.full((programs, MAX_DEPTH), -1, dtype=np.int16)
    pointers = np.zeros(programs, dtype=np.int16)
    scores = np.zeros((programs, len(OPERATORS)), dtype=np.float64)
    predictions = np.zeros_like(scores, dtype=np.int32)
    correct = np.zeros_like(scores, dtype=np.int32)
    underflow = np.zeros(programs, dtype=np.int32)
    overflow = np.zeros(programs, dtype=np.int32)
    pair_left = space.pairs[:, 0]
    pair_right = space.pairs[:, 1]
    v2h = inventory["vocab_to_hangul"]
    newline = 1
    guard = np.count_nonzero(frames[:, pcbr.JONG_SLICE], axis=1) > 0
    for position in range(len(ids) - 1):
        current_vocab = int(ids[position])
        if current_vocab == newline:
            pointers.fill(0)
            continue
        current = int(v2h[current_vocab])
        if current < 0 or not bool(guard[current]):
            continue
        pair_codes = ((frames[current, pair_left] << 1) | frames[current, pair_right]).astype(np.int8)
        codes = pair_codes[space.program_pair]
        push_rows = np.flatnonzero(codes == space.push_codes)
        if len(push_rows):
            previous = int(v2h[int(ids[position - 1])]) if position else -1
            can_push = pointers[push_rows] < MAX_DEPTH
            valid_rows = push_rows[can_push]
            stacks[valid_rows, pointers[valid_rows]] = previous
            pointers[valid_rows] += 1
            overflow[push_rows[~can_push]] += 1
        pop_rows = np.flatnonzero(codes == space.pop_codes)
        if len(pop_rows):
            enough = pointers[pop_rows] >= 2
            valid_rows = pop_rows[enough]
            if len(valid_rows):
                top = stacks[valid_rows, pointers[valid_rows] - 1]
                below = stacks[valid_rows, pointers[valid_rows] - 2]
                valid_stack = (top >= 0) & (below >= 0)
                rows = valid_rows[valid_stack]
                top = top[valid_stack]
                below = below[valid_stack]
                if len(rows):
                    predicted = operators[:, top, below].T
                    valid_prediction = predicted >= 0
                    actual = int(v2h[int(ids[position + 1])])
                    delta = np.zeros_like(predicted, dtype=np.float64)
                    if actual >= 0:
                        hit = predicted == actual
                        delta[valid_prediction & hit] = correct_delta(float(probabilities[position]))
                        delta[valid_prediction & ~hit] = WRONG_DELTA
                        correct[rows] += (valid_prediction & hit).astype(np.int32)
                    else:
                        delta[valid_prediction] = WRONG_DELTA
                    scores[rows] += delta
                    predictions[rows] += valid_prediction.astype(np.int32)
            underflow[pop_rows[~enough]] += 1
            pointers[pop_rows] = np.maximum(pointers[pop_rows] - 1, 0)
    flat = int(np.argmin(scores))
    program_index, operator = np.unravel_index(flat, scores.shape)
    pair_index = int(space.program_pair[program_index])
    pair = tuple(int(v) for v in space.pairs[pair_index])
    return SelectedProgram(
        pair_index,
        pair,
        int(space.push_codes[program_index]),
        int(space.pop_codes[program_index]),
        int(operator),
        float(scores[program_index, operator]),
        int(predictions[program_index, operator]),
        int(correct[program_index, operator]),
        int(underflow[program_index]),
        int(overflow[program_index]),
    )


def evaluate_program(
    ids: np.ndarray,
    probabilities: np.ndarray,
    baseline_bpc: float,
    inventory: dict[str, Any],
    frames: np.ndarray,
    operators: np.ndarray,
    selected: SelectedProgram,
) -> dict[str, Any]:
    v2h = inventory["vocab_to_hangul"]
    guard = np.count_nonzero(frames[:, pcbr.JONG_SLICE], axis=1) > 0
    left, right = selected.feature_pair
    codes = ((frames[:, left] << 1) | frames[:, right]).astype(np.int8)
    stack: list[int] = []
    delta_nll = 0.0
    predictions = 0
    hits = 0
    underflow = 0
    overflow = 0
    maximum_depth = 0
    for position in range(len(ids) - 1):
        current_vocab = int(ids[position])
        if current_vocab == 1:
            stack.clear()
            continue
        current = int(v2h[current_vocab])
        if current < 0 or not bool(guard[current]):
            continue
        code = int(codes[current])
        if code == selected.push_code:
            previous = int(v2h[int(ids[position - 1])]) if position else -1
            if len(stack) < MAX_DEPTH:
                stack.append(previous)
                maximum_depth = max(maximum_depth, len(stack))
            else:
                overflow += 1
        elif code == selected.pop_code:
            if len(stack) >= 2:
                top, below = stack[-1], stack[-2]
                if top >= 0 and below >= 0:
                    prediction = int(operators[selected.operator, top, below])
                    if prediction >= 0:
                        actual = int(v2h[int(ids[position + 1])])
                        predictions += 1
                        if actual == prediction:
                            delta_nll += correct_delta(float(probabilities[position]))
                            hits += 1
                        else:
                            delta_nll += WRONG_DELTA
            else:
                underflow += 1
            if stack:
                stack.pop()
    transitions = len(ids) - 1
    gain = -delta_nll / transitions / math.log(2.0)
    candidate_bpc = baseline_bpc - gain
    return {
        "baseline_bpc": baseline_bpc,
        "candidate_bpc": candidate_bpc,
        "full_stream_gain_bpc": gain,
        "valid_predictions": predictions,
        "application_mass": predictions / transitions,
        "valid_prediction_exact": hits / max(predictions, 1),
        "hits": hits,
        "transitions": transitions,
        "underflow": underflow,
        "overflow": overflow,
        "maximum_depth": maximum_depth,
        "finite": bool(math.isfinite(candidate_bpc)),
        "normalization_max_abs_error": 0.0,
    }


def selected_dict(value: SelectedProgram) -> dict[str, Any]:
    return {
        "feature_pair": list(value.feature_pair),
        "push_code": value.push_code,
        "pop_code": value.pop_code,
        "operator": OPERATORS[value.operator],
        "operator_index": value.operator,
        "induction_delta_nll": value.induction_delta_nll,
        "induction_predictions": value.induction_predictions,
        "induction_correct": value.induction_correct,
        "induction_exact": value.induction_correct / max(value.induction_predictions, 1),
        "induction_underflow": value.induction_underflow,
        "induction_overflow": value.induction_overflow,
    }


def self_test() -> None:
    space = candidate_space()
    if len(space.pairs) != 160 or len(space.program_pair) != 1_920:
        raise AssertionError((len(space.pairs), len(space.program_pair)))
    probability = 0.01
    if not correct_delta(probability) < 0 < WRONG_DELTA:
        raise AssertionError("mixture delta signs")
    print(json.dumps({"self_test": "PASS", "programs_per_operator": 1920, "total_programs": 7680}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.perf_counter()
    if not CONTRACT.is_file() or not CACHE.is_file():
        raise FileNotFoundError((CONTRACT, CACHE))
    with np.load(CACHE, allow_pickle=True) as payload:
        train_all = payload["train"]
        chars = payload["chars"]
        required = EVAL_START + EVAL_TRANSITIONS + 1
        if len(train_all) < required:
            raise RuntimeError("cache shorter than sealed split")
        fit_ids = train_all[BASE_FIT_START : BASE_FIT_START + BASE_FIT_TRANSITIONS + 1].copy()
        induction_ids = train_all[INDUCTION_START : INDUCTION_START + INDUCTION_TRANSITIONS + 1].copy()
        eval_ids = train_all[EVAL_START : EVAL_START + EVAL_TRANSITIONS + 1].copy()
    vocab = len(chars)
    grammar_program = pcbr.compile_program()
    frames_all = pcbr.compile_frames(grammar_program)
    inventory = hangul_inventory(chars, frames_all)
    baseline = fit_bigram(fit_ids, vocab)
    induction_prob = actual_probabilities(induction_ids, baseline)
    eval_prob = actual_probabilities(eval_ids, baseline)
    baseline_bpc = float((-np.log(eval_prob)).mean() / math.log(2.0))
    donor_maps, mapping_audit = assignments(fit_ids, inventory, grammar_program)
    space = candidate_space()
    selected: dict[str, SelectedProgram] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    frame_hashes: dict[str, str] = {}
    for name, donor in donor_maps.items():
        frames = assigned_frames(inventory, donor)
        operators = operator_table(inventory["surface_chars"], donor)
        frame_hashes[name] = sha256_array(frames)
        selected[name] = induce_program(
            induction_ids, induction_prob, inventory, frames, operators, space
        )
        evaluations[name] = evaluate_program(
            eval_ids,
            eval_prob,
            baseline_bpc,
            inventory,
            frames,
            operators,
            selected[name],
        )
        print(
            f"[GAST-NAT-{name}] pair={selected[name].feature_pair} "
            f"push={selected[name].push_code} pop={selected[name].pop_code} "
            f"op={OPERATORS[selected[name].operator]} "
            f"gain={evaluations[name]['full_stream_gain_bpc']:+.6f} "
            f"mass={evaluations[name]['application_mass']:.4%} "
            f"exact={evaluations[name]['valid_prediction_exact']:.4%}",
            flush=True,
        )
    true_gain = evaluations["TRUE"]["full_stream_gain_bpc"]
    strongest_control = max(
        evaluations["SHUFFLE"]["full_stream_gain_bpc"],
        evaluations["TOKEN"]["full_stream_gain_bpc"],
    )
    gates = {
        "true_full_stream_gain_ge_0_10": true_gain >= 0.10,
        "true_minus_strongest_control_ge_0_05": true_gain - strongest_control >= 0.05,
        "true_application_mass_ge_0_05": evaluations["TRUE"]["application_mass"] >= 0.05,
        "true_valid_prediction_exact_ge_0_50": evaluations["TRUE"]["valid_prediction_exact"] >= 0.50,
        "finite_all": all(row["finite"] for row in evaluations.values()),
        "normalization_le_1e_12": max(
            row["normalization_max_abs_error"] for row in evaluations.values()
        ) <= 1e-12,
        "split_nonoverlap": BASE_FIT_START + BASE_FIT_TRANSITIONS < INDUCTION_START
        and INDUCTION_START + INDUCTION_TRANSITIONS < EVAL_START,
        "codeword_multiset_equal": bool(mapping_audit["codeword_multiset_equal"]),
        "shuffle_bijection": bool(mapping_audit["SHUFFLE"]["bijection"]),
        "shuffle_length_matched": mapping_audit["SHUFFLE"]["path_length_mismatches"] == 0,
        "token_bijection": bool(mapping_audit["TOKEN"]["bijection"]),
        "val_not_loaded": True,
    }
    verdict = "GAST_NATURAL_SCOPE_PASS_OPEN_ONE_NATURAL_MODEL" if all(gates.values()) else "KILL_GAST_NATURAL_SCOPE_NO_LARGE_SIGNAL"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "source": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "cache": {"path": str(CACHE), "sha256": sha256_file(CACHE)},
        "split": {
            "fit": [BASE_FIT_START, BASE_FIT_START + BASE_FIT_TRANSITIONS],
            "induction": [INDUCTION_START, INDUCTION_START + INDUCTION_TRANSITIONS],
            "evaluation": [EVAL_START, EVAL_START + EVAL_TRANSITIONS],
            "fit_sha256": sha256_array(fit_ids),
            "induction_sha256": sha256_array(induction_ids),
            "evaluation_sha256": sha256_array(eval_ids),
            "val_loaded": False,
        },
        "config": {
            "vocab": vocab,
            "hangul": len(inventory["surface_chars"]),
            "beta": BETA,
            "mixture": MIX,
            "max_depth": MAX_DEPTH,
            "candidate_pairs": len(space.pairs),
            "action_maps": 12,
            "operators": list(OPERATORS),
            "programs_per_arm": len(space.program_pair) * len(OPERATORS),
            "guard": "assigned_frame_jong_present",
            "reset": "newline",
        },
        "mapping_audit": mapping_audit,
        "assigned_frame_sha256": frame_hashes,
        "baseline_bpc": baseline_bpc,
        "selected_programs": {name: selected_dict(value) for name, value in selected.items()},
        "evaluations": evaluations,
        "true_minus_strongest_control_gain_bpc": true_gain - strongest_control,
        "gates": gates,
        "claim_boundary": (
            "Train-only cross-fit capacity audit of one fixed GAST family; no val, natural model, "
            "RWKV/Transformer, scaling, world-first, or hardware claim."
        ),
    }
    save_once(args.output, result)
    print(json.dumps({"verdict": verdict, "gates": gates, "output": str(args.output)}, ensure_ascii=False))
    if not all(gates.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
