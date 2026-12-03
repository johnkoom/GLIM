#!/usr/bin/env python3
"""One sealed synthetic causal gate for the GLIM Attribute-Stack Transducer.

The learner receives no PUSH/POP/query/source labels.  It selects a tiny
phase-bit program only by whole-stream next-symbol likelihood.  Runtime values
are raw GLIM58 attributes held in a LIFO stack; output is one normalized joint
distribution over legal Hangul candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_LOCAL as pcbr


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_GAST_ONE_SYNTHETIC_CONTRACT_2026-08-27.md"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_GAST_ONE_SYNTHETIC_RESULT_2026-08-27.json"
SCHEMA = "GLIM4_02_GAST_ONE_SYNTHETIC_V1"
SEED = 4_027_082_701
TRAIN_SAMPLES = 256
TEST_SAMPLES = 256
MARKERS_PER_SPLIT = 10
TRAIN_DEPTHS = (1, 2, 3)
TEST_DEPTHS = (4, 5, 6, 7)
ENERGY_SCALE = 2.0
STACK_MIX = 0.99
TASK_VOCAB = 65  # 64 legal payload candidates plus one aggregate non-payload class.
BASE_NLL = math.log(TASK_VOCAB)
FALSE_POP_DELTA = -math.log(1.0 - STACK_MIX)
OPERATORS = (
    "TOP",
    "TOP_CHO_BELOW_JUNG",
    "BELOW_CHO_TOP_JUNG",
    "XOR",
)


@dataclass(frozen=True)
class StackMarkerPool:
    hidden_features: tuple[int, int]
    path_length: int
    train: np.ndarray
    test: np.ndarray
    counts: tuple[int, int, int, int]


@dataclass(frozen=True)
class Blueprint:
    payloads: np.ndarray
    push_variants: np.ndarray
    push_noop_categories: np.ndarray
    push_noop_variants: np.ndarray
    pop_variants: np.ndarray
    pop_noop_categories: np.ndarray
    pop_noop_variants: np.ndarray


@dataclass(frozen=True)
class Sample:
    ids: np.ndarray
    query_positions: np.ndarray
    target_indices: np.ndarray
    depth: int
    blueprint: Blueprint


@dataclass(frozen=True)
class LearnedProgram:
    feature_pair: tuple[int, int]
    push_code: int
    pop_code: int
    operator: int
    train_delta_nll: float
    false_pop_events: int
    valid_target_pop_events: int
    underflow_events: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest().upper()


def canonical_sample_sha(samples: Iterable[Sample]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(np.asarray(sample.ids, dtype=np.int32).tobytes())
        digest.update(np.asarray(sample.query_positions, dtype=np.int16).tobytes())
        digest.update(np.asarray(sample.target_indices, dtype=np.int16).tobytes())
    return digest.hexdigest().upper()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def discover_stack_marker_pool(
    program: pcbr.Program,
    frames: np.ndarray,
    excluded: set[int],
) -> StackMarkerPool:
    """Find four non-final-empty marker families sharing a hidden two-bit rule."""
    nonempty_jong = np.count_nonzero(frames[:, pcbr.JONG_SLICE], axis=1) > 0
    best: tuple[int, int, int, int, tuple[int, int, int, int]] | None = None
    best_groups: list[np.ndarray] | None = None
    needed = 2 * MARKERS_PER_SPLIT
    for path_length in sorted(set(int(v) for v in program.path_len[: pcbr.LEGAL_HANGUL])):
        eligible = np.flatnonzero(
            (program.path_len[: pcbr.LEGAL_HANGUL] == path_length) & nonempty_jong
        ).astype(np.int32)
        if excluded:
            eligible = eligible[~np.isin(eligible, np.fromiter(excluded, dtype=np.int32))]
        if len(eligible) < 4 * needed:
            continue
        for left, right in itertools.combinations(pcbr.CANDIDATE_FEATURES, 2):
            codes = ((frames[eligible, left] << 1) | frames[eligible, right]).astype(np.int8)
            groups = [eligible[codes == code] for code in range(4)]
            counts = tuple(int(len(group)) for group in groups)
            if min(counts) < needed:
                continue
            key = (min(counts), -max(counts), -path_length, -(left * pcbr.FRAME_BITS + right), counts)
            if best is None or key > best:
                best = key
                best_groups = groups
                best_pair = (left, right)
                best_length = path_length
    if best is None or best_groups is None:
        raise RuntimeError("no balanced nonempty-jong marker pool")
    rng = np.random.default_rng(SEED + 11)
    train = np.empty((4, MARKERS_PER_SPLIT), dtype=np.int32)
    test = np.empty_like(train)
    for code, group in enumerate(best_groups):
        chosen = group[rng.permutation(len(group))[: 2 * MARKERS_PER_SPLIT]]
        train[code] = chosen[:MARKERS_PER_SPLIT]
        test[code] = chosen[MARKERS_PER_SPLIT:]
    return StackMarkerPool(
        hidden_features=best_pair,
        path_length=best_length,
        train=train,
        test=test,
        counts=best[4],
    )


def choose_payload_stack(depth: int, heldout: bool, rng: np.random.Generator) -> np.ndarray:
    entries = [int(rng.integers(64))]
    for _ in range(depth):
        below_jung = entries[-1] % len(pcbr.JUNGS)
        choices = [
            cho
            for cho in range(len(pcbr.CHOS))
            if pcbr.is_heldout(cho, below_jung) is heldout
        ]
        cho = int(choices[int(rng.integers(len(choices)))])
        jung = int(rng.integers(len(pcbr.JUNGS)))
        entries.append(cho * len(pcbr.JUNGS) + jung)
    return np.asarray(entries, dtype=np.int16)


def make_blueprints(count: int, depths: tuple[int, ...], heldout: bool, seed: int) -> list[Blueprint]:
    rng = np.random.default_rng(seed)
    rows: list[Blueprint] = []
    for index in range(count):
        depth = depths[index % len(depths)]
        payloads = choose_payload_stack(depth, heldout, rng)
        push_variants = rng.integers(0, MARKERS_PER_SPLIT, size=depth + 1, dtype=np.int16)
        pop_variants = rng.integers(0, MARKERS_PER_SPLIT, size=depth, dtype=np.int16)
        push_noop_categories = rng.integers(2, 4, size=depth + 1, dtype=np.int8)
        push_noop_variants = rng.integers(0, MARKERS_PER_SPLIT, size=depth + 1, dtype=np.int16)
        pop_noop_categories = rng.integers(2, 4, size=depth, dtype=np.int8)
        pop_noop_variants = rng.integers(0, MARKERS_PER_SPLIT, size=depth, dtype=np.int16)
        rows.append(
            Blueprint(
                payloads,
                push_variants,
                push_noop_categories,
                push_noop_variants,
                pop_variants,
                pop_noop_categories,
                pop_noop_variants,
            )
        )
    return rows


def build_sample(
    blueprint: Blueprint,
    markers: np.ndarray,
    grid_flat: np.ndarray,
    *,
    marker_swap: bool = False,
    payload_swap: bool = False,
) -> Sample:
    payloads = blueprint.payloads.copy()
    if payload_swap and len(payloads) >= 3:
        payloads[-1], payloads[-2] = payloads[-2], payloads[-1]
    sequence: list[int] = []
    query_positions: list[int] = []
    targets: list[int] = []
    push_category = 1 if marker_swap else 0
    pop_category = 0 if marker_swap else 1
    for position, payload_index in enumerate(payloads):
        sequence.append(int(grid_flat[int(payload_index)]))
        sequence.append(int(markers[push_category, int(blueprint.push_variants[position])]))
        sequence.append(
            int(
                markers[
                    int(blueprint.push_noop_categories[position]),
                    int(blueprint.push_noop_variants[position]),
                ]
            )
        )
    for offset in range(len(payloads) - 1, 0, -1):
        pop_position = len(payloads) - 1 - offset
        sequence.append(
            int(
                markers[
                    int(blueprint.pop_noop_categories[pop_position]),
                    int(blueprint.pop_noop_variants[pop_position]),
                ]
            )
        )
        sequence.append(int(markers[pop_category, int(blueprint.pop_variants[pop_position])]))
        query_positions.append(len(sequence) - 1)
        top = int(payloads[offset])
        below = int(payloads[offset - 1])
        target = (top // len(pcbr.JUNGS)) * len(pcbr.JUNGS) + (below % len(pcbr.JUNGS))
        targets.append(target)
        sequence.append(int(grid_flat[target]))
    return Sample(
        ids=np.asarray(sequence, dtype=np.int32),
        query_positions=np.asarray(query_positions, dtype=np.int16),
        target_indices=np.asarray(targets, dtype=np.int16),
        depth=len(payloads) - 1,
        blueprint=blueprint,
    )


def build_samples(
    blueprints: list[Blueprint],
    markers: np.ndarray,
    grid_flat: np.ndarray,
    *,
    marker_swap: bool = False,
    payload_swap: bool = False,
) -> list[Sample]:
    return [
        build_sample(
            row,
            markers,
            grid_flat,
            marker_swap=marker_swap,
            payload_swap=payload_swap,
        )
        for row in blueprints
    ]


def make_operator_predictions(candidate_frames: np.ndarray) -> np.ndarray:
    top = candidate_frames[:, None, :]
    below = candidate_frames[None, :, :]
    shape = (len(candidate_frames), len(candidate_frames), pcbr.FRAME_BITS)
    predictions = np.empty((len(OPERATORS),) + shape, dtype=np.uint8)
    predictions[0] = np.broadcast_to(top, shape)
    predictions[1, :, :, pcbr.CHO_SLICE] = np.broadcast_to(top[..., pcbr.CHO_SLICE], shape[:2] + (21,))
    predictions[1, :, :, pcbr.JUNG_SLICE] = np.broadcast_to(below[..., pcbr.JUNG_SLICE], shape[:2] + (14,))
    predictions[1, :, :, pcbr.JONG_SLICE] = 0
    predictions[2, :, :, pcbr.CHO_SLICE] = np.broadcast_to(below[..., pcbr.CHO_SLICE], shape[:2] + (21,))
    predictions[2, :, :, pcbr.JUNG_SLICE] = np.broadcast_to(top[..., pcbr.JUNG_SLICE], shape[:2] + (14,))
    predictions[2, :, :, pcbr.JONG_SLICE] = 0
    predictions[3] = np.bitwise_xor(top, below)
    return predictions


def build_nll_tables(candidate_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    predictions = make_operator_predictions(candidate_frames)
    distances = np.count_nonzero(
        predictions[..., None, :] != candidate_frames[None, None, None, :, :], axis=-1
    ).astype(np.float64)
    logits = -ENERGY_SCALE * distances
    maximum = logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits - maximum)
    softmax = exp / exp.sum(axis=-1, keepdims=True)
    residual = (1.0 - STACK_MIX) / TASK_VOCAB
    probabilities = STACK_MIX * softmax + residual
    nll = -np.log(probabilities)
    argmax = np.argmax(logits, axis=-1).astype(np.int16)
    mass_error = abs(float((STACK_MIX * softmax.sum(axis=-1) + (1.0 - STACK_MIX)).max()) - 1.0)
    return nll, argmax, mass_error


def payload_lookup(grid_flat: np.ndarray) -> np.ndarray:
    lookup = np.full(pcbr.LEGAL_HANGUL, -1, dtype=np.int16)
    lookup[grid_flat] = np.arange(len(grid_flat), dtype=np.int16)
    return lookup


def mapped_features(mapping: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = frames[mapping[: pcbr.LEGAL_HANGUL]]
    guard = np.count_nonzero(features[:, pcbr.JONG_SLICE], axis=1) > 0
    return features, guard


def score_action_program(
    samples: list[Sample],
    code_by_id: np.ndarray,
    guard_by_id: np.ndarray,
    push_code: int,
    pop_code: int,
    nll_tables: np.ndarray,
    lookup: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    deltas = np.zeros(len(OPERATORS), dtype=np.float64)
    false_pop = 0
    valid_target_pop = 0
    underflow = 0
    for sample in samples:
        stack: list[int] = []
        ids = sample.ids
        for position in range(len(ids) - 1):
            current = int(ids[position])
            if not bool(guard_by_id[current]):
                continue
            code = int(code_by_id[current])
            if code == push_code:
                previous = int(lookup[int(ids[position - 1])]) if position else -1
                stack.append(previous)
            elif code == pop_code:
                actual = int(lookup[int(ids[position + 1])])
                if actual >= 0 and len(stack) >= 2 and stack[-1] >= 0 and stack[-2] >= 0:
                    top, below = stack[-1], stack[-2]
                    deltas += nll_tables[:, top, below, actual] - BASE_NLL
                    valid_target_pop += 1
                elif actual < 0:
                    deltas += FALSE_POP_DELTA
                    false_pop += 1
                else:
                    underflow += 1
                if stack:
                    stack.pop()
    return deltas, false_pop, valid_target_pop, underflow


def learn_program(
    samples: list[Sample],
    mapping: np.ndarray,
    frames: np.ndarray,
    nll_tables: np.ndarray,
    lookup: np.ndarray,
) -> LearnedProgram:
    features, guard = mapped_features(mapping, frames)
    best: tuple[tuple[float, int, int, int, int, int], LearnedProgram] | None = None
    for left, right in itertools.combinations(pcbr.CANDIDATE_FEATURES, 2):
        code = ((features[:, left] << 1) | features[:, right]).astype(np.int8)
        for push_code in range(4):
            for pop_code in range(4):
                if push_code == pop_code:
                    continue
                deltas, false_pop, valid_pop, underflow = score_action_program(
                    samples, code, guard, push_code, pop_code, nll_tables, lookup
                )
                for operator, delta in enumerate(deltas):
                    rank = (
                        float(delta),
                        false_pop,
                        underflow,
                        left,
                        right,
                        push_code * 4 + pop_code,
                        operator,
                    )
                    candidate = LearnedProgram(
                        (left, right),
                        push_code,
                        pop_code,
                        operator,
                        float(delta),
                        false_pop,
                        valid_pop,
                        underflow,
                    )
                    if best is None or rank < best[0]:
                        best = (rank, candidate)
    if best is None:
        raise RuntimeError("empty GAST program search")
    return best[1]


def evaluate_program(
    samples: list[Sample],
    learned: LearnedProgram,
    mapping: np.ndarray,
    frames: np.ndarray,
    nll_tables: np.ndarray,
    argmax_tables: np.ndarray,
    lookup: np.ndarray,
    *,
    behavior: str = "STACK",
) -> dict[str, Any]:
    features, guard = mapped_features(mapping, frames)
    left, right = learned.feature_pair
    code = ((features[:, left] << 1) | features[:, right]).astype(np.int8)
    total_nll = 0.0
    correct = 0
    queries = 0
    underflow = 0
    maximum_depth = 0
    by_depth: dict[int, dict[str, float]] = {}
    query_sets = {id(sample): set(int(v) for v in sample.query_positions) for sample in samples}
    for sample in samples:
        memory: list[int] = []
        query_set = query_sets[id(sample)]
        target_cursor = 0
        depth_nll = 0.0
        depth_correct = 0
        for position in range(len(sample.ids) - 1):
            current = int(sample.ids[position])
            is_query = position in query_set
            query_accounted = False
            action = -1
            if bool(guard[current]):
                action = int(code[current])
            if action == learned.push_code:
                if behavior != "ZERO_PUSH":
                    previous = int(lookup[int(sample.ids[position - 1])]) if position else -1
                    memory.append(previous)
                    maximum_depth = max(maximum_depth, len(memory))
            elif action == learned.pop_code:
                valid = len(memory) >= 2
                if behavior == "ZERO_POP":
                    valid = False
                if behavior == "FIFO" and valid:
                    top, below = memory[0], memory[1]
                elif valid:
                    top, below = memory[-1], memory[-2]
                else:
                    top = below = -1
                if is_query:
                    actual = int(sample.target_indices[target_cursor])
                    target_cursor += 1
                    if valid and top >= 0 and below >= 0:
                        nll = float(nll_tables[learned.operator, top, below, actual])
                        prediction = int(argmax_tables[learned.operator, top, below])
                    else:
                        nll = BASE_NLL
                        prediction = -1
                        underflow += 1
                    total_nll += nll
                    depth_nll += nll
                    correct += int(prediction == actual)
                    depth_correct += int(prediction == actual)
                    queries += 1
                    query_accounted = True
                if behavior != "ZERO_POP" and memory:
                    if behavior == "FIFO":
                        memory.pop(0)
                    else:
                        memory.pop()
            if is_query and not query_accounted:
                actual = int(sample.target_indices[target_cursor])
                del actual
                target_cursor += 1
                total_nll += BASE_NLL
                depth_nll += BASE_NLL
                queries += 1
        if target_cursor != len(sample.target_indices):
            raise AssertionError((target_cursor, len(sample.target_indices)))
        bucket = by_depth.setdefault(sample.depth, {"nll": 0.0, "correct": 0.0, "queries": 0.0})
        bucket["nll"] += depth_nll
        bucket["correct"] += depth_correct
        bucket["queries"] += len(sample.target_indices)
    metrics_by_depth = {
        str(depth): {
            "target_bpc": row["nll"] / row["queries"] / math.log(2.0),
            "exact": row["correct"] / row["queries"],
            "queries": int(row["queries"]),
        }
        for depth, row in sorted(by_depth.items())
    }
    return {
        "target_bpc": total_nll / queries / math.log(2.0),
        "exact": correct / queries,
        "queries": queries,
        "underflow_queries": underflow,
        "maximum_depth": maximum_depth,
        "by_depth": metrics_by_depth,
        "finite": bool(math.isfinite(total_nll)),
    }


def program_dict(value: LearnedProgram) -> dict[str, Any]:
    return {
        "feature_pair": list(value.feature_pair),
        "push_code": value.push_code,
        "pop_code": value.pop_code,
        "operator": OPERATORS[value.operator],
        "operator_index": value.operator,
        "train_delta_nll": value.train_delta_nll,
        "false_pop_events": value.false_pop_events,
        "valid_target_pop_events": value.valid_target_pop_events,
        "underflow_events": value.underflow_events,
    }


def self_test() -> None:
    program = pcbr.compile_program()
    frames = pcbr.compile_frames(program)
    grid, _ = pcbr.target_grid()
    grid_flat = grid.ravel()
    pool = discover_stack_marker_pool(program, frames, set(int(v) for v in grid_flat))
    blueprints = make_blueprints(8, TRAIN_DEPTHS, False, SEED + 21)
    samples = build_samples(blueprints, pool.train, grid_flat)
    true_mapping = np.arange(pcbr.LEGAL_WORDS, dtype=np.int32)
    candidate_frames = pcbr.mapped_frames(grid_flat, true_mapping, frames)
    nll, argmax, mass_error = build_nll_tables(candidate_frames)
    known = LearnedProgram(pool.hidden_features, 0, 1, 1, 0.0, 0, 0, 0)
    metrics = evaluate_program(samples, known, true_mapping, frames, nll, argmax, payload_lookup(grid_flat))
    if metrics["exact"] != 1.0 or mass_error > 1e-12:
        raise AssertionError((metrics, mass_error))
    print(json.dumps({"self_test": "PASS", "pair": pool.hidden_features, "metrics": metrics}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.perf_counter()
    if not CONTRACT.is_file():
        raise FileNotFoundError(CONTRACT)
    program = pcbr.compile_program()
    frames = pcbr.compile_frames(program)
    grid, _ = pcbr.target_grid()
    grid_flat = grid.ravel().astype(np.int32)
    lookup = payload_lookup(grid_flat)
    pool = discover_stack_marker_pool(program, frames, set(int(v) for v in grid_flat))
    train_blueprints = make_blueprints(TRAIN_SAMPLES, TRAIN_DEPTHS, False, SEED + 101)
    test_blueprints = make_blueprints(TEST_SAMPLES, TEST_DEPTHS, True, SEED + 202)
    train = build_samples(train_blueprints, pool.train, grid_flat)
    test = build_samples(test_blueprints, pool.test, grid_flat)
    test_marker_swap = build_samples(test_blueprints, pool.test, grid_flat, marker_swap=True)
    test_payload_swap = build_samples(test_blueprints, pool.test, grid_flat, payload_swap=True)

    true_mapping = np.arange(pcbr.LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_audit = pcbr.matched_derangement(program, SEED + 303)
    token_mapping, token_audit = pcbr.full_random_mapping(SEED + 404)
    mappings = {
        "TRUE_GAST": true_mapping,
        "SHUFFLE_GAST": shuffle_mapping,
        "TOKEN_GAST": token_mapping,
    }

    learned: dict[str, LearnedProgram] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    arm_tables: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for name, mapping in mappings.items():
        candidate_frames = pcbr.mapped_frames(grid_flat, mapping, frames)
        nll_tables, argmax_tables, mass_error = build_nll_tables(candidate_frames)
        arm_tables[name] = (nll_tables, argmax_tables, mass_error)
        learned[name] = learn_program(train, mapping, frames, nll_tables, lookup)
        evaluations[name] = evaluate_program(
            test,
            learned[name],
            mapping,
            frames,
            nll_tables,
            argmax_tables,
            lookup,
        )
        print(
            f"[GAST-{name}] pair={learned[name].feature_pair} "
            f"push={learned[name].push_code} pop={learned[name].pop_code} "
            f"op={OPERATORS[learned[name].operator]} "
            f"BPC={evaluations[name]['target_bpc']:.6f} exact={evaluations[name]['exact']:.4f}",
            flush=True,
        )

    true_nll, true_argmax, true_mass = arm_tables["TRUE_GAST"]
    true_program = learned["TRUE_GAST"]
    evaluations["TRUE_NO_STACK"] = evaluate_program(
        test, true_program, true_mapping, frames, true_nll, true_argmax, lookup, behavior="ZERO_PUSH"
    )
    evaluations["TRUE_FIFO"] = evaluate_program(
        test, true_program, true_mapping, frames, true_nll, true_argmax, lookup, behavior="FIFO"
    )
    causal = {
        "ZERO_PUSH": evaluations["TRUE_NO_STACK"],
        "ZERO_POP": evaluate_program(
            test, true_program, true_mapping, frames, true_nll, true_argmax, lookup, behavior="ZERO_POP"
        ),
        "REVERSE_STACK": evaluations["TRUE_FIFO"],
        "MARKER_PERMUTE": evaluate_program(
            test_marker_swap, true_program, true_mapping, frames, true_nll, true_argmax, lookup
        ),
        "PAYLOAD_SWAP": evaluate_program(
            test_payload_swap, true_program, true_mapping, frames, true_nll, true_argmax, lookup
        ),
    }

    truth = evaluations["TRUE_GAST"]
    controls = ("SHUFFLE_GAST", "TOKEN_GAST", "TRUE_NO_STACK", "TRUE_FIFO")
    margins = {name: evaluations[name]["target_bpc"] - truth["target_bpc"] for name in controls}
    causal_worsening = {
        name: row["target_bpc"] - truth["target_bpc"]
        for name, row in causal.items()
        if name != "PAYLOAD_SWAP"
    }
    gates = {
        "true_exact_ge_0_90": truth["exact"] >= 0.90,
        "all_control_bpc_margins_ge_1": min(margins.values()) >= 1.0,
        "every_test_depth_exact_ge_0_85": min(
            row["exact"] for row in truth["by_depth"].values()
        ) >= 0.85,
        "zero_push_worsening_ge_2": causal_worsening["ZERO_PUSH"] >= 2.0,
        "zero_pop_worsening_ge_2": causal_worsening["ZERO_POP"] >= 2.0,
        "reverse_stack_worsening_ge_2": causal_worsening["REVERSE_STACK"] >= 2.0,
        "marker_permute_worsening_ge_2": causal_worsening["MARKER_PERMUTE"] >= 2.0,
        "payload_swap_exact_ge_0_95": causal["PAYLOAD_SWAP"]["exact"] >= 0.95,
        "true_program_recovers_hidden_pair": set(true_program.feature_pair) == set(pool.hidden_features),
        "true_program_recovers_actions": true_program.push_code == 0 and true_program.pop_code == 1,
        "true_program_recovers_operator": true_program.operator == 1,
        "finite_all": all(row["finite"] for row in evaluations.values())
        and all(row["finite"] for row in causal.values()),
        "true_underflow_zero": truth["underflow_queries"] == 0,
        "true_max_depth_exact": truth["maximum_depth"] == max(TEST_DEPTHS) + 1,
        "legal_mass_error_le_1e_9": max(row[2] for row in arm_tables.values()) <= 1e-9,
        "marker_train_test_disjoint": len(set(pool.train.ravel()) & set(pool.test.ravel())) == 0,
        "sample_hashes_disjoint": canonical_sample_sha(train) != canonical_sample_sha(test),
        "heldout_targets_only": all(
            pcbr.is_heldout(int(target) // len(pcbr.JUNGS), int(target) % len(pcbr.JUNGS))
            for sample in test
            for target in sample.target_indices
        ),
    }
    verdict = "GAST_SYNTHETIC_CAUSAL_PASS_OPEN_POST_AUDIT" if all(gates.values()) else "KILL_GAST_SYNTHETIC_CAUSAL_FAIL"
    payload = {
        "schema": SCHEMA,
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "contract": {"path": str(CONTRACT), "sha256": sha256_file(CONTRACT)},
        "source": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "data": {
            "train_samples": len(train),
            "test_samples": len(test),
            "train_depths": list(TRAIN_DEPTHS),
            "test_depths": list(TEST_DEPTHS),
            "train_sha256": canonical_sample_sha(train),
            "test_sha256": canonical_sample_sha(test),
            "payload_grid_sha256": sha256_array(grid_flat),
            "marker_hidden_features": list(pool.hidden_features),
            "marker_path_length": pool.path_length,
            "marker_counts": list(pool.counts),
            "marker_train_sha256": sha256_array(pool.train),
            "marker_test_sha256": sha256_array(pool.test),
        },
        "controls": {
            "shuffle": shuffle_audit,
            "token": token_audit,
            "same_candidate_feature_pairs": True,
            "same_action_maps": True,
            "same_operator_set": list(OPERATORS),
            "same_runtime_stack_budget": True,
        },
        "learned_programs": {name: program_dict(value) for name, value in learned.items()},
        "evaluations": evaluations,
        "causal": causal,
        "control_minus_true_target_bpc": margins,
        "causal_worsening_target_bpc": causal_worsening,
        "gates": gates,
        "claim_boundary": (
            "One nested synthetic mechanism gate. No natural-language, RWKV, Transformer, "
            "world-first, hardware-efficiency, or scaling claim."
        ),
    }
    save_once(args.output, payload)
    print(json.dumps({"verdict": verdict, "gates": gates, "output": str(args.output)}, ensure_ascii=False))
    if not all(gates.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
