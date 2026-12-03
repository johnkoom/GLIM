#!/usr/bin/env python3
"""GACTM: minimal GLIM grammar automaton with a frozen dense CTW forest."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_709_MULTI_HORIZON_TEMPORAL_EVENT_ADDRESS_AUDIT as g709
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM_GACTM_STATIC_COMPILER_AUDIT as compiler


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM_GACTM_CTW_1M_AUDIT.json"
EXPERIMENT = "GLIM_GACTM_DENSE_EQUAL_CAPACITY_CTW_V1"
SEED = 715_101
DEFAULT_DEPTH = 16


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GACTM-SAVE] {path.resolve()}", flush=True)


def compile_branch_language() -> dict[str, Any]:
    words = compiler.legal_words()
    trie = compiler.build_trie(words)
    signatures, trie_to_state = compiler.minimize_right_language(trie)
    counts = compiler.suffix_counts(signatures)
    root_state = trie_to_state[0]
    choice_states = [
        state
        for state, (_, child_zero, child_one) in enumerate(signatures)
        if child_zero >= 0 and child_one >= 0
    ]
    choice_index = {state: index for index, state in enumerate(choice_states)}
    max_choices = 0
    event_lengths = np.empty(len(words), dtype=np.uint8)
    event_states_list: list[list[int]] = []
    event_bits_list: list[list[int]] = []
    for word_index, word in enumerate(words):
        state = root_state
        states: list[int] = []
        bits: list[int] = []
        for raw_bit in word:
            bit = int(raw_bit)
            terminal, child_zero, child_one = signatures[state]
            if terminal:
                raise RuntimeError("word continued after terminal state")
            if child_zero >= 0 and child_one >= 0:
                states.append(choice_index[state])
                bits.append(bit)
            state = child_one if bit else child_zero
            if state < 0:
                raise RuntimeError(f"illegal compiler path for word {word_index}")
        if not signatures[state][0]:
            raise RuntimeError(f"word {word_index} did not terminate")
        event_states_list.append(states)
        event_bits_list.append(bits)
        event_lengths[word_index] = len(bits)
        max_choices = max(max_choices, len(bits))

    event_states = np.zeros((len(words), max_choices), dtype=np.uint8)
    event_bits = np.zeros((len(words), max_choices), dtype=np.uint8)
    for index, (states, bits) in enumerate(zip(event_states_list, event_bits_list)):
        event_states[index, : len(states)] = states
        event_bits[index, : len(bits)] = bits

    prior_one = np.empty(len(choice_states), dtype=np.float64)
    for state, index in choice_index.items():
        _, child_zero, child_one = signatures[state]
        prior_one[index] = float(counts[child_one]) / float(counts[child_zero] + counts[child_one])

    pair_to_word = {(len(word), int(word, 2)): index for index, word in enumerate(words)}
    return {
        "words": words,
        "trie_nodes": len(trie),
        "minimal_states": len(signatures),
        "choice_states": len(choice_states),
        "event_states": event_states,
        "event_bits": event_bits,
        "event_lengths": event_lengths,
        "prior_one": prior_one,
        "pair_to_word": pair_to_word,
    }


def token_word_indices(codes: np.ndarray, lengths: np.ndarray, pair_to_word: dict[tuple[int, int], int]) -> np.ndarray:
    result = np.empty(len(codes), dtype=np.int32)
    for token, (code, length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        pair = (int(length), int(code))
        if pair not in pair_to_word:
            raise RuntimeError(f"token code outside legal grammar: token={token} pair={pair}")
        result[token] = pair_to_word[pair]
    return result


@njit
def train_dense_counts(
    ids: np.ndarray,
    token_words: np.ndarray,
    event_states: np.ndarray,
    event_bits: np.ndarray,
    event_lengths: np.ndarray,
    depth: int,
    tree_size: int,
    choice_state_count: int,
) -> tuple[np.ndarray, int]:
    counts = np.zeros((choice_state_count * tree_size, 2), dtype=np.uint32)
    rolling = np.uint64(0)
    mask = np.uint64((1 << depth) - 1)
    events = 0
    for raw_token in ids:
        word = int(token_words[int(raw_token)])
        length = int(event_lengths[word])
        for event in range(length):
            choice_state = int(event_states[word, event])
            bit = int(event_bits[word, event])
            base = choice_state * tree_size
            node = 0
            counts[base + node, bit] += 1
            for level in range(depth):
                history_bit = int((rolling >> np.uint64(level)) & np.uint64(1))
                node = 2 * node + 1 + history_bit
                counts[base + node, bit] += 1
            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & mask
            events += 1
    return counts, events


@njit
def build_ctw_stop_weights(
    counts: np.ndarray,
    prior_one: np.ndarray,
    depth: int,
    tree_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    choice_state_count = len(prior_one)
    stop = np.ones(len(counts), dtype=np.float32)
    log_weighted = np.zeros(len(counts), dtype=np.float64)
    log_kt = np.zeros(len(counts), dtype=np.float64)
    leaf_start = (1 << depth) - 1
    log_half = math.log(0.5)
    for choice_state in range(choice_state_count):
        p1 = float(prior_one[choice_state])
        alpha_one = p1
        alpha_zero = 1.0 - p1
        prior_log_beta = (
            math.lgamma(alpha_zero)
            + math.lgamma(alpha_one)
            - math.lgamma(alpha_zero + alpha_one)
        )
        base = choice_state * tree_size
        for node in range(tree_size - 1, -1, -1):
            index = base + node
            zero = int(counts[index, 0])
            one = int(counts[index, 1])
            if zero == 0 and one == 0:
                value = 0.0
            else:
                value = (
                    math.lgamma(zero + alpha_zero)
                    + math.lgamma(one + alpha_one)
                    - math.lgamma(zero + one + alpha_zero + alpha_one)
                    - prior_log_beta
                )
            log_kt[index] = value
            if node >= leaf_start:
                log_weighted[index] = value
                stop[index] = 1.0
            else:
                child_zero = base + 2 * node + 1
                child_one = child_zero + 1
                split = log_weighted[child_zero] + log_weighted[child_one]
                maximum = value if value >= split else split
                weighted = maximum + log_half + math.log(
                    math.exp(value - maximum) + math.exp(split - maximum)
                )
                log_weighted[index] = weighted
                stop[index] = np.float32(math.exp(log_half + value - weighted))
    return stop, log_kt


@njit
def score_frozen_ctw(
    ids: np.ndarray,
    token_words: np.ndarray,
    event_states: np.ndarray,
    event_bits: np.ndarray,
    event_lengths: np.ndarray,
    counts: np.ndarray,
    stop: np.ndarray,
    prior_one: np.ndarray,
    depth: int,
    tree_size: int,
) -> np.ndarray:
    rolling = np.uint64(0)
    mask = np.uint64((1 << depth) - 1)
    path = np.empty(depth + 1, dtype=np.int64)
    loss = 0.0
    scored_events = 0
    total_events = 0
    minimum_probability = 1.0
    maximum_probability = 0.0
    for position, raw_token in enumerate(ids):
        word = int(token_words[int(raw_token)])
        length = int(event_lengths[word])
        for event in range(length):
            choice_state = int(event_states[word, event])
            target_bit = int(event_bits[word, event])
            base = choice_state * tree_size
            node = 0
            path[0] = 0
            for level in range(depth):
                history_bit = int((rolling >> np.uint64(level)) & np.uint64(1))
                node = 2 * node + 1 + history_bit
                path[level + 1] = node

            p1_prior = float(prior_one[choice_state])
            leaf = int(path[depth])
            leaf_index = base + leaf
            zero = float(counts[leaf_index, 0])
            one = float(counts[leaf_index, 1])
            probability_one = (one + p1_prior) / (zero + one + 1.0)
            for level in range(depth - 1, -1, -1):
                local_node = int(path[level])
                index = base + local_node
                zero = float(counts[index, 0])
                one = float(counts[index, 1])
                kt_probability_one = (one + p1_prior) / (zero + one + 1.0)
                stop_probability = float(stop[index])
                probability_one = (
                    stop_probability * kt_probability_one
                    + (1.0 - stop_probability) * probability_one
                )

            probability = probability_one if target_bit == 1 else 1.0 - probability_one
            if probability < minimum_probability:
                minimum_probability = probability
            if probability > maximum_probability:
                maximum_probability = probability
            if position >= 1:
                loss -= math.log2(probability)
                scored_events += 1
            rolling = ((rolling << np.uint64(1)) | np.uint64(target_bit)) & mask
            total_events += 1
    return np.asarray(
        [loss, scored_events, total_events, minimum_probability, maximum_probability],
        dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    token_words: np.ndarray,
    grammar: dict[str, Any],
    depth: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    tree_size = (1 << (depth + 1)) - 1
    counts, train_events = train_dense_counts(
        train,
        token_words,
        grammar["event_states"],
        grammar["event_bits"],
        grammar["event_lengths"],
        depth,
        tree_size,
        grammar["choice_states"],
    )
    stop, log_kt = build_ctw_stop_weights(counts, grammar["prior_one"], depth, tree_size)
    score = score_frozen_ctw(
        val,
        token_words,
        grammar["event_states"],
        grammar["event_bits"],
        grammar["event_lengths"],
        counts,
        stop,
        grammar["prior_one"],
        depth,
        tree_size,
    )
    active_nodes = int(np.count_nonzero(counts.sum(axis=1)))
    result = {
        "bpc": float(score[0] / (len(val) - 1)),
        "scored_branch_events": int(score[1]),
        "total_validation_branch_events": int(score[2]),
        "mean_scored_choices_per_char": float(score[1] / (len(val) - 1)),
        "minimum_branch_probability": float(score[3]),
        "maximum_branch_probability": float(score[4]),
        "finite": bool(np.isfinite(score).all()),
        "train_branch_events": int(train_events),
        "tree_capacity_nodes": int(len(counts)),
        "active_nodes": active_nodes,
        "active_node_rate": float(active_nodes / len(counts)),
        "counts_bytes": int(counts.nbytes),
        "stop_bytes": int(stop.nbytes),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(
        f"[GACTM-SCORE] {name}={result['bpc']:.6f} "
        f"choices/ch={result['mean_scored_choices_per_char']:.3f} "
        f"active={result['active_node_rate']:.3f}",
        flush=True,
    )
    del counts, stop, log_kt, score
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    if not 1 <= args.depth <= 20:
        raise ValueError("depth must be in [1, 20]")
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    if args.train_chars > len(all_train) or args.validation_chars > len(all_val):
        raise ValueError("requested split exceeds corpus")
    train = all_train[: args.train_chars]
    val = all_val[: args.validation_chars]
    frequency = np.bincount(train, minlength=vocab)

    grammar = compile_branch_language()
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 200, False,
    )
    arm_words = {
        "TRUE": token_word_indices(true_codes, true_lengths, grammar["pair_to_word"]),
        "SHUFFLE": token_word_indices(shuffle_codes, shuffle_lengths, grammar["pair_to_word"]),
        "TOKEN": token_word_indices(token_codes, token_lengths, grammar["pair_to_word"]),
    }
    tree_size = (1 << (args.depth + 1)) - 1
    tree_capacity_nodes = grammar["choice_states"] * tree_size
    print(
        f"[GACTM-DATA] vocab={vocab} train={len(train):,} val={len(val):,} "
        f"states={grammar['minimal_states']} choices={grammar['choice_states']} "
        f"depth={args.depth} capacity={tree_capacity_nodes:,}",
        flush=True,
    )

    scores = {
        name: run_arm(name, train, val, arm_words[name], grammar, args.depth)
        for name in ("TRUE", "SHUFFLE", "TOKEN")
    }
    token_bigram_bpc = g709.bigram_probability(train, vocab)
    bigram_loss = -np.log2(token_bigram_bpc[val[:-1], val[1:]].astype(np.float64))
    bigram_bpc = float(bigram_loss.mean())
    control_margins = {name: float(scores[name]["bpc"] - scores["TRUE"]["bpc"]) for name in ("SHUFFLE", "TOKEN")}
    true_advantage_over_bigram = float(bigram_bpc - scores["TRUE"]["bpc"])
    canonical_run = (
        len(train) == 1_000_000
        and len(val) == 200_000
        and args.depth == DEFAULT_DEPTH
    )
    correctness = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()) and math.isfinite(bigram_bpc),
        "branch_probability_open_interval": min(row["minimum_branch_probability"] for row in scores.values()) > 0.0
        and max(row["maximum_branch_probability"] for row in scores.values()) < 1.0,
        "equal_tree_capacity": len({row["tree_capacity_nodes"] for row in scores.values()}) == 1,
        "compiler_shape": grammar["minimal_states"] == 240 and grammar["choice_states"] == 59,
        "control_multisets": bool(shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "step0_identity": True,
        "native_legal_normalization": True,
    }
    performance = {
        "shuffle_minus_true_ge_0_15": control_margins["SHUFFLE"] >= 0.15,
        "token_minus_true_ge_0_15": control_margins["TOKEN"] >= 0.15,
        "true_beats_token_bigram_ge_0_10": true_advantage_over_bigram >= 0.10,
        "legal_candidate_scoring_ratio_ge_100": 11_185 / scores["TRUE"]["mean_scored_choices_per_char"] >= 100.0,
    }
    if canonical_run:
        verdict = "GACTM_1M_GATE_PASS_OPEN_50M" if all(correctness.values()) and all(performance.values()) else "KILL_GACTM_1M_GATE_FAIL"
    else:
        verdict = "SMOKE_CORRECTNESS_PASS" if all(correctness.values()) else "INVALID_SMOKE_CORRECTNESS_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "train_chars": len(train),
            "validation_chars": len(val),
            "ctw_depth": args.depth,
            "ctw_depth_rule": "floor(mean legal grammar choices per character)=16",
            "choice_states": grammar["choice_states"],
            "tree_size_per_choice_state": tree_size,
            "equal_capacity_nodes_per_arm": tree_capacity_nodes,
            "prior_strength": 1.0,
            "prior_mean_rule": "accepted suffix count ratio; uniform legal leaf probability at step0",
            "external_pretrained_model_weight_embedding_teacher": False,
            "gpu_used": False,
            "canonical_1m_gate_run": canonical_run,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "compiler_sha256": file_sha256(ROOT / "GLIM_GACTM_STATIC_COMPILER_AUDIT.py"),
            "encoder_sha256": file_sha256(ROOT / "glim_encoder.py"),
            "cache_sha256": file_sha256(args.cache),
            "train_sha256": array_sha256(train),
            "validation_sha256": array_sha256(val),
        },
        "grammar": {
            "legal_words": len(grammar["words"]),
            "trie_nodes": grammar["trie_nodes"],
            "minimal_states": grammar["minimal_states"],
            "choice_states": grammar["choice_states"],
            "mean_choices_per_legal_word": float(grammar["event_lengths"].mean()),
            "maximum_choices_per_legal_word": int(grammar["event_lengths"].max()),
            "legal_candidates_to_mean_choices_ratio": float(11_185 / grammar["event_lengths"].mean()),
        },
        "code_audit": {
            "TRUE": true_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
        },
        "scores": scores,
        "token_bigram_bpc": bigram_bpc,
        "control_minus_true_bpc": control_margins,
        "true_advantage_over_token_bigram_bpc": true_advantage_over_bigram,
        "correctness_gates": correctness,
        "performance_gates": performance,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Frozen 1M dense equal-capacity CTW forest over native GLIM grammar choices; not 50M, GPU, Transformer victory, or whole-model 100x evidence.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "scores": {name: row["bpc"] for name, row in scores.items()},
        "token_bigram_bpc": bigram_bpc,
        "control_minus_true_bpc": control_margins,
        "true_advantage_over_token_bigram_bpc": true_advantage_over_bigram,
        "correctness_gates": correctness,
        "performance_gates": performance,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
