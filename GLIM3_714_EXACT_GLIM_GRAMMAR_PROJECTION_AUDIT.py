#!/usr/bin/env python3
"""GLIM3-714: exact normalization over the legal GLIM executable language."""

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
import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_714_EGGP_1M_AUDIT.json"
EXPERIMENT = "GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_V1"
SEED = 714_101
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13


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
    print(f"[714-SAVE] {path.resolve()}", flush=True)


def legal_codewords() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    words = [g713.encode_variable(chr(0xAC00 + index)) for index in range(LEGAL_HANGUL)]
    words.extend("0" + g713.int_to_bits(index, 4) for index in range(1, LEGAL_SPECIALS + 1))
    ordered = sorted(words)
    prefix_free = all(not ordered[index + 1].startswith(ordered[index]) for index in range(len(ordered) - 1))
    codes = np.asarray([int(word, 2) for word in words], dtype=np.uint64)
    lengths = np.asarray([len(word) for word in words], dtype=np.uint8)
    kraft_mass = float(np.exp2(-lengths.astype(np.float64)).sum())
    audit = {
        "codewords": len(words),
        "unique_codewords": len(set(words)),
        "prefix_free": prefix_free,
        "minimum_bits": int(lengths.min()),
        "maximum_bits": int(lengths.max()),
        "mean_bits": float(lengths.mean()),
        "fair_bit_kraft_mass": kraft_mass,
        "fair_bit_projection_gain_bpc": float(-math.log2(kraft_mass)),
        "codes_sha256": array_sha256(codes),
        "lengths_sha256": array_sha256(lengths),
    }
    if audit["unique_codewords"] != len(words) or not prefix_free:
        raise RuntimeError(f"legal GLIM language is not uniquely prefix-free: {audit}")
    return codes, lengths, audit


def build_trie(codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, ...]:
    parents = [-1]
    edge_bits = [0]
    depths = [0]
    children: dict[tuple[int, int], int] = {}
    terminal_nodes = np.empty(len(codes), dtype=np.int32)
    pair_to_terminal: dict[tuple[int, int], int] = {}
    for word_index, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        code = int(raw_code)
        length = int(raw_length)
        node = 0
        for shift in range(length - 1, -1, -1):
            bit = (code >> shift) & 1
            key = (node, bit)
            child = children.get(key)
            if child is None:
                child = len(parents)
                children[key] = child
                parents.append(node)
                edge_bits.append(bit)
                depths.append(depths[node] + 1)
            node = child
        pair = (length, code)
        if pair in pair_to_terminal:
            raise RuntimeError(f"duplicate legal codeword: {pair}")
        pair_to_terminal[pair] = node
        terminal_nodes[word_index] = node
    for node in terminal_nodes.tolist():
        if (node, 0) in children or (node, 1) in children:
            raise RuntimeError("terminal codeword has a child")
    return (
        np.asarray(parents, dtype=np.int32),
        np.asarray(edge_bits, dtype=np.uint8),
        np.asarray(depths, dtype=np.uint8),
        terminal_nodes,
    )


def token_terminal_nodes(
    codes: np.ndarray,
    lengths: np.ndarray,
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    legal_terminals: np.ndarray,
) -> np.ndarray:
    lookup = {
        (int(length), int(code)): int(node)
        for code, length, node in zip(legal_codes.tolist(), legal_lengths.tolist(), legal_terminals.tolist())
    }
    result = np.empty(len(codes), dtype=np.int32)
    for index, (code, length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        pair = (int(length), int(code))
        if pair not in lookup:
            raise RuntimeError(f"token code is outside legal language: token={index} pair={pair}")
        result[index] = lookup[pair]
    return result


@njit
def probability_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
) -> float:
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    selected = 0
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= 2.0:
                result = (one + 0.5) / (total + 1.0)
                selected = 1
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        total = zero + one
        if total >= 1.0:
            result = (one + 0.5) / (total + 1.0)
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result


@njit
def score_exact_projection(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
) -> np.ndarray:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    raw_loss = 0.0
    projected_loss = 0.0
    legal_mass_sum = 0.0
    legal_mass_min = 1.0
    legal_mass_max = 0.0
    normalization_error_max = 0.0
    target_outside = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if selection_cursor < len(selected_positions) and position == int(selected_positions[selection_cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one = probability_one(
                    parent_rolling,
                    bits_seen + int(depths[parent]),
                    keys,
                    used,
                    long_zero,
                    long_one,
                    short_zero,
                    short_one,
                    train_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_legal_mass = maximum + math.log2(scaled_sum)
            legal_mass = 2.0 ** log2_legal_mass
            normalized_sum = 0.0
            for terminal in legal_terminals:
                normalized_sum += 2.0 ** (node_log2[int(terminal)] - log2_legal_mass)
            error = abs(normalized_sum - 1.0)
            if error > normalization_error_max:
                normalization_error_max = error

            target_terminal = int(token_terminals[token])
            target_log2 = node_log2[target_terminal]
            if target_log2 > log2_legal_mass + 1.0e-10:
                target_outside += 1
            raw_loss -= target_log2
            projected_loss += -target_log2 + log2_legal_mass
            legal_mass_sum += legal_mass
            if legal_mass < legal_mass_min:
                legal_mass_min = legal_mass
            if legal_mass > legal_mass_max:
                legal_mass_max = legal_mass
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count = float(selection_cursor)
    return np.asarray(
        [
            raw_loss,
            projected_loss,
            count,
            legal_mass_sum / max(count, 1.0),
            legal_mass_min,
            legal_mass_max,
            normalization_error_max,
            float(target_outside),
        ],
        dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    selected_positions: np.ndarray,
    trie: tuple[np.ndarray, ...],
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    parents, edge_bits, depths, legal_terminals = trie
    terminals = token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model_tables, stats = tables
    score = score_exact_projection(
        val,
        codes,
        lengths,
        terminals,
        selected_positions,
        parents,
        edge_bits,
        depths,
        legal_terminals,
        *model_tables,
        stats,
    )
    count = int(score[2])
    result = {
        "raw_sample_bpc": float(score[0] / count),
        "projected_sample_bpc": float(score[1] / count),
        "projection_gain_bpc": float((score[0] - score[1]) / count),
        "sample_count": count,
        "mean_legal_mass": float(score[3]),
        "minimum_legal_mass": float(score[4]),
        "maximum_legal_mass": float(score[5]),
        "normalization_error_max": float(score[6]),
        "target_outside_count": int(score[7]),
        "finite": bool(np.isfinite(score).all()),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    print(
        f"[714-SCORE] {name} raw={result['raw_sample_bpc']:.6f} "
        f"projected={result['projected_sample_bpc']:.6f} gain={result['projection_gain_bpc']:.6f} "
        f"Zmean={result['mean_legal_mass']:.6f}",
        flush=True,
    )
    del tables, model_tables, stats, score, terminals
    gc.collect()
    return result


def sampled_bigram_bpc(train: np.ndarray, val: np.ndarray, positions: np.ndarray, vocab: int) -> float:
    probability = g709.bigram_probability(train, vocab)
    loss = -np.log2(probability[val[positions - 1], val[positions]].astype(np.float64))
    return float(loss.mean())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1_024)
    parser.add_argument("--table-bits", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    if args.train_chars > len(all_train) or args.validation_chars > len(all_val):
        raise ValueError("requested split exceeds corpus")
    if args.validation_chars < 2 or args.sample_positions < 1:
        raise ValueError("validation and sample sizes are too small")
    train = all_train[: args.train_chars]
    val = all_val[: args.validation_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    selected_positions = np.unique(np.linspace(1, len(val) - 1, sample_count, dtype=np.int64))
    if len(selected_positions) != sample_count:
        raise RuntimeError("deterministic sample positions are not unique")

    frequency = np.bincount(train, minlength=vocab)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 200, False,
    )
    legal_codes, legal_lengths, legal_audit = legal_codewords()
    trie = build_trie(legal_codes, legal_lengths)
    trie_audit = {
        "nodes_including_root": len(trie[0]),
        "terminal_nodes": len(trie[3]),
        "maximum_depth": int(trie[2].max()),
        "parents_sha256": array_sha256(trie[0]),
        "edge_bits_sha256": array_sha256(trie[1]),
        "depths_sha256": array_sha256(trie[2]),
        "terminals_sha256": array_sha256(trie[3]),
    }
    print(
        f"[714-DATA] vocab={vocab} train={len(train):,} val={len(val):,} "
        f"sample={len(selected_positions):,} trie={trie_audit['nodes_including_root']:,}",
        flush=True,
    )

    scores = {
        "TRUE": run_arm(
            "TRUE", train, val, true_codes, true_lengths, selected_positions,
            trie, legal_codes, legal_lengths, args.table_bits,
        ),
        "SHUFFLE": run_arm(
            "SHUFFLE", train, val, shuffle_codes, shuffle_lengths, selected_positions,
            trie, legal_codes, legal_lengths, args.table_bits,
        ),
        "TOKEN": run_arm(
            "TOKEN", train, val, token_codes, token_lengths, selected_positions,
            trie, legal_codes, legal_lengths, args.table_bits,
        ),
    }
    bigram_bpc = sampled_bigram_bpc(train, val, selected_positions, vocab)
    control_margins = {
        name: float(scores[name]["projected_sample_bpc"] - scores["TRUE"]["projected_sample_bpc"])
        for name in ("SHUFFLE", "TOKEN")
    }
    true_advantage_over_bigram = float(bigram_bpc - scores["TRUE"]["projected_sample_bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()) and math.isfinite(bigram_bpc),
        "normalization_error_le_1e_6": max(row["normalization_error_max"] for row in scores.values()) <= 1.0e-6,
        "all_targets_legal": sum(row["target_outside_count"] for row in scores.values()) == 0,
        "true_projection_gain_ge_0_25": scores["TRUE"]["projection_gain_bpc"] >= 0.25,
        "shuffle_minus_true_ge_0_15": control_margins["SHUFFLE"] >= 0.15,
        "token_minus_true_ge_0_15": control_margins["TOKEN"] >= 0.15,
        "true_beats_token_bigram_ge_0_10": true_advantage_over_bigram >= 0.10,
        "legal_language_prefix_free": bool(legal_audit["prefix_free"]),
        "control_codeword_multisets": bool(shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]),
        "controls_fully_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
    }
    canonical_run = (
        len(train) == 1_000_000
        and len(val) == 200_000
        and len(selected_positions) == 1_024
        and args.table_bits == 24
    )
    correctness_gates = (
        gates["all_finite"]
        and gates["normalization_error_le_1e_6"]
        and gates["all_targets_legal"]
        and gates["legal_language_prefix_free"]
        and gates["control_codeword_multisets"]
        and gates["controls_fully_moved"]
    )
    if canonical_run:
        verdict = "EGGP_1M_GATE_PASS_OPEN_10M" if all(gates.values()) else "KILL_EGGP_1M_GATE_FAIL"
    else:
        verdict = "SMOKE_CORRECTNESS_PASS" if correctness_gates else "INVALID_SMOKE_CORRECTNESS_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "short_order": g712.SHORT_ORDER,
            "long_order": g712.LONG_ORDER,
            "long_min_count": 2,
            "hash_table_bits": args.table_bits,
            "train_chars": len(train),
            "validation_chars": len(val),
            "sample_positions": len(selected_positions),
            "sample_rule": "unique linspace positions from 1 through validation_chars-1",
            "external_pretrained_model_weight_embedding_teacher": False,
            "gpu_used": False,
            "canonical_1m_gate_run": canonical_run,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "encoder_sha256": file_sha256(ROOT / "glim_encoder.py"),
            "source_713_sha256": file_sha256(ROOT / "GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT.py"),
            "cache_sha256": file_sha256(args.cache),
            "train_sha256": array_sha256(train),
            "validation_sha256": array_sha256(val),
            "sample_positions_sha256": array_sha256(selected_positions),
        },
        "legal_language_audit": legal_audit,
        "trie_audit": trie_audit,
        "code_audit": {
            "TRUE": true_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
        },
        "scores": scores,
        "sampled_token_bigram_bpc": bigram_bpc,
        "control_minus_true_projected_bpc": control_margins,
        "true_advantage_over_sampled_token_bigram_bpc": true_advantage_over_bigram,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Exact legal-language projection on 1,024 fixed positions; not a neural model, 10M/3-seed result, speed winner, or Transformer victory.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "projected_bpc": {name: row["projected_sample_bpc"] for name, row in scores.items()},
        "sampled_token_bigram_bpc": bigram_bpc,
        "control_minus_true_projected_bpc": control_margins,
        "true_advantage_over_sampled_token_bigram_bpc": true_advantage_over_bigram,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
