#!/usr/bin/env python3
"""GLIM4-01 HTSS: hard terminal support sieve, not Dirichlet log-add.

4-01 bit path masses stay in their original ratios. After grammar projection,
the previous character's content-bit xor8 is a partial address into a next-character
support set. Terminals outside that support are zeroed and the remaining 4-01
mass is renormalized. If the surviving mass is too small, the sieve is skipped
so held-out explosions cannot rewrite local odds.

Not a second next-bit table, not 4-01 key growth, not 초중종 identity rows.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, field_phase, pick_cache
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_HTSS_SMOKE_400K.json"
SCHEMA = "GLIM4_01_HTSS_V1"
SEED = 40_104_601
N_ADDR = 256
MIN_ROW = 16.0
LOG2_KEEP = math.log2(0.05)


@njit
def content8(code: np.uint64, length: int) -> int:
    acc = 0
    packed = 0
    for start_index in range(length):
        phase = field_phase(code, length, start_index)
        if phase == 1 or phase == 3 or phase == 5:
            continue
        acc ^= bit_at(code, length, start_index) << (packed % 8)
        packed += 1
    return acc & 255


@njit
def train_far(ids, codes, lengths, vocab):
    table = np.zeros((N_ADDR, vocab), dtype=np.int64)
    for index in range(1, len(ids)):
        prev = int(ids[index - 1])
        addr = content8(codes[prev], int(lengths[prev]))
        table[addr, int(ids[index])] += 1
    return table


@njit
def score_htss(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    far_table, node_to_vocab,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    skipped = 0
    far_row_mass = far_table.sum(axis=1).astype(np.float64)

    for position in range(len(ids)):
        token = int(ids[position])
        if selection_cursor < len(selected_positions) and position == int(selected_positions[selection_cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one = g714.probability_one(
                    parent_rolling,
                    bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _raw_l, proj_l, log2_mass_l = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_proj += proj_l
            sieved = 0
            if position >= 1:
                prev = int(ids[position - 1])
                addr = content8(codes[prev], int(lengths[prev]))
                if far_row_mass[addr] >= MIN_ROW:
                    alive_max = -1.0e300
                    alive_n = 0
                    for terminal in legal_terminals:
                        vid = int(node_to_vocab[int(terminal)])
                        if vid >= 0 and far_table[addr, vid] > 0:
                            value = node_log2[int(terminal)]
                            if value > alive_max:
                                alive_max = value
                            alive_n += 1
                    if alive_n > 0 and alive_max > -1.0e200:
                        alive_sum = 0.0
                        for terminal in legal_terminals:
                            vid = int(node_to_vocab[int(terminal)])
                            if vid >= 0 and far_table[addr, vid] > 0:
                                alive_sum += 2.0 ** (node_log2[int(terminal)] - alive_max)
                        alive_log2 = alive_max + math.log2(alive_sum)
                        if alive_log2 - log2_mass_l >= LOG2_KEEP:
                            for terminal in legal_terminals:
                                vid = int(node_to_vocab[int(terminal)])
                                if vid < 0 or far_table[addr, vid] <= 0:
                                    node_log2[int(terminal)] = -1.0e300
                            sieved = 1
            if sieved == 1:
                applied += 1
            else:
                skipped += 1
            _raw_m, proj_m, _mass_m = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            mix_proj += proj_m
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count = float(selection_cursor)
    return np.asarray(
        [local_proj, mix_proj, count, float(applied), float(skipped)],
        dtype=np.float64,
    )


def node_vocab_map(n_nodes: int, token_terminals: np.ndarray) -> np.ndarray:
    mapping = np.full(n_nodes, -1, dtype=np.int32)
    for vocab_id, node in enumerate(token_terminals.tolist()):
        mapping[int(node)] = int(vocab_id)
    return mapping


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
    vocab: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[{name}] HTSS content8 support sieve", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model_tables, stats = tables
    far_table = train_far(train, codes, lengths, vocab)
    mapping = node_vocab_map(len(parents), terminals)
    score = score_htss(
        val, codes, lengths, terminals, selected_positions,
        parents, edge_bits, depths, legal_terminals,
        *model_tables, stats, far_table, mapping,
    )
    count = float(score[2])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "sieve_projected_bpc": float(score[1] / count),
        "far_gain_projected_bpc": float((score[0] - score[1]) / count),
        "sample_count": int(count),
        "sieve_applied": int(score[3]),
        "sieve_skipped": int(score[4]),
        "sieve_apply_rate": float(score[3] / count),
        "far_nonzero": int(np.count_nonzero(far_table)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"sieve={result['sieve_projected_bpc']:.4f} dFar={result['far_gain_projected_bpc']:+.4f} "
        f"apply={result['sieve_apply_rate']:.3f}",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=20_000)
    parser.add_argument("--sample-positions", type=int, default=128)
    parser.add_argument("--local-bits", type=int, default=22)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    selected = np.unique(np.linspace(1, len(val) - 1, sample_count, dtype=np.int64))
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    vocab = len(chars)
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, train, val, codes, lengths, selected, trie,
            legal_codes, legal_lengths, args.local_bits, vocab,
        )
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_projected_bpc"] >= 0.02,
        "sieve_beats_shuffle": true["sieve_projected_bpc"] < arms["SHUFFLE"]["sieve_projected_bpc"],
        "sieve_beats_token": true["sieve_projected_bpc"] < arms["TOKEN"]["sieve_projected_bpc"],
        "does_not_hurt_local": true["far_gain_projected_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    verdict = "PASS_HTSS_SMOKE_GATES" if passed else "HOLD_HTSS_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "hard_terminal_support_sieve_content8_lag1",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": args.local_bits,
            "min_row": MIN_ROW,
            "keep_mass": 0.05,
        },
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
