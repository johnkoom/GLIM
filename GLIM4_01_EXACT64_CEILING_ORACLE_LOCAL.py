#!/usr/bin/env python3
"""Oracle: projected BPC if last-64 long counts never hash-collide.

Same locked 1024 linspace and legal-terminal projection as 4-01.
Long table is an exact map over the query keys that scoring actually
touches (trie parent rollings at those points). Short-20 and global
backoff stay identical to 4-01. Not a body; measures whether removing
24–26 bit hashing can buy Δg > 0.400 on 1→10.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_EXACT64_CEILING_ORACLE.json"
T64_SHEET = {
    "1000000": 5.2907,
    "10000000": 3.9898,
    "30000000": 3.6492,
}
HASHED_TRUE = {
    "1000000": 4.997554978733232,
    "10000000": 4.096599758217737,
    "30000000": 3.8299079601950416,
}
SCALES = (1_000_000, 10_000_000, 30_000_000)


@njit
def boundary_rollings(ids, codes, lengths, selected):
    rolling = np.uint64(0)
    bits_seen = 0
    out = np.zeros(len(selected), dtype=np.uint64)
    cursor = 0
    for position in range(len(ids)):
        if cursor < len(selected) and position == int(selected[cursor]):
            out[cursor] = rolling
            cursor += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return out


@njit
def fill_parent_keys(rollings, parents, edge_bits, out):
    n_nodes = len(parents)
    node_rolling = np.empty(n_nodes, dtype=np.uint64)
    k = 0
    for index in range(len(rollings)):
        node_rolling[0] = rollings[index]
        for node in range(1, n_nodes):
            parent = int(parents[node])
            bit = int(edge_bits[node])
            node_rolling[node] = (node_rolling[parent] << np.uint64(1)) | np.uint64(bit)
            out[k] = node_rolling[parent]
            k += 1
    return k


TABLE_BITS_EXACT = 27
PROBE_LIMIT = 64


@njit
def locate_open(keys, used, key, mask):
    slot = np.int64(g712.mix64(key) & np.uint64(mask))
    for _ in range(64):
        if used[slot] == 0:
            return slot, False
        if keys[slot] == key:
            return slot, True
        slot = (slot + np.int64(1)) & np.int64(mask)
    return -1, False


@njit
def preseed_keys(needed, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    dropped = 0
    inserted = 0
    for index in range(len(needed)):
        key = needed[index]
        slot, found = locate_open(keys, used, key, mask)
        if slot < 0:
            dropped += 1
            continue
        if not found:
            used[slot] = 1
            keys[slot] = key
            inserted += 1
    return keys, used, inserted, dropped


@njit
def count_exact(ids, codes, lengths, keys, used):
    mask = len(keys) - 1
    long_zero = np.zeros(len(keys), dtype=np.uint32)
    long_one = np.zeros(len(keys), dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    short_mask = short_size - 1
    rolling = np.uint64(0)
    bits_seen = 0
    global_zero = 0
    global_one = 0
    long_hits = 0
    long_queries = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= g712.LONG_ORDER:
                long_queries += 1
                slot, found = locate_open(keys, used, rolling, mask)
                if found:
                    long_hits += 1
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
            if bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    stats = np.asarray(
        [long_hits, long_queries, 0, global_zero, global_one, bits_seen],
        dtype=np.int64,
    )
    return long_zero, long_one, short_zero, short_one, stats


@njit
def probability_one_exact(
    rolling, bits_seen, keys, used, long_zero, long_one,
    short_zero, short_one, train_stats,
):
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    selected = 0
    if bits_seen >= g712.LONG_ORDER:
        slot, found = locate_open(keys, used, rolling, len(keys) - 1)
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
def score_points_exact(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    nlls = np.empty(len(selected_positions), dtype=np.float64)
    long_used = 0
    queries = 0
    mask = len(keys) - 1
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one = probability_one_exact(
                    parent_rolling,
                    bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one,
                    short_zero, short_one, train_stats,
                )
                queries += 1
                slot, found = locate_open(keys, used, parent_rolling, mask)
                if found and float(long_zero[slot]) + float(long_one[slot]) >= 2.0:
                    long_used += 1
                probability = one if bit == 1 else 1.0 - one
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
            target = int(token_terminals[token])
            _r, nll, _m = projected_nll_from_logs(node_log2, legal_terminals, target)
            nlls[cursor] = nll
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return nlls, long_used, queries


def drop(a: float, b: float) -> float:
    return a - b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--linspace-start", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(
            max(1, args.linspace_start),
            len(val) - 1,
            min(args.sample_positions, len(val) - 1),
            dtype=np.int64,
        )
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    print(f"[E64] trie_nodes={len(parents)} selected={len(selected)}", flush=True)
    rollings = boundary_rollings(val, true_codes, true_lengths, selected)
    parent_buf = np.empty(len(selected) * (len(parents) - 1), dtype=np.uint64)
    filled = fill_parent_keys(rollings, parents, edge_bits, parent_buf)
    sorted_keys = np.unique(parent_buf[:filled])
    del parent_buf
    print(f"[E64] unique_query_keys={len(sorted_keys)}", flush=True)
    keys, used, inserted, dropped = preseed_keys(sorted_keys, TABLE_BITS_EXACT)
    print(
        f"[E64] hash_bits={TABLE_BITS_EXACT} inserted={inserted} dropped={dropped}",
        flush=True,
    )
    if dropped:
        raise RuntimeError(f"exact64 preseed dropped {dropped} keys; raise TABLE_BITS_EXACT")
    del sorted_keys
    occupied = used.astype(bool)
    scales: dict[str, dict[str, float]] = {}
    for n in SCALES:
        print(f"[E64] train={n} hashed_bits={TABLE_BITS_BY_TRAIN[n]}", flush=True)
        train = payload["train"].astype(np.int64, copy=False)[:n]
        t0 = time.perf_counter()
        long_zero, long_one, short_zero, short_one, stats = count_exact(
            train, true_codes, true_lengths, keys, used,
        )
        print(f"[E64] count_s={time.perf_counter() - t0:.1f} long_hits={int(stats[0])}/{int(stats[1])}", flush=True)
        totals = long_zero.astype(np.int64) + long_one.astype(np.int64)
        occ_tot = totals[occupied]
        nlls, long_used, queries = score_points_exact(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            keys, used, long_zero, long_one, short_zero, short_one, stats,
        )
        bpc = float(nlls.mean())
        hashed = HASHED_TRUE[str(n)]
        row = {
            "exact64_projected_bpc": bpc,
            "hashed_true_projected_bpc": hashed,
            "hashed_minus_exact": hashed - bpc,
            "long_train_hit_rate": float(stats[0] / max(int(stats[1]), 1)),
            "long_score_use_rate": float(long_used / max(queries, 1)),
            "keys_with_count_ge2": float((occ_tot >= 2).mean()) if len(occ_tot) else 0.0,
            "mean_long_count": float(occ_tot.mean()) if len(occ_tot) else 0.0,
            "sample_count": int(len(selected)),
            "table_bits_hashed": int(TABLE_BITS_BY_TRAIN[n]),
            "preseed_dropped": float(dropped),
        }
        scales[str(n)] = row
        print(
            f"[E64] n={n} exact={bpc:.6f} hashed={hashed:.6f} "
            f"gain={hashed - bpc:.4f} use={row['long_score_use_rate']:.3f}",
            flush=True,
        )
        del train, long_zero, long_one, short_zero, short_one, nlls
    exact = {k: scales[k]["exact64_projected_bpc"] for k in scales}
    hashed = {k: HASHED_TRUE[k] for k in scales}
    slope = {
        "exact64": {
            "drop_1_10": drop(exact["1000000"], exact["10000000"]),
            "drop_10_30": drop(exact["10000000"], exact["30000000"]),
        },
        "hashed_true": {
            "drop_1_10": drop(hashed["1000000"], hashed["10000000"]),
            "drop_10_30": drop(hashed["10000000"], hashed["30000000"]),
        },
        "T64": {
            "drop_1_10": drop(T64_SHEET["1000000"], T64_SHEET["10000000"]),
            "drop_10_30": drop(T64_SHEET["10000000"], T64_SHEET["30000000"]),
        },
    }
    dg = {
        "g_1M": hashed["1000000"] - exact["1000000"],
        "g_10M": hashed["10000000"] - exact["10000000"],
        "g_30M": hashed["30000000"] - exact["30000000"],
    }
    dg["delta_g_1_10"] = dg["g_10M"] - dg["g_1M"]
    dg["delta_g_10_30"] = dg["g_30M"] - dg["g_10M"]
    result = {
        "schema": "GLIM4_01_EXACT64_CEILING_V1",
        "verdict": "ORACLE_EXACT64_CEILING",
        "unique_query_keys": int(inserted),
        "trie_nodes": int(len(parents)),
        "hash_table_bits": TABLE_BITS_EXACT,
        "scales": scales,
        "mix_gains": dg,
        "slopes": slope,
        "slope_gap_vs_t64": {
            "exact_1_10_shortfall": slope["T64"]["drop_1_10"] - slope["exact64"]["drop_1_10"],
            "exact_10_30_shortfall": slope["T64"]["drop_10_30"] - slope["exact64"]["drop_10_30"],
        },
        "gates": {
            "exact_1_10_beats_t64": slope["exact64"]["drop_1_10"] > slope["T64"]["drop_1_10"],
            "exact_10_30_beats_t64": slope["exact64"]["drop_10_30"] > slope["T64"]["drop_10_30"],
            "both_slopes_beats_t64": (
                slope["exact64"]["drop_1_10"] > slope["T64"]["drop_1_10"]
                and slope["exact64"]["drop_10_30"] > slope["T64"]["drop_10_30"]
            ),
            "delta_g_1_10_beats_0_400": dg["delta_g_1_10"] > 0.400,
        },
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": (
            "Sparse exact last-64 counts on locked val queries; not a shippable body."
        ),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_EXACT64_CEILING", json.dumps(result["gates"]), flush=True)


if __name__ == "__main__":
    main()
