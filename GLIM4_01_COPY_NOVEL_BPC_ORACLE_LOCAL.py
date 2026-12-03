#!/usr/bin/env python3
"""Oracle: 4-01 projected BPC split by window-64 copy vs novel hangul.

WINDOW64_ECHO showed 2nd-syllable hangul is ~1/3 far identity copy and
~2/3 novel in the 64-character window. Field echoes have no TRUE>SHUFFLE.
This asks where 4-01's own 1→10 / 10→30 drops live: far-copy points
(T64 can point, 4-01 last-64 cannot see) vs novel points (no copy).

Not a body. Not a pointer license. Same 1024 linspace and table bits.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_COPY_NOVEL_BPC_ORACLE.json"
WINDOW = 64
LOCAL = 4
# 0 space, 1 hangul_local, 2 hangul_far, 3 hangul_novel, 4 other
NAMES = ("space", "hangul_local", "hangul_far", "hangul_novel", "other")


@njit
def word_index(ids, space_mask, position):
    if position <= 0:
        return 1
    idx = 1
    cursor = position - 1
    while cursor >= 0:
        if int(space_mask[int(ids[cursor])]) == 1:
            break
        idx += 1
        cursor -= 1
        if idx > 12:
            break
    return idx


@njit
def score_points(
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
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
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
    return nlls


def echo_label(val, space_mask, kind, i):
    tgt = int(val[i])
    if int(space_mask[tgt]) == 1:
        return 0
    start = max(0, i - WINDOW)
    local_start = max(0, i - LOCAL)
    local = bool(np.any(val[local_start:i] == tgt)) if i > local_start else False
    far = bool(np.any(val[start:local_start] == tgt)) if local_start > start else False
    if int(kind[tgt]) == 1:
        if local:
            return 1
        if far:
            return 2
        return 3
    return 4


def pack_nlls(nlls, labels, word_idx):
    row = {"n": float(len(nlls)), "bpc": float(nlls.mean())}
    for code, name in enumerate(NAMES):
        mask = labels == code
        row[f"{name}_n"] = float(mask.sum())
        row[f"{name}_bpc"] = float(nlls[mask].mean()) if mask.any() else None
        for wi in (2, 3):
            sub = mask & (word_idx == wi)
            row[f"w{wi}_{name}_n"] = float(sub.sum())
            row[f"w{wi}_{name}_bpc"] = float(nlls[sub].mean()) if sub.any() else None
    return row


def drop_of(a, b, key):
    if a.get(key) is None or b.get(key) is None:
        return None
    return float(a[key] - b[key])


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
    space_mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            space_mask[index] = 1
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    kind = np.array(
        [int(parse_fields(true_codes[i], int(true_lengths[i]))[0]) for i in range(len(chars))],
        dtype=np.int64,
    )
    labels = np.zeros(len(selected), dtype=np.int8)
    word_idx = np.zeros(len(selected), dtype=np.int8)
    for index, pos in enumerate(selected.tolist()):
        i = int(pos)
        labels[index] = echo_label(val, space_mask, kind, i)
        wi = word_index(val, space_mask, i)
        word_idx[index] = 4 if wi > 4 else wi
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    result = {
        "schema": "GLIM4_01_COPY_NOVEL_BPC_V1",
        "verdict": "ORACLE_COPY_NOVEL_BPC",
        "label_counts": {name: int((labels == code).sum()) for code, name in enumerate(NAMES)},
        "w2_label_counts": {
            name: int(((labels == code) & (word_idx == 2)).sum()) for code, name in enumerate(NAMES)
        },
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[CN] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        nlls = score_points(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
        )
        row = pack_nlls(nlls, labels, word_idx)
        result["scales"][str(n)] = row
        print(
            f"[CN] n={n} all={row['bpc']:.4f} far={row['hangul_far_bpc']} "
            f"novel={row['hangul_novel_bpc']} w2_far={row['w2_hangul_far_bpc']} "
            f"w2_novel={row['w2_hangul_novel_bpc']}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    s30 = result["scales"]["30000000"]
    keys = [
        "bpc",
        "hangul_far_bpc",
        "hangul_novel_bpc",
        "hangul_local_bpc",
        "w2_hangul_far_bpc",
        "w2_hangul_novel_bpc",
        "w3_hangul_far_bpc",
        "w3_hangul_novel_bpc",
    ]
    result["drop_1_10"] = {key: drop_of(s1, s10, key) for key in keys}
    result["drop_10_30"] = {key: drop_of(s10, s30, key) for key in keys}
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CN] 1→10 {result['drop_1_10']}", flush=True)
    print("[VERDICT] ORACLE_COPY_NOVEL_BPC", flush=True)


if __name__ == "__main__":
    main()
