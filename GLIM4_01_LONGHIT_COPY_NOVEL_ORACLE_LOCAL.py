#!/usr/bin/env python3
"""Oracle: 4-01 long64 hit rate on the true next-char path, copy vs novel.

If window-novels already hit last-64, the leftover slope is not a miss-path
repair (LSWB/S1L sealed). If they miss, that is a fact, not a license to
retune backoff. Same 1024 linspace. No mix.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import NAMES, echo_label, word_index
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_LONGHIT_COPY_NOVEL_ORACLE.json"


@njit
def long_selected(rolling, bits_seen, keys, used, long_zero, long_one):
    if bits_seen < g712.LONG_ORDER:
        return 0
    slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
    if not found:
        return 0
    if float(long_zero[slot]) + float(long_one[slot]) >= 2.0:
        return 1
    return 0


@njit
def score_longhit(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths,
    keys, used, long_zero, long_one,
):
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = len(selected_positions)
    hits = np.zeros(n, dtype=np.float64)
    paths = np.zeros(n, dtype=np.float64)
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < n and position == int(selected_positions[cursor]):
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                node_rolling[node] = (node_rolling[parent] << np.uint64(1)) | np.uint64(bit)
            target = int(token_terminals[token])
            node = target
            hit = 0
            path = 0
            while node != 0:
                parent = int(parents[node])
                path += 1
                hit += long_selected(
                    node_rolling[parent],
                    bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one,
                )
                node = parent
            hits[cursor] = hit / path if path else 0.0
            paths[cursor] = float(path)
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return hits, paths


def pack_hits(hits, labels, word_idx):
    row = {"n": float(len(hits)), "long_hit": float(hits.mean())}
    for code, name in enumerate(NAMES):
        mask = labels == code
        row[f"{name}_n"] = float(mask.sum())
        row[f"{name}_long_hit"] = float(hits[mask].mean()) if mask.any() else None
        for wi in (2, 3):
            sub = mask & (word_idx == wi)
            row[f"w{wi}_{name}_n"] = float(sub.sum())
            row[f"w{wi}_{name}_long_hit"] = float(hits[sub].mean()) if sub.any() else None
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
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
        np.linspace(1, len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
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
    parents, edge_bits, depths, _legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, _legal_terminals,
    )
    result = {
        "schema": "GLIM4_01_LONGHIT_COPY_NOVEL_V1",
        "verdict": "ORACLE_LONGHIT_COPY_NOVEL",
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[LH] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, _stats = tables
        hits, _paths = score_longhit(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths,
            model[0], model[1], model[2], model[3],
        )
        row = pack_hits(hits, labels, word_idx)
        result["scales"][str(n)] = row
        print(
            f"[LH] n={n} all={row['long_hit']:.3f} far={row['hangul_far_long_hit']} "
            f"novel={row['hangul_novel_long_hit']} w2_far={row['w2_hangul_far_long_hit']} "
            f"w2_novel={row['w2_hangul_novel_long_hit']}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    s30 = result["scales"]["30000000"]

    def delta(a, b, key):
        if a.get(key) is None or b.get(key) is None:
            return None
        return float(b[key] - a[key])

    keys = [
        "long_hit",
        "hangul_far_long_hit",
        "hangul_novel_long_hit",
        "w2_hangul_far_long_hit",
        "w2_hangul_novel_long_hit",
        "w3_hangul_far_long_hit",
        "w3_hangul_novel_long_hit",
    ]
    result["grow_1_10"] = {key: delta(s1, s10, key) for key in keys}
    result["grow_10_30"] = {key: delta(s10, s30, key) for key in keys}
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[LH] 1→10 grow {result['grow_1_10']}", flush=True)
    print("[VERDICT] ORACLE_LONGHIT_COPY_NOVEL", flush=True)


if __name__ == "__main__":
    main()
