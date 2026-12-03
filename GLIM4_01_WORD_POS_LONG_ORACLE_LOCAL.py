#!/usr/bin/env python3
"""Oracle: word-internal syllable index of hard positions, and last-64 count
at the start of after-space characters.

Does not retune WINL (no long after space). Asks whether hard mid-word is
syllable 2+, and whether after-space hard is low-count long vs high-count
ambiguous.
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_POS_LONG_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def long_count(rolling, bits_seen, keys, used, long_zero, long_one):
    if bits_seen < g712.LONG_ORDER:
        return 0.0, 0
    slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
    if not found:
        return 0.0, 0
    total = float(long_zero[slot] + long_one[slot])
    return total, 1


@njit
def word_index(ids, space_mask, position):
    if position <= 0:
        return 1
    idx = 1
    cursor = position - 1
    while cursor >= 0:
        tok = int(ids[cursor])
        if int(space_mask[tok]) == 1:
            break
        idx += 1
        cursor -= 1
        if idx > 12:
            break
    return idx


@njit
def score_pos(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    space_mask,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    # word index 1..4+ buckets for all / hard / easy
    w_all = np.zeros(5, dtype=np.float64)
    w_hard = np.zeros(5, dtype=np.float64)
    w_easy = np.zeros(5, dtype=np.float64)
    n_space = 0
    n_hard_space = 0
    n_easy_space = 0
    space_found = 0
    hard_space_found = 0
    easy_space_found = 0
    space_cnt = 0.0
    hard_space_cnt = 0.0
    easy_space_cnt = 0.0
    space_log = 0.0
    hard_space_log = 0.0
    easy_space_log = 0.0
    hard_space_lt5 = 0
    easy_space_lt5 = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            widx = word_index(ids, space_mask, position)
            bucket = widx if widx < 5 else 4
            after_space = 1 if position > 0 and int(space_mask[int(ids[position - 1])]) == 1 else 0
            cnt, found = long_count(rolling, bits_seen, keys, used, long_zero, long_one)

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
            _raw, _proj, log2_mass = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)

            n += 1
            w_all[bucket] += 1.0
            if after_space == 1:
                n_space += 1
                if found == 1:
                    space_found += 1
                    space_cnt += cnt
                    space_log += math.log(cnt + 1.0)
            if p401 < HARD_P:
                n_hard += 1
                w_hard[bucket] += 1.0
                if after_space == 1:
                    n_hard_space += 1
                    if found == 1:
                        hard_space_found += 1
                        hard_space_cnt += cnt
                        hard_space_log += math.log(cnt + 1.0)
                        if cnt < 5.0:
                            hard_space_lt5 += 1
            else:
                w_easy[bucket] += 1.0
                if after_space == 1:
                    n_easy_space += 1
                    if found == 1:
                        easy_space_found += 1
                        easy_space_cnt += cnt
                        easy_space_log += math.log(cnt + 1.0)
                        if cnt < 5.0:
                            easy_space_lt5 += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    ne = float(n - n_hard) if n > n_hard else 1.0
    out = np.empty(5 + 5 + 5 + 16, dtype=np.float64)
    for i in range(5):
        out[i] = w_all[i] / nf
        out[5 + i] = w_hard[i] / nh
        out[10 + i] = w_easy[i] / ne
    out[15] = nf
    out[16] = nh
    out[17] = float(n_space)
    out[18] = float(n_hard_space)
    out[19] = float(n_easy_space)
    out[20] = float(space_found) / float(n_space) if n_space else 0.0
    out[21] = float(hard_space_found) / float(n_hard_space) if n_hard_space else 0.0
    out[22] = float(easy_space_found) / float(n_easy_space) if n_easy_space else 0.0
    out[23] = space_cnt / float(space_found) if space_found else 0.0
    out[24] = hard_space_cnt / float(hard_space_found) if hard_space_found else 0.0
    out[25] = easy_space_cnt / float(easy_space_found) if easy_space_found else 0.0
    out[26] = space_log / float(space_found) if space_found else 0.0
    out[27] = hard_space_log / float(hard_space_found) if hard_space_found else 0.0
    out[28] = easy_space_log / float(easy_space_found) if easy_space_found else 0.0
    out[29] = float(hard_space_lt5) / float(hard_space_found) if hard_space_found else 0.0
    out[30] = float(easy_space_lt5) / float(easy_space_found) if easy_space_found else 0.0
    return out


def pack_row(score):
    labels = ("w1", "w2", "w3", "w4", "w5p")
    row = {
        "n": float(score[15]),
        "n_hard": float(score[16]),
        "n_space": float(score[17]),
        "n_hard_space": float(score[18]),
        "n_easy_space": float(score[19]),
        "space_long_hit": float(score[20]),
        "hard_space_long_hit": float(score[21]),
        "easy_space_long_hit": float(score[22]),
        "space_mean_count": float(score[23]),
        "hard_space_mean_count": float(score[24]),
        "easy_space_mean_count": float(score[25]),
        "space_mean_log1p": float(score[26]),
        "hard_space_mean_log1p": float(score[27]),
        "easy_space_mean_log1p": float(score[28]),
        "hard_space_lt5": float(score[29]),
        "easy_space_lt5": float(score[30]),
    }
    for i, name in enumerate(labels):
        row[f"all_{name}"] = float(score[i])
        row[f"hard_{name}"] = float(score[5 + i])
        row[f"easy_{name}"] = float(score[10 + i])
    return row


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
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    result = {
        "schema": "GLIM4_01_WORD_POS_LONG_V1",
        "verdict": "ORACLE_WORD_POS_LONG",
        "config": {"hard_p": HARD_P},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[WPL] train={n}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_pos(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, space_mask,
        )
        row = pack_row(score)
        result["scales"][str(n)] = row
        print(
            f"[WPL] n={n} hard_w1={row['hard_w1']:.3f} hard_w2={row['hard_w2']:.3f} "
            f"hard_w3={row['hard_w3']:.3f} easy_w1={row['easy_w1']:.3f} "
            f"hs_hit={row['hard_space_long_hit']:.3f} es_hit={row['easy_space_long_hit']:.3f} "
            f"hs_cnt={row['hard_space_mean_count']:.1f} es_cnt={row['easy_space_mean_count']:.1f}",
            flush=True,
        )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_WORD_POS_LONG", flush=True)


if __name__ == "__main__":
    main()
