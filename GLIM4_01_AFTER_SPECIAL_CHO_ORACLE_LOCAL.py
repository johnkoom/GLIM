#!/usr/bin/env python3
"""Oracle: after a GLIM special (0+4bit), key the NEXT hangul's cho bits
from bits since that special — not last-64 or short20.

Space is a 5-bit special. short20 after space still holds ~15 bits of the
previous word. last-64 holds even more. WINL dropped all long after space
and 10M got worse. This keeps last-64 for jung/jong, and only the cho
assembly (kind, cho_len, cho strokes) reads a rolling that resets at the
special. 713 variable stream: 1 + cho_len:5 + cho_payload + jung...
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
from glim_encoder import CHO_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_AFTER_SPECIAL_CHO_ORACLE_1M10M.json"
HARD_P = 0.05
SINCE_BITS = 20
GOLDEN = np.uint64(0x9E3779B97F4A7C15)


@njit
def since_key(since, since_len):
    mixed = since ^ (np.uint64(since_len + 1) * GOLDEN)
    mixed ^= mixed >> np.uint64(33)
    return mixed


@njit
def cho_phase_from_node(node, parents, edge_bits, depths):
    nbits = int(depths[node])
    if nbits <= 0:
        return 0
    bits = np.empty(nbits, dtype=np.int64)
    cur = node
    i = nbits - 1
    while cur > 0 and i >= 0:
        bits[i] = int(edge_bits[cur])
        cur = int(parents[cur])
        i -= 1
    if int(bits[0]) == 0:
        return 0
    if nbits < 1 + CHO_LEN_BITS:
        return 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        cho_len = (cho_len << 1) | int(bits[1 + offset])
    if nbits < 1 + CHO_LEN_BITS + cho_len:
        return 2
    return 3


@njit
def train_since(
    ids, codes, lengths, space_mask, table_bits,
):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    after = 0
    since = np.uint64(0)
    since_len = 0
    wrote = 0
    for index in range(len(ids)):
        token = int(ids[index])
        code = codes[token]
        length = int(lengths[token])
        is_space = int(space_mask[token]) == 1
        if is_space:
            after = 1
            since = np.uint64(0)
            since_len = 0
            for shift in range(length - 1, -1, -1):
                bit = (code >> np.uint64(shift)) & np.uint64(1)
                since = (since << np.uint64(1)) | bit
                since_len += 1
            continue
        pos = 1
        cho_len = 0
        if length > 0 and int((code >> np.uint64(length - 1)) & np.uint64(1)) == 1:
            if length > CHO_LEN_BITS:
                for offset in range(CHO_LEN_BITS):
                    cho_len = (cho_len << 1) | int(
                        (code >> np.uint64(length - 1 - (1 + offset))) & np.uint64(1)
                    )
                pos = 1 + CHO_LEN_BITS + cho_len
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            in_cho = after == 1 and start_index < pos
            if in_cho:
                key = since_key(since, since_len)
                slot, found = g712.locate_slot(keys, used, key, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = key
                    if bit == 0:
                        zero[slot] += 1
                    else:
                        one[slot] += 1
                    wrote += 1
            since = (since << np.uint64(1)) | np.uint64(bit)
            since_len += 1
        if after == 1:
            after = 0
            since = np.uint64(0)
            since_len = 0
    return keys, used, zero, one, wrote


@njit
def p_since(since, since_len, keys, used, zero, one, train_stats):
    key = since_key(since, since_len)
    slot, found = g712.locate_slot(keys, used, key, len(keys) - 1)
    if found:
        z = float(zero[slot])
        o = float(one[slot])
        total = z + o
        if total >= 1.0:
            result = (o + 0.5) / (total + 1.0)
            if result < g712.PROBABILITY_FLOOR:
                result = g712.PROBABILITY_FLOOR
            elif result > 1.0 - g712.PROBABILITY_FLOOR:
                result = 1.0 - g712.PROBABILITY_FLOOR
            return result, 1
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    return result, 0


@njit
def score_gate(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    space_mask, s_keys, s_used, s_zero, s_one,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_gate = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    since = np.uint64(0)
    since_len = 0
    after = 0
    cursor = 0
    n = 0
    n_hard = 0
    n_space = 0
    local_sum = 0.0
    gate_sum = 0.0
    hard_local = 0.0
    hard_gate = 0.0
    space_local = 0.0
    space_gate = 0.0
    cho_n = 0
    cho_hit = 0
    cho_since_hit = 0
    cho_ready = 0

    for position in range(len(ids)):
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        is_space = int(space_mask[token]) == 1
        word_init = 1 if after == 1 and not is_space else 0
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_gate[0] = 0.0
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
                one_g = one
                if word_init == 1:
                    phase = cho_phase_from_node(parent, parents, edge_bits, depths)
                    if phase <= 2:
                        one_g, _rdy = p_since(
                            since, since_len, s_keys, s_used, s_zero, s_one, train_stats,
                        )
                probability = one if bit == 1 else 1.0 - one
                probability_g = one_g if bit == 1 else 1.0 - one_g
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_gate[node] = node_gate[parent] + math.log2(probability_g)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _r, nll401, _m = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            _rg, nll_g, _mg = projected_nll_from_logs(node_gate, legal_terminals, target_node)
            p401 = 2.0 ** (node_log2[target_node] - _m)
            n += 1
            local_sum += nll401
            gate_sum += nll_g
            if word_init == 1:
                n_space += 1
                space_local += nll401
                space_gate += nll_g
                pos = 1 + CHO_LEN_BITS
                if length > CHO_LEN_BITS and int((code >> np.uint64(length - 1)) & np.uint64(1)) == 1:
                    cho_len = 0
                    for offset in range(CHO_LEN_BITS):
                        cho_len = (cho_len << 1) | int(
                            (code >> np.uint64(length - 1 - (1 + offset))) & np.uint64(1)
                        )
                    pos = 1 + CHO_LEN_BITS + cho_len
                walk_since = since
                walk_len = since_len
                char_roll = rolling
                for start_index in range(min(pos, length)):
                    bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
                    one = g714.probability_one(
                        char_roll,
                        bits_seen + start_index,
                        keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                    )
                    one_s, ready = p_since(
                        walk_since, walk_len, s_keys, s_used, s_zero, s_one, train_stats,
                    )
                    cho_n += 1
                    if ready:
                        cho_ready += 1
                    pred401 = 1 if one >= 0.5 else 0
                    preds = 1 if one_s >= 0.5 else 0
                    if pred401 == bit:
                        cho_hit += 1
                    if preds == bit:
                        cho_since_hit += 1
                    walk_since = (walk_since << np.uint64(1)) | np.uint64(bit)
                    walk_len += 1
                    char_roll = (char_roll << np.uint64(1)) | np.uint64(bit)
            if p401 < HARD_P:
                n_hard += 1
                hard_local += nll401
                hard_gate += nll_g
            cursor += 1

        if is_space:
            after = 1
            since = np.uint64(0)
            since_len = 0
            for shift in range(length - 1, -1, -1):
                bit = (code >> np.uint64(shift)) & np.uint64(1)
                since = (since << np.uint64(1)) | bit
                since_len += 1
                rolling = (rolling << np.uint64(1)) | bit
                bits_seen += 1
            continue

        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
            if after == 1:
                since = (since << np.uint64(1)) | bit
                since_len += 1
        if after == 1:
            after = 0
            since = np.uint64(0)
            since_len = 0

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    ns = float(n_space) if n_space else 1.0
    cn = float(cho_n) if cho_n else 1.0
    return np.asarray(
        [
            nf, nh, ns,
            local_sum / nf, gate_sum / nf,
            hard_local / nh, hard_gate / nh,
            space_local / ns, space_gate / ns,
            float(cho_hit) / cn, float(cho_since_hit) / cn, float(cho_ready) / cn,
        ],
        dtype=np.float64,
    )


def pack_row(score):
    keys = [
        "n", "n_hard", "n_space",
        "bpc_401", "bpc_gate",
        "hard_bpc_401", "hard_bpc_gate",
        "space_bpc_401", "space_bpc_gate",
        "cho_acc_401_maj", "cho_acc_since_maj", "cho_since_ready",
    ]
    row = {key: float(score[i]) for i, key in enumerate(keys)}
    row["gain"] = row["bpc_401"] - row["bpc_gate"]
    row["hard_gain"] = row["hard_bpc_401"] - row["hard_bpc_gate"]
    row["space_gain"] = row["space_bpc_401"] - row["space_bpc_gate"]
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
        "schema": "GLIM4_01_AFTER_SPECIAL_CHO_V1",
        "verdict": "ORACLE_AFTER_SPECIAL_CHO",
        "config": {"hard_p": HARD_P, "since_bits": SINCE_BITS, "cho_len_bits": CHO_LEN_BITS},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[ASC2] train={n}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        s_keys, s_used, s_zero, s_one, wrote = train_since(
            train, true_codes, true_lengths, space_mask, SINCE_BITS,
        )
        print(f"[ASC2] since_wrote={int(wrote)}", flush=True)
        score = score_gate(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, space_mask, s_keys, s_used, s_zero, s_one,
        )
        row = pack_row(score)
        row["since_wrote"] = int(wrote)
        result["scales"][str(n)] = row
        print(
            f"[ASC2] n={n} 401={row['bpc_401']:.4f} gate={row['bpc_gate']:.4f} "
            f"({row['gain']:+.4f}) space_gain={row['space_gain']:+.4f} "
            f"hard_gain={row['hard_gain']:+.4f} cho_maj 401={row['cho_acc_401_maj']:.3f} "
            f"since={row['cho_acc_since_maj']:.3f} ready={row['cho_since_ready']:.3f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_gate"] = s1["bpc_gate"] - s10["bpc_gate"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[ASC2] 1→10 401={result['drop_401']:.4f} gate={result['drop_gate']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_AFTER_SPECIAL_CHO", flush=True)


if __name__ == "__main__":
    main()
