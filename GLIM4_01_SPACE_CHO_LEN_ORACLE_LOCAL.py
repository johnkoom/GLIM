#!/usr/bin/env python3
"""Oracle: after-space cho_len (5-bit 713 length prefix) on hard vs easy.

SPACE_PHASE_LOSS: cho_len is the most expensive after-space phase (2.24).
AFTER_SPECIAL_CHO replace exploded. This does not replace bits. It asks
whether the true word-initial cho_len is the common pooled length or the
rare one. If hard matches the train prior, a legal-mass reweight by
P(cho_len|after_space) can be mixed. If hard is the rare lengths, the
prior would tax the tail.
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
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import LAMBDA, TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from glim_encoder import CHO_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SPACE_CHO_LEN_ORACLE_1M10M.json"
HARD_P = 0.05
N_LEN = 1 << CHO_LEN_BITS


@njit
def cho_len_of(code, length):
    if length <= CHO_LEN_BITS:
        return -1
    if int((code >> np.uint64(length - 1)) & np.uint64(1)) == 0:
        return -1
    value = 0
    for offset in range(CHO_LEN_BITS):
        value = (value << 1) | int(
            (code >> np.uint64(length - 1 - (1 + offset))) & np.uint64(1)
        )
    return value


@njit
def train_prior(ids, codes, lengths, space_mask):
    counts = np.zeros(N_LEN, dtype=np.float64)
    for i in range(1, len(ids)):
        if int(space_mask[int(ids[i - 1])]) != 1:
            continue
        cl = cho_len_of(codes[int(ids[i])], int(lengths[int(ids[i])]))
        if cl >= 0:
            counts[cl] += 1.0
    total = 0.0
    for i in range(N_LEN):
        total += counts[i]
    prior = np.zeros(N_LEN, dtype=np.float64)
    if total > 0:
        for i in range(N_LEN):
            prior[i] = (counts[i] + 0.5) / (total + 0.5 * N_LEN)
    return prior, total


@njit
def score_mix(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    space_mask, prior, term_cho_len,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_space = 0
    n_hard_space = 0
    n_easy_space = 0
    local_sum = 0.0
    mix_sum = 0.0
    space_local = 0.0
    space_mix = 0.0
    hard_space_local = 0.0
    hard_space_mix = 0.0
    prior_mass_space = 0.0
    prior_mass_hard = 0.0
    prior_mass_easy = 0.0
    mode = 0
    best = -1.0
    for i in range(N_LEN):
        if prior[i] > best:
            best = prior[i]
            mode = i
    hard_mode = 0
    easy_mode = 0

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
            _r, nll401, log2_mass = projected_nll_from_logs(
                node_log2, legal_terminals, target,
            )
            p401 = 2.0 ** (node_log2[target] - log2_mass)
            after = 1 if position > 0 and int(space_mask[int(ids[position - 1])]) == 1 else 0
            nll_mix = nll401
            if after == 1:
                # reweight legal mass by cho_len prior, then mix
                maximum = -1.0e300
                for terminal in legal_terminals:
                    node = int(terminal)
                    cl = int(term_cho_len[node])
                    w = prior[cl] if cl >= 0 else prior[0]
                    value = node_log2[node] + math.log2(w + 1.0e-30)
                    if value > maximum:
                        maximum = value
                z = 0.0
                tval = 0.0
                for terminal in legal_terminals:
                    node = int(terminal)
                    cl = int(term_cho_len[node])
                    w = prior[cl] if cl >= 0 else prior[0]
                    value = 2.0 ** (node_log2[node] + math.log2(w + 1.0e-30) - maximum)
                    z += value
                    if node == target:
                        tval = value
                p_rew = tval / z if z > 0 else 0.0
                pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_rew
                if pmix < 1.0e-12:
                    pmix = 1.0e-12
                nll_mix = -math.log2(pmix)
            n += 1
            local_sum += nll401
            mix_sum += nll_mix
            if after == 1:
                cl = cho_len_of(codes[token], int(lengths[token]))
                pm = prior[cl] if cl >= 0 else 0.0
                n_space += 1
                space_local += nll401
                space_mix += nll_mix
                prior_mass_space += pm
                if p401 < HARD_P:
                    n_hard_space += 1
                    hard_space_local += nll401
                    hard_space_mix += nll_mix
                    prior_mass_hard += pm
                    if cl == mode:
                        hard_mode += 1
                else:
                    n_easy_space += 1
                    prior_mass_easy += pm
                    if cl == mode:
                        easy_mode += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    ns = float(n_space) if n_space else 1.0
    nhs = float(n_hard_space) if n_hard_space else 1.0
    nes = float(n_easy_space) if n_easy_space else 1.0
    return np.asarray(
        [
            nf, ns, nhs, nes,
            local_sum / nf, mix_sum / nf,
            space_local / ns, space_mix / ns,
            hard_space_local / nhs, hard_space_mix / nhs,
            prior_mass_space / ns, prior_mass_hard / nhs, prior_mass_easy / nes,
            float(hard_mode) / nhs, float(easy_mode) / nes,
            float(mode),
        ],
        dtype=np.float64,
    )


def term_cho_lens(legal_codes, legal_lengths, legal_terminals, n_nodes):
    out = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(len(legal_terminals)):
        out[int(legal_terminals[i])] = cho_len_of(legal_codes[i], int(legal_lengths[i]))
    return out


def pack_row(score):
    keys = [
        "n", "n_space", "n_hard_space", "n_easy_space",
        "bpc_401", "bpc_mix",
        "space_bpc_401", "space_bpc_mix",
        "hard_space_bpc_401", "hard_space_bpc_mix",
        "prior_mass_space", "prior_mass_hard", "prior_mass_easy",
        "hard_on_mode", "easy_on_mode", "mode_cho_len",
    ]
    row = {key: float(score[i]) for i, key in enumerate(keys)}
    row["gain"] = row["bpc_401"] - row["bpc_mix"]
    row["space_gain"] = row["space_bpc_401"] - row["space_bpc_mix"]
    row["hard_space_gain"] = row["hard_space_bpc_401"] - row["hard_space_bpc_mix"]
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
    term_cl = term_cho_lens(legal_codes, legal_lengths, legal_terminals, len(parents))
    result = {
        "schema": "GLIM4_01_SPACE_CHO_LEN_V1",
        "verdict": "ORACLE_SPACE_CHO_LEN",
        "config": {"hard_p": HARD_P, "lambda": LAMBDA, "cho_len_bits": CHO_LEN_BITS},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[SCL] train={n}", flush=True)
        prior, n_as = train_prior(train, true_codes, true_lengths, space_mask)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_mix(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, space_mask, prior, term_cl,
        )
        row = pack_row(score)
        row["prior_n"] = float(n_as)
        top = []
        order = np.argsort(-prior)
        for i in order[:6]:
            if prior[int(i)] > 0.01:
                top.append({"cho_len": int(i), "p": float(prior[int(i)])})
        row["prior_top"] = top
        result["scales"][str(n)] = row
        print(
            f"[SCL] n={n} 401={row['bpc_401']:.4f} mix={row['bpc_mix']:.4f} "
            f"({row['gain']:+.4f}) hs_prior={row['prior_mass_hard']:.3f} "
            f"es_prior={row['prior_mass_easy']:.3f} hs_mode={row['hard_on_mode']:.3f} "
            f"es_mode={row['easy_on_mode']:.3f} mode={int(row['mode_cho_len'])}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_mix"] = s1["bpc_mix"] - s10["bpc_mix"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SCL] 1→10 401={result['drop_401']:.4f} mix={result['drop_mix']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_SPACE_CHO_LEN", flush=True)


if __name__ == "__main__":
    main()
