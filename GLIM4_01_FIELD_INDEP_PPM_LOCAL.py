#!/usr/bin/env python3
"""GLIM4-01 FIPP: independent Hangul-field PPM mixed into 4-01.

SA copy neighborhoods do not thin the 4-01-hard tail 1→10. JCBN's cho
marginal is not a token probability. This model estimates P(next cho),
P(next jung), P(next jong) separately given a short field context, then
sets P_sa = P(hang) * P(cho) * P(jung) * P(jong). That is a distribution
on the field product space, so unseen syllables can assemble from parts.
Backoff order-2 → order-1 → unigram. Not 4-01 key growth, not identity
tables, not suffix-array retune.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import LAMBDA, TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FIPP_FAR_1M.json"
SCHEMA = "GLIM4_01_FIPP_V1"
SEED = 40_105_931
MIN_CTX = 8
T64_PROJECTED = {
    1_000_000: 5.2907,
    10_000_000: 3.9898,
    30_000_000: 3.6492,
}


def field_key(kind, cho, jung, jong):
    if int(kind) != 1:
        return (0, int(cho), 0, 0)
    return (1, int(cho), int(jung), int(jong))


def empty_node():
    return {
        "n": 0,
        "hang": 0,
        "cho": Counter(),
        "jung": Counter(),
        "jong": Counter(),
        "spec": Counter(),
    }


def add_next(store, ctx, nxt):
    node = store.get(ctx)
    if node is None:
        node = empty_node()
        store[ctx] = node
    node["n"] += 1
    if nxt[0] == 1:
        node["hang"] += 1
        node["cho"][nxt[1]] += 1
        node["jung"][nxt[2]] += 1
        node["jong"][nxt[3]] += 1
    else:
        node["spec"][nxt[1]] += 1


def p_indep(node, nxt):
    n = node["n"]
    if n <= 0:
        return 0.0
    if nxt[0] != 1:
        return node["spec"].get(nxt[1], 0) / n
    hang = node["hang"]
    if hang <= 0:
        return 0.0
    p_hang = hang / n
    p_cho = node["cho"].get(nxt[1], 0) / hang
    p_jung = node["jung"].get(nxt[2], 0) / hang
    p_jong = node["jong"].get(nxt[3], 0) / hang
    return p_hang * p_cho * p_jung * p_jong


def build_stores(kind, cho, jung, jong):
    n = len(kind)
    keys = [field_key(kind[i], cho[i], jung[i], jong[i]) for i in range(n)]
    uni = {}
    ord1 = {}
    ord2 = {}
    for i in range(n):
        nxt = keys[i]
        add_next(uni, (), nxt)
        if i >= 1:
            add_next(ord1, keys[i - 1], nxt)
        if i >= 2:
            add_next(ord2, (keys[i - 2], keys[i - 1]), nxt)
    return keys, uni, ord1, ord2


def p_backoff(uni, ord1, ord2, prev2, prev1, nxt):
    if prev2 is not None and prev1 is not None:
        node = ord2.get((prev2, prev1))
        if node is not None and node["n"] >= MIN_CTX:
            return p_indep(node, nxt), 2, node["n"]
    if prev1 is not None:
        node = ord1.get(prev1)
        if node is not None and node["n"] >= MIN_CTX:
            return p_indep(node, nxt), 1, node["n"]
    node = uni.get(())
    if node is not None and node["n"] >= MIN_CTX:
        return p_indep(node, nxt), 0, node["n"]
    return 0.0, -1, 0


def fill_psa(val_kind, val_cho, val_jung, val_jong, uni, ord1, ord2, selected):
    n = len(val_kind)
    psa = np.zeros(n, dtype=np.float64)
    order = np.full(n, -1, dtype=np.int32)
    selected_set = set(int(x) for x in selected.tolist())
    prev1 = None
    prev2 = None
    for i in range(n):
        nxt = field_key(val_kind[i], val_cho[i], val_jung[i], val_jong[i])
        if i in selected_set:
            p, used, _nctx = p_backoff(uni, ord1, ord2, prev2, prev1, nxt)
            psa[i] = p
            order[i] = used
        prev2 = prev1
        prev1 = nxt
    return psa, order


@njit
def score_fipp(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    psa,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    sum_psa = 0.0
    sum_p401 = 0.0
    beats = 0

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
            _raw, proj_l, log2_mass = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_proj += proj_l
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            p_sa = float(psa[position])
            pmix = p401
            if p_sa > 0.0:
                applied += 1
                sum_psa += p_sa
                sum_p401 += p401
                if p_sa >= p401:
                    beats += 1
                pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_sa
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [
            local_proj, mix_proj, count_sel, float(applied),
            sum_psa, sum_p401, float(beats),
        ],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] FIPP independent field PPM mix", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    train_kind, train_cho, train_jung, train_jong = encode_fields(train, codes, lengths)
    val_kind, val_cho, val_jung, val_jong = encode_fields(val, codes, lengths)
    _keys, uni, ord1, ord2 = build_stores(train_kind, train_cho, train_jung, train_jong)
    psa, order = fill_psa(val_kind, val_cho, val_jung, val_jong, uni, ord1, ord2, selected)
    used = order[selected]
    score = score_fipp(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats, psa,
    )
    count = float(score[2])
    applied = float(score[3])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "sa_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": applied / count,
        "mean_psa": float(score[4] / applied) if applied else 0.0,
        "mean_p401_when_applied": float(score[5] / applied) if applied else 0.0,
        "frac_psa_beats_p401": float(score[6] / applied) if applied else 0.0,
        "frac_order2": float(np.mean(used == 2)),
        "frac_order1": float(np.mean(used == 1)),
        "frac_unigram": float(np.mean(used == 0)),
        "n_ord2_ctx": int(len(ord2)),
        "n_ord1_ctx": int(len(ord1)),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['sa_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} psa={result['mean_psa']:.4f} "
        f"p401={result['mean_p401_when_applied']:.4f} beat={result['frac_psa_beats_p401']:.3f} "
        f"o2={result['frac_order2']:.3f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--local-bits", type=int, default=0)
    parser.add_argument("--linspace-start", type=int, default=1)
    parser.add_argument("--true-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    table_bits = args.local_bits or TABLE_BITS_BY_TRAIN.get(args.train_chars, 24)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    start = max(1, args.linspace_start)
    selected = np.unique(np.linspace(start, len(val) - 1, sample_count, dtype=np.int64))
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    named = [("TRUE", true_codes, true_lengths)]
    if not args.true_only:
        shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        token_codes, token_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 200, False,
        )
        named.extend(
            (
                ("SHUFFLE", shuffle_codes, shuffle_lengths),
                ("TOKEN", token_codes, token_lengths),
            )
        )
    arms = {}
    for name, codes, lengths in named:
        arms[name] = run_arm(
            name, train, val, codes, lengths, selected, trie,
            legal_codes, legal_lengths, table_bits,
        )
    true = arms["TRUE"]
    gates = {
        "fipp_helps_true": true["sa_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.20,
        "not_tanking": true["sa_gain_projected_bpc"] >= -0.010,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["fipp_helps_true"] and ownership and gates["not_tanking"]:
        verdict = "PASS_FIPP_SMOKE_GATES"
    elif gates["not_exploded"] and true["sa_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_FIPP_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_FIPP_SILENT_OR_TAX"
    else:
        verdict = "HOLD_FIPP_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "glim_field_independent_ppm_mix",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "min_ctx": MIN_CTX,
            "lambda": LAMBDA,
            "linspace_start": start,
            "true_only": args.true_only,
        },
        "t64_projected_hint": T64_PROJECTED.get(args.train_chars),
        "arms": arms,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
