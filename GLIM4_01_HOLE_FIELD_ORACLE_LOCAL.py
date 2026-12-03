#!/usr/bin/env python3
"""Oracle: 4-01 confusion geometry on the 30M tail×T64-top10 hole.

RANK_CALIB leftover mass is 4-01 rank>=11 while T64 rank<=10.
Asks whether those competitors share 713 cho/jung/jong with the true
syllable (partial address almost done) or are just frequent IDs.
TRUE field-share vs frequency-binned SHUFFLE field-share on the same
top-10 IDs. Not a body. 30M tables only.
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
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_RANK_SLOPE_ORACLE_LOCAL import log2_mass_of


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_HOLE_FIELD_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
K = 10


@njit
def fill_token_nlls(node_log2, token_terminals, mass, out):
    for index in range(len(token_terminals)):
        out[index] = -node_log2[int(token_terminals[index])] + mass


@njit
def topk_ids(nlls, k):
    n = len(nlls)
    ids = np.empty(k, dtype=np.int64)
    used = np.zeros(n, dtype=np.uint8)
    for slot in range(k):
        best = 1.0e300
        best_id = 0
        for index in range(n):
            if used[index] == 1:
                continue
            value = nlls[index]
            if value < best:
                best = value
                best_id = index
        ids[slot] = best_id
        used[best_id] = 1
    return ids


@njit
def score_topk(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats, k,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    nlls = np.empty(len(token_terminals), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    top = np.empty((len(selected_positions), k), dtype=np.int64)
    ranks = np.empty(len(selected_positions), dtype=np.float64)
    true_nlls = np.empty(len(selected_positions), dtype=np.float64)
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
            mass = log2_mass_of(node_log2, legal_terminals)
            fill_token_nlls(node_log2, token_terminals, mass, nlls)
            top[cursor] = topk_ids(nlls, k)
            true_nlls[cursor] = nlls[token]
            better = 0
            ties = 0
            true_nll = nlls[token]
            for index in range(len(nlls)):
                value = nlls[index]
                if value < true_nll:
                    better += 1
                elif value == true_nll:
                    ties += 1
            ranks[cursor] = 1.0 + float(better) + 0.5 * float(ties - 1 if ties > 1 else 0)
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return top, ranks, true_nlls


def pack_share(mask, true_ids, top, kind, cho, jung, jong, shuf_kind, shuf_cho, shuf_jung, shuf_jong, freq, rng):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"n": 0.0}
    cho_hit = jung_hit = jong_hit = cj_hit = 0.0
    shuf_cho_hit = shuf_jung_hit = shuf_cj_hit = 0.0
    rand_cho_hit = uni_cho_hit = 0.0
    hangul_n = 0.0
    top1_true = 0.0
    same_cho_in_top = []
    vocab = np.arange(len(kind), dtype=np.int64)
    hangul_vocab = vocab[kind == 1]
    freq_hangul = freq[hangul_vocab].astype(np.float64)
    freq_hangul = freq_hangul / freq_hangul.sum()
    uni_order = hangul_vocab[np.argsort(-freq[hangul_vocab])]
    for row in idx.tolist():
        tgt = int(true_ids[row])
        ids = top[row]
        top1_true += float(int(ids[0]) == tgt)
        if int(kind[tgt]) != 1:
            continue
        hangul_n += 1.0
        others = [int(x) for x in ids.tolist() if int(x) != tgt][:K]
        if not others:
            continue
        t_cho, t_jung, t_jong = int(cho[tgt]), int(jung[tgt]), int(jong[tgt])
        cho_hit += np.mean([int(cho[i]) == t_cho and int(kind[i]) == 1 for i in others])
        jung_hit += np.mean([int(jung[i]) == t_jung and int(kind[i]) == 1 for i in others])
        jong_hit += np.mean([int(jong[i]) == t_jong and int(kind[i]) == 1 for i in others])
        cj_hit += np.mean([
            int(kind[i]) == 1 and int(cho[i]) == t_cho and int(jung[i]) == t_jung for i in others
        ])
        same_cho_in_top.append(sum(int(cho[i]) == t_cho and int(kind[i]) == 1 for i in others))
        s_cho, s_jung = int(shuf_cho[tgt]), int(shuf_jung[tgt])
        shuf_cho_hit += np.mean([int(shuf_cho[i]) == s_cho and int(shuf_kind[i]) == 1 for i in others])
        shuf_jung_hit += np.mean([int(shuf_jung[i]) == s_jung and int(shuf_kind[i]) == 1 for i in others])
        shuf_cj_hit += np.mean([
            int(shuf_kind[i]) == 1 and int(shuf_cho[i]) == s_cho and int(shuf_jung[i]) == s_jung
            for i in others
        ])
        rand = rng.choice(hangul_vocab, size=min(K, len(hangul_vocab)), replace=False)
        rand = [int(x) for x in rand.tolist() if int(x) != tgt][:K]
        rand_cho_hit += np.mean([int(cho[i]) == t_cho for i in rand]) if rand else 0.0
        uni = [int(x) for x in uni_order.tolist() if int(x) != tgt][:K]
        uni_cho_hit += np.mean([int(cho[i]) == t_cho for i in uni]) if uni else 0.0
    out = {
        "n": float(len(idx)),
        "hangul_n": hangul_n,
        "top1_is_true": top1_true / float(len(idx)),
    }
    if hangul_n:
        out.update({
            "top_same_cho": cho_hit / hangul_n,
            "top_same_jung": jung_hit / hangul_n,
            "top_same_jong": jong_hit / hangul_n,
            "top_same_chojung": cj_hit / hangul_n,
            "shuf_top_same_cho": shuf_cho_hit / hangul_n,
            "shuf_top_same_jung": shuf_jung_hit / hangul_n,
            "shuf_top_same_chojung": shuf_cj_hit / hangul_n,
            "rand_same_cho": rand_cho_hit / hangul_n,
            "unigram_same_cho": uni_cho_hit / hangul_n,
            "mean_same_cho_count": float(np.mean(same_cho_in_top)) if same_cho_in_top else 0.0,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=30_000_000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not args.points.exists():
        raise FileNotFoundError(args.points)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    points = np.load(args.points)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    t64_rank = points["t64_rank"]
    g_rank = points["rank_30000000"]
    true_ids = val[selected]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    freq = np.bincount(payload["train"].astype(np.int64, copy=False)[: args.train_chars], minlength=len(chars))
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, freq, 40_164_010, True,
    )
    kind = np.zeros(len(chars), dtype=np.int64)
    cho = np.zeros(len(chars), dtype=np.int64)
    jung = np.zeros(len(chars), dtype=np.int64)
    jong = np.zeros(len(chars), dtype=np.int64)
    shuf_kind = np.zeros(len(chars), dtype=np.int64)
    shuf_cho = np.zeros(len(chars), dtype=np.int64)
    shuf_jung = np.zeros(len(chars), dtype=np.int64)
    shuf_jong = np.zeros(len(chars), dtype=np.int64)
    for index in range(len(chars)):
        kind[index], cho[index], jung[index], jong[index] = parse_fields(
            true_codes[index], int(true_lengths[index]),
        )
        shuf_kind[index], shuf_cho[index], shuf_jung[index], shuf_jong[index] = parse_fields(
            shuf_codes[index], int(shuf_lengths[index]),
        )
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    print(f"[HF] train={args.train_chars} hole={( (g_rank>=11)&(t64_rank<=10) ).sum()}", flush=True)
    tables = g713.train_tables_variable(
        payload["train"].astype(np.int64, copy=False)[: args.train_chars],
        true_codes, true_lengths, TABLE_BITS_BY_TRAIN[args.train_chars],
    )
    *model, stats = tables
    top, ranks, _nlls = score_topk(
        val, true_codes, true_lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats, K,
    )
    rng = np.random.default_rng(40_164_058)
    hole = (g_rank >= 11.0) & (t64_rank <= 10.0)
    slices = {
        "hole": hole,
        "hole_novel": hole & (labels == 3),
        "hole_far": hole & (labels == 2),
        "hole_novel_w2": hole & (labels == 3) & (word_idx == 2),
        "hole_after_space": hole & (labels == 3) & (word_idx == 1),
        "all_tail": g_rank >= 11.0,
        "all_novel": labels == 3,
    }
    result = {
        "schema": "GLIM4_01_HOLE_FIELD_V1",
        "verdict": "ORACLE_HOLE_FIELD",
        "k": K,
        "rank_check_mean": float(np.mean(np.abs(ranks - g_rank))),
        "slices": {},
        "elapsed_seconds": 0.0,
    }
    for name, mask in slices.items():
        row = pack_share(
            mask, true_ids, top, kind, cho, jung, jong,
            shuf_kind, shuf_cho, shuf_jung, shuf_jong, freq, rng,
        )
        result["slices"][name] = row
        print(
            f"[HF] {name} n={row['n']:.0f} cho={row.get('top_same_cho')} "
            f"shuf={row.get('shuf_top_same_cho')} cj={row.get('top_same_chojung')}",
            flush=True,
        )
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_HOLE_FIELD", flush=True)


if __name__ == "__main__":
    main()
