#!/usr/bin/env python3
"""Oracle: 4-01 NLL bucketed by cache-vocab rank, vs T64 30M on the same points.

RANK_SLOPE: retrieval already grows 1→10 and nearly matches T64 at 30M.
This splits leftover BPC into (a) still-worse rank tail vs (b) underconfident
mass at the same rank. Same trie, same 1024 linspace. Not a body.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import echo_label, word_index
from GLIM4_01_NEIGHBOR_GEOMETRY_ORACLE_LOCAL import ranks_from_scores
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_RANK_SLOPE_ORACLE_LOCAL import log2_mass_of
from GLIM4_01_T64_BOUNDARY_SLICE_LOCAL import position_nlls, space_mask_of


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RANK_CALIB_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
DEFAULT_CKPT = ROOT / "GLIM4_01_TRANSFORMER_T64_SEED40101_FAR_30M.pt"
BUCKETS = (("r1", 1.0, 1.0), ("r2_10", 2.0, 10.0), ("r11", 11.0, 1.0e9))


@njit
def rank_and_nll(node_log2, token_terminals, true_id, mass):
    true_nll = -node_log2[int(token_terminals[true_id])] + mass
    better = 0
    ties = 0
    for index in range(len(token_terminals)):
        nll = -node_log2[int(token_terminals[index])] + mass
        if nll < true_nll:
            better += 1
        elif nll == true_nll:
            ties += 1
    rank = 1.0 + float(better) + 0.5 * float(ties - 1 if ties > 1 else 0)
    return rank, true_nll


@njit
def score_rank_nll(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    ranks = np.empty(len(selected_positions), dtype=np.float64)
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
            mass = log2_mass_of(node_log2, legal_terminals)
            ranks[cursor], nlls[cursor] = rank_and_nll(node_log2, token_terminals, token, mass)
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return ranks, nlls


def bucket_row(ranks, nlls, labels, word_idx):
    ranks = np.asarray(ranks, dtype=np.float64)
    nlls = np.asarray(nlls, dtype=np.float64)
    out = {
        "n": float(len(ranks)),
        "bpc": float(nlls.mean()),
        "mean_rank": float(ranks.mean()),
        "rank1_rate": float((ranks <= 1.0).mean()),
    }
    slices = {
        "all": np.ones(len(ranks), dtype=bool),
        "far": labels == 2,
        "novel": labels == 3,
        "w2_novel": (labels == 3) & (word_idx == 2),
        "w2_far": (labels == 2) & (word_idx == 2),
    }
    for slice_name, mask in slices.items():
        if not mask.any():
            continue
        out[f"{slice_name}_n"] = float(mask.sum())
        out[f"{slice_name}_bpc"] = float(nlls[mask].mean())
        out[f"{slice_name}_mean_rank"] = float(ranks[mask].mean())
        out[f"{slice_name}_rank1_rate"] = float((ranks[mask] <= 1.0).mean())
        for bucket, lo, hi in BUCKETS:
            bucket_mask = mask & (ranks >= lo) & (ranks <= hi)
            key = f"{slice_name}_{bucket}"
            out[f"{key}_n"] = float(bucket_mask.sum())
            if bucket_mask.any():
                out[f"{key}_bpc"] = float(nlls[bucket_mask].mean())
                out[f"{key}_mean_rank"] = float(ranks[bucket_mask].mean())
    return out


def t64_rank_nll(checkpoint, chars, val, selected, batch_size):
    import torch
    from GLIM4_01_TRANSFORMER_MATCHED_SCALING_LOCAL import TransformerLM, build_legal_map

    device = torch.device("cuda:0")
    legal_map, _ = build_legal_map(chars)
    validation = legal_map[val.astype(np.int32, copy=False)]
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    model = TransformerLM(
        11172 + 13, int(cfg["context_characters"]), int(cfg["width"]),
        int(cfg["layers"]), int(cfg["heads"]), int(cfg["expansion"]),
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    nlls = position_nlls(model, validation, selected, 64, device, batch_size)
    ranks = np.zeros(len(selected), dtype=np.float64)
    lengths = np.minimum(selected, 64)
    order = np.arange(len(selected))
    model.eval()
    with torch.inference_mode():
        for length in np.unique(lengths):
            group_idx = order[lengths == length]
            group = selected[group_idx]
            offsets = np.arange(int(length), 0, -1, dtype=np.int64)
            for begin in range(0, len(group), batch_size):
                sl = slice(begin, begin + batch_size)
                current = group[sl]
                idx = group_idx[sl]
                indices = current[:, None] - offsets[None, :]
                x = torch.as_tensor(validation[indices], device=device, dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x, only_last=True).float().detach().cpu().numpy()
                cache_logits = logits[:, legal_map]
                for local, pos_i in enumerate(idx.tolist()):
                    ranks[pos_i] = ranks_from_scores(
                        cache_logits[local], int(val[int(current[local])]), True,
                    )
    del model
    torch.cuda.empty_cache()
    return ranks, nlls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--skip-t64", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(chars)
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
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    result = {
        "schema": "GLIM4_01_RANK_CALIB_V1",
        "verdict": "ORACLE_RANK_CALIB",
        "visible_cuda": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    point_blob = {
        "selected": selected,
        "labels": labels,
        "word_idx": word_idx,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[RC] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        ranks, nlls = score_rank_nll(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
        )
        row = bucket_row(ranks, nlls, labels, word_idx)
        result["scales"][str(n)] = row
        point_blob[f"rank_{n}"] = ranks
        point_blob[f"nll_{n}"] = nlls
        print(
            f"[RC] n={n} bpc={row['bpc']:.4f} r1={row['rank1_rate']:.3f} "
            f"r1_bpc={row.get('all_r1_bpc')} r11_bpc={row.get('all_r11_bpc')} "
            f"novel_r1={row.get('novel_r1_n')}",
            flush=True,
        )
        del train
    if not args.skip_t64:
        import torch
        if not args.checkpoint.exists():
            raise FileNotFoundError(args.checkpoint)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for T64 calib; pass --skip-t64")
        print("[RC] T64 30M paired", flush=True)
        t_ranks, t_nlls = t64_rank_nll(args.checkpoint, chars, val, selected, args.eval_batch_size)
        result["t64_30m"] = bucket_row(t_ranks, t_nlls, labels, word_idx)
        result["t64_30m"]["checkpoint"] = str(args.checkpoint)
        point_blob["t64_rank"] = t_ranks
        point_blob["t64_nll"] = t_nlls
        g401 = result["scales"]["30000000"]
        t64 = result["t64_30m"]
        result["paired_30m"] = {}
        for name in ("all", "far", "novel", "w2_novel", "w2_far"):
            for bucket, _, _ in BUCKETS:
                key = f"{name}_{bucket}"
                g_n = g401.get(f"{key}_n", 0.0)
                t_n = t64.get(f"{key}_n", 0.0)
                if g_n or t_n:
                    result["paired_30m"][key] = {
                        "g401_n": g_n,
                        "g401_bpc": g401.get(f"{key}_bpc"),
                        "t64_n": t_n,
                        "t64_bpc": t64.get(f"{key}_bpc"),
                    }
        print(
            f"[RC] T64 bpc={t64['bpc']:.4f} r1={t64['rank1_rate']:.3f} "
            f"r1_bpc={t64.get('all_r1_bpc')} vs 4-01 r1_bpc={g401.get('all_r1_bpc')}",
            flush=True,
        )
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(args.points, **point_blob)
    print("[VERDICT] ORACLE_RANK_CALIB", flush=True)


if __name__ == "__main__":
    main()
