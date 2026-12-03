#!/usr/bin/env python3
"""Oracle: who ranks the true next character — 713 shape distance or T64 vectors?

User question: Hangul-as-bits preserves glyph shape. Most LMs find 'meaning'
by vector address distance. Does 713 Hamming retrieve the next syllable, or
does the locked T64 logit (embedding inner product) own that lookup?

Not a body. Not W64HS (no mix into 4-01). TRUE 713 Hamming / frequency-binned
SHUFFLE Hamming / unigram / T64 30M logits. Same 1024 linspace.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import NAMES, echo_label, word_index
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_T64_BOUNDARY_SLICE_LOCAL import space_mask_of
from GLIM4_01_TRANSFORMER_MATCHED_SCALING_LOCAL import TransformerLM, build_legal_map


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_NEIGHBOR_GEOMETRY_ORACLE.json"
DEFAULT_CKPT = ROOT / "GLIM4_01_TRANSFORMER_T64_SEED40101_FAR_30M.pt"
WINDOW = 64


def popcount64(values):
    raw = np.ascontiguousarray(values, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(raw).astype(np.int64)
        return np.unpackbits(raw.view(np.uint8)).reshape(len(raw), 64).sum(axis=1).astype(np.int64)


def hamming_to_vocab(query_code, query_len, codes, lengths):
    n_bit = np.minimum(lengths.astype(np.int64), int(query_len))
    shift_q = np.maximum(0, int(query_len) - n_bit).astype(np.uint64)
    shift_v = np.maximum(0, lengths.astype(np.int64) - n_bit).astype(np.uint64)
    ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    mask = np.where(n_bit >= 64, ones, (np.uint64(1) << n_bit.astype(np.uint64)) - np.uint64(1))
    qa = (np.uint64(query_code) >> shift_q) & mask
    va = (codes.astype(np.uint64) >> shift_v) & mask
    dist = popcount64(np.bitwise_xor(qa, va))
    return dist + np.abs(lengths.astype(np.int64) - int(query_len))


def ranks_from_scores(scores, true_id, higher_is_better):
    true = float(scores[true_id])
    if higher_is_better:
        better = scores > true
        ties = scores == true
    else:
        better = scores < true
        ties = scores == true
    return 1.0 + float(better.sum()) + 0.5 * float(max(int(ties.sum()) - 1, 0))


def pack_ranks(ranks, labels, word_idx):
    arr = np.asarray(ranks, dtype=np.float64)
    out = {
        "n": float(len(arr)),
        "mean_rank": float(arr.mean()),
        "median_rank": float(np.median(arr)),
        "mrr": float((1.0 / arr).mean()),
        "top10": float((arr <= 10.0).mean()),
    }
    for code, name in enumerate(NAMES):
        mask = labels == code
        if not mask.any():
            continue
        sl = arr[mask]
        out[f"{name}_n"] = float(mask.sum())
        out[f"{name}_mean_rank"] = float(sl.mean())
        out[f"{name}_mrr"] = float((1.0 / sl).mean())
        out[f"{name}_top10"] = float((sl <= 10.0).mean())
    mask = (labels == 3) & (word_idx == 2)
    if mask.any():
        sl = arr[mask]
        out["w2_novel_n"] = float(mask.sum())
        out["w2_novel_mean_rank"] = float(sl.mean())
        out["w2_novel_mrr"] = float((1.0 / sl).mean())
        out["w2_novel_top10"] = float((sl <= 10.0).mean())
    mask = (labels == 2) & (word_idx == 2)
    if mask.any():
        sl = arr[mask]
        out["w2_far_n"] = float(mask.sum())
        out["w2_far_mean_rank"] = float(sl.mean())
        out["w2_far_mrr"] = float((1.0 / sl).mean())
        out["w2_far_top10"] = float((sl <= 10.0).mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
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
    freq = np.bincount(payload["train"].astype(np.int64, copy=False)[:10_000_000], minlength=len(chars)).astype(np.int64)
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, freq, 40_164_010, True,
    )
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

    arms = {name: [] for name in ("unigram", "ham_prev", "ham_window", "ham_prev_shuf", "ham_window_shuf")}
    vocab_n = len(chars)
    print(f"[GEO] vocab={vocab_n} points={len(selected)}", flush=True)
    for pos in selected.tolist():
        i = int(pos)
        tgt = int(val[i])
        prev = int(val[i - 1]) if i > 0 else 0
        start = max(0, i - WINDOW)
        window = val[start:i]
        arms["unigram"].append(ranks_from_scores(freq.astype(np.float64), tgt, True))
        d_prev = hamming_to_vocab(true_codes[prev], int(true_lengths[prev]), true_codes, true_lengths)
        arms["ham_prev"].append(ranks_from_scores(d_prev.astype(np.float64), tgt, False))
        d_prev_s = hamming_to_vocab(shuf_codes[prev], int(shuf_lengths[prev]), shuf_codes, shuf_lengths)
        arms["ham_prev_shuf"].append(ranks_from_scores(d_prev_s.astype(np.float64), tgt, False))
        if len(window) == 0:
            d_win = np.full(vocab_n, 999, dtype=np.int64)
            d_win_s = d_win
        else:
            d_win = np.min(
                np.stack([hamming_to_vocab(true_codes[int(w)], int(true_lengths[int(w)]), true_codes, true_lengths) for w in np.unique(window)]),
                axis=0,
            )
            d_win_s = np.min(
                np.stack([hamming_to_vocab(shuf_codes[int(w)], int(shuf_lengths[int(w)]), shuf_codes, shuf_lengths) for w in np.unique(window)]),
                axis=0,
            )
        arms["ham_window"].append(ranks_from_scores(d_win.astype(np.float64), tgt, False))
        arms["ham_window_shuf"].append(ranks_from_scores(d_win_s.astype(np.float64), tgt, False))

    result = {
        "schema": "GLIM4_01_NEIGHBOR_GEOMETRY_V1",
        "verdict": "ORACLE_NEIGHBOR_GEOMETRY",
        "vocab": vocab_n,
        "arms": {name: pack_ranks(vals, labels, word_idx) for name, vals in arms.items()},
        "elapsed_seconds": 0.0,
    }
    for name, vals in arms.items():
        packed = result["arms"][name]
        print(
            f"[GEO] {name} mean={packed['mean_rank']:.1f} mrr={packed['mrr']:.3f} "
            f"top10={packed['top10']:.3f} w2_novel={packed.get('w2_novel_mean_rank')}",
            flush=True,
        )

    if args.checkpoint.exists() and torch.cuda.is_available():
        device = torch.device("cuda:0")
        legal_map, _ = build_legal_map(chars)
        validation = legal_map[val.astype(np.int32, copy=False)]
        blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = blob["config"]
        model = TransformerLM(
            11172 + 13, int(cfg["context_characters"]), int(cfg["width"]),
            int(cfg["layers"]), int(cfg["heads"]), int(cfg["expansion"]),
        ).to(device)
        model.load_state_dict(blob["state_dict"])
        # batched ranks
        ranks = np.zeros(len(selected), dtype=np.float64)
        lengths = np.minimum(selected, 64)
        order = np.arange(len(selected))
        model.eval()
        with torch.inference_mode():
            for length in np.unique(lengths):
                group_idx = order[lengths == length]
                group = selected[group_idx]
                offsets = np.arange(int(length), 0, -1, dtype=np.int64)
                for begin in range(0, len(group), args.eval_batch_size):
                    sl = slice(begin, begin + args.eval_batch_size)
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
        result["arms"]["t64_logit"] = pack_ranks(ranks, labels, word_idx)
        packed = result["arms"]["t64_logit"]
        print(
            f"[GEO] t64_logit mean={packed['mean_rank']:.1f} mrr={packed['mrr']:.3f} "
            f"top10={packed['top10']:.3f} w2_novel={packed.get('w2_novel_mean_rank')}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_NEIGHBOR_GEOMETRY", flush=True)


if __name__ == "__main__":
    main()
