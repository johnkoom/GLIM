#!/usr/bin/env python3
"""T64 last-query attention by character distance at locked 1M/10M/30M.

Not a new body. Asks whether T64's mid-word slope reads the last ~3
characters (4-01's bit horizon) or the far 64-character window. Same
recipe as the locked T64 30M run, seed 40101.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from GLIM4_01_TRANSFORMER_MATCHED_SCALING_LOCAL import (
    LEGAL_VOCAB,
    TransformerLM,
    build_legal_map,
    learning_rate,
    parse_markers,
)
from GLIM4_01_T64_BOUNDARY_SLICE_LOCAL import space_mask_of, word_index


SLICE_MARKERS = {1_000_000, 10_000_000, 30_000_000}
LOCKED_MARKERS = "100000,400000,1000000,2000000,4000000,10000000,30000000"
BINS = (("d0", 0, 0), ("d1", 1, 1), ("d2_3", 2, 3), ("d4_7", 4, 7), ("d8_15", 8, 15), ("d16_31", 16, 31), ("d32_63", 32, 63))


@torch.inference_mode()
def last_query_attn(model, ids):
    hidden = model.token(ids) + model.position(torch.arange(ids.shape[1], device=ids.device))[None, :, :]
    first = None
    last = None
    for block in model.blocks:
        x = block.ln1(hidden)
        attn = block.attention
        batch, steps, _width = x.shape
        qkv = attn.qkv(x).view(batch, steps, 3, attn.heads, attn.head_width)
        query, key, _value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)[:, :, -1:, :]
        key = key.transpose(1, 2)
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * (attn.head_width ** -0.5)
        weight = torch.softmax(scores, dim=-1).mean(dim=1).squeeze(1)
        if first is None:
            first = weight
        last = weight
        hidden = block(hidden)
    return first, last


def pack_attn(first_w, last_w, source_val, space_mask, positions, context_len):
    n = first_w.shape[0]
    dist = np.arange(context_len)[::-1]
    buckets = {"all": [], "w1": [], "w2": [], "w3": [], "w4": []}
    for i, pos in enumerate(positions.tolist()):
        wi = min(word_index(source_val, space_mask, int(pos)), 4)
        buckets["all"].append(i)
        buckets[f"w{wi}"].append(i)

    def summarize(weights, rows):
        if not rows:
            return {name: 0.0 for name, _a, _b in BINS} | {"local3": 0.0, "far8": 0.0, "n": 0.0}
        mat = weights[np.asarray(rows, dtype=np.int64)]
        out = {"n": float(len(rows))}
        for name, lo, hi in BINS:
            mask = (dist >= lo) & (dist <= hi)
            out[name] = float(mat[:, mask].sum(axis=1).mean()) if mask.any() else 0.0
        out["local3"] = float(mat[:, dist <= 2].sum(axis=1).mean())
        out["far8"] = float(mat[:, dist >= 8].sum(axis=1).mean())
        return out

    return {
        "layer0": {name: summarize(first_w, rows) for name, rows in buckets.items()},
        "layer_last": {name: summarize(last_w, rows) for name, rows in buckets.items()},
    }


@torch.inference_mode()
def collect_attn(model, validation, source_val, space_mask, positions, context, device, batch_size):
    model.eval()
    keep = positions[positions >= 1]
    keep = keep[np.minimum(keep, context) == context]
    first_all = []
    last_all = []
    used = []
    offsets = np.arange(context, 0, -1, dtype=np.int64)
    for begin in range(0, len(keep), batch_size):
        current = keep[begin:begin + batch_size]
        indices = current[:, None] - offsets[None, :]
        x = torch.as_tensor(validation[indices], device=device, dtype=torch.long)
        first, last = last_query_attn(model, x)
        first_all.append(first.float().cpu().numpy())
        last_all.append(last.float().cpu().numpy())
        used.append(current)
    first_w = np.concatenate(first_all, axis=0)
    last_w = np.concatenate(last_all, axis=0)
    used_pos = np.concatenate(used, axis=0)
    return pack_attn(first_w, last_w, source_val, space_mask, used_pos, context)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=40101)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--markers", default=LOCKED_MARKERS)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--tokens-per-step", type=int, default=4096)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--expansion", type=int, default=1024)
    parser.add_argument("--peak-lr", type=float, default=3e-4)
    parser.add_argument("--warmup-targets", type=int, default=100_000)
    parser.add_argument("--lr-floor-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    markers = parse_markers(args.markers)
    max_train = markers[-1]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    payload = np.load(args.cache, allow_pickle=True)
    characters = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(characters)
    source_train = np.asarray(payload["train"][:max_train], dtype=np.int32)
    source_validation = np.asarray(payload["val"][: args.validation_chars], dtype=np.int32)
    legal_map, _audit = build_legal_map(characters)
    train = legal_map[source_train]
    validation = legal_map[source_validation]
    sample_positions = np.unique(
        np.linspace(1, len(validation) - 1, min(args.sample_positions, len(validation) - 1), dtype=np.int64)
    )

    model = TransformerLM(
        LEGAL_VOCAB, args.context, args.width, args.layers, args.heads, args.expansion,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.peak_lr, betas=(0.9, 0.95),
        weight_decay=args.weight_decay, fused=True,
    )
    batch_size = max(1, args.tokens_per_step // args.context)
    total_targets = max_train - 1
    cursor = 0
    targets_seen = 0
    slices = {}

    for marker in markers:
        sequence_count = (marker - cursor - 1) // args.context
        starts = cursor + np.arange(sequence_count, dtype=np.int64) * args.context
        rng = np.random.default_rng(args.seed ^ marker)
        rng.shuffle(starts)
        model.train()
        offsets = np.arange(args.context + 1, dtype=np.int64)
        for begin in range(0, sequence_count, batch_size):
            batch_starts = starts[begin:begin + batch_size]
            sequences = train[batch_starts[:, None] + offsets[None, :]]
            x = torch.as_tensor(sequences[:, :-1], device=device, dtype=torch.long)
            target = torch.as_tensor(sequences[:, 1:], device=device, dtype=torch.long)
            targets_seen += int(target.numel())
            lr = learning_rate(
                targets_seen, total_targets, args.peak_lr,
                args.warmup_targets, args.lr_floor_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, LEGAL_VOCAB), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        full_end = cursor + sequence_count * args.context
        remainder = marker - full_end - 1
        if remainder > 0:
            sequence = train[full_end:marker]
            x = torch.as_tensor(sequence[:-1][None, :], device=device, dtype=torch.long)
            target = torch.as_tensor(sequence[1:][None, :], device=device, dtype=torch.long)
            targets_seen += int(target.numel())
            lr = learning_rate(
                targets_seen, total_targets, args.peak_lr,
                args.warmup_targets, args.lr_floor_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, LEGAL_VOCAB), target.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        cursor = marker - 1
        torch.cuda.synchronize(device)
        if marker in SLICE_MARKERS:
            row = collect_attn(
                model, validation, source_validation, space_mask, sample_positions,
                args.context, device, args.eval_batch_size,
            )
            slices[str(marker)] = row
            w2 = row["layer_last"]["w2"]
            print(
                f"[ATTN] train={marker} w2 local3={w2['local3']:.3f} far8={w2['far8']:.3f} "
                f"d0={w2['d0']:.3f} d4_7={w2['d4_7']:.3f} d32_63={w2['d32_63']:.3f}",
                flush=True,
            )

    result = {
        "schema": "GLIM4_01_T64_ATTENTION_SLICE_V1",
        "verdict": "ORACLE_T64_ATTENTION_SLICE",
        "config": {"seed": args.seed, "bins": [name for name, _a, _b in BINS]},
        "scales": slices,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_T64_ATTENTION_SLICE", flush=True)


if __name__ == "__main__":
    main()
