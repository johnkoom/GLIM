#!/usr/bin/env python3
"""T64 far-heldout BPC sliced by after-space vs mid-word at locked markers.

Retrains the locked T64 recipe (same cache, seed 40101, markers, context 64)
and dumps projected character BPC on the same 1024 linspace points, split by
the original cache space mask. Not a new body. Locates where T64's 1→10 /
10→30 drops actually live.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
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


ROOT = Path(__file__).resolve().parent
SLICE_MARKERS = {1_000_000, 10_000_000, 30_000_000}
LOCKED_MARKERS = "100000,400000,1000000,2000000,4000000,10000000,30000000"


def space_mask_of(characters: list[str]) -> np.ndarray:
    mask = np.zeros(len(characters), dtype=np.int8)
    for index, ch in enumerate(characters):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def word_index(ids: np.ndarray, space_mask: np.ndarray, position: int) -> int:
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


@torch.inference_mode()
def position_nlls(model, validation, positions, context, device, batch_size):
    model.eval()
    nlls = np.zeros(len(positions), dtype=np.float64)
    lengths = np.minimum(positions, context)
    order = np.arange(len(positions))
    for length in np.unique(lengths):
        group_idx = order[lengths == length]
        group = positions[group_idx]
        offsets = np.arange(int(length), 0, -1, dtype=np.int64)
        for begin in range(0, len(group), batch_size):
            sl = slice(begin, begin + batch_size)
            current = group[sl]
            idx = group_idx[sl]
            indices = current[:, None] - offsets[None, :]
            x = torch.as_tensor(validation[indices], device=device, dtype=torch.long)
            target = torch.as_tensor(validation[current], device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x, only_last=True)
            nll = F.cross_entropy(logits.float(), target, reduction="none") / math.log(2.0)
            nlls[idx] = nll.detach().cpu().numpy()
    torch.cuda.synchronize(device)
    return nlls


def pack_slice(nlls, source_val, space_mask, positions):
    after = np.zeros(len(positions), dtype=np.int8)
    widx = np.zeros(len(positions), dtype=np.int8)
    for i, pos in enumerate(positions.tolist()):
        p = int(pos)
        after[i] = 1 if p > 0 and int(space_mask[int(source_val[p - 1])]) == 1 else 0
        widx[i] = min(word_index(source_val, space_mask, p), 4)
    row = {
        "n": float(len(nlls)),
        "bpc": float(nlls.mean()),
        "n_space": float(after.sum()),
        "n_mid": float((1 - after).sum()),
        "space_bpc": float(nlls[after == 1].mean()) if after.any() else None,
        "mid_bpc": float(nlls[after == 0].mean()) if (1 - after).any() else None,
    }
    for bucket in range(1, 5):
        mask = widx == bucket
        row[f"w{bucket}_n"] = float(mask.sum())
        row[f"w{bucket}_bpc"] = float(nlls[mask].mean()) if mask.any() else None
    return row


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
    parser.add_argument("--eval-batch-size", type=int, default=512)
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
    torch.set_float32_matmul_precision("high")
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
    optimizer_steps = 0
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
            current_targets = int(target.numel())
            targets_seen += current_targets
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
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {optimizer_steps}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"non-finite gradient at step {optimizer_steps}")
            optimizer.step()
            optimizer_steps += 1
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
            optimizer_steps += 1
        cursor = marker - 1
        torch.cuda.synchronize(device)
        if marker in SLICE_MARKERS:
            nlls = position_nlls(
                model, validation, sample_positions, args.context, device, args.eval_batch_size,
            )
            row = pack_slice(nlls, source_validation, space_mask, sample_positions)
            slices[str(marker)] = row
            print(
                f"[SLICE] seed={args.seed} train={marker} bpc={row['bpc']:.4f} "
                f"space={row['space_bpc']:.4f} mid={row['mid_bpc']:.4f} "
                f"w1={row['w1_bpc']:.4f} w2={row['w2_bpc']:.4f}",
                flush=True,
            )

    s1 = slices["1000000"]
    s10 = slices["10000000"]
    s30 = slices["30000000"]
    result = {
        "schema": "GLIM4_01_T64_BOUNDARY_SLICE_V1",
        "verdict": "ORACLE_T64_BOUNDARY_SLICE",
        "config": {
            "seed": args.seed,
            "markers": list(markers),
            "slice_markers": sorted(SLICE_MARKERS),
            "cache": str(args.cache),
        },
        "scales": slices,
        "drop_1_10": {
            "all": s1["bpc"] - s10["bpc"],
            "space": s1["space_bpc"] - s10["space_bpc"],
            "mid": s1["mid_bpc"] - s10["mid_bpc"],
            "w1": s1["w1_bpc"] - s10["w1_bpc"],
            "w2": s1["w2_bpc"] - s10["w2_bpc"],
        },
        "drop_10_30": {
            "all": s10["bpc"] - s30["bpc"],
            "space": s10["space_bpc"] - s30["space_bpc"],
            "mid": s10["mid_bpc"] - s30["mid_bpc"],
            "w1": s10["w1_bpc"] - s30["w1_bpc"],
            "w2": s10["w2_bpc"] - s30["w2_bpc"],
        },
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SLICE] 1→10 all={result['drop_1_10']['all']:.4f} "
        f"space={result['drop_1_10']['space']:.4f} mid={result['drop_1_10']['mid']:.4f}",
        flush=True,
    )
    print("[VERDICT] ORACLE_T64_BOUNDARY_SLICE", flush=True)


if __name__ == "__main__":
    main()
