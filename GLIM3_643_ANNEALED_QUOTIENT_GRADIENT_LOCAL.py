#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-643: annealed quotient-gradient preconditioning (AQGP).

The forward model is identical in every arm.  TRUE and SHUFFLE only rotate the
joint-output gradient toward a GLIM-derived group subspace during early steps;
the original head-gradient norm is restored before AdamW.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_641_ERASE_WRITE_MATRIX_BODY_LOCAL as g641
import GLIM3_625_627_MATH_BRAIN_COMMON as common


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_643_ANNEALED_QUOTIENT_GRADIENT_V1"
SEED = 643_256_004
LAMBDA0 = 1.0
ANNEAL_FRACTION = 0.75
TOTAL_GAIN_GATE = 0.030
OWNERSHIP_GATE = 0.015
NON_HANGUL_GROUP = 19


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[643-SAVE] {path.resolve()}", flush=True)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def jong_length_groups(frames: torch.Tensor) -> torch.Tensor:
    """Return 0..18 Hangul jong payload length; all non-Hangul share group 19."""
    frames = frames.detach().float().cpu()
    hangul = frames[:, :5].sum(dim=1) > 0
    weights = torch.tensor([16, 8, 4, 2, 1], dtype=frames.dtype)
    length = torch.round(frames[:, 35:40] @ weights).long()
    if bool((length < 0).any() or (length > 18).any()):
        raise RuntimeError("invalid jong payload length")
    return torch.where(hangul, length, torch.full_like(length, NON_HANGUL_GROUP))


def group_counts(groups: torch.Tensor) -> torch.Tensor:
    return torch.bincount(groups.long(), minlength=NON_HANGUL_GROUP + 1)


def group_project(gradient: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection onto row-constant subspaces for the partition."""
    if gradient.shape[0] != groups.numel():
        raise ValueError("gradient rows and group ids differ")
    flat = gradient.float().reshape(gradient.shape[0], -1)
    count = group_counts(groups).to(device=flat.device, dtype=flat.dtype).clamp_min(1)
    sums = torch.zeros(
        NON_HANGUL_GROUP + 1, flat.shape[1], device=flat.device, dtype=flat.dtype
    )
    sums.index_add_(0, groups, flat)
    mean = sums / count.unsqueeze(1)
    return mean[groups].reshape_as(gradient).to(dtype=gradient.dtype)


def precondition_head_gradient(
    head: nn.Linear, groups: torch.Tensor, strength: float
) -> dict[str, float]:
    if strength <= 0.0:
        return {"strength": 0.0, "cosine": 1.0, "norm_ratio_before_match": 1.0}
    parameters = [head.weight]
    if head.bias is not None:
        parameters.append(head.bias)
    originals = [parameter.grad.detach().float().clone() for parameter in parameters]
    projected = [group_project(value, groups).float() for value in originals]
    transformed = [value + strength * shared for value, shared in zip(originals, projected)]
    old_sq = sum(value.square().sum() for value in originals)
    new_sq = sum(value.square().sum() for value in transformed)
    old_norm = torch.sqrt(old_sq).clamp_min(1.0e-20)
    new_norm = torch.sqrt(new_sq).clamp_min(1.0e-20)
    scale = old_norm / new_norm
    dot = sum((left * right).sum() for left, right in zip(originals, transformed))
    cosine = dot / (old_norm * new_norm)
    for parameter, value in zip(parameters, transformed):
        parameter.grad.copy_((value * scale).to(dtype=parameter.grad.dtype))
    return {
        "strength": float(strength),
        "cosine": float(cosine),
        "norm_ratio_before_match": float(new_norm / old_norm),
    }


def strength_at(step: int, steps: int) -> float:
    active = max(1, int(math.ceil(steps * ANNEAL_FRACTION)))
    if step >= active:
        return 0.0
    return LAMBDA0 * 0.5 * (1.0 + math.cos(math.pi * step / active))


def mathematical_self_test() -> dict[str, Any]:
    torch.manual_seed(SEED)
    groups = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.long)
    value = torch.randn(7, 5)
    projected = group_project(value, groups)
    twice = group_project(projected, groups)
    residual = value - projected
    residual_projection = group_project(residual, groups)
    transformed = value + 0.7 * projected
    transformed_projection = group_project(transformed, groups)
    result = {
        "idempotence_max_abs": float((twice - projected).abs().max()),
        "nullspace_projection_max_abs": float(residual_projection.abs().max()),
        "shared_scale_max_abs": float((transformed_projection - 1.7 * projected).abs().max()),
        "finite": bool(torch.isfinite(transformed).all()),
    }
    if (
        result["idempotence_max_abs"] > 1.0e-6
        or result["nullspace_projection_max_abs"] > 1.0e-6
        or result["shared_scale_max_abs"] > 2.0e-6
        or not result["finite"]
    ):
        raise RuntimeError(f"AQGP mathematical self-test failed: {result}")
    return result


def build_model(chars: list[str], device: torch.device) -> nn.Module:
    table = g641.g129.g62.구조표만들기(chars, "bits58").to(device)
    torch.manual_seed(SEED)
    return g641.GLIMTransformer(
        table, g641.HIDDEN, g641.LAYERS, g641.HEADS, g641.FF_HIDDEN
    ).to(device)


def build_groups(
    chars: list[str], train_ids: np.ndarray, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    true_frames = g641.g129.g62.구조표만들기(chars, "bits58").cpu()
    frequency = np.bincount(train_ids.astype(np.int64), minlength=len(chars)).astype(np.int64)
    char2idx = {character: index for index, character in enumerate(chars)}
    shuffled_frames, shuffle_audit = common.matched_frame_shuffle(
        true_frames, char2idx, frequency, SEED + 77
    )
    true = jong_length_groups(true_frames)
    shuffled = jong_length_groups(shuffled_frames)
    true_counts = group_counts(true)
    shuffled_counts = group_counts(shuffled)
    if not torch.equal(true_counts, shuffled_counts):
        raise RuntimeError("true/shuffle group-size multiset changed")
    moved = float((true != shuffled).float().mean())
    groups = {
        "TRUE": true.to(device=device),
        "SHUFFLE": shuffled.to(device=device),
    }
    audit = {
        "true_counts": true_counts.tolist(),
        "shuffle_counts": shuffled_counts.tolist(),
        "counts_equal": True,
        "group_assignment_moved_rate": moved,
        "frame_shuffle": shuffle_audit,
    }
    return groups, audit


@torch.no_grad()
def evaluate(model: nn.Module, val: np.ndarray, device: torch.device, windows: int) -> dict[str, float]:
    starts = g641.g129.g61.창만들기(val, g641.SEQ, limit=windows)
    total_loss = 0.0
    total = 0
    model.eval()
    for left in range(0, len(starts), g641.MICRO_BATCH):
        active = starts[left : left + g641.MICRO_BATCH]
        x = torch.as_tensor(
            np.stack([val[start : start + g641.SEQ] for start in active]),
            dtype=torch.long,
            device=device,
        )
        y = torch.as_tensor(
            np.stack([val[start + 1 : start + g641.SEQ + 1] for start in active]),
            dtype=torch.long,
            device=device,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        total_loss += float(
            F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            )
        )
        total += int(y.numel())
    model.train()
    return {"bpc": total_loss / total / math.log(2.0), "tokens": total}


def train(
    tag: str,
    model: nn.Module,
    groups: torch.Tensor | None,
    train_ids: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    steps: int,
    log_every: int,
    val_windows: int,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=g641.LR, betas=(0.9, 0.95), weight_decay=g641.WEIGHT_DECAY
    )
    warmup = max(1, int(steps * g641.WARMUP_RATIO))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))),
    )
    starts = g641.g129.g61.창만들기(train_ids, g641.SEQ)
    rng = np.random.RandomState(SEED)
    rng.shuffle(starts)
    pointer = 0
    losses: list[float] = []
    geometry: list[dict[str, float]] = []
    started = time.time()
    model.train()
    for step in range(steps):
        if pointer + g641.EFFECTIVE_BATCH > len(starts):
            rng.shuffle(starts)
            pointer = 0
        chosen = starts[pointer : pointer + g641.EFFECTIVE_BATCH]
        pointer += g641.EFFECTIVE_BATCH
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(g641.GRAD_ACCUM):
            chunk = chosen[micro * g641.MICRO_BATCH : (micro + 1) * g641.MICRO_BATCH]
            x = torch.as_tensor(
                np.stack([train_ids[start : start + g641.SEQ] for start in chunk]),
                dtype=torch.long,
                device=device,
            )
            y = torch.as_tensor(
                np.stack([train_ids[start + 1 : start + g641.SEQ + 1] for start in chunk]),
                dtype=torch.long,
                device=device,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"{tag} non-finite loss at step {step + 1}")
            (loss / g641.GRAD_ACCUM).backward()
            step_loss += float(loss) / g641.GRAD_ACCUM
        record = {"strength": 0.0, "cosine": 1.0, "norm_ratio_before_match": 1.0}
        if groups is not None:
            record = precondition_head_gradient(model.head, groups, strength_at(step, steps))
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise RuntimeError(f"{tag} non-finite gradient at step {step + 1}")
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)
        geometry.append(record)
        if step == 0 or (step + 1) % log_every == 0:
            rate = (step + 1) / max(time.time() - started, 1.0e-9)
            print(
                f"[643/{tag}] step={step + 1}/{steps} loss={step_loss:.4f} "
                f"lambda={record['strength']:.3f} cos={record['cosine']:.4f} "
                f"rate={rate:.3f}it/s eta={(steps-step-1)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
    metrics = evaluate(model, val, device, val_windows)
    elapsed = time.time() - started
    return {
        "params": parameter_count(model),
        "body": {**model.body_cfg, "output": "joint_token_softmax"},
        "optimizer_intervention": tag,
        "steps": steps,
        "seconds": elapsed,
        "rate": steps / max(elapsed, 1.0e-9),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "metrics": metrics,
        "geometry_mean": {
            key: float(np.mean([row[key] for row in geometry]))
            for key in geometry[0]
        },
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
    }


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    g641.configure()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    self_test = mathematical_self_test()
    train_chars = 131_072 if args.smoke else args.train_chars
    steps = 2 if args.smoke else args.steps
    val_windows = 4 if args.smoke else args.val_windows
    train_ids, val, chars = g641.g155._load_data_light(train_chars)
    val = np.ascontiguousarray(val[: g641.VAL_CHARS])
    group_tables, group_audit = build_groups(chars, train_ids, device)
    model = build_model(chars, device)
    torch.manual_seed(SEED)
    reference = build_model(chars, device)
    state_error = max(
        float((model.state_dict()[name].float() - reference.state_dict()[name].float()).abs().max())
        for name in model.state_dict()
    )
    if state_error != 0.0:
        raise RuntimeError("initialization identity failed")
    del reference
    initial = evaluate(model, val, device, val_windows)
    torch.cuda.reset_peak_memory_stats(device)
    active_groups = None if args.only == "BASE" else group_tables[args.only]
    trained = train(
        args.only, model, active_groups, train_ids, val, device,
        steps, args.log_every, val_windows,
    )
    payload = {
        "experiment": EXPERIMENT,
        "arm": args.only,
        "smoke": bool(args.smoke),
        "verdict": "SMOKE_PASS" if args.smoke else "AWAIT_PAIRED_MERGE",
        "question": "Can annealed GLIM quotient-gradient preconditioning improve LM learning without changing forward capacity?",
        "configuration": {
            "seq": g641.SEQ,
            "hidden": g641.HIDDEN,
            "layers": g641.LAYERS,
            "heads": g641.HEADS,
            "train_chars": train_chars,
            "steps": steps,
            "effective_batch": g641.EFFECTIVE_BATCH,
            "micro_batch": g641.MICRO_BATCH,
            "lr": g641.LR,
            "seed": SEED,
            "lambda0": LAMBDA0,
            "anneal_fraction": ANNEAL_FRACTION,
            "total_gain_gate": TOTAL_GAIN_GATE,
            "ownership_gate": OWNERSHIP_GATE,
            "external_pretrained_weights_embeddings_teachers": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "cache": sha256(g641.g129.CACHE_104),
        },
        "self_test": self_test,
        "initial_parameter_max_abs": state_error,
        "group_audit": group_audit,
        "initial": initial,
        "result": trained,
        "claim_boundary": "H256x4 T256 optimizer death gate; no 50M, slope, or packed-speed claim.",
    }
    if args.output:
        output = Path(args.output)
    else:
        suffix = "SMOKE" if args.smoke else f"{steps}STEP"
        output = ROOT / f"GLIM3_643_AQGP_{args.only}_{suffix}.json"
    save_once(output, payload)
    print(
        f"[643-FINAL] arm={args.only} bpc={trained['metrics']['bpc']:.6f} "
        f"rate={trained['rate']:.3f}it/s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("BASE", "TRUE", "SHUFFLE"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--val-windows", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
