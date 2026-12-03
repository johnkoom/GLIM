#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-642: causal error-shaped ternary residual body.

The model keeps raw GLIM58 input and a joint token softmax.  IND and CESQ have
the same parameters and initialization; only the parameter-free quantization
law differs.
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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_642_CAUSAL_ERROR_SHAPED_TERNARY_BODY_V1"
SEED = 642_256_004
INIT_SCALE = 0.25
GAIN_GATE = 0.030


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[642-SAVE] {path.resolve()}", flush=True)


def round_ste(value: torch.Tensor) -> torch.Tensor:
    rounded = torch.round(value)
    return value + (rounded - value).detach()


class ResidualPulseQuantizer(nn.Module):
    """Independent ternary or causal cumulative-error-shaped ternary pulses."""

    def __init__(self, hidden: int, mode: str) -> None:
        super().__init__()
        if mode not in {"IND", "CESQ", "FLOAT"}:
            raise ValueError(f"unknown quantizer mode {mode}")
        self.mode = mode
        initial_raw = math.log(math.expm1(INIT_SCALE))
        self.raw_scale = nn.Parameter(torch.full((hidden,), initial_raw))

    def scale(self) -> torch.Tensor:
        return F.softplus(self.raw_scale.float()) + 1.0e-4

    def normalized(self, delta: torch.Tensor) -> torch.Tensor:
        scale = self.scale().view(1, 1, -1)
        return torch.tanh(delta.float() / scale)

    def pulse(self, normalized: torch.Tensor) -> torch.Tensor:
        if self.mode == "IND":
            return round_ste(normalized)
        if self.mode == "CESQ":
            prefix = torch.cumsum(normalized, dim=1)
            quantized_prefix = round_ste(prefix)
            previous = F.pad(quantized_prefix[:, :-1], (0, 0, 1, 0))
            return quantized_prefix - previous
        return normalized

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        if self.mode == "FLOAT":
            # raw_scale remains present so parameter schemas stay identical.
            return delta + self.raw_scale.sum().to(delta.dtype) * 0.0
        normalized = self.normalized(delta)
        pulses = self.pulse(normalized)
        return (self.scale().view(1, 1, -1) * pulses).to(delta.dtype)


class PulseTransformerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ff_hidden: int, mode: str) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.attn_pulse = ResidualPulseQuantizer(hidden, mode)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, ff_hidden), nn.GELU(), nn.Linear(ff_hidden, hidden)
        )
        self.ff_pulse = ResidualPulseQuantizer(hidden, mode)
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, hidden = x.shape
        qkv = self.qkv(self.norm1(x)).view(
            batch, length, 3, self.heads, hidden // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_delta = self.proj(
            attended.transpose(1, 2).reshape(batch, length, hidden)
        )
        x = x + self.attn_pulse(attn_delta)
        ff_delta = self.ff(self.norm2(x))
        return x + self.ff_pulse(ff_delta)


class PulseGLIMTransformer(nn.Module):
    def __init__(self, table: torch.Tensor, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.emb = g641.g129.g62.처방사영(table)
        self.pos = nn.Parameter(torch.zeros(g641.SEQ, g641.HIDDEN))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [
                PulseTransformerBlock(
                    g641.HIDDEN, g641.HEADS, g641.FF_HIDDEN, mode
                )
                for _ in range(g641.LAYERS)
            ]
        )
        self.norm = nn.LayerNorm(g641.HIDDEN)
        self.head = nn.Linear(g641.HIDDEN, int(table.shape[0]))
        self.body_cfg = {
            "kind": "glim_causal_error_shaped_ternary_transformer",
            "mode": mode,
            "hidden": g641.HIDDEN,
            "layers": g641.LAYERS,
            "heads": g641.HEADS,
            "ff_hidden": g641.FF_HIDDEN,
            "input": "raw_glim58_projection",
            "output": "joint_token_softmax",
        }

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(chars: list[str], device: torch.device, mode: str) -> nn.Module:
    table = g641.g129.g62.구조표만들기(chars, "bits58").to(device)
    torch.manual_seed(SEED)
    return PulseGLIMTransformer(table, mode).to(device)


def schema_identity(chars: list[str], device: torch.device) -> dict[str, Any]:
    left = build_model(chars, device, "IND")
    right = build_model(chars, device, "CESQ")
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state.keys() != right_state.keys():
        raise RuntimeError("IND/CESQ state schemas differ")
    max_abs = max(
        float((left_state[name].float() - right_state[name].float()).abs().max())
        for name in left_state
    )
    result = {
        "IND_params": parameter_count(left),
        "CESQ_params": parameter_count(right),
        "initial_parameter_max_abs": max_abs,
    }
    del left, right
    if result["IND_params"] != result["CESQ_params"] or max_abs != 0.0:
        raise RuntimeError(f"parameter match failed: {result}")
    return result


def mathematical_self_test(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(SEED)
    quantizer = ResidualPulseQuantizer(17, "CESQ").to(device)
    delta = torch.randn(3, 29, 17, device=device, requires_grad=True)
    normalized = quantizer.normalized(delta)
    pulses = quantizer.pulse(normalized)
    prefix_error = torch.cumsum(normalized.detach() - pulses.detach(), dim=1)
    alphabet_error = float((pulses.detach() - torch.round(pulses.detach())).abs().max())
    pulse_abs_max = float(pulses.detach().abs().max())
    prefix_error_max = float(prefix_error.abs().max())

    changed = delta.detach().clone()
    changed[:, 13:] = torch.randn_like(changed[:, 13:]) * 7.0
    original_prefix = quantizer(delta)[:, :13].detach()
    changed_prefix = quantizer(changed)[:, :13].detach()
    future_prefix_max_abs = float((original_prefix - changed_prefix).abs().max())

    output = quantizer(delta)
    loss = output.square().mean()
    loss.backward()
    finite = bool(
        torch.isfinite(output).all()
        and torch.isfinite(delta.grad).all()
        and torch.isfinite(quantizer.raw_scale.grad).all()
    )
    gradient_l1 = float(delta.grad.abs().sum() + quantizer.raw_scale.grad.abs().sum())
    result = {
        "prefix_error_max": prefix_error_max,
        "pulse_abs_max": pulse_abs_max,
        "pulse_integer_max_abs": alphabet_error,
        "future_prefix_max_abs": future_prefix_max_abs,
        "finite": finite,
        "gradient_l1": gradient_l1,
    }
    if prefix_error_max > 0.50001:
        raise RuntimeError(f"prefix error bound failed: {result}")
    if pulse_abs_max > 1.00001 or alphabet_error > 1.0e-6:
        raise RuntimeError(f"ternary pulse alphabet failed: {result}")
    if future_prefix_max_abs != 0.0 or not finite or gradient_l1 <= 0.0:
        raise RuntimeError(f"causality/gradient self-test failed: {result}")
    return result


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val: np.ndarray,
    device: torch.device,
    windows: int,
) -> dict[str, float]:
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
    train_ids: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    steps: int,
    log_every: int,
    val_windows: int,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=g641.LR,
        betas=(0.9, 0.95),
        weight_decay=g641.WEIGHT_DECAY,
    )
    warmup = max(1, int(steps * g641.WARMUP_RATIO))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5
        * (
            1.0
            + math.cos(
                math.pi * (step - warmup) / max(1, steps - warmup)
            )
        ),
    )
    starts = g641.g129.g61.창만들기(train_ids, g641.SEQ)
    rng = np.random.RandomState(SEED)
    rng.shuffle(starts)
    pointer = 0
    losses: list[float] = []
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
            chunk = chosen[
                micro * g641.MICRO_BATCH : (micro + 1) * g641.MICRO_BATCH
            ]
            x = torch.as_tensor(
                np.stack([train_ids[start : start + g641.SEQ] for start in chunk]),
                dtype=torch.long,
                device=device,
            )
            y = torch.as_tensor(
                np.stack(
                    [train_ids[start + 1 : start + g641.SEQ + 1] for start in chunk]
                ),
                dtype=torch.long,
                device=device,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)
            )
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"{tag} non-finite loss at step {step + 1}")
            (loss / g641.GRAD_ACCUM).backward()
            step_loss += float(loss) / g641.GRAD_ACCUM
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise RuntimeError(f"{tag} non-finite gradient at step {step + 1}")
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)
        if step == 0 or (step + 1) % log_every == 0:
            rate = (step + 1) / max(time.time() - started, 1.0e-9)
            print(
                f"[642/{tag}] step={step + 1}/{steps} loss={step_loss:.4f} "
                f"rate={rate:.3f}it/s eta={(steps-step-1)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
    metrics = evaluate(model, val, device, val_windows)
    elapsed = time.time() - started
    scales = torch.cat(
        [
            module.scale().detach().cpu()
            for module in model.modules()
            if isinstance(module, ResidualPulseQuantizer)
        ]
    )
    return {
        "params": parameter_count(model),
        "body": model.body_cfg,
        "steps": steps,
        "seconds": elapsed,
        "rate": steps / max(elapsed, 1.0e-9),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "metrics": metrics,
        "scale_mean_min_max": [
            float(scales.mean()), float(scales.min()), float(scales.max())
        ],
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

    self_test = mathematical_self_test(device)
    train_chars = 131_072 if args.smoke else args.train_chars
    steps = 2 if args.smoke else args.steps
    val_windows = 4 if args.smoke else args.val_windows
    train_ids, val, chars = g641.g155._load_data_light(train_chars)
    val = np.ascontiguousarray(val[: g641.VAL_CHARS])
    matching = schema_identity(chars, device)
    model = build_model(chars, device, args.only)
    initial = evaluate(model, val, device, val_windows)
    torch.cuda.reset_peak_memory_stats(device)
    trained = train(
        args.only,
        model,
        train_ids,
        val,
        device,
        steps,
        args.log_every,
        val_windows,
    )
    payload = {
        "experiment": EXPERIMENT,
        "arm": args.only,
        "smoke": bool(args.smoke),
        "verdict": "SMOKE_PASS" if args.smoke else "AWAIT_PAIRED_MERGE",
        "question": "Does causal cumulative error shaping beat independent ternary residual quantization at identical parameters and initialization?",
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
            "gain_gate_IND_minus_CESQ_bpc": GAIN_GATE,
            "external_pretrained_weights_embeddings_teachers": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "cache": sha256(g641.g129.CACHE_104),
        },
        "self_test": self_test,
        "parameter_matching": matching,
        "initial": initial,
        "result": trained,
        "claim_boundary": "H256x4 T256 body death gate. No GLIM ownership, full-50M, slope, or packed-speed claim.",
    }
    if args.output:
        output = Path(args.output)
    else:
        suffix = "SMOKE" if args.smoke else f"{steps}STEP"
        output = ROOT / f"GLIM3_642_CESQ_{args.only}_{suffix}.json"
    save_once(output, payload)
    print(
        f"[642-FINAL] arm={args.only} bpc={trained['metrics']['bpc']:.6f} "
        f"rate={trained['rate']:.3f}it/s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("IND", "CESQ", "FLOAT"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--val-windows", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
