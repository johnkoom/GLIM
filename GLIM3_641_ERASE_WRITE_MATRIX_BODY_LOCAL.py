#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-641: from-scratch erase/write matrix-state body versus matched TF."""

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

import GLIM_129_H768_T256_SLOPE_LOCAL as g129
import GLIM_155_BCTM_PREFLIGHT_LOCAL as g155


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM3_641_ERASE_WRITE_MATRIX_BODY_LOCAL.json"
SMOKE_OUTPUT = ROOT / "GLIM3_641_ERASE_WRITE_MATRIX_BODY_SMOKE.json"
EXPERIMENT = "GLIM3_641_ERASE_WRITE_MATRIX_BODY_V1"
SEQ = 256
HIDDEN = 256
LAYERS = 4
HEADS = 4
HEAD_DIM = HIDDEN // HEADS
FF_HIDDEN = HIDDEN * 4
TRAIN_CHARS = 5_000_000
VAL_CHARS = 2_000_000
STEPS = 1_000
EFFECTIVE_BATCH = 8
MICRO_BATCH = 2
GRAD_ACCUM = EFFECTIVE_BATCH // MICRO_BATCH
LR = 8.0e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
VAL_WINDOWS = 64
SEED = 641_256_004
GAIN_GATE = 0.03


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[641-SAVE] {path.resolve()}", flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def configure() -> None:
    g129._몸설정()
    g129.g61.HIDDEN = HIDDEN
    g129.g62.HIDDEN = HIDDEN
    g129.g61.N_LAYERS = LAYERS
    g129.g61.SEQ_LEN = SEQ
    g129.g61.TAU_MAX = float(SEQ)
    g129.g62.SEQ_LEN = SEQ
    g129.g62.USE_BF16 = True


class GatedDeltaRule2(nn.Module):
    """Independent erase/write/decay matrix recurrence, implemented from the equation."""

    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must divide heads")
        self.hidden = hidden
        self.heads = heads
        self.dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.erase = nn.Linear(hidden, hidden)
        self.write = nn.Linear(hidden, hidden)
        self.decay = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden, bias=False)
        nn.init.constant_(self.erase.bias, -2.0)
        nn.init.constant_(self.write.bias, -2.0)
        nn.init.constant_(self.decay.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.normalize(q.float().view(batch, length, self.heads, self.dim), dim=-1)
        k = F.normalize(k.float().view(batch, length, self.heads, self.dim), dim=-1)
        v = torch.tanh(v.float().view(batch, length, self.heads, self.dim))
        erase = torch.sigmoid(self.erase(x).float()).view(batch, length, self.heads, self.dim)
        write = torch.sigmoid(self.write(x).float()).view(batch, length, self.heads, self.dim)
        decay = torch.exp(-F.softplus(self.decay(x).float())).view(
            batch, length, self.heads, self.dim
        )
        state = x.new_zeros(batch * self.heads, self.dim, self.dim, dtype=torch.float32)
        outputs: list[torch.Tensor] = []
        for position in range(length):
            q_t = q[:, position].reshape(batch * self.heads, self.dim)
            k_t = k[:, position].reshape(batch * self.heads, self.dim)
            v_t = v[:, position].reshape(batch * self.heads, self.dim)
            b_t = erase[:, position].reshape(batch * self.heads, self.dim)
            w_t = write[:, position].reshape(batch * self.heads, self.dim)
            a_t = decay[:, position].reshape(batch * self.heads, self.dim)
            decayed = state * a_t.unsqueeze(-1)
            erase_read = torch.bmm(
                (b_t * k_t).unsqueeze(1), decayed
            ).squeeze(1)
            state = (
                decayed
                - k_t.unsqueeze(-1) * erase_read.unsqueeze(-2)
                + k_t.unsqueeze(-1) * (w_t * v_t).unsqueeze(-2)
            )
            read = torch.bmm(q_t.unsqueeze(1), state).squeeze(1)
            outputs.append(read.view(batch, self.heads, self.dim))
        output = torch.stack(outputs, dim=1).reshape(batch, length, self.hidden)
        return self.out(output.to(dtype=x.dtype))


class EWBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ff_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.mixer = GatedDeltaRule2(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, ff_hidden), nn.GELU(), nn.Linear(ff_hidden, hidden)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.ff(self.norm2(x))


class EWBody(nn.Module):
    def __init__(self, table: torch.Tensor, hidden: int, layers: int, heads: int) -> None:
        super().__init__()
        self.emb = g129.g62.처방사영(table)
        self.blocks = nn.ModuleList(
            [EWBlock(hidden, heads, FF_HIDDEN) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, int(table.shape[0]))
        self.body_cfg = {
            "kind": "erase_write_matrix_state",
            "hidden": hidden,
            "layers": layers,
            "heads": heads,
            "head_dim": hidden // heads,
            "ff_hidden": FF_HIDDEN,
            "input": "raw_glim58_projection",
        }

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class GLIMTFBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ff_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, ff_hidden), nn.GELU(), nn.Linear(ff_hidden, hidden)
        )
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, hidden = x.shape
        qkv = self.qkv(self.norm1(x)).view(
            batch, length, 3, self.heads, hidden // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, hidden))
        return x + self.ff(self.norm2(x))


class GLIMTransformer(nn.Module):
    def __init__(
        self, table: torch.Tensor, hidden: int, layers: int, heads: int, ff_hidden: int
    ) -> None:
        super().__init__()
        self.emb = g129.g62.처방사영(table)
        self.pos = nn.Parameter(torch.zeros(SEQ, hidden))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [GLIMTFBlock(hidden, heads, ff_hidden) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, int(table.shape[0]))
        self.body_cfg = {
            "kind": "matched_glim_transformer",
            "hidden": hidden,
            "layers": layers,
            "heads": heads,
            "ff_hidden": ff_hidden,
            "input": "raw_glim58_projection",
        }

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids) + self.pos[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_models(chars: list[str], device: torch.device) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    table = g129.g62.구조표만들기(chars, "bits58").to(device)
    torch.manual_seed(SEED)
    ew = EWBody(table, HIDDEN, LAYERS, HEADS).to(device)
    ew_params = count_params(ew)
    fixed_without_ff = None
    best: tuple[int, nn.Module, int] | None = None
    for ff_hidden in range(FF_HIDDEN, HIDDEN * 8 + 1, 16):
        torch.manual_seed(SEED)
        tf = GLIMTransformer(table, HIDDEN, LAYERS, HEADS, ff_hidden).to(device)
        params = count_params(tf)
        error = abs(params - ew_params)
        if best is None or error < best[0]:
            best = (error, tf, ff_hidden)
        else:
            del tf
        if params >= ew_params:
            break
    if best is None:
        raise RuntimeError("failed to match transformer parameters")
    tf = best[1]
    tf_params = count_params(tf)
    ratio = abs(tf_params - ew_params) / ew_params
    if ratio > 0.01:
        raise RuntimeError(f"parameter mismatch EW={ew_params} TF={tf_params}")
    return ew, tf, {
        "EW": ew_params,
        "TF": tf_params,
        "relative_difference": ratio,
        "tf_ff_hidden": best[2],
        "table_shape": list(table.shape),
    }


def self_test(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(SEED)
    layer = GatedDeltaRule2(32, 4).to(device)
    x = torch.randn(2, 12, 32, device=device, requires_grad=True)
    y = layer(x)
    loss = y.square().mean()
    loss.backward()
    grad = sum(
        float(parameter.grad.abs().sum())
        for parameter in layer.parameters()
        if parameter.grad is not None
    )
    result = {
        "shape": list(y.shape),
        "finite": bool(torch.isfinite(y).all() and torch.isfinite(x.grad).all()),
        "gradient_l1": grad,
        "erase_write_distinct": bool(
            layer.erase.weight.data_ptr() != layer.write.weight.data_ptr()
        ),
    }
    if result != {**result, "finite": True, "erase_write_distinct": True} or grad <= 0.0:
        raise RuntimeError(f"self test failed: {result}")
    return result


@torch.no_grad()
def evaluate(model: nn.Module, val: np.ndarray, device: torch.device, windows: int) -> dict[str, float]:
    starts = g129.g61.창만들기(val, SEQ, limit=windows)
    total_loss = 0.0
    total = 0
    model.eval()
    for left in range(0, len(starts), MICRO_BATCH):
        active = starts[left : left + MICRO_BATCH]
        x = torch.as_tensor(
            np.stack([val[start : start + SEQ] for start in active]),
            dtype=torch.long, device=device,
        )
        y = torch.as_tensor(
            np.stack([val[start + 1 : start + SEQ + 1] for start in active]),
            dtype=torch.long, device=device,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total += int(y.numel())
    model.train()
    return {"bpc": total_loss / total / math.log(2.0), "tokens": total}


def train_arm(
    tag: str,
    model: nn.Module,
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    steps: int,
    log_every: int,
    val_windows: int,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY
    )
    warmup = max(1, int(steps * WARMUP_RATIO))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup if step < warmup else 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        ),
    )
    starts = g129.g61.창만들기(train, SEQ)
    rng = np.random.RandomState(SEED)
    rng.shuffle(starts)
    pointer = 0
    losses: list[float] = []
    started = time.time()
    model.train()
    for step in range(steps):
        if pointer + EFFECTIVE_BATCH > len(starts):
            rng.shuffle(starts)
            pointer = 0
        chosen = starts[pointer : pointer + EFFECTIVE_BATCH]
        pointer += EFFECTIVE_BATCH
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(GRAD_ACCUM):
            chunk = chosen[micro * MICRO_BATCH : (micro + 1) * MICRO_BATCH]
            x = torch.as_tensor(
                np.stack([train[start : start + SEQ] for start in chunk]),
                dtype=torch.long, device=device,
            )
            y = torch.as_tensor(
                np.stack([train[start + 1 : start + SEQ + 1] for start in chunk]),
                dtype=torch.long, device=device,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"{tag} non-finite loss step {step+1}")
            (loss / GRAD_ACCUM).backward()
            step_loss += float(loss) / GRAD_ACCUM
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad):
            raise RuntimeError(f"{tag} non-finite gradient step {step+1}")
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)
        if step == 0 or (step + 1) % log_every == 0:
            rate = (step + 1) / max(time.time() - started, 1.0e-9)
            print(
                f"[641/{tag}] step={step+1}/{steps} loss={step_loss:.4f} "
                f"rate={rate:.3f}it/s eta={(steps-step-1)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
    metrics = evaluate(model, val, device, val_windows)
    return {
        "params": count_params(model),
        "body": model.body_cfg,
        "steps": steps,
        "seconds": time.time() - started,
        "rate": steps / max(time.time() - started, 1.0e-9),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "metrics": metrics,
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
    }


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    configure()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    test = self_test(device)
    train_chars = 131_072 if args.smoke else args.train_chars
    steps = 2 if args.smoke else args.steps
    val_windows = 4 if args.smoke else args.val_windows
    train, val, chars = g155._load_data_light(train_chars)
    val = np.ascontiguousarray(val[:VAL_CHARS])
    ew, tf, matching = build_models(chars, device)
    arms = {"EW": ew, "TF": tf}
    if args.only:
        arms = {args.only: arms[args.only]}
    results: dict[str, Any] = {}
    initial = {name: evaluate(model, val, device, val_windows) for name, model in arms.items()}
    for name, model in arms.items():
        torch.cuda.reset_peak_memory_stats(device)
        results[name] = train_arm(
            name, model, train, val, device, steps, args.log_every, val_windows
        )
    verdict = "PARTIAL"
    gain = None
    if set(results) == {"EW", "TF"}:
        gain = results["TF"]["metrics"]["bpc"] - results["EW"]["metrics"]["bpc"]
        verdict = "SCOUT_PASS" if gain >= GAIN_GATE else "KILL_NO_BODY_GAIN"
    payload = {
        "experiment": EXPERIMENT,
        "smoke": bool(args.smoke),
        "verdict": verdict,
        "question": "Can an erase/write matrix-state body beat a matched GLIM-input Transformer before GLIM routing is introduced?",
        "configuration": {
            "seq": SEQ, "hidden": HIDDEN, "layers": LAYERS, "heads": HEADS,
            "train_chars": train_chars, "steps": steps, "effective_batch": EFFECTIVE_BATCH,
            "micro_batch": MICRO_BATCH, "lr": LR, "seed": SEED,
            "external_pretrained_weights_embeddings_teachers": False,
            "external_code_copied": False,
        },
        "hashes": {"code": file_sha256(Path(__file__)), "cache": file_sha256(g129.CACHE_104)},
        "self_test": test,
        "parameter_matching": matching,
        "initial": initial,
        "results": results,
        "gain_TF_minus_EW_bpc": gain,
        "gate": GAIN_GATE,
        "claim_boundary": "Small H256x4 body scout. No GLIM ownership or scaling claim before 50M/100M and true/shuffle hard routing.",
    }
    output = Path(args.output) if args.output else (SMOKE_OUTPUT if args.smoke else OUTPUT)
    save_once(output, payload)
    print(f"[641-FINAL] {verdict} gain={gain}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-windows", type=int, default=VAL_WINDOWS)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--only", choices=("EW", "TF"))
    parser.add_argument("--output")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
