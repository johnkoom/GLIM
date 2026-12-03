#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 620: GLIM58-bound successor retrieval engine.

This is a strict two-arm jackpot scout.

A: GLIM60-style raw 58-bit projection + H512/L6 RWKV body.
B: A + one causal successor-retrieval engine between body halves.

For every earlier position i, B binds the contextual key at i with the fixed
GLIM58 form of x_i and associates it with the already-observed successor
x_(i+1).  Position t queries those causal associations with its own bound key.
Four heads use half-lives 4/16/64/256.  The branch is gated from exact zero, so
step 0 is bit-for-bit identical to A.  There is no STE or learned discrete
operator.  Only B-A >= 0.30 BPC at step 500 survives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as base


EXPERIMENT = "GLIM3_620_GLIM58_BOUND_SUCCESSOR_ENGINE_V1"
HALF_LIVES = (4, 16, 64, 256)
HEADS = 4
KEY_DIM = 32
VALUE_DIM = 32
JACKPOT_GAIN = 0.30


def build_raw_table(chars: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[0.0] * base.STRUCT_DIM] + [base.bits58(char) for char in chars],
        dtype=torch.float32,
    )


def build_binding_table(raw_table: torch.Tensor, heads: int, key_dim: int) -> tuple[torch.Tensor, dict[str, Any]]:
    """Expand GLIM58 by deterministic bit selection; no learned address table."""
    if heads * key_dim < base.STRUCT_DIM:
        raise ValueError("combined binding width must cover all 58 GLIM bits")
    bipolar = raw_table.mul(2.0).sub(1.0)
    # Token 0 is reserved UNK.  The canonical all-zero placeholder otherwise
    # collides with the literal U+0000 fallback frame, so give only UNK a fixed
    # out-of-band binary address.  All real character rows remain untouched.
    unk_stream = "".join(f"{byte:08b}" for byte in hashlib.sha256(b"GLIM620-UNK").digest())
    bipolar[0] = torch.tensor(
        [1.0 if bit == "1" else -1.0 for bit in unk_stream[: base.STRUCT_DIM]],
        dtype=bipolar.dtype,
    )
    # 17 is coprime to 58.  Each head sees a different cyclic view and the
    # combined address covers every source bit at least twice.
    indices = torch.tensor(
        [[((head * key_dim + lane) * 17) % base.STRUCT_DIM for lane in range(key_dim)]
         for head in range(heads)],
        dtype=torch.long,
    )
    table = bipolar[:, indices]
    packed = (table > 0).reshape(table.shape[0], -1).to(torch.uint8).cpu().numpy()
    unique = int(np.unique(np.packbits(packed, axis=1), axis=0).shape[0])
    audit = {
        "rows": int(table.shape[0]),
        "heads": heads,
        "key_dim": key_dim,
        "source_bits": base.STRUCT_DIM,
        "covered_source_bits": int(torch.unique(indices).numel()),
        "unique_rows": unique,
        "collisions": int(table.shape[0] - unique),
        "operation": "fixed GLIM bit select + bipolar bind",
        "unk_address": "reserved fixed 58-bit out-of-band code",
    }
    if audit["covered_source_bits"] != base.STRUCT_DIM or audit["collisions"] != 0:
        raise RuntimeError(f"binding audit failed: {audit}")
    return table.contiguous(), audit


class BoundSuccessorRetrieval(nn.Module):
    """Causal induction memory whose address is contextual state XOR GLIM form."""

    def __init__(
        self,
        binding_table: torch.Tensor,
        hidden: int,
        heads: int = HEADS,
        key_dim: int = KEY_DIM,
        value_dim: int = VALUE_DIM,
        half_lives: tuple[int, ...] = HALF_LIVES,
    ) -> None:
        super().__init__()
        if binding_table.ndim != 3 or binding_table.shape[1:] != (heads, key_dim):
            raise ValueError("binding table shape mismatch")
        if len(half_lives) != heads:
            raise ValueError("one half-life is required per head")
        self.heads = heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.register_buffer("binding_table", binding_table.detach().clone())
        self.register_buffer(
            "log_decay",
            torch.tensor([-math.log(2.0) / float(value) for value in half_lives]),
        )
        self.norm = nn.LayerNorm(hidden)
        self.key = nn.Linear(hidden, heads * key_dim, bias=False)
        self.value = nn.Linear(hidden, heads * value_dim, bias=False)
        self.out = nn.Linear(heads * value_dim, hidden, bias=False)
        self.out_norm = nn.LayerNorm(heads * value_dim)
        self.logit_scale_raw = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))
        self.gate = nn.Parameter(torch.zeros(()))

    @property
    def scale(self) -> torch.Tensor:
        return F.softplus(self.logit_scale_raw) + 1.0e-3

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        work = self.norm(hidden)
        semantic = self.key(work).view(batch, length, self.heads, self.key_dim)
        semantic = F.normalize(semantic, dim=-1, eps=1.0e-6)
        form = self.binding_table[token_ids].to(dtype=semantic.dtype)
        bound = semantic * form
        values = self.value(work).view(batch, length, self.heads, self.value_dim)

        # Source slot 0 is a null. Source slot s>0 stores key_(s-1) -> value_s.
        # For target t, only s<=t is visible, hence value_s is already observed.
        null_key = torch.zeros(
            batch, 1, self.heads, self.key_dim,
            device=hidden.device, dtype=hidden.dtype,
        )
        null_value = torch.zeros(
            batch, 1, self.heads, self.value_dim,
            device=hidden.device, dtype=hidden.dtype,
        )
        source_keys = torch.cat((null_key, bound[:, :-1]), dim=1)
        source_values = torch.cat((null_value, values[:, 1:]), dim=1)
        query = bound.permute(0, 2, 1, 3)
        source_keys_h = source_keys.permute(0, 2, 1, 3)
        source_values_h = source_values.permute(0, 2, 1, 3)
        logits = torch.einsum("bhtk,bhsk->bhts", query, source_keys_h)
        logits = logits * self.scale.to(dtype=logits.dtype)

        target = torch.arange(length, device=hidden.device).view(length, 1)
        source = torch.arange(length, device=hidden.device).view(1, length)
        valid = source <= target
        # Actual source s>0 came from context key i=s-1, so gap=t-i=t-s+1.
        gap = (target - source + 1).clamp_min(1).to(dtype=logits.dtype)
        decay_bias = self.log_decay.to(dtype=logits.dtype).view(self.heads, 1, 1) * gap
        decay_bias[:, :, 0] = 0.0  # null slot is a learned abstention baseline
        logits = logits + decay_bias.unsqueeze(0)
        logits = logits.masked_fill(~valid.view(1, 1, length, length), -1.0e4)
        weights = torch.softmax(logits.float(), dim=-1).to(dtype=hidden.dtype)
        retrieved = torch.einsum("bhts,bhsv->bhtv", weights, source_values_h)
        retrieved = retrieved.permute(0, 2, 1, 3).reshape(
            batch, length, self.heads * self.value_dim
        )
        update = self.out(self.out_norm(retrieved))
        return hidden + torch.tanh(self.gate) * update


class GLIM620Model(nn.Module):
    def __init__(
        self,
        raw_table: torch.Tensor,
        binding_table: torch.Tensor,
        hidden: int,
        layers: int,
        dropout: float,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.projection = base.RawProjection(raw_table, hidden, dropout)
        self.blocks = nn.ModuleList(
            [base.RWKVBlock(hidden, dropout, seq_len, scan_chunk) for _ in range(layers)]
        )
        self.memory_after = max(1, layers // 2) - 1
        self.memory = BoundSuccessorRetrieval(binding_table, hidden)
        self.head = nn.Linear(hidden, int(raw_table.shape[0]))

    def hidden_states(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for index, block in enumerate(self.blocks):
            hidden = block(hidden)
            if index == self.memory_after:
                hidden = self.memory(hidden, token_ids)
        return hidden

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_states(token_ids))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def gate_value(model: GLIM620Model) -> float:
    return float(torch.tanh(model.memory.gate.detach()).cpu())


def evaluate_pair(models, data, starts, args, device, amp_dtype):
    return {
        name: base.evaluate_bpc(
            model, data.val_ids, starts, args.seq_len, args.eval_batch_size, device, amp_dtype
        )
        for name, model in models.items()
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("GLIM3 620 training requires CUDA; use --allow-cpu for smoke only")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    base.seed_everything(args.seed)
    data = base.load_or_build_data(args)
    raw_table = build_raw_table(data.chars)
    binding_table, binding_audit = build_binding_table(raw_table, HEADS, KEY_DIM)

    base.seed_everything(args.seed)
    model_a = base.GLIMLanguageModel(
        raw_table, args.hidden, args.layers, args.dropout,
        args.seq_len, args.scan_chunk, None,
    )
    base.seed_everything(args.seed + 1)
    model_b = GLIM620Model(
        raw_table, binding_table, args.hidden, args.layers, args.dropout,
        args.seq_len, args.scan_chunk,
    )
    init_audit = base.copy_shared_initialization(model_a, (model_b,))
    models = {"A": model_a.to(device), "B": model_b.to(device)}

    with torch.inference_mode():
        probe = torch.arange(min(128, len(data.chars) + 1), device=device).view(1, -1)
        model_a.eval(); model_b.eval()
        logits_a = model_a(probe).float()
        logits_b = model_b(probe).float()
        identity_max = float((logits_a - logits_b).abs().max())
        identity_mismatch = float(
            (logits_a.argmax(-1) != logits_b.argmax(-1)).float().mean()
        )
    if identity_max != 0.0 or identity_mismatch != 0.0:
        raise AssertionError("step-0 identity failed")

    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for name, model in models.items()
    }
    schedulers = {
        name: base.make_scheduler(opt, args.steps, args.warmup_steps, args.min_lr_ratio)
        for name, opt in optimizers.items()
    }
    scaler_enabled = device.type == "cuda" and amp_dtype == torch.float16
    scalers = {
        name: torch.amp.GradScaler("cuda", enabled=scaler_enabled) for name in models
    }
    schedule = base.make_schedule(
        len(data.train_ids), args.seq_len, args.batch_size, args.steps, args.seed + 1
    )
    probe_starts = base.validation_starts(
        len(data.val_ids), args.seq_len, args.step_probe_windows
    )
    final_starts = base.validation_starts(
        len(data.val_ids), args.seq_len, args.final_windows
    )
    config = {
        "experiment": EXPERIMENT,
        "corpus": str(args.corpus),
        "vocab_size": len(data.chars) + 1,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "hidden": args.hidden,
        "layers": args.layers,
        "parameters": {name: parameter_count(model) for name, model in models.items()},
        "binding": binding_audit,
        "half_lives": list(HALF_LIVES),
        "step0_identity": {"max_abs": identity_max, "argmax_mismatch": identity_mismatch},
        "initialization": init_audit,
        "jackpot": "B-A >= 0.30 BPC; otherwise KILL, no PARK",
        "causal_contract": "source i binds context_i to already-seen successor x_(i+1); target t sees i<t only",
        "claim_boundary": "500-step two-arm scout; no GLIM ownership, 2G, 1.5 BPC, or speed claim",
    }
    print(f"[620-DEVICE] {device} AMP={device.type == 'cuda'} dtype={amp_dtype}", flush=True)
    print("[620-CONFIG] " + json.dumps(config, ensure_ascii=False), flush=True)

    curve: list[dict[str, Any]] = []
    started = time.time()
    last_train = {}
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = base.pack_batch(data.train_ids, schedule[zero_step], args.seq_len, device)
        shared_seed = (args.seed * 1_000_003 + step) % (2**63 - 1)
        for name in ("A", "B"):
            base.set_step_seed(shared_seed)
            last_train[name] = base.train_step(
                models[name], optimizers[name], scalers[name], x, y,
                args, device, amp_dtype,
            )
            schedulers[name].step()
        del x, y

        if step % args.bpc_every == 0 or step == args.steps:
            scores = evaluate_pair(models, data, probe_starts, args, device, amp_dtype)
            gain = float(scores["A"]["bpc"] - scores["B"]["bpc"])
            row = {
                "step": step,
                "train_bpc": {name: last_train[name]["train_bpc"] for name in models},
                "heldout_bpc": {name: float(scores[name]["bpc"]) for name in models},
                "gain_B_vs_A": gain,
                "memory_gate": gate_value(model_b),
                "attention_scale": float(model_b.memory.scale.detach().cpu()),
                "lr": schedulers["A"].get_last_lr()[0],
            }
            curve.append(row)
            print(
                f"[BPC {step:4d}] train A={row['train_bpc']['A']:.4f} "
                f"B={row['train_bpc']['B']:.4f} | heldout A={row['heldout_bpc']['A']:.4f} "
                f"B={row['heldout_bpc']['B']:.4f} gain={gain:+.4f} "
                f"gate={row['memory_gate']:+.4f}",
                flush=True,
            )
            base.atomic_json(
                {"experiment": EXPERIMENT, "completed": False, "step": step,
                 "config": config, "curve": curve, "elapsed_seconds": time.time() - started},
                Path(args.results),
            )
        elif step % args.log_every == 0:
            elapsed = time.time() - started
            eta = elapsed / step * (args.steps - step)
            print(f"[RUN] step={step:,}/{args.steps:,} ETA={eta/60:.1f}m", flush=True)

    final_scores = evaluate_pair(models, data, final_starts, args, device, amp_dtype)
    final_gain = float(final_scores["A"]["bpc"] - final_scores["B"]["bpc"])
    verdict = "GLIM3_620_JACKPOT_PROMOTE" if final_gain >= JACKPOT_GAIN else "GLIM3_620_KILL_NOT_JACKPOT"
    result = {
        "experiment": EXPERIMENT,
        "completed": True,
        "config": config,
        "curve": curve,
        "final": {"scores": final_scores, "gain_B_vs_A": final_gain,
                  "memory_gate": gate_value(model_b)},
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "saved_model": None,
    }
    if verdict == "GLIM3_620_JACKPOT_PROMOTE":
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save({"experiment": EXPERIMENT, "config": config,
                    "model_B": model_b.state_dict(), "chars": data.chars,
                    "final": result["final"]}, temporary)
        os.replace(temporary, output)
        result["saved_model"] = str(output)
    base.atomic_json(result, Path(args.results))
    print(
        f"[FINAL] {verdict} A={final_scores['A']['bpc']:.5f} "
        f"B={final_scores['B']['bpc']:.5f} gain={final_gain:+.5f}", flush=True,
    )
    print(f"[SAVE] {args.results}", flush=True)
    if result["saved_model"]:
        print(f"[JACKPOT-SAVE] {result['saved_model']}", flush=True)
    else:
        print("[NO MODEL SAVE] non-jackpot discarded", flush=True)
    return result


def self_test() -> None:
    base.seed_everything(620)
    chars = ["가", "각", "나", "한", "글", " ", ".", "A"]
    raw = build_raw_table(chars)
    binding, audit = build_binding_table(raw, HEADS, KEY_DIM)
    assert audit["collisions"] == 0
    a = base.GLIMLanguageModel(raw, 64, 2, 0.0, 16, 8, None)
    b = GLIM620Model(raw, binding, 64, 2, 0.0, 16, 8)
    base.copy_shared_initialization(a, (b,))
    x = torch.randint(0, len(chars) + 1, (2, 16))
    a.eval(); b.eval()
    la, lb = a(x), b(x)
    assert torch.equal(la, lb)
    with torch.no_grad():
        b.memory.gate.fill_(0.25)
    x2 = x.clone()
    x2[:, 10:] = torch.randint(0, len(chars) + 1, x2[:, 10:].shape)
    p1, p2 = b(x), b(x2)
    assert torch.allclose(p1[:, :10], p2[:, :10], atol=1.0e-5, rtol=1.0e-5)
    loss = F.cross_entropy(p1.transpose(1, 2), torch.randint(0, len(chars) + 1, (2, 16)))
    loss.backward()
    assert b.memory.key.weight.grad is not None
    assert torch.isfinite(b.memory.key.weight.grad).all()
    print("[620-SELF-TEST] PASS")


def parser() -> argparse.ArgumentParser:
    p = base.build_parser()
    p.description = __doc__
    p.set_defaults(
        cache="glim_61_corpus_cache_50m.npz",
        results="glim3_620_local_results.json",
        output="glim3_620_LOCAL_JACKPOT.pt",
        batch_size=8,
        steps=500,
        warmup_steps=100,
        bpc_every=100,
        log_every=50,
        step_probe_windows=64,
    )
    p.add_argument("--final-windows", type=int, default=256)
    return p


def main() -> None:
    args, unknown = parser().parse_known_args()
    if unknown:
        print(f"[620-ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
