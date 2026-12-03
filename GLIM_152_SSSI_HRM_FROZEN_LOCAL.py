#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM152: semantic-structural self-indexed HRM on a frozen XL136 body."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_136_HYBRID_MUON_LOCAL as g136
import GLIM_148_XL136_AREM_LOCAL as g148
import GLIM_150_GSI_HRM_MQAR_LOCAL as g150
import GLIM_151_GSI_HRM_FROZEN_LOCAL as g151


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM152_SSSI_HRM_FROZEN"
CODE_VERSION = "152_CONTEXT_TENSOR_GLIM_COMPONENT_KERNEL_SELF_INDEX_HRM_V1"
RESULT_PATH = ROOT / "glim_152_sssi_hrm_frozen_results.json"
SMOKE_PATH = ROOT / "glim_152_sssi_hrm_frozen_SMOKE.json"

SEQ = 256
HIDDEN = 768
KEY_DIM = 64
LEVELS = int(math.log2(SEQ)) + 1
TRAIN_STEPS = 1_000
TRAIN_BATCH = 4
EVAL_WINDOWS = 128
LR = 2e-3
WEIGHT_DECAY = 1e-4
SEED = 152_001
SHUFFLE_SEED = 152_019
FREQ_BINS = 10
GAIN_GATE = 0.050
OWNERSHIP_GATE = 0.020
SOFTPLUS_ONE_BIAS = g150.SOFTPLUS_ONE_BIAS


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _component_maps(
    chars: list[str], train: np.ndarray
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    cho = torch.empty(len(chars), dtype=torch.long)
    jung = torch.empty(len(chars), dtype=torch.long)
    jong = torch.empty(len(chars), dtype=torch.long)
    hangul: list[int] = []
    for token_id, ch in enumerate(chars):
        if len(ch) == 1 and g150.HANGUL_BASE <= ord(ch) < g150.HANGUL_BASE + g150.HANGUL_COUNT:
            index = ord(ch) - g150.HANGUL_BASE
            cho[token_id] = index // (g150.JUNG * g150.JONG)
            jung[token_id] = (index % (g150.JUNG * g150.JONG)) // g150.JONG
            jong[token_id] = index % g150.JONG
            hangul.append(token_id)
        else:
            # Non-Hangul shares a component only with itself.
            cho[token_id] = g150.CHO + token_id
            jung[token_id] = g150.JUNG + token_id
            jong[token_id] = g150.JONG + token_id
    true = {"cho": cho, "jung": jung, "jong": jong}
    shuffled = {name: value.clone() for name, value in true.items()}
    frequency = np.bincount(train, minlength=len(chars)).astype(np.int64)
    ordered = np.asarray(
        sorted(hangul, key=lambda i: (int(frequency[i]), i)), dtype=np.int64
    )
    rng = np.random.RandomState(SHUFFLE_SEED)
    bins: list[dict[str, Any]] = []
    for band in np.array_split(ordered, FREQ_BINS):
        donors = band.copy()
        rng.shuffle(donors)
        dst = torch.from_numpy(band)
        src = torch.from_numpy(donors)
        for name in shuffled:
            shuffled[name][dst] = true[name][src]
        bins.append({
            "rows": int(len(band)),
            "freq_min": int(frequency[band].min()),
            "freq_max": int(frequency[band].max()),
        })
    moved = float(
        (shuffled["cho"][torch.from_numpy(ordered)] != true["cho"][torch.from_numpy(ordered)])
        .float().mean()
    )
    if moved < 0.85:
        raise RuntimeError(f"component shuffle moved too little {moved}")
    return true, shuffled, {
        "vocab": len(chars),
        "hangul_rows": len(hangul),
        "nonhangul_rows": len(chars) - len(hangul),
        "shuffle_seed": SHUFFLE_SEED,
        "frequency_bins": bins,
        "cho_moved_rate": moved,
        "true_counts": {
            name: int(torch.unique(value[torch.from_numpy(ordered)]).numel())
            for name, value in true.items()
        },
    }


class LevelGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 32)
        self.fc2 = nn.Linear(32, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.softplus(
            self.fc2(F.gelu(self.fc1(features))).squeeze(-1) + SOFTPLUS_ONE_BIAS
        )


class ContextStructuralGSI(nn.Module):
    def __init__(
        self,
        vocab: int,
        mode: str,
        component_map: dict[str, torch.Tensor] | None,
    ) -> None:
        super().__init__()
        if mode not in ("context", "true", "shuffle"):
            raise ValueError(mode)
        self.vocab = vocab
        self.mode = mode
        self.proj = nn.Linear(HIDDEN, KEY_DIM, bias=False)
        self.gate = LevelGate()
        self.raw_component = nn.Parameter(torch.full((4,), -2.0))
        self.raw_strength = nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.zeros(()))
        level_map = g150._fenwick_level_map(SEQ)
        rows = torch.arange(SEQ, dtype=torch.long)
        self.register_buffer("levels", level_map[rows, :SEQ].to(torch.long))
        if component_map is None:
            component_map = {
                "cho": torch.zeros(vocab, dtype=torch.long),
                "jung": torch.zeros(vocab, dtype=torch.long),
                "jong": torch.zeros(vocab, dtype=torch.long),
            }
        for name, value in component_map.items():
            self.register_buffer(name, value.clone())

    def _structural_kernel(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "context":
            return torch.ones(x.size(0), SEQ, SEQ, device=x.device)
        weights = F.softplus(self.raw_component)
        same_cho = (self.cho[x].unsqueeze(2) == self.cho[x].unsqueeze(1)).to(torch.float32)
        same_jung = (self.jung[x].unsqueeze(2) == self.jung[x].unsqueeze(1)).to(torch.float32)
        same_jong = (self.jong[x].unsqueeze(2) == self.jong[x].unsqueeze(1)).to(torch.float32)
        same_full = (x.unsqueeze(2) == x.unsqueeze(1)).to(torch.float32)
        numerator = (
            1.0 + weights[0] * same_cho + weights[1] * same_jung
            + weights[2] * same_jong + weights[3] * same_full
        )
        return numerator / (1.0 + weights.sum())

    def forward(
        self, body_logits: torch.Tensor, hidden: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b = x.size(0)
        vectors = F.normalize(self.proj(hidden.float()), dim=-1)
        context_sim = torch.einsum("bqd,bkd->bqk", vectors, vectors)
        sim = context_sim * self._structural_kernel(x)
        levels = self.levels.to(x.device)
        active = levels > 0
        values = torch.cat(
            (x[:, 1:], torch.zeros(b, 1, dtype=x.dtype, device=x.device)), dim=1
        )
        index = values.unsqueeze(1).expand(-1, SEQ, -1)
        energies: list[torch.Tensor] = []
        counts: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for level in range(1, LEVELS + 1):
            mask = (levels == level).to(sim.dtype)
            masks.append(mask)
            energies.append((sim.square() * mask).sum(dim=-1))
            counts.append(mask.sum(dim=-1).expand(b, -1))
        energy = torch.stack(energies, dim=-1)
        count = torch.stack(counts, dim=-1)
        mean = count / KEY_DIM
        std = torch.sqrt(2.0 * count.clamp_min(1.0)) / KEY_DIM
        z = ((energy - mean) / std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        level_feature = torch.linspace(
            1.0 / LEVELS, 1.0, LEVELS, device=x.device
        ).view(1, 1, -1).expand_as(z)
        features = torch.stack(
            (z, torch.log1p(count) / math.log1p(SEQ), level_feature), dim=-1
        )
        gate = self.gate(features) * (count > 0).to(features.dtype)
        mixed = torch.zeros(b, SEQ, self.vocab, device=x.device, dtype=torch.float32)
        for li, mask in enumerate(masks):
            read = torch.zeros_like(mixed)
            read.scatter_add_(2, index, sim * mask)
            mixed = mixed + gate[:, :, li].unsqueeze(-1) * read
        scale = self.log_scale.exp().clamp(0.125, 32.0)
        strength = 2.0 * torch.tanh(self.raw_strength)
        logits = body_logits + strength * scale * mixed
        return logits, {
            "strength": strength.detach(),
            "scale": scale.detach(),
            "gate": gate.detach(),
            "component_weights": F.softplus(self.raw_component.detach()),
            "exact_token_hit": ((x.unsqueeze(2) == x.unsqueeze(1)) & active.unsqueeze(0)).any(dim=-1),
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "strength": float(2.0 * torch.tanh(self.raw_strength.detach())),
            "scale": float(self.log_scale.detach().exp()),
            "component_weights": F.softplus(self.raw_component.detach()).cpu().tolist(),
            "gate_rms": float(self.gate.fc2.weight.detach().square().mean().sqrt()),
            "projection_norm": float(self.proj.weight.detach().norm()),
        }


@torch.no_grad()
def _body_hidden(body: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    body.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        h = body.emb(x)
        for block, ffn in zip(body.stack.blocks, body.ffn):
            h = block(h)
            h = h + body.drop(ffn(h))
        h = body.stack.post_blocks_norm(h)
        logits = body.head(h)
    return logits.float(), h.float()


def _fresh_heads(
    vocab: int,
    true_map: dict[str, torch.Tensor],
    shuffle_map: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, ContextStructuralGSI]:
    _seed(SEED)
    context = ContextStructuralGSI(vocab, "context", None).to(device)
    _seed(SEED)
    true = ContextStructuralGSI(vocab, "true", true_map).to(device)
    _seed(SEED)
    shuffle = ContextStructuralGSI(vocab, "shuffle", shuffle_map).to(device)
    counts = {sum(p.numel() for p in model.parameters()) for model in (context, true, shuffle)}
    if len(counts) != 1:
        raise RuntimeError(f"parameter mismatch {counts}")
    return {"B_context": context, "D_true": true, "E_shuffle": shuffle}


def _self_tests(
    body: nn.Module,
    heads: dict[str, ContextStructuralGSI],
    vocab: int,
    device: torch.device,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(152_777)
    x = torch.randint(0, vocab, (2, SEQ), generator=gen).to(device)
    x[:, 80:96] = x[:, 16:32]
    base, hidden = _body_hidden(body, x)
    identity: dict[str, float] = {}
    for name, head in heads.items():
        out, _ = head(base, hidden, x)
        identity[name] = float((out - base).abs().max())
        if identity[name] != 0.0:
            raise RuntimeError(f"{name} step0 identity {identity[name]}")
    true = heads["D_true"]
    true.raw_strength.data.fill_(0.1)
    out_a, _ = true(base, hidden, x)
    x2 = x.clone()
    x2[:, 160:] = torch.flip(x2[:, 160:], dims=[1])
    out_b, _ = true(base, hidden, x2)
    future_error = float((out_a[:, :159] - out_b[:, :159]).abs().max())
    if future_error > 1e-6:
        raise RuntimeError(f"future leak {future_error}")
    target = torch.roll(x, shifts=-1, dims=1)
    true.zero_grad(set_to_none=True)
    logits, _ = true(base, hidden, x)
    loss = F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1))
    loss.backward()
    grads = {
        "strength": float(true.raw_strength.grad.abs()),
        "gate": float(true.gate.fc2.weight.grad.abs().max()),
        "projection": float(true.proj.weight.grad.abs().max()),
        "component": float(true.raw_component.grad.abs().max()),
    }
    if min(grads.values()) <= 0 or not all(math.isfinite(v) for v in grads.values()):
        raise RuntimeError(f"dead gradient {grads}")
    return {
        "step0_identity_max_abs": identity,
        "future_prefix_max_abs": future_error,
        "gradient_max": grads,
    }


def _batch(arr: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.stack([arr[int(s):int(s) + SEQ] for s in starts])).long().to(device)
    y = torch.from_numpy(np.stack([arr[int(s) + 1:int(s) + SEQ + 1] for s in starts])).long().to(device)
    return x, y


def _train(
    body: nn.Module,
    heads: dict[str, ContextStructuralGSI],
    train: np.ndarray,
    device: torch.device,
    steps: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    starts = g136.g61.창만들기(train, g136.g61.TRAIN_STRIDE).copy()
    rng = np.random.RandomState(SEED)
    rng.shuffle(starts)
    ptr = 0
    opts = {
        name: torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        for name, head in heads.items()
    }
    history: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if ptr + batch_size > len(starts):
            rng.shuffle(starts)
            ptr = 0
        x, y = _batch(train, starts[ptr:ptr + batch_size], device)
        ptr += batch_size
        base, hidden = _body_hidden(body, x)
        base_loss = F.cross_entropy(base.reshape(-1, base.shape[-1]), y.reshape(-1)).detach()
        row: dict[str, Any] = {"step": step, "A_body_bits": float(base_loss / math.log(2.0))}
        for name, head in heads.items():
            head.train()
            opts[name].zero_grad(set_to_none=True)
            logits, _ = head(base, hidden, x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise RuntimeError(f"{name} non-finite at step {step}")
            opts[name].step()
            row[name] = {
                "bits": float(loss.detach() / math.log(2.0)),
                "gain": float((base_loss - loss.detach()) / math.log(2.0)),
            }
        if step == 1 or step % 100 == 0 or step == steps:
            history.append(row)
            rate = step / max(time.time() - t0, 1e-9)
            print(
                f"[152-TRAIN {step:4d}/{steps}] A={row['A_body_bits']:.4f} "
                + " ".join(f"{n}={row[n]['bits']:.4f}({row[n]['gain']:+.4f})" for n in heads)
                + f" {rate:.2f}it/s eta={(steps-step)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
        del x, y, base, hidden
    return history


@torch.no_grad()
def _evaluate(
    body: nn.Module,
    heads: dict[str, ContextStructuralGSI],
    val: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    sums = {"A_body": 0.0, **{name: 0.0 for name in heads}}
    tokens = 0
    hit_n = 0
    hit_sums = {"A_body": 0.0, **{name: 0.0 for name in heads}}
    for left in range(0, len(starts), batch_size):
        x, y = _batch(val, starts[left:left + batch_size], device)
        base, hidden = _body_hidden(body, x)
        base_nll = F.cross_entropy(
            base.reshape(-1, base.shape[-1]), y.reshape(-1), reduction="none"
        ).view_as(y)
        sums["A_body"] += float(base_nll.sum())
        outputs: dict[str, torch.Tensor] = {}
        hit = None
        for name, head in heads.items():
            head.eval()
            logits, diag = head(base, hidden, x)
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
            ).view_as(y)
            sums[name] += float(nll.sum())
            outputs[name] = nll
            if name == "D_true":
                hit = diag["exact_token_hit"]
        assert hit is not None
        hit_n += int(hit.sum())
        hit_sums["A_body"] += float(base_nll[hit].sum())
        for name, nll in outputs.items():
            hit_sums[name] += float(nll[hit].sum())
        tokens += y.numel()
    return {
        "arms": {
            name: {"bpc": value / (tokens * math.log(2.0)), "tokens": tokens}
            for name, value in sums.items()
        },
        "repeated_token_slice": {
            "hit_rate": hit_n / tokens,
            "tokens": hit_n,
            "bpc": {
                name: value / (hit_n * math.log(2.0)) if hit_n else None
                for name, value in hit_sums.items()
            },
        },
    }


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[152-SAVE] {path.resolve()}", flush=True)


def run(smoke: bool) -> None:
    started = time.time()
    g136._configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM152 requires CUDA through the shared GPU bus")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[152-DEVICE] {torch.cuda.get_device_name(0)}", flush=True)
    train, val, chars = g148._load_data()
    body, checkpoint = g151._load_frozen_body(chars, device)
    true_map, shuffle_map, map_audit = _component_maps(chars, train)
    heads = _fresh_heads(len(chars), true_map, shuffle_map, device)
    tests = _self_tests(body, heads, len(chars), device)
    print("[152-SELFTEST] " + json.dumps(tests), flush=True)
    del heads
    torch.cuda.empty_cache()
    heads = _fresh_heads(len(chars), true_map, shuffle_map, device)
    steps = 3 if smoke else TRAIN_STEPS
    batch_size = 2 if smoke else TRAIN_BATCH
    history = _train(body, heads, train, device, steps, batch_size)
    starts = g136.g61.창만들기(val, SEQ, limit=4 if smoke else EVAL_WINDOWS)
    evaluation = _evaluate(body, heads, val, starts, device, batch_size)
    arms = evaluation["arms"]
    print(
        "[152-EVAL] " + " ".join(f"{name}={row['bpc']:.5f}" for name, row in arms.items()),
        flush=True,
    )
    if smoke:
        _save(SMOKE_PATH, {
            "experiment": EXPERIMENT,
            "code_version": CODE_VERSION,
            "smoke": True,
            "bpc": float(arms["D_true"]["bpc"]),
            "self_tests": tests,
            "evaluation": evaluation,
            "seconds": time.time() - started,
        })
        return
    gain_a = arms["A_body"]["bpc"] - arms["D_true"]["bpc"]
    gain_b = arms["B_context"]["bpc"] - arms["D_true"]["bpc"]
    gain_e = arms["E_shuffle"]["bpc"] - arms["D_true"]["bpc"]
    checks = {
        "true_gain_vs_body_ge_0p050": gain_a >= GAIN_GATE,
        "true_gain_vs_context_ge_0p020": gain_b >= OWNERSHIP_GATE,
        "true_gain_vs_shuffle_ge_0p020": gain_e >= OWNERSHIP_GATE,
    }
    if all(checks.values()):
        verdict = "PROMOTE_JOINT_50M_GLIM_OWNED"
    elif gain_a >= GAIN_GATE:
        verdict = "GENERIC_CONTEXT_MEMORY_NO_GLIM_OWNERSHIP"
    else:
        verdict = "NO_NATURAL_LANGUAGE_GAIN"
    payload = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "bpc": 3.5,
        "checkpoint": checkpoint,
        "config": {
            "seq": SEQ, "hidden": HIDDEN, "key_dim": KEY_DIM,
            "steps": TRAIN_STEPS, "batch": TRAIN_BATCH,
            "eval_windows": EVAL_WINDOWS, "lr": LR, "seed": SEED,
            "body_frozen": True,
        },
        "component_map_audit": map_audit,
        "self_tests": tests,
        "history": history,
        "evaluation": evaluation,
        "diagnostics": {name: head.diagnostics() for name, head in heads.items()},
        "gains": {
            "D_true_vs_A_body": gain_a,
            "D_true_vs_B_context": gain_b,
            "D_true_vs_E_shuffle": gain_e,
        },
        "checks": checks,
        "verdict": verdict,
        "next": (
            "Joint 50M training only if all ownership gates pass."
            if verdict == "PROMOTE_JOINT_50M_GLIM_OWNED" else
            "Close SSSI-HRM; do not spend a joint 50M run."
        ),
        "seconds": time.time() - started,
        "claim_boundary": (
            "Frozen 50M body and 1000-step context-memory scout at T256; "
            "not joint pretraining, T4096 natural language, 2G slope, meaning, or BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(f"[152-FINAL] {verdict} gains={payload['gains']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.smoke)


if __name__ == "__main__":
    main()
