#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM151: frozen XL136 plus natural-language GSI-HRM ownership scout."""
from __future__ import annotations

import argparse
import hashlib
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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM151_GSI_HRM_FROZEN"
CODE_VERSION = "151_FROZEN_XL136_TOKEN_EXACT_VS_TRUE_VS_SHUFFLED_GSI_HRM_V1"
RESULT_PATH = ROOT / "glim_151_gsi_hrm_frozen_results.json"
SMOKE_PATH = ROOT / "glim_151_gsi_hrm_frozen_SMOKE.json"

SEQ = 256
ADDRESS_DIM = g150.ADDRESS_DIM
LEVELS = int(math.log2(SEQ)) + 1
TRAIN_STEPS = 1_000
TRAIN_BATCH = 4
EVAL_WINDOWS = 128
LR = 3e-3
WEIGHT_DECAY = 1e-4
SEED = 151_001
GAIN_GATE = 0.050
OWNERSHIP_GATE = 0.020
SHUFFLE_SEED = 151_019
FREQ_BINS = 10
SOFTPLUS_ONE_BIAS = g150.SOFTPLUS_ONE_BIAS


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha_tensor(x: torch.Tensor) -> str:
    a = np.ascontiguousarray(x.detach().cpu().numpy())
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def _load_frozen_body(
    chars: list[str], device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(g148.CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    if payload.get("chars_sha256") != g148._chars_sha256(chars):
        raise RuntimeError("GLIM148 checkpoint vocabulary mismatch")
    model = g136._fresh(chars, device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "path": str(g148.CHECKPOINT_PATH),
        "sha256": g148._sha256(g148.CHECKPOINT_PATH),
        "body_metrics_saved": payload.get("body_metrics"),
        "params": sum(p.numel() for p in model.parameters()),
        "all_frozen": all(not p.requires_grad for p in model.parameters()),
    }


def _address_tables(
    chars: list[str], train: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    gen = torch.Generator(device="cpu").manual_seed(g150.SEED)
    r_cho = g150._rademacher((g150.CHO, ADDRESS_DIM), gen)
    r_jung = g150._rademacher((g150.JUNG, ADDRESS_DIM), gen)
    r_jong = g150._rademacher((g150.JONG, ADDRESS_DIM), gen)
    nonhangul_proj = g150._rademacher((58, ADDRESS_DIM), gen) / math.sqrt(58.0)
    bits = g136.g62.구조표만들기(chars, "bits58")
    true = torch.empty(len(chars), ADDRESS_DIM, dtype=torch.float32)
    hangul: list[int] = []
    for token_id, ch in enumerate(chars):
        if len(ch) == 1 and g150.HANGUL_BASE <= ord(ch) < g150.HANGUL_BASE + g150.HANGUL_COUNT:
            index = ord(ch) - g150.HANGUL_BASE
            ci = index // (g150.JUNG * g150.JONG)
            ji = (index % (g150.JUNG * g150.JONG)) // g150.JONG
            ti = index % g150.JONG
            true[token_id] = r_cho[ci] * r_jung[ji] * r_jong[ti]
            hangul.append(token_id)
        else:
            bipolar = bits[token_id] * 2.0 - 1.0
            true[token_id] = torch.tanh(bipolar @ nonhangul_proj)
    true = F.normalize(true, dim=-1)

    frequency = np.bincount(train, minlength=len(chars)).astype(np.int64)
    shuffled = true.clone()
    ordered = np.asarray(
        sorted(hangul, key=lambda i: (int(frequency[i]), i)), dtype=np.int64
    )
    rng = np.random.RandomState(SHUFFLE_SEED)
    bin_audit: list[dict[str, Any]] = []
    for band in np.array_split(ordered, FREQ_BINS):
        donors = band.copy()
        rng.shuffle(donors)
        shuffled[torch.from_numpy(band)] = true[torch.from_numpy(donors)]
        bin_audit.append({
            "rows": int(len(band)),
            "freq_min": int(frequency[band].min()),
            "freq_max": int(frequency[band].max()),
        })
    moved = float(
        (shuffled[torch.from_numpy(ordered)] != true[torch.from_numpy(ordered)])
        .any(dim=-1).float().mean()
    )
    if moved < 0.95:
        raise RuntimeError(f"address shuffle moved rate too low {moved}")
    return true, shuffled, {
        "vocab": len(chars),
        "hangul_rows": len(hangul),
        "nonhangul_rows": len(chars) - len(hangul),
        "dim": ADDRESS_DIM,
        "true_sha256": _sha_tensor(true),
        "shuffle_sha256": _sha_tensor(shuffled),
        "shuffle_seed": SHUFFLE_SEED,
        "shuffle_moved_rate": moved,
        "frequency_bins": bin_audit,
        "per_syllable_learned_embedding": False,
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


class MemoryOrder(nn.Module):
    def __init__(self, seq: int, vocab: int, order: int, mode: str) -> None:
        super().__init__()
        if order not in (1, 2) or mode not in ("exact", "address"):
            raise ValueError((order, mode))
        self.seq = seq
        self.vocab = vocab
        self.order = order
        self.mode = mode
        q = seq if order == 1 else seq - 1
        level_map = g150._fenwick_level_map(q)
        rows = torch.arange(q, dtype=torch.long)
        self.register_buffer("levels", level_map[rows, :q].to(torch.long))
        self.gate = LevelGate()
        self.raw_strength = nn.Parameter(torch.zeros(()))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def _contexts(
        self, x: torch.Tensor, addresses: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = x.shape
        if t != self.seq:
            raise RuntimeError(f"expected T{self.seq}, got {t}")
        if self.order == 1:
            if self.mode == "exact":
                sim = (x.unsqueeze(2) == x.unsqueeze(1)).to(torch.float32)
            else:
                assert addresses is not None
                vectors = addresses[x]
                sim = torch.einsum("bqd,bkd->bqk", vectors, vectors)
            values = torch.cat((x[:, 1:], torch.zeros(b, 1, dtype=x.dtype, device=x.device)), dim=1)
            return sim, values, torch.zeros((), device=x.device)

        prev, current = x[:, :-1], x[:, 1:]
        if self.mode == "exact":
            sim = (
                (prev.unsqueeze(2) == prev.unsqueeze(1))
                & (current.unsqueeze(2) == current.unsqueeze(1))
            ).to(torch.float32)
        else:
            assert addresses is not None
            vectors = F.normalize(
                addresses[prev] * torch.roll(addresses[current], shifts=1, dims=-1),
                dim=-1,
            )
            sim = torch.einsum("bqd,bkd->bqk", vectors, vectors)
        values = torch.cat((x[:, 2:], torch.zeros(b, 1, dtype=x.dtype, device=x.device)), dim=1)
        return sim, values, torch.zeros((), device=x.device)

    def forward(
        self, x: torch.Tensor, addresses: torch.Tensor | None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        sim, values, _ = self._contexts(x, addresses)
        b, q, _ = sim.shape
        levels = self.levels.to(x.device)
        active = levels > 0
        index = values.unsqueeze(1).expand(-1, q, -1)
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
        if self.mode == "exact":
            z = energy.clamp(0.0, 8.0)
        else:
            mean = count / ADDRESS_DIM
            std = torch.sqrt(2.0 * count.clamp_min(1.0)) / ADDRESS_DIM
            z = ((energy - mean) / std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        level_feature = torch.linspace(
            1.0 / LEVELS, 1.0, LEVELS, device=x.device
        ).view(1, 1, -1).expand_as(z)
        features = torch.stack(
            (z, torch.log1p(count) / math.log1p(SEQ), level_feature), dim=-1
        )
        gate = self.gate(features) * (count > 0).to(features.dtype)
        mixed = torch.zeros(b, q, self.vocab, device=x.device, dtype=torch.float32)
        for li, mask in enumerate(masks):
            read = torch.zeros_like(mixed)
            read.scatter_add_(2, index, sim * mask)
            mixed = mixed + gate[:, :, li].unsqueeze(-1) * read
        memory = self.log_scale.exp().clamp(0.125, 32.0) * mixed
        strength = 2.0 * torch.tanh(self.raw_strength)
        memory = strength * memory
        exact_hit = ((sim > 0.9999) & active.unsqueeze(0)).any(dim=-1)
        return memory, {
            "strength": strength.detach(),
            "scale": self.log_scale.exp().detach(),
            "gate": gate.detach(),
            "exact_hit": exact_hit.detach(),
        }


class NaturalGSI(nn.Module):
    def __init__(
        self, seq: int, vocab: int, mode: str, addresses: torch.Tensor | None
    ) -> None:
        super().__init__()
        if mode not in ("exact", "true", "shuffle"):
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer(
            "addresses",
            torch.empty(0) if addresses is None else addresses.clone(),
        )
        order_mode = "exact" if mode == "exact" else "address"
        self.order1 = MemoryOrder(seq, vocab, 1, order_mode)
        self.order2 = MemoryOrder(seq, vocab, 2, order_mode)

    def forward(
        self, body_logits: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        address = None if self.mode == "exact" else self.addresses
        one, d1 = self.order1(x, address)
        two, d2 = self.order2(x, address)
        residual = one.clone()
        residual[:, 1:] += two
        return body_logits + residual, {"order1": d1, "order2": d2}

    def diagnostics(self) -> dict[str, float]:
        return {
            "order1_strength": float(2.0 * torch.tanh(self.order1.raw_strength.detach())),
            "order1_scale": float(self.order1.log_scale.detach().exp()),
            "order2_strength": float(2.0 * torch.tanh(self.order2.raw_strength.detach())),
            "order2_scale": float(self.order2.log_scale.detach().exp()),
            "order1_gate_rms": float(self.order1.gate.fc2.weight.detach().square().mean().sqrt()),
            "order2_gate_rms": float(self.order2.gate.fc2.weight.detach().square().mean().sqrt()),
        }


@torch.no_grad()
def _body_logits(body: nn.Module, x: torch.Tensor) -> torch.Tensor:
    body.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return body(x).float()


def _fresh_heads(
    vocab: int,
    true_address: torch.Tensor,
    shuffle_address: torch.Tensor,
    device: torch.device,
) -> dict[str, NaturalGSI]:
    _seed(SEED)
    exact = NaturalGSI(SEQ, vocab, "exact", None).to(device)
    _seed(SEED)
    true = NaturalGSI(SEQ, vocab, "true", true_address).to(device)
    _seed(SEED)
    shuffle = NaturalGSI(SEQ, vocab, "shuffle", shuffle_address).to(device)
    if sum(p.numel() for p in exact.parameters()) != sum(p.numel() for p in true.parameters()):
        raise RuntimeError("head parameter mismatch")
    return {"B_exact": exact, "D_true": true, "E_shuffle": shuffle}


def _self_tests(
    body: nn.Module,
    heads: dict[str, NaturalGSI],
    vocab: int,
    device: torch.device,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(151_777)
    x = torch.randint(0, vocab, (2, SEQ), generator=gen).to(device)
    # Insert repeated contexts so every path is exercised.
    x[:, 80:96] = x[:, 16:32]
    base = _body_logits(body, x)
    identity: dict[str, float] = {}
    for name, head in heads.items():
        out, _ = head(base, x)
        identity[name] = float((out - base).abs().max())
        if identity[name] != 0.0:
            raise RuntimeError(f"{name} step0 identity {identity[name]}")

    true = heads["D_true"]
    true.order1.raw_strength.data.fill_(0.1)
    true.order2.raw_strength.data.fill_(0.1)
    out_a, _ = true(base, x)
    x2 = x.clone()
    x2[:, 160:] = torch.flip(x2[:, 160:], dims=[1])
    base2 = base.clone()
    out_b, _ = true(base2, x2)
    future_error = float((out_a[:, :159] - out_b[:, :159]).abs().max())
    if future_error > 1e-6:
        raise RuntimeError(f"memory future leak {future_error}")

    target = torch.roll(x, shifts=-1, dims=1)
    true.zero_grad(set_to_none=True)
    logits, _ = true(base, x)
    loss = F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1))
    loss.backward()
    raw_grad = max(
        float(true.order1.raw_strength.grad.abs()),
        float(true.order2.raw_strength.grad.abs()),
    )
    gate_grad = max(
        float(true.order1.gate.fc2.weight.grad.abs().max()),
        float(true.order2.gate.fc2.weight.grad.abs().max()),
    )
    if min(raw_grad, gate_grad) <= 0 or not math.isfinite(raw_grad + gate_grad):
        raise RuntimeError(f"dead natural memory gradient raw={raw_grad} gate={gate_grad}")
    return {
        "step0_identity_max_abs": identity,
        "future_prefix_max_abs": future_error,
        "strength_gradient_max": raw_grad,
        "gate_gradient_max": gate_grad,
    }


def _batch(arr: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.stack([arr[int(s):int(s) + SEQ] for s in starts])).long().to(device)
    y = torch.from_numpy(np.stack([arr[int(s) + 1:int(s) + SEQ + 1] for s in starts])).long().to(device)
    return x, y


def _train_heads(
    body: nn.Module,
    heads: dict[str, NaturalGSI],
    train: np.ndarray,
    device: torch.device,
    steps: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    starts = g136.g61.창만들기(train, g136.g61.TRAIN_STRIDE).copy()
    rng = np.random.RandomState(SEED)
    rng.shuffle(starts)
    ptr = 0
    optimizers = {
        name: torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        for name, head in heads.items()
    }
    history: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if ptr + batch_size > len(starts):
            rng.shuffle(starts)
            ptr = 0
        chosen = starts[ptr:ptr + batch_size]
        ptr += batch_size
        x, y = _batch(train, chosen, device)
        base = _body_logits(body, x)
        base_loss = F.cross_entropy(base.reshape(-1, base.shape[-1]), y.reshape(-1)).detach()
        row: dict[str, Any] = {"step": step, "A_body_bits": float(base_loss / math.log(2.0))}
        for name, head in heads.items():
            head.train()
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            logits, _ = head(base, x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name} non-finite loss at {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            if not torch.isfinite(grad):
                raise RuntimeError(f"{name} non-finite grad at {step}")
            opt.step()
            row[name] = {
                "bits": float(loss.detach() / math.log(2.0)),
                "gain": float((base_loss - loss.detach()) / math.log(2.0)),
            }
        if step == 1 or step % 100 == 0 or step == steps:
            history.append(row)
            rate = step / max(time.time() - t0, 1e-9)
            eta = (steps - step) / max(rate, 1e-9) / 60.0
            print(
                f"[151-TRAIN {step:4d}/{steps}] A={row['A_body_bits']:.4f} "
                + " ".join(f"{n}={row[n]['bits']:.4f}({row[n]['gain']:+.4f})" for n in heads)
                + f" {rate:.2f}it/s eta={eta:.1f}m",
                flush=True,
            )
        del x, y, base
    return history


@torch.no_grad()
def _evaluate(
    body: nn.Module,
    heads: dict[str, NaturalGSI],
    val: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    sums = {"A_body": 0.0, **{name: 0.0 for name in heads}}
    hit_sums = {
        "order1": {"n": 0, "A_nll": 0.0, **{name: 0.0 for name in heads}},
        "order2": {"n": 0, "A_nll": 0.0, **{name: 0.0 for name in heads}},
        "union": {"n": 0, "A_nll": 0.0, **{name: 0.0 for name in heads}},
    }
    tokens = 0
    for left in range(0, len(starts), batch_size):
        x, y = _batch(val, starts[left:left + batch_size], device)
        base = _body_logits(body, x)
        base_nll = F.cross_entropy(
            base.reshape(-1, base.shape[-1]), y.reshape(-1), reduction="none"
        ).view_as(y)
        sums["A_body"] += float(base_nll.sum())
        outputs: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {}
        for name, head in heads.items():
            head.eval()
            logits, diag = head(base, x)
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
            ).view_as(y)
            sums[name] += float(nll.sum())
            outputs[name] = (nll, diag)
        exact_diag = outputs["B_exact"][1]
        hit1 = exact_diag["order1"]["exact_hit"]
        hit2 = torch.zeros_like(hit1)
        hit2[:, 1:] = exact_diag["order2"]["exact_hit"]
        for label, mask in (("order1", hit1), ("order2", hit2), ("union", hit1 | hit2)):
            n = int(mask.sum())
            hit_sums[label]["n"] += n
            if n:
                hit_sums[label]["A_nll"] += float(base_nll[mask].sum())
                for name, (nll, _) in outputs.items():
                    hit_sums[label][name] += float(nll[mask].sum())
        tokens += y.numel()
    result = {
        name: {"bpc": value / (tokens * math.log(2.0)), "tokens": tokens}
        for name, value in sums.items()
    }
    slices: dict[str, Any] = {}
    for label, row in hit_sums.items():
        n = row["n"]
        slices[label] = {
            "hit_rate": n / tokens,
            "tokens": n,
            "A_body_bpc": None if n == 0 else row["A_nll"] / (n * math.log(2.0)),
            "arms": {
                name: None if n == 0 else row[name] / (n * math.log(2.0))
                for name in heads
            },
        }
    return {"arms": result, "ar_slices": slices}


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[151-SAVE] {path.resolve()}", flush=True)


def run(smoke: bool) -> None:
    started = time.time()
    g136._configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM151 requires CUDA through the shared GPU bus")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[151-DEVICE] {torch.cuda.get_device_name(0)}", flush=True)
    train, val, chars = g148._load_data()
    body, checkpoint = _load_frozen_body(chars, device)
    true_address, shuffle_address, address_audit = _address_tables(chars, train)
    heads = _fresh_heads(len(chars), true_address, shuffle_address, device)
    tests = _self_tests(body, heads, len(chars), device)
    print("[151-SELFTEST] " + json.dumps(tests), flush=True)
    del heads
    torch.cuda.empty_cache()
    heads = _fresh_heads(len(chars), true_address, shuffle_address, device)

    steps = 3 if smoke else TRAIN_STEPS
    batch_size = 2 if smoke else TRAIN_BATCH
    history = _train_heads(body, heads, train, device, steps, batch_size)
    windows = 4 if smoke else EVAL_WINDOWS
    starts = g136.g61.창만들기(val, SEQ, limit=windows)
    evaluation = _evaluate(body, heads, val, starts, device, batch_size)
    arms = evaluation["arms"]
    print(
        "[151-EVAL] " + " ".join(f"{name}={row['bpc']:.5f}" for name, row in arms.items()),
        flush=True,
    )
    if smoke:
        payload = {
            "experiment": EXPERIMENT,
            "code_version": CODE_VERSION,
            "smoke": True,
            "bpc": float(arms["D_true"]["bpc"]),
            "self_tests": tests,
            "evaluation": evaluation,
            "seconds": time.time() - started,
            "claim_boundary": "Three-step frozen-body CUDA smoke only.",
        }
        _save(SMOKE_PATH, payload)
        return

    gain_a = arms["A_body"]["bpc"] - arms["D_true"]["bpc"]
    gain_b = arms["B_exact"]["bpc"] - arms["D_true"]["bpc"]
    gain_e = arms["E_shuffle"]["bpc"] - arms["D_true"]["bpc"]
    checks = {
        "true_gain_vs_body_ge_0p050": gain_a >= GAIN_GATE,
        "true_gain_vs_token_exact_ge_0p020": gain_b >= OWNERSHIP_GATE,
        "true_gain_vs_shuffle_ge_0p020": gain_e >= OWNERSHIP_GATE,
    }
    if all(checks.values()):
        verdict = "PROMOTE_JOINT_50M_GLIM_OWNED"
    elif gain_a >= GAIN_GATE:
        verdict = "GENERIC_MEMORY_GAIN_NO_GLIM_OWNERSHIP"
    else:
        verdict = "NO_NATURAL_LANGUAGE_GAIN"
    payload = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "bpc": 3.5,
        "checkpoint": checkpoint,
        "config": {
            "seq": SEQ,
            "steps": TRAIN_STEPS,
            "batch": TRAIN_BATCH,
            "eval_windows": EVAL_WINDOWS,
            "lr": LR,
            "seed": SEED,
            "body_frozen": True,
            "orders": [1, 2],
            "address_dim": ADDRESS_DIM,
        },
        "address_audit": address_audit,
        "self_tests": tests,
        "history": history,
        "evaluation": evaluation,
        "diagnostics": {name: head.diagnostics() for name, head in heads.items()},
        "gains": {
            "D_true_vs_A_body": gain_a,
            "D_true_vs_B_token_exact": gain_b,
            "D_true_vs_E_shuffle": gain_e,
        },
        "checks": checks,
        "verdict": verdict,
        "next": (
            "Joint-train sealed XL+Muon plus GSI-HRM for 50M."
            if verdict == "PROMOTE_JOINT_50M_GLIM_OWNED" else
            "Stop this natural-language branch; do not spend a joint 50M run."
        ),
        "seconds": time.time() - started,
        "claim_boundary": (
            "Frozen 50M body plus 1000-step memory-head scout on T256; not joint pretraining, "
            "T4096 natural language, 2G slope, meaning, or BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(f"[151-FINAL] {verdict} gains={payload['gains']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.smoke)


if __name__ == "__main__":
    main()
