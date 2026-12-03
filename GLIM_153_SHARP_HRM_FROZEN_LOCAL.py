#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM153: surprise-weighted hierarchical addressed residual probability memory."""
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
import GLIM_152_SSSI_HRM_FROZEN_LOCAL as g152


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM153_SHARP_HRM_FROZEN"
CODE_VERSION = "153_SURPRISE_KERNEL_LOG_RATIO_FENWICK_GLIM_OWNERSHIP_V1"
RESULT_PATH = ROOT / "glim_153_sharp_hrm_frozen_results.json"
SMOKE_PATH = ROOT / "glim_153_sharp_hrm_frozen_SMOKE.json"

SEQ = 256
HIDDEN = 768
KEY_DIM = 64
LEVELS = int(math.log2(SEQ)) + 1
TRAIN_STEPS = 1_000
TRAIN_BATCH = 4
EVAL_WINDOWS = 128
LR = 2e-3
WEIGHT_DECAY = 1e-4
SEED = 153_001
GAIN_GATE = 0.050
OWNERSHIP_GATE = 0.020
LOG2 = math.log(2.0)


def _inv_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LevelGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 32)
        self.fc2 = nn.Linear(32, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.softplus(
            self.fc2(F.gelu(self.fc1(features))).squeeze(-1)
            + g150.SOFTPLUS_ONE_BIAS
        )


class SharpHRM(nn.Module):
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
        self.raw_temperature = nn.Parameter(torch.tensor(_inv_softplus(7.0)))
        self.raw_prior = nn.Parameter(torch.tensor(_inv_softplus(8.0)))
        self.raw_surprise = nn.Parameter(torch.tensor(_inv_softplus(0.05)))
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
        same_cho = self.cho[x].unsqueeze(2) == self.cho[x].unsqueeze(1)
        same_jung = self.jung[x].unsqueeze(2) == self.jung[x].unsqueeze(1)
        same_jong = self.jong[x].unsqueeze(2) == self.jong[x].unsqueeze(1)
        same_full = x.unsqueeze(2) == x.unsqueeze(1)
        return (
            1.0
            + weights[0] * same_cho.to(torch.float32)
            + weights[1] * same_jung.to(torch.float32)
            + weights[2] * same_jong.to(torch.float32)
            + weights[3] * same_full.to(torch.float32)
        )

    def forward(
        self, body_logits: torch.Tensor, hidden: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch = x.size(0)
        body_logp = F.log_softmax(body_logits.float(), dim=-1)
        body_p = body_logp.exp()
        vectors = F.normalize(self.proj(hidden.float()), dim=-1)
        cosine = torch.einsum("bqd,bkd->bqk", vectors, vectors).clamp(-1.0, 1.0)
        temperature = 1.0 + F.softplus(self.raw_temperature)
        kernel = torch.exp((cosine - 1.0) * temperature)
        kernel = kernel * self._structural_kernel(x)

        levels = self.levels.to(x.device)
        active = levels > 0
        values = torch.cat(
            (x[:, 1:], torch.zeros(batch, 1, dtype=x.dtype, device=x.device)), dim=1
        )
        value_index = values.unsqueeze(1).expand(-1, SEQ, -1)
        write_nll = -body_logp.gather(2, values.unsqueeze(-1)).squeeze(-1)
        surprise_bits = (write_nll / LOG2).clamp(0.0, 16.0)
        surprise_gain = F.softplus(self.raw_surprise)
        write_weight = 1.0 + surprise_gain * F.relu(surprise_bits - 2.0)
        prior = 1.0 + F.softplus(self.raw_prior)

        mixed = torch.zeros_like(body_logits, dtype=torch.float32)
        gates: list[torch.Tensor] = []
        masses: list[torch.Tensor] = []
        ess_rows: list[torch.Tensor] = []
        for level in range(1, LEVELS + 1):
            mask = (levels == level).to(kernel.dtype)
            weights = kernel * mask.unsqueeze(0) * write_weight.unsqueeze(1)
            mass = weights.sum(dim=-1)
            squared_mass = weights.square().sum(dim=-1)
            ess = mass.square() / squared_mass.clamp_min(1e-8)
            count = torch.zeros_like(body_logits, dtype=torch.float32)
            count.scatter_add_(2, value_index, weights)
            log_ratio = torch.log1p(
                count / (prior * body_p).clamp_min(1e-9)
            ).clamp_max(12.0)
            level_feature = torch.full_like(mass, level / LEVELS)
            features = torch.stack(
                (
                    torch.log1p(mass) / math.log1p(SEQ),
                    torch.log1p(ess) / math.log1p(SEQ),
                    level_feature,
                ),
                dim=-1,
            )
            gate = self.gate(features) * (mass > 0).to(features.dtype)
            mixed = mixed + gate.unsqueeze(-1) * log_ratio
            gates.append(gate)
            masses.append(mass)
            ess_rows.append(ess)

        strength = 0.5 * torch.tanh(self.raw_strength)
        logits = body_logits + strength * mixed
        exact_hit = (
            (x.unsqueeze(2) == x.unsqueeze(1)) & active.unsqueeze(0)
        ).any(dim=-1)
        return logits, {
            "strength": strength.detach(),
            "temperature": temperature.detach(),
            "prior": prior.detach(),
            "surprise_gain": surprise_gain.detach(),
            "component_weights": F.softplus(self.raw_component.detach()),
            "gate": torch.stack(gates, dim=-1).detach(),
            "mass": torch.stack(masses, dim=-1).detach(),
            "ess": torch.stack(ess_rows, dim=-1).detach(),
            "exact_token_hit": exact_hit,
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "strength": float(0.5 * torch.tanh(self.raw_strength.detach())),
            "temperature": float(1.0 + F.softplus(self.raw_temperature.detach())),
            "prior": float(1.0 + F.softplus(self.raw_prior.detach())),
            "surprise_gain": float(F.softplus(self.raw_surprise.detach())),
            "component_weights": F.softplus(self.raw_component.detach()).cpu().tolist(),
            "gate_rms": float(self.gate.fc2.weight.detach().square().mean().sqrt()),
            "projection_norm": float(self.proj.weight.detach().norm()),
        }


def _fresh_heads(
    vocab: int,
    true_map: dict[str, torch.Tensor],
    shuffle_map: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, SharpHRM]:
    _seed(SEED)
    context = SharpHRM(vocab, "context", None).to(device)
    _seed(SEED)
    true = SharpHRM(vocab, "true", true_map).to(device)
    _seed(SEED)
    shuffle = SharpHRM(vocab, "shuffle", shuffle_map).to(device)
    counts = {sum(p.numel() for p in model.parameters()) for model in (context, true, shuffle)}
    if len(counts) != 1:
        raise RuntimeError(f"parameter mismatch {counts}")
    return {"B_context": context, "D_true": true, "E_shuffle": shuffle}


def _self_tests(
    body: nn.Module,
    heads: dict[str, SharpHRM],
    vocab: int,
    device: torch.device,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(153_777)
    x = torch.randint(0, vocab, (2, SEQ), generator=gen).to(device)
    x[:, 80:96] = x[:, 16:32]
    base, hidden = g152._body_hidden(body, x)
    identity: dict[str, float] = {}
    probability_errors: dict[str, float] = {}
    for name, head in heads.items():
        out, _ = head(base, hidden, x)
        identity[name] = float((out - base).abs().max())
        probability_errors[name] = float(
            (torch.softmax(out, -1).sum(-1) - 1.0).abs().max()
        )
        if identity[name] != 0.0 or probability_errors[name] > 2e-6:
            raise RuntimeError(f"{name} identity/probability {identity[name]} {probability_errors[name]}")

    true = heads["D_true"]
    true.raw_strength.data.fill_(0.1)
    out_a, _ = true(base, hidden, x)
    x2 = x.clone()
    x2[:, 160:] = torch.flip(x2[:, 160:], dims=[1])
    out_b, _ = true(base, hidden, x2)
    future_error = float((out_a[:, :159] - out_b[:, :159]).abs().max())
    if future_error > 2e-6:
        raise RuntimeError(f"future leak {future_error}")

    y = torch.roll(x, shifts=-1, dims=1)
    true.zero_grad(set_to_none=True)
    logits, _ = true(base, hidden, x)
    loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
    loss.backward()
    grads = {
        "strength": float(true.raw_strength.grad.abs()),
        "gate": float(true.gate.fc2.weight.grad.abs().max()),
        "projection": float(true.proj.weight.grad.abs().max()),
        "component": float(true.raw_component.grad.abs().max()),
        "temperature": float(true.raw_temperature.grad.abs()),
        "prior": float(true.raw_prior.grad.abs()),
        "surprise": float(true.raw_surprise.grad.abs()),
    }
    if min(grads.values()) <= 0 or not all(math.isfinite(v) for v in grads.values()):
        raise RuntimeError(f"dead gradient {grads}")
    return {
        "step0_identity_max_abs": identity,
        "probability_sum_max_error": probability_errors,
        "future_prefix_max_abs": future_error,
        "gradient_max": grads,
    }


def _train(
    body: nn.Module,
    heads: dict[str, SharpHRM],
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
    started = time.time()
    for step in range(1, steps + 1):
        if ptr + batch_size > len(starts):
            rng.shuffle(starts)
            ptr = 0
        x, y = g152._batch(train, starts[ptr:ptr + batch_size], device)
        ptr += batch_size
        base, hidden = g152._body_hidden(body, x)
        base_loss = F.cross_entropy(base.reshape(-1, base.shape[-1]), y.reshape(-1)).detach()
        row: dict[str, Any] = {"step": step, "A_body_bits": float(base_loss / LOG2)}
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
                "bits": float(loss.detach() / LOG2),
                "gain": float((base_loss - loss.detach()) / LOG2),
            }
        if step == 1 or step % 100 == 0 or step == steps:
            history.append(row)
            rate = step / max(time.time() - started, 1e-9)
            print(
                f"[153-TRAIN {step:4d}/{steps}] A={row['A_body_bits']:.4f} "
                + " ".join(
                    f"{name}={row[name]['bits']:.4f}({row[name]['gain']:+.4f})"
                    for name in heads
                )
                + f" {rate:.2f}it/s eta={(steps-step)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
        del x, y, base, hidden
    return history


@torch.no_grad()
def _evaluate(
    body: nn.Module,
    heads: dict[str, SharpHRM],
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
        x, y = g152._batch(val, starts[left:left + batch_size], device)
        base, hidden = g152._body_hidden(body, x)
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
            name: {"bpc": value / (tokens * LOG2), "tokens": tokens}
            for name, value in sums.items()
        },
        "repeated_token_slice": {
            "hit_rate": hit_n / tokens,
            "tokens": hit_n,
            "bpc": {
                name: value / (hit_n * LOG2) if hit_n else None
                for name, value in hit_sums.items()
            },
        },
    }


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[153-SAVE] {path.resolve()}", flush=True)


def run(smoke: bool) -> None:
    started = time.time()
    g136._configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM153 requires CUDA through the shared GPU bus")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[153-DEVICE] {torch.cuda.get_device_name(0)}", flush=True)
    train, val, chars = g148._load_data()
    body, checkpoint = g151._load_frozen_body(chars, device)
    true_map, shuffle_map, map_audit = g152._component_maps(chars, train)
    heads = _fresh_heads(len(chars), true_map, shuffle_map, device)
    tests = _self_tests(body, heads, len(chars), device)
    print("[153-SELFTEST] " + json.dumps(tests), flush=True)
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
        "[153-EVAL] " + " ".join(f"{name}={row['bpc']:.5f}" for name, row in arms.items()),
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
        verdict = "GENERIC_SURPRISE_MEMORY_NO_GLIM_OWNERSHIP"
    else:
        verdict = "NO_LARGE_NATURAL_LANGUAGE_GAIN"
    payload = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "bpc": 3.5,
        "checkpoint": checkpoint,
        "config": {
            "seq": SEQ,
            "hidden": HIDDEN,
            "key_dim": KEY_DIM,
            "steps": TRAIN_STEPS,
            "batch": TRAIN_BATCH,
            "eval_windows": EVAL_WINDOWS,
            "lr": LR,
            "seed": SEED,
            "body_frozen": True,
        },
        "formula": {
            "kernel": "exp(temp*(cos(Pht,Phs)-1))*S_phi",
            "write": "1+softplus(rho)*relu(body_surprise_bits-2)",
            "residual": "sum_l gate_l*log1p(weighted_count_l/(prior*p_body))",
            "combination": "joint_logits + zero_init_strength*residual",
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
            if verdict == "PROMOTE_JOINT_50M_GLIM_OWNED"
            else "Close SHARP-HRM; do not spend a joint 50M run."
        ),
        "seconds": time.time() - started,
        "claim_boundary": (
            "Frozen 50M body and 1000-step T256 final-logit memory scout; "
            "not joint pretraining, long-context proof, 2G slope, meaning, or BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(f"[153-FINAL] {verdict} gains={payload['gains']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.smoke)


if __name__ == "__main__":
    main()
