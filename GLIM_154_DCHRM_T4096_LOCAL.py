#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM154: dynamic-carry hierarchical relation memory at T4096.

This is deliberately not another closed-vocabulary GLIM ownership test.  The
sealed GLIM136 XL+Muon body stays frozen and still sees independent T256
chunks.  A small learned sidecar writes high-surprise relation landmarks into
binary-carry levels and reads all live levels before the joint LM head.

The number of live relation banks grows O(log T).  A 1,000-step T4096 scout
must improve the exact frozen-body control by at least 0.050 BPC or the branch
is stopped.  No 50M, slope, 2G, meaning, or BPC-1.5 claim follows from this
scout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_136_HYBRID_MUON_LOCAL as g136
import GLIM_148_XL136_AREM_LOCAL as g148
import GLIM_151_GSI_HRM_FROZEN_LOCAL as g151
import GLIM_152_SSSI_HRM_FROZEN_LOCAL as g152


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM154_DCHRM_T4096"
CODE_VERSION = "154_FROZEN_XL136_DYNAMIC_CARRY_HRM_T4096_V1"
RESULT_PATH = ROOT / "glim_154_dchrm_t4096_results.json"
SMOKE_PATH = ROOT / "glim_154_dchrm_t4096_SMOKE.json"

CONTEXT = 4096
BODY_CHUNK = 256
WRITE_BLOCK = 32
BLOCKS = CONTEXT // WRITE_BLOCK
MAX_LEVELS = int(math.ceil(math.log2(BLOCKS))) + 1
SLOTS = 8
HIDDEN = 768
KEY_DIM = 128
TRAIN_STEPS = 1_000
EVAL_SEQUENCES = 8
LR = 2e-3
WEIGHT_DECAY = 1e-4
SEED = 154_001
GAIN_GATE = 0.050
LOG2 = math.log(2.0)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Summary:
    keys: torch.Tensor
    values: torch.Tensor
    importance: torch.Tensor
    span_blocks: int


class CarryState:
    """At most SLOTS landmarks per binary-carry level."""

    def __init__(self, slots: int) -> None:
        self.slots = int(slots)
        self.levels: list[Summary | None] = []

    def _compress(self, a: Summary, b: Summary) -> Summary:
        keys = torch.cat((a.keys, b.keys), dim=0)
        values = torch.cat((a.values, b.values), dim=0)
        importance = torch.cat((a.importance, b.importance), dim=0)
        keep = min(self.slots, importance.numel())
        # Deterministic, data-dependent compression.  Selection is outside the
        # learned path; all selected keys and values remain ordinary tensors.
        index = torch.topk(importance, keep, sorted=True).indices
        return Summary(
            keys=keys[index],
            values=values[index],
            importance=importance[index],
            span_blocks=a.span_blocks + b.span_blocks,
        )

    def add(self, summary: Summary) -> None:
        level = 0
        carry = summary
        while True:
            if level == len(self.levels):
                self.levels.append(carry)
                return
            if self.levels[level] is None:
                self.levels[level] = carry
                return
            carry = self._compress(self.levels[level], carry)
            self.levels[level] = None
            level += 1

    def active(self) -> list[tuple[int, Summary]]:
        return [(i, row) for i, row in enumerate(self.levels) if row is not None]

    def slots_live(self) -> int:
        return sum(int(row.keys.size(0)) for _, row in self.active())


class DCHRM(nn.Module):
    def __init__(self, head: nn.Linear) -> None:
        super().__init__()
        self.head = head
        self.q_proj = nn.Linear(HIDDEN, KEY_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, KEY_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.out_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.level_gate = nn.Linear(HIDDEN, MAX_LEVELS, bias=True)
        self.level_bias = nn.Parameter(-0.20 * torch.arange(MAX_LEVELS, dtype=torch.float32))
        self.raw_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(3.0))))
        self.raw_strength = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)
        nn.init.eye_(self.out_proj.weight)
        nn.init.zeros_(self.level_gate.weight)
        nn.init.zeros_(self.level_gate.bias)

    def query(self, hidden: torch.Tensor, state: CarryState) -> tuple[torch.Tensor, dict[str, Any]]:
        active = state.active()
        if not active:
            return self.head(hidden), {"levels": 0, "slots": 0, "strength": 0.0}
        q = F.normalize(self.q_proj(hidden.float()), dim=-1)
        all_level_out: list[torch.Tensor] = []
        all_gates: list[torch.Tensor] = []
        gate_logits = self.level_gate(hidden.float())
        temperature = 1.0 + F.softplus(self.raw_temperature)
        for level, summary in active:
            k = F.normalize(self.k_proj(summary.keys.float()), dim=-1)
            v = self.v_proj(summary.values.float())
            score = torch.einsum("btd,sd->bts", q, k) * temperature
            score = score + torch.log1p(summary.importance.float()).view(1, 1, -1)
            attention = torch.softmax(score, dim=-1)
            read = torch.einsum("bts,sh->bth", attention, v)
            gate = torch.sigmoid(gate_logits[..., level] + self.level_bias[level])
            all_level_out.append(read)
            all_gates.append(gate)
        stacked = torch.stack(all_level_out, dim=-2)
        gates = torch.stack(all_gates, dim=-1)
        mixed = (stacked * gates.unsqueeze(-1)).sum(dim=-2)
        mixed = mixed / gates.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        residual = self.out_proj(mixed)
        strength = 0.5 * torch.tanh(self.raw_strength)
        logits = self.head(hidden.float() + strength * residual)
        return logits, {
            "levels": len(active),
            "slots": state.slots_live(),
            "strength": float(strength.detach()),
            "temperature": float(temperature.detach()),
            "gate_mean": float(gates.detach().mean()),
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        # The body head is shared and frozen; it must not enter this optimizer.
        return [p for name, p in self.named_parameters() if not name.startswith("head.")]


def _write_summary(
    hidden: torch.Tensor,
    base_logits: torch.Tensor,
    target: torch.Tensor,
) -> Summary:
    # The final position's target lies outside this observed block.  Excluding
    # it makes the write strictly available only after its successor was seen.
    source = hidden[:, :-1].detach().reshape(-1, HIDDEN)
    value = hidden[:, 1:].detach().reshape(-1, HIDDEN)
    logits = base_logits[:, :-1].detach().float().reshape(-1, base_logits.size(-1))
    y = target[:, :-1].reshape(-1)
    nll = F.cross_entropy(logits, y, reduction="none") / LOG2
    keep = min(SLOTS, nll.numel())
    index = torch.topk(nll, keep, sorted=True).indices
    return Summary(
        keys=source[index],
        values=value[index],
        importance=nll[index].clamp(0.0, 16.0),
        span_blocks=1,
    )


@torch.no_grad()
def _body_sequence(
    body: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    logits: list[torch.Tensor] = []
    hidden: list[torch.Tensor] = []
    for left in range(0, CONTEXT, BODY_CHUNK):
        a, h = g152._body_hidden(body, x[:, left:left + BODY_CHUNK])
        logits.append(a)
        hidden.append(h)
    return torch.cat(logits, dim=1), torch.cat(hidden, dim=1)


def _run_sidecar(
    sidecar: DCHRM,
    base: torch.Tensor,
    hidden: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    state = CarryState(SLOTS)
    outputs: list[torch.Tensor] = []
    level_sum = 0
    slot_sum = 0
    max_levels = 0
    max_slots = 0
    for left in range(0, CONTEXT, WRITE_BLOCK):
        right = left + WRITE_BLOCK
        block_h = hidden[:, left:right]
        block_base = base[:, left:right]
        block_y = target[:, left:right]
        candidate, diag = sidecar.query(block_h, state)
        outputs.append(candidate)
        level_sum += int(diag["levels"])
        slot_sum += int(diag["slots"])
        max_levels = max(max_levels, int(diag["levels"]))
        max_slots = max(max_slots, int(diag["slots"]))
        state.add(_write_summary(block_h, block_base, block_y))
    return torch.cat(outputs, dim=1), {
        "mean_active_levels": level_sum / BLOCKS,
        "mean_live_slots": slot_sum / BLOCKS,
        "max_active_levels": max_levels,
        "max_live_slots": max_slots,
        "final_live_slots": state.slots_live(),
    }


def _batch(arr: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(np.stack([arr[int(s):int(s) + CONTEXT] for s in starts])).long().to(device)
    y = torch.from_numpy(np.stack([arr[int(s) + 1:int(s) + CONTEXT + 1] for s in starts])).long().to(device)
    return x, y


def _starts(arr: np.ndarray, seed: int) -> np.ndarray:
    starts = np.arange(0, len(arr) - CONTEXT - 1, CONTEXT, dtype=np.int64)
    rng = np.random.RandomState(seed)
    rng.shuffle(starts)
    return starts


def _self_tests(body: nn.Module, sidecar: DCHRM, vocab: int, device: torch.device) -> dict[str, Any]:
    if "3060 Ti" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"GLIM154 must run on GPU2/3060Ti, got {torch.cuda.get_device_name(0)}")
    gen = torch.Generator(device="cpu").manual_seed(154_777)
    x = torch.randint(0, vocab, (1, CONTEXT), generator=gen).to(device)
    y = torch.roll(x, shifts=-1, dims=1)
    base, hidden = _body_sequence(body, x)
    out0, memory_diag = _run_sidecar(sidecar, base, hidden, y)
    identity = float((out0 - base).abs().max())
    if identity != 0.0:
        raise RuntimeError(f"step0 identity {identity}")

    sidecar.raw_strength.data.fill_(0.2)
    cut = CONTEXT // 2
    x2 = x.clone()
    x2[:, cut:] = torch.flip(x2[:, cut:], dims=[1])
    base2, hidden2 = _body_sequence(body, x2)
    out_a, _ = _run_sidecar(sidecar, base, hidden, y)
    out_b, _ = _run_sidecar(sidecar, base2, hidden2, torch.roll(x2, -1, 1))
    future_error = float((out_a[:, :cut] - out_b[:, :cut]).abs().max())
    if future_error > 2e-6:
        raise RuntimeError(f"future leak {future_error}")

    sidecar.zero_grad(set_to_none=True)
    loss = F.cross_entropy(out_a[:, WRITE_BLOCK:].reshape(-1, vocab), y[:, WRITE_BLOCK:].reshape(-1))
    loss.backward()
    grads = {
        "strength": float(sidecar.raw_strength.grad.abs()),
        "q": float(sidecar.q_proj.weight.grad.abs().max()),
        "k": float(sidecar.k_proj.weight.grad.abs().max()),
        "v": float(sidecar.v_proj.weight.grad.abs().max()),
        "out": float(sidecar.out_proj.weight.grad.abs().max()),
        "gate": float(sidecar.level_gate.weight.grad.abs().max()),
    }
    if min(grads.values()) <= 0.0 or not all(math.isfinite(v) for v in grads.values()):
        raise RuntimeError(f"dead gradient {grads}")
    sidecar.raw_strength.data.zero_()
    sidecar.zero_grad(set_to_none=True)
    return {
        "device": torch.cuda.get_device_name(0),
        "step0_identity_max_abs": identity,
        "future_prefix_max_abs": future_error,
        "gradient_max": grads,
        "memory": memory_diag,
        "capacity_contract": "at most slots_per_level * O(log2(context/write_block))",
    }


def _train(
    body: nn.Module,
    sidecar: DCHRM,
    train: np.ndarray,
    device: torch.device,
    steps: int,
) -> list[dict[str, Any]]:
    starts = _starts(train, SEED)
    opt = torch.optim.AdamW(sidecar.trainable_parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = _batch(train, starts[(step - 1) % len(starts):(step - 1) % len(starts) + 1], device)
        base, hidden = _body_sequence(body, x)
        base_loss = F.cross_entropy(base.reshape(-1, base.size(-1)), y.reshape(-1)).detach()
        opt.zero_grad(set_to_none=True)
        candidate, memory_diag = _run_sidecar(sidecar, base, hidden, y)
        loss = F.cross_entropy(candidate.reshape(-1, candidate.size(-1)), y.reshape(-1))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(sidecar.trainable_parameters(), 5.0)
        if not torch.isfinite(loss) or not torch.isfinite(grad):
            raise RuntimeError(f"non-finite at step {step}")
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            a = float(base_loss / LOG2)
            b = float(loss.detach() / LOG2)
            row = {"step": step, "A_body_bpc": a, "B_dchrm_bpc": b, "gain": a - b}
            history.append(row)
            rate = step / max(time.time() - t0, 1e-9)
            print(
                f"[154-TRAIN {step:4d}/{steps}] A={a:.4f} B={b:.4f} "
                f"gain={a-b:+.4f} levels={memory_diag['max_active_levels']} "
                f"slots={memory_diag['max_live_slots']} {rate:.2f}it/s "
                f"eta={(steps-step)/max(rate,1e-9)/60:.1f}m",
                flush=True,
            )
        del x, y, base, hidden, candidate, loss
    return history


@torch.no_grad()
def _evaluate(
    body: nn.Module,
    sidecar: DCHRM,
    val: np.ndarray,
    device: torch.device,
    sequences: int,
) -> dict[str, Any]:
    starts = np.arange(0, min(len(val) - CONTEXT - 1, sequences * CONTEXT), CONTEXT, dtype=np.int64)
    sum_a = 0.0
    sum_b = 0.0
    sum_a_late = 0.0
    sum_b_late = 0.0
    tokens = 0
    late_tokens = 0
    diag_rows: list[dict[str, Any]] = []
    sidecar.eval()
    for start in starts:
        x, y = _batch(val, np.asarray([start], dtype=np.int64), device)
        base, hidden = _body_sequence(body, x)
        candidate, diag = _run_sidecar(sidecar, base, hidden, y)
        nll_a = F.cross_entropy(base.reshape(-1, base.size(-1)), y.reshape(-1), reduction="none").view_as(y)
        nll_b = F.cross_entropy(candidate.reshape(-1, candidate.size(-1)), y.reshape(-1), reduction="none").view_as(y)
        sum_a += float(nll_a.sum())
        sum_b += float(nll_b.sum())
        sum_a_late += float(nll_a[:, BODY_CHUNK:].sum())
        sum_b_late += float(nll_b[:, BODY_CHUNK:].sum())
        tokens += y.numel()
        late_tokens += y[:, BODY_CHUNK:].numel()
        diag_rows.append(diag)
    return {
        "A_body_bpc": sum_a / (tokens * LOG2),
        "B_dchrm_bpc": sum_b / (tokens * LOG2),
        "gain": (sum_a - sum_b) / (tokens * LOG2),
        "late_A_body_bpc": sum_a_late / (late_tokens * LOG2),
        "late_B_dchrm_bpc": sum_b_late / (late_tokens * LOG2),
        "late_gain": (sum_a_late - sum_b_late) / (late_tokens * LOG2),
        "tokens": tokens,
        "sequences": len(starts),
        "memory": diag_rows[-1] if diag_rows else {},
    }


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[154-SAVE] {path.resolve()}", flush=True)


def run(smoke: bool) -> None:
    started = time.time()
    g136._configure()
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM154 requires CUDA through the shared GPU bus")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"[154-DEVICE] {torch.cuda.get_device_name(0)}", flush=True)
    train, val, chars = g148._load_data()
    body, checkpoint = g151._load_frozen_body(chars, device)
    _seed(SEED)
    sidecar = DCHRM(body.head).to(device)
    tests = _self_tests(body, sidecar, len(chars), device)
    print("[154-SELFTEST] " + json.dumps(tests), flush=True)
    del sidecar
    torch.cuda.empty_cache()
    _seed(SEED)
    sidecar = DCHRM(body.head).to(device)
    steps = 3 if smoke else TRAIN_STEPS
    history = _train(body, sidecar, train, device, steps)
    evaluation = _evaluate(body, sidecar, val, device, 1 if smoke else EVAL_SEQUENCES)
    verdict = (
        "PROMOTE_JOINT_T4096_SCALING_MEMORY"
        if evaluation["gain"] >= GAIN_GATE
        else "EARLY_NO_LARGE_SIGNAL"
    )
    payload = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": smoke,
        "bpc": float(evaluation["B_dchrm_bpc"]),
        "checkpoint": {**checkpoint, "sha256_live": _sha256(g148.CHECKPOINT_PATH)},
        "config": {
            "context": CONTEXT,
            "body_chunk": BODY_CHUNK,
            "write_block": WRITE_BLOCK,
            "blocks": BLOCKS,
            "slots_per_level": SLOTS,
            "max_levels": MAX_LEVELS,
            "key_dim": KEY_DIM,
            "train_steps": steps,
            "eval_sequences": 1 if smoke else EVAL_SEQUENCES,
            "lr": LR,
            "seed": SEED,
            "body_frozen": True,
            "gpu_contract": "CUDA_VISIBLE_DEVICES=1; visible cuda:0 must be RTX 3060 Ti",
        },
        "formula": {
            "write": "top-surprise (h_s, h_{s+1}) landmarks after each observed block",
            "carry": "equal-span summaries merge; retain S highest-importance landmarks",
            "read": "sum_l sigmoid(g_l(q))*softmax(qK_l)*V_l",
            "combine": "joint_head(h + 0.5*tanh(strength)*W_o*read)",
        },
        "self_tests": tests,
        "history": history,
        "evaluation": evaluation,
        "gate_bpc": GAIN_GATE,
        "verdict": verdict,
        "next": (
            "Stop and report. Joint T4096 training requires a separate user gate."
            if verdict.startswith("PROMOTE")
            else "Close DCHRM-T4096; do not tune slots or thresholds on this plate."
        ),
        "seconds": time.time() - started,
        "claim_boundary": (
            "Frozen-body T4096 1000-step scaling-memory scout only; no GLIM ownership, "
            "50M joint-training, slope, 2G, meaning, or BPC 1.5 claim."
        ),
    }
    _save(SMOKE_PATH if smoke else RESULT_PATH, payload)
    print(f"[154-FINAL] {verdict} gain={evaluation['gain']:+.5f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.smoke)


if __name__ == "__main__":
    main()
