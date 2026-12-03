#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM150 GSI-HRM: GLIM self-indexed hierarchical relation memory.

This is a long-context mechanism probe, not a 50M language-model run.  It uses
all 11,172 compositional Hangul addresses, trains on T512 MQAR, and evaluates
extrapolation to T4096.  The fixed-state, shuffled-index, and true-index arms
share the same deterministic address and initial output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM150_GSI_HRM_MQAR"
CODE_VERSION = "150_GLIM_COMPOSITIONAL_SELF_INDEX_FENWICK_HRM_V1"
RESULT_PATH = ROOT / "glim_150_gsi_hrm_mqar_results.json"
SMOKE_PATH = ROOT / "glim_150_gsi_hrm_mqar_SMOKE.json"

HANGUL_BASE = 0xAC00
HANGUL_COUNT = 11_172
CHO = 19
JUNG = 21
JONG = 28
ADDRESS_DIM = 64
VALUE_CLASSES = 32
T_MAX = 4_096
LEVELS = int(math.log2(T_MAX)) + 1
TRAIN_T = 512
TRAIN_WRITES = 128
TRAIN_QUERIES = 32
TRAIN_BATCH = 96
TRAIN_STEPS = 1_000
LR = 3e-3
WEIGHT_DECAY = 1e-4
SEED = 150_001
SOFTPLUS_ONE_BIAS = math.log(math.e - 1.0)
EPS = 1e-8


@dataclass(frozen=True)
class Batch:
    key_ids: torch.Tensor
    values: torch.Tensor
    write_pos: torch.Tensor
    query_key_ids: torch.Tensor
    query_pos: torch.Tensor
    targets: torch.Tensor
    levels: torch.Tensor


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


def _glim_audit() -> tuple[torch.Tensor, dict[str, Any]]:
    chars = [chr(HANGUL_BASE + i) for i in range(HANGUL_COUNT)]
    bits = g62.구조표만들기(chars, "bits58").to(torch.uint8)
    if tuple(bits.shape) != (HANGUL_COUNT, 58):
        raise RuntimeError(f"bad GLIM table {tuple(bits.shape)}")
    packed = np.packbits(bits.numpy(), axis=1)
    unique = int(len(np.unique(packed, axis=0)))
    if unique != HANGUL_COUNT:
        raise RuntimeError(f"GLIM58 collision: {HANGUL_COUNT - unique}")
    return bits, {
        "rows": HANGUL_COUNT,
        "bits": 58,
        "unique_rows": unique,
        "collisions": HANGUL_COUNT - unique,
        "rank_float64": int(np.linalg.matrix_rank(bits.numpy().astype(np.float64))),
        "sha256": _sha_tensor(bits),
    }


def _rademacher(shape: tuple[int, int], generator: torch.Generator) -> torch.Tensor:
    return torch.randint(0, 2, shape, generator=generator, dtype=torch.float32).mul_(2).sub_(1)


def _compositional_addresses(seed: int = SEED) -> tuple[torch.Tensor, dict[str, Any]]:
    """Table-free syllable addresses from 19+21+28 role vectors."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r_cho = _rademacher((CHO, ADDRESS_DIM), gen)
    r_jung = _rademacher((JUNG, ADDRESS_DIM), gen)
    r_jong = _rademacher((JONG, ADDRESS_DIM), gen)
    index = torch.arange(HANGUL_COUNT, dtype=torch.long)
    ci = index // (JUNG * JONG)
    ji = (index % (JUNG * JONG)) // JONG
    ti = index % JONG
    addresses = r_cho[ci] * r_jung[ji] * r_jong[ti]
    addresses = F.normalize(addresses, dim=-1)
    packed = np.packbits((addresses.numpy() > 0).astype(np.uint8), axis=1)
    unique = int(len(np.unique(packed, axis=0)))
    if unique != HANGUL_COUNT:
        raise RuntimeError(f"binding-address collision: {HANGUL_COUNT - unique}")
    sample = addresses[::37][:256]
    gram = sample @ sample.T
    off = gram[~torch.eye(len(sample), dtype=torch.bool)]
    return addresses.contiguous(), {
        "formula": "normalize(Rcho[c] * Rjung[j] * Rjong[k])",
        "role_vectors": CHO + JUNG + JONG,
        "per_syllable_embedding_rows": 0,
        "address_dim": ADDRESS_DIM,
        "unique_rows": unique,
        "collisions": HANGUL_COUNT - unique,
        "sample_offdiag_abs_mean": float(off.abs().mean()),
        "sample_offdiag_abs_max": float(off.abs().max()),
        "sha256": _sha_tensor(addresses),
    }


def _fenwick_level_map(t_max: int) -> torch.Tensor:
    """Row t partitions the causal prefix [0,t) into disjoint dyadic buckets."""
    out = torch.zeros((t_max + 1, t_max), dtype=torch.uint8)
    for t in range(1, t_max + 1):
        end = t
        while end:
            width = end & -end
            start = end - width
            level = int(math.log2(width)) + 1
            out[t, start:end] = level
            end = start
    for t in (1, 2, 3, 7, min(127, t_max), t_max):
        active = out[t, :t]
        if int((active > 0).sum()) != t:
            raise RuntimeError(f"Fenwick coverage failed at t={t}")
        if bool((out[t, t:] > 0).any()):
            raise RuntimeError(f"Fenwick future leak at t={t}")
    return out


def _make_batch(
    *,
    seed: int,
    batch_size: int,
    seq_len: int,
    writes: int,
    queries: int,
    level_map: torch.Tensor,
    device: torch.device,
) -> Batch:
    if not (1 <= writes < seq_len <= level_map.shape[0] - 1):
        raise ValueError((writes, seq_len, tuple(level_map.shape)))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    offsets = torch.randint(0, HANGUL_COUNT, (batch_size, 1), generator=gen)
    # 73 is coprime with 11172, so every row is collision-free for writes < vocab.
    key_ids = (offsets + 73 * torch.arange(writes).view(1, -1)) % HANGUL_COUNT
    if bool((key_ids[:, 1:] == key_ids[:, :-1]).any()):
        raise RuntimeError("key schedule collision")
    values = torch.randint(0, VALUE_CLASSES, (batch_size, writes), generator=gen)

    # One write per disjoint temporal bin gives unique, broadly distributed positions.
    bin_width = (seq_len - 1) // writes
    if bin_width < 1:
        raise RuntimeError("not enough temporal bins for unique writes")
    jitter = torch.randint(0, bin_width, (batch_size, writes), generator=gen)
    write_pos = torch.arange(writes).view(1, -1) * bin_width + jitter
    if bool((write_pos[:, 1:] <= write_pos[:, :-1]).any()):
        raise RuntimeError("write positions are not strictly increasing")

    target_index = torch.randint(0, writes, (batch_size, queries), generator=gen)
    target_write = torch.gather(write_pos, 1, target_index)
    room = (seq_len - target_write).clamp_min(1)
    query_pos = target_write + 1 + torch.floor(
        torch.rand((batch_size, queries), generator=gen) * room
    ).long()
    query_pos.clamp_max_(seq_len)
    query_key_ids = torch.gather(key_ids, 1, target_index)
    targets = torch.gather(values, 1, target_index)

    # Advanced indexing obtains one Fenwick level for every query/write pair.
    levels = level_map[
        query_pos.unsqueeze(-1), write_pos.unsqueeze(1)
    ].to(torch.long)
    if bool((levels.gather(2, target_index.unsqueeze(-1)).squeeze(-1) == 0).any()):
        raise RuntimeError("target write is not causal")
    return Batch(*[
        x.to(device, non_blocking=True)
        for x in (key_ids, values, write_pos, query_key_ids, query_pos, targets, levels)
    ])


class LevelGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 32)
        self.fc2 = nn.Linear(32, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(F.gelu(self.fc1(features))).squeeze(-1)
        return F.softplus(delta + SOFTPLUS_ONE_BIAS)


class RecallArm(nn.Module):
    def __init__(self, addresses: torch.Tensor, mode: str) -> None:
        super().__init__()
        if mode not in {"fixed", "shuffled", "true"}:
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("addresses", addresses.clone())
        self.log_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.gate = None if mode == "fixed" else LevelGate()

    def _fixed_read(self, sim: torch.Tensor, values: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        b, q, _ = sim.shape
        out = torch.zeros(b, q, VALUE_CLASSES, device=sim.device, dtype=sim.dtype)
        index = values.unsqueeze(1).expand(-1, q, -1)
        out.scatter_add_(2, index, sim * active)
        return out

    def forward(self, batch: Batch, return_diag: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        keys = self.addresses[batch.key_ids]
        queries = self.addresses[batch.query_key_ids]
        sim = torch.einsum("bqd,bwd->bqw", queries, keys)
        active = (batch.levels > 0).to(sim.dtype)
        fixed = self._fixed_read(sim, batch.values, active)
        diag: dict[str, torch.Tensor] = {}
        if self.mode == "fixed":
            logits = self.log_scale.exp().clamp(1.0, 64.0) * fixed
            return logits, diag

        reads: list[torch.Tensor] = []
        energies: list[torch.Tensor] = []
        counts: list[torch.Tensor] = []
        b, q, _ = sim.shape
        index = batch.values.unsqueeze(1).expand(-1, q, -1)
        for level in range(1, LEVELS + 1):
            mask = (batch.levels == level).to(sim.dtype)
            read = torch.zeros(b, q, VALUE_CLASSES, device=sim.device, dtype=sim.dtype)
            read.scatter_add_(2, index, sim * mask)
            reads.append(read)
            energies.append((sim.square() * mask).sum(dim=-1))
            counts.append(mask.sum(dim=-1))
        read_stack = torch.stack(reads, dim=2)
        energy = torch.stack(energies, dim=-1)
        count = torch.stack(counts, dim=-1)

        mean = count / ADDRESS_DIM
        std = torch.sqrt(2.0 * count.clamp_min(1.0)) / ADDRESS_DIM
        z = ((energy - mean) / std.clamp_min(1e-4)).clamp(-8.0, 8.0)
        if self.mode == "shuffled":
            flat = z.reshape(-1, LEVELS)
            z = torch.roll(flat, shifts=max(1, flat.shape[0] // 3), dims=0).view_as(z)
        level_feature = torch.linspace(
            1.0 / LEVELS, 1.0, LEVELS, device=sim.device, dtype=sim.dtype
        ).view(1, 1, -1).expand_as(z)
        features = torch.stack(
            (z, torch.log1p(count) / math.log1p(TRAIN_WRITES), level_feature), dim=-1
        )
        gate = self.gate(features)
        gate = gate * (count > 0).to(gate.dtype)
        mixed = (gate.unsqueeze(-1) * read_stack).sum(dim=2)
        logits = self.log_scale.exp().clamp(1.0, 64.0) * mixed
        if return_diag:
            diag = {
                "fixed_read": fixed.detach(),
                "mixed_read": mixed.detach(),
                "gate": gate.detach(),
                "z": z.detach(),
                "count": count.detach(),
                "energy": energy.detach(),
            }
        return logits, diag


def _metrics(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, int]:
    loss = F.cross_entropy(logits.reshape(-1, VALUE_CLASSES), targets.reshape(-1), reduction="sum")
    correct = int((logits.argmax(dim=-1) == targets).sum())
    return float(loss.detach()), float(loss.detach() / math.log(2.0)), correct


def _self_tests(
    addresses: torch.Tensor,
    level_map_cpu: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    batch = _make_batch(
        seed=150_777, batch_size=3, seq_len=128, writes=16, queries=5,
        level_map=level_map_cpu, device=device,
    )
    fixed = RecallArm(addresses, "fixed").to(device)
    true = RecallArm(addresses, "true").to(device)
    shuffled = RecallArm(addresses, "shuffled").to(device)
    true.log_scale.data.copy_(fixed.log_scale.data)
    shuffled.log_scale.data.copy_(fixed.log_scale.data)
    shuffled.gate.load_state_dict(true.gate.state_dict())
    with torch.no_grad():
        f, _ = fixed(batch)
        g, gd = true(batch, return_diag=True)
        s, _ = shuffled(batch)
    identity_true = float((f - g).abs().max())
    identity_shuffle = float((f - s).abs().max())
    if identity_true > 2e-6 or identity_shuffle > 2e-6:
        raise RuntimeError(f"step0 identity failed {identity_true} {identity_shuffle}")

    # Explicit C_l/A_l matrices must equal the direct query-write formulation.
    qi = 0
    bi = 0
    qid = int(batch.query_key_ids[bi, qi].detach().cpu())
    qvec = addresses[qid].to(device)
    max_read_error = 0.0
    max_energy_error = 0.0
    for level in range(1, LEVELS + 1):
        mask = batch.levels[bi, qi] == level
        if not bool(mask.any()):
            continue
        key_index = batch.key_ids[bi, mask].detach().cpu()
        k = addresses[key_index].to(device)
        value = batch.values[bi, mask]
        onehot = F.one_hot(value, VALUE_CLASSES).to(k.dtype)
        cmat = k.T @ onehot
        amat = k.T @ k
        explicit_read = qvec @ cmat
        explicit_energy = qvec @ amat @ qvec
        direct_read = torch.zeros(VALUE_CLASSES, device=device)
        direct_read.scatter_add_(0, value, k @ qvec)
        direct_energy = ((k @ qvec) ** 2).sum()
        max_read_error = max(max_read_error, float((explicit_read - direct_read).abs().max()))
        max_energy_error = max(max_energy_error, float((explicit_energy - direct_energy).abs()))
    if max_read_error > 2e-5 or max_energy_error > 2e-5:
        raise RuntimeError(f"matrix equivalence failed {max_read_error} {max_energy_error}")

    true.zero_grad(set_to_none=True)
    g_grad, _ = true(batch)
    loss = F.cross_entropy(g_grad.reshape(-1, VALUE_CLASSES), batch.targets.reshape(-1))
    loss.backward()
    grad = float(true.gate.fc2.weight.grad.abs().max())
    if not math.isfinite(grad) or grad <= 0:
        raise RuntimeError(f"gate gradient failed {grad}")
    return {
        "step0_true_max_abs": identity_true,
        "step0_shuffle_max_abs": identity_shuffle,
        "explicit_relation_read_max_abs": max_read_error,
        "explicit_self_index_energy_max_abs": max_energy_error,
        "gate_grad_max_abs": grad,
        "causal_future_cells": int((level_map_cpu[128, 128:] > 0).sum()),
    }


@torch.no_grad()
def _evaluate(
    models: dict[str, RecallArm],
    *,
    seq_len: int,
    writes: int,
    queries: int,
    batch_size: int,
    batches_per_seed: int,
    seeds: list[int],
    level_map: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    totals = {
        name: {"nll": 0.0, "bits": 0.0, "correct": 0, "tokens": 0,
               "gate_sum": 0.0, "gate_n": 0, "gate_min": float("inf"), "gate_max": 0.0}
        for name in models
    }
    for seed in seeds:
        for batch_index in range(batches_per_seed):
            batch = _make_batch(
                seed=seed * 10_000 + batch_index,
                batch_size=batch_size,
                seq_len=seq_len,
                writes=writes,
                queries=queries,
                level_map=level_map,
                device=device,
            )
            for name, model in models.items():
                model.eval()
                logits, diag = model(batch, return_diag=True)
                nll, bits, correct = _metrics(logits, batch.targets)
                row = totals[name]
                row["nll"] += nll
                row["bits"] += bits
                row["correct"] += correct
                row["tokens"] += int(batch.targets.numel())
                if "gate" in diag:
                    active = diag["count"] > 0
                    values = diag["gate"][active]
                    if values.numel():
                        row["gate_sum"] += float(values.sum())
                        row["gate_n"] += int(values.numel())
                        row["gate_min"] = min(row["gate_min"], float(values.min()))
                        row["gate_max"] = max(row["gate_max"], float(values.max()))
    result: dict[str, Any] = {}
    for name, row in totals.items():
        tokens = row["tokens"]
        result[name] = {
            "ce_bits": row["bits"] / tokens,
            "accuracy": row["correct"] / tokens,
            "queries": tokens,
            "gate_mean": row["gate_sum"] / max(1, row["gate_n"]),
            "gate_min": None if row["gate_n"] == 0 else row["gate_min"],
            "gate_max": None if row["gate_n"] == 0 else row["gate_max"],
            "logit_scale": float(models[name].log_scale.exp().clamp(1.0, 64.0)),
        }
    return result


def _train(
    addresses: torch.Tensor,
    level_map: torch.Tensor,
    device: torch.device,
    steps: int,
    smoke: bool,
) -> tuple[dict[str, RecallArm], list[dict[str, Any]]]:
    _seed(SEED)
    fixed = RecallArm(addresses, "fixed").to(device)
    true = RecallArm(addresses, "true").to(device)
    shuffled = RecallArm(addresses, "shuffled").to(device)
    true.log_scale.data.copy_(fixed.log_scale.data)
    shuffled.log_scale.data.copy_(fixed.log_scale.data)
    shuffled.gate.load_state_dict(true.gate.state_dict())
    models = {"fixed": fixed, "shuffled": shuffled, "true": true}
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        for name, model in models.items()
    }
    history: list[dict[str, Any]] = []
    batch_size = 8 if smoke else TRAIN_BATCH
    writes = 16 if smoke else TRAIN_WRITES
    queries = 4 if smoke else TRAIN_QUERIES
    seq_len = 128 if smoke else TRAIN_T
    for step in range(1, steps + 1):
        batch = _make_batch(
            seed=SEED * 1_000_003 + step,
            batch_size=batch_size,
            seq_len=seq_len,
            writes=writes,
            queries=queries,
            level_map=level_map,
            device=device,
        )
        row: dict[str, Any] = {"step": step}
        for name, model in models.items():
            model.train()
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            logits, _ = model(batch)
            loss = F.cross_entropy(logits.reshape(-1, VALUE_CLASSES), batch.targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            row[name] = {
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "accuracy": float((logits.argmax(dim=-1) == batch.targets).float().mean()),
            }
        if smoke or step == 1 or step % 100 == 0 or step == steps:
            history.append(row)
            print(
                f"[150-TRAIN {step:4d}/{steps}] "
                + " ".join(
                    f"{name}=b{row[name]['loss_bits']:.3f}/a{row[name]['accuracy']:.3f}"
                    for name in ("fixed", "shuffled", "true")
                ),
                flush=True,
            )
    return models, history


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[150-SAVE] {path.resolve()}", flush=True)


def run(smoke: bool) -> None:
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM150 probe requires CUDA through the shared GPU bus")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[150-DEVICE] {torch.cuda.get_device_name(0)}", flush=True)
    bits, glim_audit = _glim_audit()
    addresses_cpu, address_audit = _compositional_addresses()
    t_max = 128 if smoke else T_MAX
    level_map_cpu = _fenwick_level_map(t_max)
    addresses = addresses_cpu.to(device)
    tests = _self_tests(addresses_cpu, level_map_cpu, device)
    print("[150-SELFTEST] " + json.dumps(tests), flush=True)

    steps = 3 if smoke else TRAIN_STEPS
    models, history = _train(addresses, level_map_cpu, device, steps, smoke)
    if smoke:
        evaluation = _evaluate(
            models, seq_len=128, writes=16, queries=4, batch_size=8,
            batches_per_seed=1, seeds=[1509], level_map=level_map_cpu, device=device,
        )
        payload = {
            "experiment": EXPERIMENT,
            "code_version": CODE_VERSION,
            "smoke": True,
            "bpc": float(evaluation["true"]["ce_bits"]),
            "self_tests": tests,
            "evaluation": evaluation,
            "seconds": time.time() - started,
            "claim_boundary": "Three-step CUDA integration smoke only.",
        }
        _save(SMOKE_PATH, payload)
        return

    settings = {
        "train_like_T512_W128": (512, 128, 32, 64, 8),
        "long_sparse_T4096_W128": (4096, 128, 64, 64, 8),
        "long_heavy_T4096_W512": (4096, 512, 64, 48, 8),
    }
    evaluations: dict[str, Any] = {}
    for name, (seq_len, writes, queries, batch_size, batches_per_seed) in settings.items():
        evaluations[name] = _evaluate(
            models,
            seq_len=seq_len,
            writes=writes,
            queries=queries,
            batch_size=batch_size,
            batches_per_seed=batches_per_seed,
            seeds=[15011, 15017, 15023],
            level_map=level_map_cpu,
            device=device,
        )
        row = evaluations[name]
        print(
            f"[150-EVAL {name}] "
            + " ".join(
                f"{arm}=b{row[arm]['ce_bits']:.3f}/a{row[arm]['accuracy']:.3f}"
                for arm in ("fixed", "shuffled", "true")
            ),
            flush=True,
        )

    heavy = evaluations["long_heavy_T4096_W512"]
    train_like = evaluations["train_like_T512_W128"]
    acc_gain_fixed = heavy["true"]["accuracy"] - heavy["fixed"]["accuracy"]
    acc_gain_shuffle = heavy["true"]["accuracy"] - heavy["shuffled"]["accuracy"]
    bit_gain_fixed = heavy["fixed"]["ce_bits"] - heavy["true"]["ce_bits"]
    bit_gain_shuffle = heavy["shuffled"]["ce_bits"] - heavy["true"]["ce_bits"]
    no_train_regression = (
        train_like["true"]["ce_bits"] <= train_like["fixed"]["ce_bits"] + 0.05
    )
    checks = {
        "accuracy_gain_vs_fixed_ge_0p10": acc_gain_fixed >= 0.10,
        "accuracy_gain_vs_shuffled_ge_0p05": acc_gain_shuffle >= 0.05,
        "ce_bit_gain_vs_fixed_ge_0p20": bit_gain_fixed >= 0.20,
        "ce_bit_gain_vs_shuffled_ge_0p10": bit_gain_shuffle >= 0.10,
        "train_like_no_regression": no_train_regression,
    }
    passed = all(checks.values())
    verdict = "PROMOTE_NATURAL_LM_50M" if passed else "NO_LONG_CONTEXT_BREAKTHROUGH"
    payload = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        # The shared bus expects a finite BPC-like scalar; 3.5 prevents its
        # natural-LM threshold from misclassifying this synthetic probe.
        "bpc": 3.5,
        "question": "Can content self-indexing make O(log T) relation states beat one fixed matrix on GLIM-address MQAR?",
        "config": {
            "train_t": TRAIN_T,
            "train_writes": TRAIN_WRITES,
            "train_queries": TRAIN_QUERIES,
            "train_batch": TRAIN_BATCH,
            "train_steps": TRAIN_STEPS,
            "address_dim": ADDRESS_DIM,
            "value_classes": VALUE_CLASSES,
            "max_t": T_MAX,
            "levels": LEVELS,
            "optimizer": "AdamW",
            "lr": LR,
            "seed": SEED,
        },
        "glim58_audit": glim_audit,
        "address_audit": address_audit,
        "self_tests": tests,
        "history": history,
        "evaluations": evaluations,
        "gains_long_heavy": {
            "accuracy_vs_fixed": acc_gain_fixed,
            "accuracy_vs_shuffled": acc_gain_shuffle,
            "ce_bits_vs_fixed": bit_gain_fixed,
            "ce_bits_vs_shuffled": bit_gain_shuffle,
        },
        "checks": checks,
        "passed": passed,
        "verdict": verdict,
        "next": (
            "Insert one zero-init GSI-HRM residual into sealed XL+Muon and run 50M."
            if passed else
            "Close this formula; do not spend 50M."
        ),
        "seconds": time.time() - started,
        "claim_boundary": (
            "Single-training-seed synthetic T512-to-T4096 mechanism probe with three evaluation seeds; "
            "not natural-language BPC, GLIM semantic ownership, 2G slope, meaning, or BPC 1.5."
        ),
        "sources": [
            "https://arxiv.org/abs/2506.04761",
            "https://arxiv.org/abs/2605.06946",
            "https://arxiv.org/abs/2312.04927",
        ],
    }
    _save(RESULT_PATH, payload)
    print(f"[150-FINAL] {verdict} checks={checks}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args.smoke)


if __name__ == "__main__":
    main()
