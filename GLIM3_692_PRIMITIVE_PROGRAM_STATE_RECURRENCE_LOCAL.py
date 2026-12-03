#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-692 Primitive-Program State Recurrence (PPSR)."""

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
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as g687


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_692_PPSR_1X_SEED692101.json"
EXPERIMENT = "GLIM3_692_PRIMITIVE_PROGRAM_STATE_RECURRENCE_V1"
ARMS = ("BASE", "TRUE", "SHUFFLE")
SEED = 692_101
SHUFFLE_SEED = 692_701
ATOM_NAMES = ("X", "Y", "O", "UP", "DOWN", "LEFT", "RIGHT")
ATOM_INDEX = {name: index for index, name in enumerate(ATOM_NAMES)}
ROLE_SIZES = (19, 21, 28)
GAIN_BASE = 0.15
GAIN_SHUFFLE = 0.10


VOWEL_PROGRAMS = {
    "ㅏ": ("Y", "RIGHT"),
    "ㅐ": ("Y", "RIGHT", "Y"),
    "ㅑ": ("Y", "RIGHT", "Y", "RIGHT"),
    "ㅒ": ("Y", "RIGHT", "Y", "RIGHT", "Y"),
    "ㅓ": ("Y", "LEFT"),
    "ㅔ": ("Y", "LEFT", "Y"),
    "ㅕ": ("Y", "LEFT", "Y", "LEFT"),
    "ㅖ": ("Y", "LEFT", "Y", "LEFT", "Y"),
    "ㅗ": ("X", "UP"),
    "ㅘ": ("X", "UP", "Y", "RIGHT"),
    "ㅙ": ("X", "UP", "Y", "RIGHT", "Y"),
    "ㅚ": ("X", "UP", "Y"),
    "ㅛ": ("X", "UP", "X", "UP"),
    "ㅜ": ("X", "DOWN"),
    "ㅝ": ("X", "DOWN", "Y", "LEFT"),
    "ㅞ": ("X", "DOWN", "Y", "LEFT", "Y"),
    "ㅟ": ("X", "DOWN", "Y"),
    "ㅠ": ("X", "DOWN", "X", "DOWN"),
    "ㅡ": ("X",),
    "ㅢ": ("X", "Y"),
    "ㅣ": ("Y",),
}


def parse_consonant_bits(bits: str) -> tuple[str, ...]:
    result: list[str] = []
    offset = 0
    while offset < len(bits):
        if bits[offset] == "0":
            result.append("O")
            offset += 1
        else:
            pair = bits[offset : offset + 2]
            if pair == "10":
                result.append("X")
            elif pair == "11":
                result.append("Y")
            else:
                raise RuntimeError(f"invalid consonant primitive prefix: {bits}")
            offset += 2
    return tuple(result)


def primitive_programs() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]:
    cho = [
        tuple(ATOM_INDEX[value] for value in parse_consonant_bits(base.consonant_bits(jamo)))
        for jamo in base.CHOSUNG_LIST
    ]
    jung = [
        tuple(ATOM_INDEX[value] for value in VOWEL_PROGRAMS[jamo])
        for jamo in base.JUNGSUNG_LIST
    ]
    jong = [()] + [
        tuple(ATOM_INDEX[value] for value in parse_consonant_bits(base.consonant_bits(jamo)))
        for jamo in base.JONGSUNG_LIST[1:]
    ]
    if len(set(cho)) != 19 or len(set(jung)) != 21 or len(set(jong)) != 28:
        raise RuntimeError("primitive programs are not unique within roles")
    return cho, jung, jong


def build_maps(
    chars: list[str], frequency: np.ndarray
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    true = np.empty((len(chars), 3), dtype=np.int16)
    true[:] = np.asarray(ROLE_SIZES, dtype=np.int16)
    hangul: list[int] = []
    for token, character in enumerate(chars):
        parts = base.split_hangul(character)
        if parts is not None:
            true[token] = parts
            hangul.append(token)
    shuffled = true.copy()
    order = np.asarray(
        sorted(hangul, key=lambda token: (int(frequency[token]), token)), dtype=np.int64
    )
    bins = np.array_split(order, 8)
    rng = np.random.default_rng(SHUFFLE_SEED)
    for ids in bins:
        rng.shuffle(ids)
        shuffled[ids] = true[np.roll(ids, 1)]
    active = np.asarray(hangul, dtype=np.int64)
    difference = float(np.mean(np.any(true[active] != shuffled[active], axis=1)))
    if difference != 1.0:
        raise RuntimeError(f"shuffle derangement failed: {difference}")
    base_map = np.empty_like(true)
    base_map[:] = np.asarray(ROLE_SIZES, dtype=np.int16)
    maps_np = {"BASE": base_map, "TRUE": true, "SHUFFLE": shuffled}
    audit = {
        "vocab": len(chars),
        "hangul_rows": len(hangul),
        "shuffle_difference_rate": difference,
        "frequency_quantile_bin_sizes": [int(len(ids)) for ids in bins],
        "sha256": {name: g687.sha256_array(value) for name, value in maps_np.items()},
        "target_or_future_used": False,
    }
    return {name: torch.from_numpy(value.astype(np.int64)) for name, value in maps_np.items()}, audit


def skew_from_six(values: torch.Tensor) -> torch.Tensor:
    output = values.new_zeros(values.shape[:-1] + (4, 4))
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for index, (left, right) in enumerate(pairs):
        output[..., left, right] = values[..., index]
        output[..., right, left] = -values[..., index]
    return output


class PrimitiveOperatorBank(nn.Module):
    def __init__(self, heads: int, programs: tuple[list[tuple[int, ...]], ...]) -> None:
        super().__init__()
        self.heads = heads
        self.programs = programs
        self.raw = nn.Parameter(torch.zeros(3, len(ATOM_NAMES), heads, 6))

    def atom_operators(self) -> torch.Tensor:
        skew = skew_from_six(torch.tanh(self.raw) * 0.35)
        identity = torch.eye(4, device=skew.device, dtype=skew.dtype)
        identity = identity.view(1, 1, 1, 4, 4)
        # Cayley transform (I-A)(I+A)^-1; solve avoids an explicit inverse.
        left = identity - skew
        right = identity + skew
        return torch.linalg.solve(right.transpose(-1, -2), left.transpose(-1, -2)).transpose(-1, -2)

    def component_operators(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        atoms = self.atom_operators()
        identity = torch.eye(4, device=atoms.device, dtype=atoms.dtype)
        identity = identity.view(1, 4, 4).expand(self.heads, -1, -1)
        roles: list[torch.Tensor] = []
        for role, role_programs in enumerate(self.programs):
            rows: list[torch.Tensor] = []
            for program in role_programs:
                value = identity
                for atom in program:
                    value = atoms[role, atom] @ value
                rows.append(value)
            rows.append(identity)  # non-Hangul / BASE sentinel
            roles.append(torch.stack(rows))
        return roles[0], roles[1], roles[2]


class ProgramStateMix(nn.Module):
    def __init__(self, hidden: int, mapping: torch.Tensor, programs) -> None:
        super().__init__()
        if hidden % 4:
            raise ValueError("hidden must be divisible by four")
        self.heads = hidden // 4
        self.register_buffer("mapping", mapping.detach().clone())
        self.bank = PrimitiveOperatorBank(self.heads, programs)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.receptance = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, hidden, bias=False)
        initial_tau = torch.logspace(math.log10(2.0), math.log10(256.0), self.heads)
        self.log_tau = nn.Parameter(initial_tau.log())

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        q_c, q_j, q_t = self.bank.component_operators()
        route = self.mapping[token_ids]
        qc = q_c[route[..., 0]]
        qj = q_j[route[..., 1]]
        qt = q_t[route[..., 2]]
        operators = (qt @ qj @ qc).to(dtype=hidden.dtype)
        write = self.value(hidden).view(batch, length, self.heads, 4)
        gate = torch.sigmoid(self.receptance(hidden)).view(batch, length, self.heads, 4)
        tau = torch.exp(self.log_tau).clamp(1.0, 4096.0)
        decay = torch.exp(-math.log(2.0) / tau).to(dtype=hidden.dtype).view(1, self.heads, 1)
        state = hidden.new_zeros(batch, self.heads, 4)
        output = hidden.new_empty(batch, length, self.heads, 4)
        for position in range(length):
            rotated = torch.einsum("bhij,bhj->bhi", operators[:, position], state)
            state = decay * rotated + write[:, position]
            output[:, position] = gate[:, position] * state
        return self.output(output.reshape(batch, length, width))


class PPSRBlock(nn.Module):
    def __init__(self, hidden: int, mapping: torch.Tensor, programs) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.mix = ProgramStateMix(hidden, mapping, programs)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.GELU(), nn.Linear(hidden * 4, hidden)
        )

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.mix(self.norm1(hidden), token_ids)
        return hidden + self.ffn(self.norm2(hidden))


class PPSRModel(nn.Module):
    def __init__(self, raw: torch.Tensor, mapping: torch.Tensor, hidden: int, layers: int) -> None:
        super().__init__()
        programs = primitive_programs()
        self.projection = base.RawProjection(raw, hidden, 0.0)
        self.blocks = nn.ModuleList(
            [PPSRBlock(hidden, mapping, programs) for _ in range(layers)]
        )
        self.head = nn.Linear(hidden, int(raw.shape[0]))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for block in self.blocks:
            hidden = block(hidden, token_ids)
        return self.head(hidden)


def train_arm(
    arm: str, model: PPSRModel, train: np.ndarray, val: np.ndarray,
    train_starts: np.ndarray, eval_starts: np.ndarray, args: argparse.Namespace,
    device: torch.device, amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    milestones: list[dict[str, Any]] = []
    initial = g687.evaluate(model, val, eval_starts, args.seq_len, args.eval_batch, device, amp_dtype)
    milestones.append({"step": 0, **initial})
    started = time.perf_counter()
    for step in range(args.steps):
        g687.seed_all(args.seed + step)
        x, y = g687.pack(train, train_starts[step], args.seq_len, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{arm} non-finite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad)):
            raise RuntimeError(f"{arm} non-finite gradient")
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            score = g687.evaluate(
                model, val, eval_starts, args.seq_len, args.eval_batch, device, amp_dtype
            )
            milestones.append({"step": step + 1, **score})
            print(
                f"[692-{arm}] step={step + 1}/{args.steps} "
                f"train={float(loss) / math.log(2.0):.5f} val={score['bpc']:.5f}",
                flush=True,
            )
    norms = [float(block.mix.bank.raw.detach().float().norm().cpu()) for block in model.blocks]
    result = {
        "milestones": milestones,
        "final_bpc": milestones[-1]["bpc"],
        "finite": True,
        "primitive_parameter_norms": norms,
        "program_used": max(norms, default=0.0) > 0.0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    model.to("cpu")
    del optimizer, scaler
    torch.cuda.empty_cache()
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    train, val, chars, frequency = g687.load_data(args.train_chars)
    raw = torch.tensor([base.bits58(character) for character in chars], dtype=torch.float32)
    maps, map_audit = build_maps(chars, frequency)
    train_starts = g687.schedule(len(train), args.seq_len, args.batch_size, args.steps, args.seed)
    eval_starts = np.linspace(0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64)

    g687.seed_all(args.seed)
    template = PPSRModel(raw, maps["BASE"], args.hidden, args.layers)
    parameter_count = g687.trainable_count(template)
    models: dict[str, PPSRModel] = {}
    for arm in ARMS:
        g687.seed_all(args.seed)
        model = PPSRModel(raw, maps[arm], args.hidden, args.layers)
        g687.copy_trainable_state(template, model)
        if g687.trainable_count(model) != parameter_count:
            raise RuntimeError("parameter count mismatch")
        models[arm] = model

    programs = primitive_programs()
    program_hash = hashlib.sha256(repr(programs).encode("utf-8")).hexdigest()
    # Algebraic order-sensitivity probe on a disposable nonzero bank.
    probe_bank = PrimitiveOperatorBank(1, programs)
    with torch.no_grad():
        probe_bank.raw.copy_(
            torch.linspace(-0.2, 0.2, probe_bank.raw.numel()).view_as(probe_bank.raw)
        )
    atom = probe_bank.atom_operators()[0]
    commutator = float((atom[0, 0] @ atom[1, 0] - atom[1, 0] @ atom[0, 0]).abs().max())
    orthogonal_error = float(
        (atom[0, 0].T @ atom[0, 0] - torch.eye(4)).abs().max()
    )
    if commutator <= 1e-5 or orthogonal_error >= 1e-5:
        raise RuntimeError("primitive operator algebra audit failed")

    probe_ids = torch.arange(64, dtype=torch.long).view(2, 32)
    for model in models.values():
        model.eval()
    with torch.no_grad():
        logits0 = {arm: models[arm](probe_ids) for arm in ARMS}
    step0_max = max(float((logits0["BASE"] - logits0[arm]).abs().max()) for arm in ARMS[1:])
    if step0_max != 0.0:
        raise RuntimeError(f"step0 identity failed: {step0_max}")

    arms: dict[str, Any] = {}
    for arm in ARMS:
        arms[arm] = train_arm(
            arm, models[arm], train, val, train_starts, eval_starts,
            args, device, amp_dtype,
        )
    bpc = {arm: float(arms[arm]["final_bpc"]) for arm in ARMS}
    gains = {
        "BASE_minus_TRUE": bpc["BASE"] - bpc["TRUE"],
        "SHUFFLE_minus_TRUE": bpc["SHUFFLE"] - bpc["TRUE"],
    }
    gates = {
        "all_finite": all(arms[arm]["finite"] for arm in ARMS),
        "true_and_shuffle_program_used": arms["TRUE"]["program_used"] and arms["SHUFFLE"]["program_used"],
        "step0_exact": step0_max == 0.0,
        "equal_trainable_parameters": all(g687.trainable_count(models[arm]) == parameter_count for arm in ARMS),
        "noncommutative_primitive_program": commutator > 1e-5,
        "orthogonal_primitive_operator": orthogonal_error < 1e-5,
        "base_gain_ge_0_15": gains["BASE_minus_TRUE"] >= GAIN_BASE,
        "shuffle_ownership_ge_0_10": gains["SHUFFLE_minus_TRUE"] >= GAIN_SHUFFLE,
    }
    technical = all(gates[name] for name in (
        "all_finite", "true_and_shuffle_program_used", "step0_exact",
        "equal_trainable_parameters", "noncommutative_primitive_program",
        "orthogonal_primitive_operator",
    ))
    if args.smoke:
        verdict = "PPSR_SMOKE_PASS" if technical else "PPSR_SMOKE_FAIL"
    else:
        verdict = "PROMOTE_PPSR_TO_3SEED_4X" if all(gates.values()) else "KILL_PPSR_NO_LARGE_GLIM_OWNED_GAIN"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args),
        "device": {
            "type": device.type,
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": {
            "code_sha256": g687.sha256_file(Path(__file__).resolve()),
            "cache_sha256": g687.sha256_file(g687.CACHE),
            "train_ids_sha256": g687.sha256_array(train),
            "val_ids_sha256": g687.sha256_array(val),
            "train_starts_sha256": g687.sha256_array(train_starts),
            "eval_starts_sha256": g687.sha256_array(eval_starts),
            "primitive_program_sha256": program_hash,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "map_audit": map_audit,
        "algebra_audit": {
            "commutator_max_abs": commutator,
            "orthogonal_max_abs_error": orthogonal_error,
        },
        "audits": {
            "trainable_parameters_each_arm": parameter_count,
            "step0_max_abs_difference": step0_max,
            "target_or_future_used_in_program": False,
        },
        "arms": arms,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "One-seed primitive-program body scout; no Transformer superiority claim.",
    }
    g687.atomic_json(Path(args.output), result)
    print(json.dumps({"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates}, ensure_ascii=False, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--train-chars", type=int, default=10_000_000)
    value.add_argument("--seq-len", type=int, default=64)
    value.add_argument("--batch-size", type=int, default=8)
    value.add_argument("--steps", type=int, default=400)
    value.add_argument("--hidden", type=int, default=128)
    value.add_argument("--layers", type=int, default=2)
    value.add_argument("--lr", type=float, default=4e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=16)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_692_PPSR_SMOKE.json")
        args.train_chars = 100_000
        args.seq_len = 16
        args.batch_size = 2
        args.steps = 2
        args.hidden = 32
        args.layers = 1
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
