# -*- coding: utf-8 -*-
"""GLIM3 621: GLIM58 non-abelian similarity scan.

One experiment, four arms, same corpus and batches.

  A: canonical GLIM58 input + GLIM60 RWKV body
  B: canonical GLIM58 input + TRUE GLIM58 programmed Sim(3) scan
  C: canonical GLIM58 input + frequency-matched SHUFFLED program scan
  D: canonical GLIM58 input + IDENTITY (no token operator) scan

The 58-bit frame is not treated as a semantic distance.  Its cho/jung/jong
slots compile three ordered rotations.  Each observed syllable therefore
selects a stable, non-commuting state transition:

    s_t[l] = decay[l] * R(program58(x_t, l)) s_{t-1}[l] + write_t[l]

Scaled rotations and translations compose associatively, so the recurrence
uses an O(log T) parallel prefix scan.  The joint vocabulary softmax remains
unchanged.  There is no independent-bit output or STE in the new body.

Run:
  python GLIM3_621_GLIM58_NONABELIAN_SIMILARITY_SCAN.py --self-test
  python GLIM3_621_GLIM58_NONABELIAN_SIMILARITY_SCAN.py
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as base
from glim_encoder import decode_syllable, encode_syllable


EXPERIMENT = "GLIM3_621_GLIM58_NONABELIAN_SIMILARITY_SCAN_4ARM_V1"
STRUCT_DIM = 58
AXIS_SLICES = (slice(0, 21), slice(21, 35), slice(35, 58))

DEFAULT_ROOT = Path("/content/drive/MyDrive/GLIM3_621")
DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")

DEFAULT_HIDDEN = 192
DEFAULT_LAYERS = 4
DEFAULT_BATCH = 8
DEFAULT_STEPS = 1_000
DEFAULT_PROGRAM_SEED = 621_017
DEFAULT_MAX_AXIS_ANGLE = math.pi / 2.0

JACKPOT_FINAL_A = 0.30
JACKPOT_FINAL_C = 0.10
JACKPOT_FINAL_D = 0.10
JACKPOT_TAIL_A = 0.20
JACKPOT_TAIL_C = 0.08
JACKPOT_TAIL_D = 0.08
MIN_PROGRAM_USE = 0.01


# ---------------------------------------------------------------------------
# GLIM58 program tables and matched shuffle
# ---------------------------------------------------------------------------


def build_raw_table(chars: list[str]) -> torch.Tensor:
    rows = [[0.0] * STRUCT_DIM]
    rows.extend(base.bits58(char) for char in chars)
    table = torch.tensor(rows, dtype=torch.float32)
    if table.shape != (len(chars) + 1, STRUCT_DIM):
        raise AssertionError("GLIM58 table shape mismatch")
    return table


def _frequency_band(value: int) -> int:
    return int(math.floor(math.log2(max(1, int(value)))))


def build_matched_shuffle(
    raw: torch.Tensor,
    chars: list[str],
    frequencies: np.ndarray,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Permute complete code rows within Hangul/frequency bands.

    This preserves the exact global code distribution and approximately
    preserves token frequency.  UNK stays fixed.  A cyclic derangement is used
    inside every non-singleton group, so accidental fixed points are avoided.
    """

    if raw.shape[0] != len(chars) + 1:
        raise ValueError("raw table and vocabulary disagree")
    if len(frequencies) != raw.shape[0]:
        raise ValueError("frequency table and vocabulary disagree")

    groups: dict[tuple[bool, int], list[int]] = collections.defaultdict(list)
    for token_id, char in enumerate(chars, start=1):
        is_hangul = base.split_hangul(char) is not None
        groups[(is_hangul, _frequency_band(int(frequencies[token_id])))].append(token_id)

    shuffled = raw.clone()
    rng = np.random.default_rng(seed)
    moved = 0
    movable = 0
    singleton = 0
    for ids in groups.values():
        if len(ids) < 2:
            singleton += len(ids)
            continue
        order = np.asarray(ids, dtype=np.int64)
        rng.shuffle(order)
        source = np.roll(order, 1)
        shuffled[torch.from_numpy(order)] = raw[torch.from_numpy(source)]
        moved += int(np.count_nonzero(order != source))
        movable += len(ids)

    different = (raw != shuffled).any(dim=1)
    audit = {
        "seed": int(seed),
        "groups": len(groups),
        "singleton_rows": singleton,
        "movable_rows": movable,
        "moved_rows": moved,
        "moved_rate_excluding_unk": float(different[1:].float().mean()),
        "true_sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
        "shuffled_sha256": hashlib.sha256(shuffled.numpy().tobytes()).hexdigest(),
        "global_column_sums_equal": bool(torch.equal(raw.sum(0), shuffled.sum(0))),
    }
    if not audit["global_column_sums_equal"]:
        raise AssertionError("shuffle changed GLIM58 marginals")
    if audit["moved_rate_excluding_unk"] < 0.50:
        raise AssertionError("matched shuffle moved too few vocabulary rows")
    return shuffled, audit


# ---------------------------------------------------------------------------
# Quaternion and Sim(3) algebra
# ---------------------------------------------------------------------------


def quat_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Hamilton product, with scalar component first."""

    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def axis_quaternion(angle: torch.Tensor, axis: int) -> torch.Tensor:
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    half = 0.5 * angle
    scalar = torch.cos(half)
    sine = torch.sin(half)
    zeros = torch.zeros_like(sine)
    vector = [zeros, zeros, zeros]
    vector[axis] = sine
    return torch.stack((scalar, vector[0], vector[1], vector[2]), dim=-1)


def quat_rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate a 3-vector by a unit quaternion without materializing a matrix."""

    qv = quaternion[..., 1:]
    qw = quaternion[..., :1]
    first = torch.cross(qv, vector, dim=-1)
    second = torch.cross(qv, first, dim=-1)
    return vector + 2.0 * (qw * first + second)


def identity_quaternion(shape: Iterable[int], device, dtype) -> torch.Tensor:
    result = torch.zeros(*shape, 4, device=device, dtype=dtype)
    result[..., 0] = 1.0
    return result


def similarity_scan(
    decay: torch.Tensor,
    rotations: torch.Tensor,
    writes: torch.Tensor,
) -> torch.Tensor:
    """Inclusive parallel scan of h <- decay * R(q) h + write.

    The associative composition law is

      (d2,q2,b2) o (d1,q1,b1)
        = (d2*d1, q2*q1, d2*R(q2)b1 + b2).
    """

    if rotations.ndim != 4 or rotations.shape[-1] != 4:
        raise ValueError("rotations must be [B,T,L,4]")
    if writes.shape != rotations.shape[:-1] + (3,):
        raise ValueError("write shape mismatch")
    batch, length, lanes, _ = rotations.shape
    if decay.shape != (lanes,):
        raise ValueError("decay must be [lanes]")

    d_acc = decay.view(1, 1, lanes).expand(batch, length, lanes)
    q_acc = rotations
    b_acc = writes
    offset = 1
    while offset < length:
        d_left = d_acc[:, :-offset]
        q_left = q_acc[:, :-offset]
        b_left = b_acc[:, :-offset]
        d_right = d_acc[:, offset:]
        q_right = q_acc[:, offset:]
        b_right = b_acc[:, offset:]

        d_tail = d_right * d_left
        q_tail = quat_mul(q_right, q_left)
        b_tail = d_right.unsqueeze(-1) * quat_rotate(q_right, b_left) + b_right
        d_acc = torch.cat((d_acc[:, :offset], d_tail), dim=1)
        q_acc = torch.cat((q_acc[:, :offset], q_tail), dim=1)
        b_acc = torch.cat((b_acc[:, :offset], b_tail), dim=1)
        offset *= 2
    return b_acc


def similarity_scan_sequential(
    decay: torch.Tensor,
    rotations: torch.Tensor,
    writes: torch.Tensor,
) -> torch.Tensor:
    batch, length, lanes, _ = rotations.shape
    state = torch.zeros(batch, lanes, 3, device=writes.device, dtype=writes.dtype)
    states = []
    for index in range(length):
        state = (
            decay.view(1, lanes, 1)
            * quat_rotate(rotations[:, index], state)
            + writes[:, index]
        )
        states.append(state)
    return torch.stack(states, dim=1)


# ---------------------------------------------------------------------------
# GLIM58-programmed sequence body
# ---------------------------------------------------------------------------


class GLIMProgramSimilarityBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        dropout: float,
        seq_len: int,
        compiler_mode: str,
        max_axis_angle: float,
    ):
        super().__init__()
        if hidden % 3:
            raise ValueError("hidden must be divisible by 3")
        if compiler_mode not in {"program", "identity"}:
            raise ValueError("compiler_mode must be program or identity")
        self.hidden = hidden
        self.lanes = hidden // 3
        self.compiler_mode = compiler_mode
        self.max_axis_angle = float(max_axis_angle)

        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.value_proj = nn.Linear(hidden, hidden, bias=False)
        self.write_proj = nn.Linear(hidden, hidden, bias=False)
        self.read_proj = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)
        self.channel = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )
        self.drop = nn.Dropout(dropout)

        # A position-specific scalar compiler.  The three legal GLIM slots
        # become ordered rotations around x, y, and z.  The initial strength is
        # exactly zero: B/C/D have identical logits before any update, while the
        # strength parameter still receives a gradient.
        self.angle_weights = nn.Parameter(torch.empty(STRUCT_DIM, self.lanes))
        self.raw_program_strength = nn.Parameter(torch.zeros(self.lanes))
        nn.init.normal_(self.angle_weights, mean=0.0, std=0.35)

        low = math.log2(2.0)
        high = math.log2(max(4.0, float(seq_len) * 2.0))
        self.log2_half_life = nn.Parameter(torch.linspace(low, high, self.lanes))

    def effective_decay(self) -> torch.Tensor:
        log2_tau = self.log2_half_life.clamp(0.0, 16.0)
        return torch.exp(-math.log(2.0) / torch.pow(2.0, log2_tau))

    def program_strength(self) -> torch.Tensor:
        return torch.tanh(self.raw_program_strength)

    def compile_quaternion(self, codes01: torch.Tensor) -> torch.Tensor:
        shape = codes01.shape[:-1] + (self.lanes,)
        if self.compiler_mode == "identity":
            return identity_quaternion(shape, codes01.device, codes01.dtype)

        signed = 2.0 * codes01 - 1.0
        angles = []
        strength = self.max_axis_angle * self.program_strength()
        for block_slice in AXIS_SLICES:
            width = block_slice.stop - block_slice.start
            operand = torch.matmul(
                signed[..., block_slice], self.angle_weights[block_slice]
            ) / math.sqrt(float(width))
            angles.append(strength * torch.tanh(operand))

        qx = axis_quaternion(angles[0], 0)
        qy = axis_quaternion(angles[1], 1)
        qz = axis_quaternion(angles[2], 2)
        # Canonical cho -> jung -> jong execution order.
        return quat_mul(qz, quat_mul(qy, qx))

    def forward(self, x: torch.Tensor, operator_codes: torch.Tensor) -> torch.Tensor:
        work = self.ln1(x)
        value = self.value_proj(work)
        write = torch.sigmoid(self.write_proj(work)) * value
        read = torch.sigmoid(self.read_proj(work))

        with torch.autocast(device_type=x.device.type, enabled=False):
            rotations = self.compile_quaternion(operator_codes.float())
            states = similarity_scan(
                self.effective_decay().float(),
                rotations.float(),
                write.float().reshape(*write.shape[:-1], self.lanes, 3),
            )
            flat = states.reshape(*states.shape[:-2], self.hidden)
            flat = flat * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-6)

        x = x + self.drop(self.out_proj(read * flat.to(x.dtype)))
        return x + self.drop(self.channel(self.ln2(x)))


class GLIMProgramSimilarityLM(nn.Module):
    def __init__(
        self,
        raw_table: torch.Tensor,
        operator_table: torch.Tensor,
        hidden: int,
        layers: int,
        dropout: float,
        seq_len: int,
        compiler_mode: str,
        max_axis_angle: float,
    ):
        super().__init__()
        if raw_table.shape != operator_table.shape:
            raise ValueError("input and operator tables must have the same shape")
        self.projection = base.RawProjection(raw_table, hidden, dropout)
        self.register_buffer("operator_table", operator_table.detach().clone())
        self.blocks = nn.ModuleList(
            [
                GLIMProgramSimilarityBlock(
                    hidden, dropout, seq_len, compiler_mode, max_axis_angle
                )
                for _ in range(layers)
            ]
        )
        self.head = nn.Linear(hidden, int(raw_table.shape[0]))

    def hidden_states(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.projection(token_ids)
        codes = self.operator_table[token_ids]
        for block in self.blocks:
            x = block(x, codes)
        return x

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_states(token_ids))

    def strength_mean(self) -> float:
        values = [block.program_strength().detach().abs().mean() for block in self.blocks]
        return float(torch.stack(values).mean().cpu())

    @torch.no_grad()
    def operator_audit(self, token_ids: torch.Tensor) -> dict[str, float]:
        if token_ids.numel() < 2:
            return {"commutator": 0.0, "context_effect_std": 0.0}
        block = self.blocks[0]
        codes = self.operator_table[token_ids[:2]].view(1, 2, STRUCT_DIM)
        q = block.compile_quaternion(codes.float())[0, :, 0]
        qxy = quat_mul(q[0], q[1])
        qyx = quat_mul(q[1], q[0])
        commutator = float((qxy - qyx).square().sum().sqrt().cpu())
        generator = torch.Generator(device=token_ids.device)
        generator.manual_seed(621_999)
        contexts = torch.randn(
            16, 3, generator=generator, device=token_ids.device, dtype=q.dtype
        )
        contexts = F.normalize(contexts, dim=-1)
        left = quat_rotate(q[0].expand(16, -1), contexts)
        right = quat_rotate(q[1].expand(16, -1), contexts)
        effect = (left - right).norm(dim=-1)
        return {
            "commutator": commutator,
            "context_effect_std": float(effect.std(unbiased=False).cpu()),
        }


def copy_trainable_parameters(source: nn.Module, targets: Iterable[nn.Module]) -> None:
    source_params = dict(source.named_parameters())
    with torch.no_grad():
        for target in targets:
            target_params = dict(target.named_parameters())
            if source_params.keys() != target_params.keys():
                raise AssertionError("B/C/D parameter names differ")
            for name, value in source_params.items():
                if value.shape != target_params[name].shape:
                    raise AssertionError(f"parameter shape differs: {name}")
                target_params[name].copy_(value)


def copy_projection_and_head(source: nn.Module, targets: Iterable[nn.Module]) -> None:
    with torch.no_grad():
        for target in targets:
            target.projection.load_state_dict(source.projection.state_dict(), strict=True)
            target.head.load_state_dict(source.head.state_dict(), strict=True)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# ---------------------------------------------------------------------------
# Evaluation, generation, and verdict
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_models(
    models: dict[str, nn.Module],
    data: base.DataBundle,
    starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, dict[str, float | int]]:
    return {
        name: base.evaluate_bpc(
            model,
            data.val_ids,
            starts,
            args.seq_len,
            args.eval_batch_size,
            device,
            amp_dtype,
        )
        for name, model in models.items()
    }


def score_row(step: int, metrics: dict[str, dict[str, float | int]]) -> dict[str, Any]:
    bpc = {name: float(metric["bpc"]) for name, metric in metrics.items()}
    return {
        "step": int(step),
        "heldout_bpc": bpc,
        "gain_B_vs_A": bpc["A"] - bpc["B"],
        "gain_B_vs_C": bpc["C"] - bpc["B"],
        "gain_B_vs_D": bpc["D"] - bpc["B"],
    }


def print_score(prefix: str, row: dict[str, Any]) -> None:
    bpc = row["heldout_bpc"]
    print(
        f"[{prefix}] A={bpc['A']:.5f} B={bpc['B']:.5f} "
        f"C={bpc['C']:.5f} D={bpc['D']:.5f} | "
        f"B-A={row['gain_B_vs_A']:+.5f} "
        f"B-C={row['gain_B_vs_C']:+.5f} "
        f"B-D={row['gain_B_vs_D']:+.5f}",
        flush=True,
    )


def generate_pair(
    models: dict[str, nn.Module],
    data: base.DataBundle,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> list[dict[str, Any]]:
    rows = []
    for prompt in base.GEN_PROMPTS:
        row: dict[str, Any] = {"prompt": prompt}
        for name in ("A", "B"):
            text = base.generate_greedy(
                models[name],
                prompt,
                data.chars,
                args.seq_len,
                args.gen_new_chars,
                device,
                amp_dtype,
            )
            row[name] = text
            row[f"repeat4_{name}"] = base.repeat4(text)
            print(f"[GEN/{name}] {text}")
        rows.append(row)
    return rows


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    base.atomic_json(payload, path)


def tail_mean(curve: list[dict[str, Any]], key: str, count: int = 3) -> float:
    tail = curve[-min(count, len(curve)) :]
    return float(np.mean([float(row[key]) for row in tail]))


def decide_verdict(
    final: dict[str, Any],
    curve: list[dict[str, Any]],
    vocab_size: int,
    strength: float,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any]]:
    uniform_bpc = math.log2(vocab_size)
    validity_limit = uniform_bpc - 0.05
    valid = all(
        float(value) < validity_limit for value in final["heldout_bpc"].values()
    )
    tail = {
        "B_vs_A": tail_mean(curve, "gain_B_vs_A"),
        "B_vs_C": tail_mean(curve, "gain_B_vs_C"),
        "B_vs_D": tail_mean(curve, "gain_B_vs_D"),
    }
    gates = {
        "all_arms_trained": valid,
        "program_used": strength >= args.min_program_use,
        "final_B_vs_A": final["gain_B_vs_A"] >= args.jackpot_final_a,
        "final_B_vs_C": final["gain_B_vs_C"] >= args.jackpot_final_c,
        "final_B_vs_D": final["gain_B_vs_D"] >= args.jackpot_final_d,
        "tail_B_vs_A": tail["B_vs_A"] >= args.jackpot_tail_a,
        "tail_B_vs_C": tail["B_vs_C"] >= args.jackpot_tail_c,
        "tail_B_vs_D": tail["B_vs_D"] >= args.jackpot_tail_d,
        "uniform_bpc": uniform_bpc,
        "validity_limit": validity_limit,
        "tail_mean_gains": tail,
    }
    if not valid:
        verdict = "GLIM3_621_KILL_INVALID_UNTRAINED"
    elif not gates["program_used"]:
        verdict = "GLIM3_621_KILL_PROGRAM_UNUSED"
    elif not gates["final_B_vs_C"] or not gates["tail_B_vs_C"]:
        verdict = "GLIM3_621_KILL_NOT_GLIM_OWNED"
    elif not gates["final_B_vs_D"] or not gates["tail_B_vs_D"]:
        verdict = "GLIM3_621_KILL_OPERATOR_USELESS"
    elif not gates["final_B_vs_A"] or not gates["tail_B_vs_A"]:
        verdict = "GLIM3_621_KILL_BELOW_GLIM60"
    else:
        verdict = "GLIM3_621_JACKPOT_GLIM_NATIVE"
    return verdict, gates


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    paths = [Path(args.corpus), Path(args.cache), Path(args.results), Path(args.output)]
    base.mount_drive_if_needed(paths)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required; use --allow-cpu only for a tiny smoke run")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(
        f"[621-DEVICE] {device} AMP={device.type == 'cuda'} dtype={amp_dtype} "
        "arms=A_RWKV/B_TRUE/C_SHUFFLE/D_IDENTITY"
    )

    base.seed_everything(args.seed)
    data = base.load_or_build_data(args)
    raw = build_raw_table(data.chars)
    shuffled, shuffle_audit = build_matched_shuffle(
        raw, data.chars, data.frequencies, args.program_seed
    )
    print(
        f"[621-SHUFFLE] moved={shuffle_audit['moved_rate_excluding_unk']:.2%} "
        f"groups={shuffle_audit['groups']} marginals=PASS"
    )

    def make_program(table: torch.Tensor, mode: str) -> GLIMProgramSimilarityLM:
        return GLIMProgramSimilarityLM(
            raw,
            table,
            args.hidden,
            args.layers,
            args.dropout,
            args.seq_len,
            mode,
            args.max_axis_angle,
        )

    base.seed_everything(args.seed)
    model_a = base.GLIMLanguageModel(
        raw,
        args.hidden,
        args.layers,
        args.dropout,
        args.seq_len,
        args.scan_chunk,
        None,
    )
    base.seed_everything(args.seed + 1)
    model_b = make_program(raw, "program")
    base.seed_everything(args.seed + 2)
    model_c = make_program(shuffled, "program")
    base.seed_everything(args.seed + 3)
    model_d = make_program(raw, "identity")
    copy_trainable_parameters(model_b, (model_c, model_d))
    copy_projection_and_head(model_a, (model_b, model_c, model_d))

    counts = {
        "A": parameter_count(model_a),
        "B": parameter_count(model_b),
        "C": parameter_count(model_c),
        "D": parameter_count(model_d),
    }
    if counts["B"] != counts["C"] or counts["B"] != counts["D"]:
        raise AssertionError("matched program arms have different parameter counts")
    width_ratio = abs(counts["B"] - counts["A"]) / max(1, counts["A"])
    if width_ratio > 0.05:
        raise AssertionError(f"A/B parameter mismatch is too large: {width_ratio:.2%}")

    models: dict[str, nn.Module] = {
        "A": model_a.to(device),
        "B": model_b.to(device),
        "C": model_c.to(device),
        "D": model_d.to(device),
    }
    with torch.inference_mode():
        probe = torch.arange(min(128, raw.shape[0]), device=device).view(1, -1)
        for model in models.values():
            model.eval()
        lb = model_b(probe).float()
        lc = model_c(probe).float()
        ld = model_d(probe).float()
        step0_max_abs = max(
            float((lb - lc).abs().max()), float((lb - ld).abs().max())
        )
        step0_mismatch = max(
            float((lb.argmax(-1) != lc.argmax(-1)).float().mean()),
            float((lb.argmax(-1) != ld.argmax(-1)).float().mean()),
        )
    if step0_max_abs != 0.0 or step0_mismatch != 0.0:
        raise AssertionError("B/C/D step-0 identity failed")

    optimizers = {
        name: torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        for name, model in models.items()
    }
    schedulers = {
        name: base.make_scheduler(
            optimizer, args.steps, args.warmup_steps, args.min_lr_ratio
        )
        for name, optimizer in optimizers.items()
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
    milestone_starts = base.validation_starts(
        len(data.val_ids), args.seq_len, args.milestone_windows
    )

    config = {
        "experiment": EXPERIMENT,
        "corpus": str(args.corpus),
        "corpus_prefix_sha256": data.corpus_prefix_sha256,
        "train_chars": args.train_chars,
        "val_chars": args.val_chars,
        "vocab_size": len(data.chars) + 1,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "hidden": args.hidden,
        "lanes": args.hidden // 3,
        "layers": args.layers,
        "lr": args.lr,
        "parameters": counts,
        "A_B_parameter_difference_ratio": width_ratio,
        "step0_B_C_D_identity": {
            "max_abs": step0_max_abs,
            "argmax_mismatch": step0_mismatch,
        },
        "shuffle_audit": shuffle_audit,
        "binary_contract": (
            "canonical GLIM58 is the only input and program address; no learned "
            "input embedding table; output remains one joint vocabulary softmax"
        ),
        "claim_boundary": (
            "1k-step four-arm invention scout. No 2G, BPC-1.5, transformer, "
            "semantic-understanding, or speed claim unless every jackpot gate passes."
        ),
    }
    print("[621-CONFIG] " + json.dumps(config, ensure_ascii=False))

    curve: list[dict[str, Any]] = []
    milestones: list[dict[str, Any]] = []
    started = time.time()
    last_train: dict[str, dict[str, float]] = {}
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = base.pack_batch(
            data.train_ids, schedule[zero_step], args.seq_len, device
        )
        shared_seed = (args.seed * 1_000_003 + step) % (2**63 - 1)
        for name in ("A", "B", "C", "D"):
            base.set_step_seed(shared_seed)
            last_train[name] = base.train_step(
                models[name],
                optimizers[name],
                scalers[name],
                x,
                y,
                args,
                device,
                amp_dtype,
            )
            schedulers[name].step()
        del x, y

        if step % args.bpc_every == 0 or step == args.steps:
            metrics = evaluate_models(
                models, data, probe_starts, args, device, amp_dtype
            )
            row = score_row(step, metrics)
            row["train_bpc"] = {
                name: last_train[name]["train_bpc"] for name in models
            }
            row["program_strength_B"] = model_b.strength_mean()
            row["program_strength_C"] = model_c.strength_mean()
            row["lr"] = schedulers["A"].get_last_lr()[0]
            curve.append(row)
            print_score(f"BPC {step:4d}", row)
            print(
                f"[PROGRAM {step:4d}] strength B={row['program_strength_B']:.5f} "
                f"C={row['program_strength_C']:.5f}"
            )
        elif step % args.log_every == 0:
            elapsed = time.time() - started
            eta = elapsed / step * (args.steps - step)
            print(f"[RUN] step={step:,}/{args.steps:,} ETA={eta/60:.1f}m", flush=True)

        if step % args.milestone_every == 0 or step == args.steps:
            metrics = evaluate_models(
                models, data, milestone_starts, args, device, amp_dtype
            )
            milestone = score_row(step, metrics)
            milestone["program_strength_B"] = model_b.strength_mean()
            milestone["operator_audit_B"] = model_b.operator_audit(
                torch.tensor([1, min(2, raw.shape[0] - 1)], device=device)
            )
            milestone["generations"] = []
            print_score(f"MILESTONE {step}", milestone)
            if step % args.gen_every == 0 or step == args.steps:
                milestone["generations"] = generate_pair(
                    models, data, args, device, amp_dtype
                )
            milestones.append(milestone)
            atomic_json(
                {
                    "experiment": EXPERIMENT,
                    "completed": False,
                    "step": step,
                    "config": config,
                    "curve": curve,
                    "milestones": milestones,
                    "elapsed_seconds": time.time() - started,
                },
                Path(args.results),
            )
            print(f"[SAVE] {args.results} step={step} (JSON only)")

    final = milestones[-1]
    verdict, gates = decide_verdict(
        final,
        curve,
        len(data.chars) + 1,
        model_b.strength_mean(),
        args,
    )
    result = {
        "experiment": EXPERIMENT,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "saved_model": None,
    }
    if verdict == "GLIM3_621_JACKPOT_GLIM_NATIVE":
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(
            {
                "experiment": EXPERIMENT,
                "config": config,
                "model_B": model_b.state_dict(),
                "vocab_chars": "".join(data.chars),
                "final": final,
                "gates": gates,
            },
            temporary,
        )
        os.replace(temporary, output)
        result["saved_model"] = str(output)
    atomic_json(result, Path(args.results))
    print_score("FINAL-SCORES", final)
    print(f"[FINAL] {verdict}")
    if result["saved_model"]:
        print(f"[JACKPOT-SAVE] {result['saved_model']}")
    else:
        print("[NO MODEL SAVE] non-jackpot result discarded")
    return result


# ---------------------------------------------------------------------------
# Mathematical suicide tests
# ---------------------------------------------------------------------------


def self_test() -> None:
    base.seed_everything(621)

    # 1. Canonical codec must be bijective over all modern Hangul syllables.
    codes = []
    for offset in range(11_172):
        char = chr(0xAC00 + offset)
        code = encode_syllable(char)
        if code is None or len(code) != STRUCT_DIM or decode_syllable(code) != char:
            raise AssertionError(f"codec round trip failed at {char}")
        codes.append(code)
    if len(set(codes)) != 11_172:
        raise AssertionError("canonical GLIM58 is not injective")

    # 2. The non-abelian path must not collapse to a shared linear map.
    angle_x = torch.tensor(math.pi / 3.0)
    angle_y = torch.tensor(math.pi / 4.0)
    qx = axis_quaternion(angle_x, 0)
    qy = axis_quaternion(angle_y, 1)
    commutator = float((quat_mul(qx, qy) - quat_mul(qy, qx)).norm())
    if commutator <= 0.05:
        raise AssertionError("rotation program accidentally commutes")
    qz1 = axis_quaternion(torch.tensor(0.31), 2)
    qz2 = axis_quaternion(torch.tensor(-0.47), 2)
    abelian_error = float((quat_mul(qz1, qz2) - quat_mul(qz2, qz1)).abs().max())
    if abelian_error > 1e-6:
        raise AssertionError("commuting control is broken")

    contexts = torch.eye(3)
    effect = (
        quat_rotate(qx.expand(3, -1), contexts)
        - quat_rotate(qy.expand(3, -1), contexts)
    ).norm(dim=-1)
    if float(effect.std(unbiased=False)) <= 0.01:
        raise AssertionError("token effect distance is context independent")

    # 3. O(log T) scan must agree with the literal recurrence.
    batch, length, lanes = 2, 19, 4
    angles = torch.randn(batch, length, lanes) * 0.3
    rotations = axis_quaternion(angles, 0)
    rotations = quat_mul(
        axis_quaternion(torch.randn(batch, length, lanes) * 0.3, 2), rotations
    )
    writes = torch.randn(batch, length, lanes, 3) * 0.2
    decay = torch.linspace(0.7, 0.995, lanes)
    parallel = similarity_scan(decay, rotations, writes)
    sequential = similarity_scan_sequential(decay, rotations, writes)
    scan_error = float((parallel - sequential).abs().max())
    if scan_error > 2e-5:
        raise AssertionError(f"parallel scan mismatch: {scan_error}")

    # 4. Matched arms must have exact step-0 identity and a live gradient.
    chars = ["가", "각", "나", "다", "한", "글", " ", ".", "A", "1"]
    raw = build_raw_table(chars)
    # Small synthetic vocab cannot guarantee a 50% move under narrow bands;
    # use a direct row reversal only for this algebraic unit test.
    shuffled = raw.clone()
    shuffled[1:] = raw[torch.arange(raw.shape[0] - 1, 0, -1)]
    hidden = 12
    b = GLIMProgramSimilarityLM(raw, raw, hidden, 1, 0.0, 32, "program", 1.0)
    c = GLIMProgramSimilarityLM(raw, shuffled, hidden, 1, 0.0, 32, "program", 1.0)
    d = GLIMProgramSimilarityLM(raw, raw, hidden, 1, 0.0, 32, "identity", 1.0)
    copy_trainable_parameters(b, (c, d))
    tokens = torch.randint(0, raw.shape[0], (2, 13))
    b.eval()
    c.eval()
    d.eval()
    lb, lc, ld = b(tokens), c(tokens), d(tokens)
    if not torch.equal(lb, lc) or not torch.equal(lb, ld):
        raise AssertionError("step-0 B/C/D identity failed")
    targets = torch.randint(0, raw.shape[0], tokens.shape)
    F.cross_entropy(lb.transpose(1, 2), targets).backward()
    gradient = b.blocks[0].raw_program_strength.grad
    if gradient is None or not torch.isfinite(gradient).all() or float(gradient.abs().max()) == 0.0:
        raise AssertionError("program-strength gradient is dead")

    # 5. No learned input lookup table is allowed.  The joint output head is.
    for name, parameter in b.named_parameters():
        if parameter.ndim and parameter.shape[0] == raw.shape[0] and not name.startswith("head"):
            raise AssertionError(f"learned vocabulary input table found: {name}")

    print(
        "[621-SELF-TEST] PASS | "
        f"codec=11172 commutator={commutator:.4f} "
        f"context_std={float(effect.std(unbiased=False)):.4f} "
        f"scan_error={scan_error:.3e} gradient={float(gradient.abs().max()):.3e}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = base.build_parser()
    parser.description = __doc__
    parser.set_defaults(
        corpus=str(DEFAULT_CORPUS),
        cache=str(DEFAULT_ROOT / "glim3_621_cache_50m.npz"),
        results=str(DEFAULT_ROOT / "glim3_621_results.json"),
        output=str(DEFAULT_ROOT / "glim3_621_JACKPOT.pt"),
        batch_size=DEFAULT_BATCH,
        steps=DEFAULT_STEPS,
        hidden=DEFAULT_HIDDEN,
        layers=DEFAULT_LAYERS,
        gen_new_chars=64,
    )
    parser.add_argument("--program-seed", type=int, default=DEFAULT_PROGRAM_SEED)
    parser.add_argument("--max-axis-angle", type=float, default=DEFAULT_MAX_AXIS_ANGLE)
    parser.add_argument("--min-program-use", type=float, default=MIN_PROGRAM_USE)
    parser.add_argument("--jackpot-final-a", type=float, default=JACKPOT_FINAL_A)
    parser.add_argument("--jackpot-final-c", type=float, default=JACKPOT_FINAL_C)
    parser.add_argument("--jackpot-final-d", type=float, default=JACKPOT_FINAL_D)
    parser.add_argument("--jackpot-tail-a", type=float, default=JACKPOT_TAIL_A)
    parser.add_argument("--jackpot-tail-c", type=float, default=JACKPOT_TAIL_C)
    parser.add_argument("--jackpot-tail-d", type=float, default=JACKPOT_TAIL_D)
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[621-ARGS] ignoring notebook arguments: {unknown}")
    if args.hidden % 3:
        parser.error("--hidden must be divisible by 3")
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
