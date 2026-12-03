#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-683 GTQIM local implementation and matched causal LM test.

The interdomain recurrence is evaluated as its exact zero-state causal
convolution.  No external model, weight, embedding, teacher, or code is used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as glim
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as common


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM3_683_GTQIM_SCREEN_SEED683101.json"
EXPERIMENT = "GLIM3_683_GTQIM_LOCAL_V1"
ROLE_ARMS = ("GI", "TRUE", "TOKEN", "SHUFFLE")
ALL_ARMS = ("TF",) + ROLE_ARMS
SEED = 683_101
MAP_SEED = 683_701


def rms_norm(value: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    value = value * torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(value.dtype)
    return value * scale + bias


def fixed_role_vectors(role_sizes: tuple[int, int, int], width: int) -> torch.Tensor:
    """Fixed balanced projections; the final row of every role is the sentinel."""
    output = torch.zeros(3, max(role_sizes) + 1, width, dtype=torch.float32)
    for role, size in enumerate(role_sizes):
        rng = np.random.default_rng(MAP_SEED + 100 + role)
        value = rng.integers(0, 2, size=(size, width), dtype=np.int8)
        value = value.astype(np.float32) * 2.0 - 1.0
        value -= value.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(value, axis=1, keepdims=True)
        value /= np.maximum(norm, 1e-6)
        output[role, :size] = torch.from_numpy(value)
    return output


def build_role_maps(
    chars: list[str], frequency: np.ndarray,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    role_sizes = (19, 21, 28)
    sentinel = np.asarray(role_sizes, dtype=np.int16)
    true = np.empty((len(chars), 3), dtype=np.int16)
    true[:] = sentinel
    hangul: list[int] = []
    for token, character in enumerate(chars):
        split = glim.split_hangul(character)
        if split is not None:
            true[token] = split
            hangul.append(token)
    active = np.asarray(hangul, dtype=np.int64)
    if len(np.unique(true[active], axis=0)) != len(active):
        raise RuntimeError("active Hangul role triples are not unique")

    gi = np.empty_like(true)
    gi[:] = sentinel
    token = true.copy()
    shuffled = true.copy()
    rng = np.random.default_rng(MAP_SEED)

    global_order = active.copy()
    rng.shuffle(global_order)
    token[global_order] = true[np.roll(global_order, 1)]

    frequency_order = np.asarray(
        sorted(hangul, key=lambda index: (int(frequency[index]), index)), dtype=np.int64
    )
    bins = np.array_split(frequency_order, 8)
    for ids in bins:
        ids = ids.copy()
        rng.shuffle(ids)
        shuffled[ids] = true[np.roll(ids, 1)]

    maps = {"GI": gi, "TRUE": true, "TOKEN": token, "SHUFFLE": shuffled}
    difference = {
        name: float(np.mean(np.any(value[active] != true[active], axis=1)))
        for name, value in maps.items()
    }
    if difference["TOKEN"] != 1.0 or difference["SHUFFLE"] != 1.0:
        raise RuntimeError(f"role-map derangement failed: {difference}")
    for name in ("TOKEN", "SHUFFLE"):
        if sorted(map(tuple, maps[name][active])) != sorted(map(tuple, true[active])):
            raise RuntimeError(f"{name} did not preserve the role-triple multiset")
    audit = {
        "vocab": len(chars),
        "hangul_rows": len(active),
        "role_sizes": role_sizes,
        "difference_from_true": difference,
        "frequency_bin_sizes": [int(len(value)) for value in bins],
        "triple_multiset_preserved": {name: True for name in ("TOKEN", "SHUFFLE")},
        "target_or_future_used": False,
        "sha256": {name: common.sha256_array(value) for name, value in maps.items()},
    }
    return {name: torch.from_numpy(value.astype(np.int64)) for name, value in maps.items()}, audit


class RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(value.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, width: int, expansion: int) -> None:
        super().__init__()
        self.up = nn.Linear(width, 2 * expansion, bias=False)
        self.down = nn.Linear(expansion, width, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        gate, content = self.up(value).chunk(2, dim=-1)
        return self.down(F.silu(gate) * content)


class GTQIMMixer(nn.Module):
    def __init__(
        self, width: int, heads: int, basis: int, role_map: torch.Tensor,
    ) -> None:
        super().__init__()
        if width % heads or heads % 4:
            raise ValueError("width must divide by heads and heads must divide into G/C/J/T")
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.basis = basis
        self.register_buffer("role_map", role_map.detach().clone(), persistent=True)
        self.register_buffer(
            "role_vectors", fixed_role_vectors((19, 21, 28), self.head_width), persistent=True
        )

        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_conv = nn.Conv1d(width, width, 4, groups=width, bias=False)
        self.k_conv = nn.Conv1d(width, width, 4, groups=width, bias=False)
        self.role_gate = nn.Parameter(torch.zeros(3))
        self.key_scale = nn.Parameter(torch.ones(heads, self.head_width))
        self.key_bias = nn.Parameter(torch.zeros(heads, self.head_width))
        self.value_scale = nn.Parameter(torch.ones(heads, self.head_width))
        self.value_bias = nn.Parameter(torch.zeros(heads, self.head_width))

        half_life = torch.logspace(math.log10(2.0), math.log10(256.0), basis)
        self.log_half_life = nn.Parameter(half_life.log().repeat(heads, 1))
        angle = torch.linspace(0.0, math.pi * 0.875, basis).repeat(heads, 1)
        self.angle = nn.Parameter(angle)
        self.b_re = nn.Parameter(torch.ones(heads, basis) / math.sqrt(basis))
        self.b_im = nn.Parameter(torch.zeros(heads, basis))
        identity = torch.eye(basis).repeat(heads, 1, 1)
        self.c_re = nn.Parameter(identity)
        self.c_im = nn.Parameter(torch.zeros(heads, basis, basis))
        self.binder = nn.Linear(7 * width // 4, width, bias=False)

    @staticmethod
    def causal_conv(module: nn.Conv1d, value: torch.Tensor) -> torch.Tensor:
        return module(F.pad(value.transpose(1, 2), (3, 0))).transpose(1, 2)

    def role_condition(self, token_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        batch, length = token_ids.shape
        per_domain = self.heads // 4
        result = torch.zeros(
            batch, length, self.heads, self.head_width,
            device=token_ids.device, dtype=dtype,
        )
        route = self.role_map[token_ids]
        vectors = self.role_vectors.to(dtype=dtype)
        for role in range(3):
            left = (role + 1) * per_domain
            right = left + per_domain
            selected = vectors[role, route[..., role]]
            result[:, :, left:right] = selected.unsqueeze(2) * torch.tanh(self.role_gate[role])
        return result

    def impulse_kernel(self, length: int, device: torch.device) -> torch.Tensor:
        """Return real K[h, m_out, lag] for the exact complex diagonal scan."""
        with torch.autocast(device_type=device.type, enabled=False):
            half_life = self.log_half_life.float().exp().clamp(1.0, 16384.0)
            decay = torch.exp(-math.log(2.0) / half_life)
            lag = torch.arange(length, device=device, dtype=torch.float32)
            modulus = decay.unsqueeze(-1).pow(lag)
            phase = self.angle.float().unsqueeze(-1) * lag
            lam = torch.complex(modulus * torch.cos(phase), modulus * torch.sin(phase))
            b = torch.complex(self.b_re.float(), self.b_im.float()).unsqueeze(-1)
            c = torch.complex(self.c_re.float(), self.c_im.float())
            return torch.einsum("hmn,hnl->hml", c, lam * b).real

    def ssm(self, source: torch.Tensor) -> torch.Tensor:
        """Exact causal convolution, independently for every input channel."""
        batch, length, heads, channels = source.shape
        fft_length = 2 * length - 1
        with torch.autocast(device_type=source.device.type, enabled=False):
            source_fft = torch.fft.rfft(
                source.float().permute(0, 2, 3, 1), n=fft_length, dim=-1
            )
            kernel_fft = torch.fft.rfft(
                self.impulse_kernel(length, source.device), n=fft_length, dim=-1
            )
            mixed = torch.fft.irfft(
                source_fft.unsqueeze(2) * kernel_fft.unsqueeze(0).unsqueeze(3),
                n=fft_length, dim=-1,
            )[..., :length]
            return mixed.permute(0, 4, 1, 2, 3).to(source.dtype)

    def forward(self, value: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = value.shape
        query, key, content = self.qkv(value).chunk(3, dim=-1)
        query = self.causal_conv(self.q_conv, query).view(batch, length, self.heads, self.head_width)
        key = self.causal_conv(self.k_conv, key).view(batch, length, self.heads, self.head_width)
        key = key + self.role_condition(token_ids, key.dtype)
        query = F.normalize(F.silu(query), dim=-1, eps=1e-6)
        key = F.normalize(F.silu(key), dim=-1, eps=1e-6)
        content = content.view(batch, length, self.heads, self.head_width)
        key = rms_norm(key, self.key_scale, self.key_bias)
        content = rms_norm(content, self.value_scale, self.value_bias)
        coefficients = self.ssm(torch.cat((key, content), dim=-1))
        u, gamma = coefficients.split(self.head_width, dim=-1)
        score = torch.einsum("bthr,bthmr->bthm", query, u) / math.sqrt(self.head_width)
        head_output = torch.einsum("bthm,bthmd->bthd", score, gamma) / math.sqrt(self.basis)
        domains = head_output.reshape(batch, length, 4, self.width // 4)
        generic, cho, jung, jong = domains.unbind(dim=2)
        bound = torch.cat(
            (generic, cho, jung, jong, cho * jung, jung * jong, jong * cho), dim=-1
        )
        return self.binder(bound)


class GTQIMBlock(nn.Module):
    def __init__(self, width: int, heads: int, basis: int, expansion: int, role_map: torch.Tensor) -> None:
        super().__init__()
        self.norm1 = RMSNorm(width)
        self.norm2 = RMSNorm(width)
        self.mixer = GTQIMMixer(width, heads, basis, role_map)
        self.ffn = SwiGLU(width, expansion)

    def forward(self, value: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        value = value + self.mixer(self.norm1(value), token_ids)
        return value + self.ffn(self.norm2(value))


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, expansion: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(width)
        self.norm2 = RMSNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, bias=False, batch_first=True)
        self.ffn = SwiGLU(width, expansion)

    def forward(self, value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(value)
        mixed = self.attention(normed, normed, normed, attn_mask=mask, need_weights=False)[0]
        value = value + mixed
        return value + self.ffn(self.norm2(value))


class LanguageModel(nn.Module):
    def __init__(
        self, vocab: int, seq_len: int, width: int, layers: int, heads: int,
        expansion: int, arm: str, role_map: torch.Tensor | None, basis: int,
        checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.checkpoint_blocks = checkpoint_blocks
        self.embedding = nn.Embedding(vocab, width)
        self.position = nn.Embedding(seq_len, width)
        if arm == "TF":
            self.blocks = nn.ModuleList(
                [TransformerBlock(width, heads, expansion) for _ in range(layers)]
            )
        else:
            if role_map is None:
                raise ValueError("GTQIM arm needs a role map")
            self.blocks = nn.ModuleList(
                [GTQIMBlock(width, heads, basis, expansion, role_map) for _ in range(layers)]
            )
        self.norm = RMSNorm(width)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device)
        value = self.embedding(token_ids) + self.position(positions).unsqueeze(0)
        if self.arm == "TF":
            mask = torch.ones(length, length, device=token_ids.device, dtype=torch.bool).triu(1)
            for block in self.blocks:
                value = checkpoint(block, value, mask, use_reentrant=False) if self.training and self.checkpoint_blocks else block(value, mask)
        else:
            for block in self.blocks:
                value = checkpoint(block, value, token_ids, use_reentrant=False) if self.training and self.checkpoint_blocks else block(value, token_ids)
        return F.linear(self.norm(value), self.embedding.weight)


def build_model(
    arm: str, vocab: int, role_maps: dict[str, torch.Tensor], args: argparse.Namespace,
) -> LanguageModel:
    expansion = args.tf_ff if arm == "TF" else args.gtqim_ff
    role_map = None if arm == "TF" else role_maps[arm]
    return LanguageModel(
        vocab, args.seq_len, args.hidden, args.layers, args.heads, expansion,
        arm, role_map, args.basis, args.checkpoint_blocks,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module, val: np.ndarray, starts: np.ndarray, args: argparse.Namespace,
    device: torch.device, amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.eval()
    losses: list[np.ndarray] = []
    for left in range(0, len(starts), args.eval_batch):
        x, y = common.pack(val, starts[left : left + args.eval_batch], args.seq_len, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(x)
        token_loss = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none") / math.log(2.0)
        losses.append(token_loss.mean(dim=1).cpu().numpy())
    windows = np.concatenate(losses)
    return {"bpc": float(windows.mean()), "window_bpc": windows.tolist(), "finite": bool(np.isfinite(windows).all())}


def train_arm(
    arm: str, model: LanguageModel, initial: dict[str, torch.Tensor], train: np.ndarray,
    val: np.ndarray, schedule: np.ndarray, eval_starts: np.ndarray,
    args: argparse.Namespace, device: torch.device, amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.load_state_dict(initial, strict=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    milestones = [{"step": 0, **evaluate(model, val, eval_starts, args, device, amp_dtype)}]
    started = time.perf_counter()
    for step, starts in enumerate(schedule, start=1):
        x, y = common.pack(train, starts, args.seq_len, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(x).transpose(1, 2), y)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{arm}: non-finite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad)):
            raise RuntimeError(f"{arm}: non-finite gradient")
        scaler.step(optimizer)
        scaler.update()
        if step % args.eval_every == 0 or step == len(schedule):
            score = evaluate(model, val, eval_starts, args, device, amp_dtype)
            milestones.append({"step": step, **score})
            print(
                f"[683-{arm}] step={step}/{len(schedule)} train={float(loss) / math.log(2.0):.5f} "
                f"val={score['bpc']:.5f}", flush=True,
            )
    gates = []
    if arm != "TF":
        gates = [float(block.mixer.role_gate.detach().float().abs().max().cpu()) for block in model.blocks]
    result = {
        "milestones": milestones,
        "final_bpc": milestones[-1]["bpc"],
        "role_gate_max_abs_by_layer": gates,
        "role_path_used": arm == "TF" or max(gates, default=0.0) > 0.0,
        "finite": all(row["finite"] for row in milestones),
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
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    train, val, chars, frequency = common.load_data(args.train_chars)
    role_maps, map_audit = build_role_maps(chars, frequency)
    schedule = common.schedule(len(train), args.seq_len, args.batch_size, args.steps, args.seed)
    eval_starts = np.linspace(0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64)

    parameter_counts: dict[str, int] = {}
    initial_states: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), role_maps, args)
        parameter_counts[arm] = common.trainable_count(model)
        initial_states[arm] = {name: value.detach().clone() for name, value in model.state_dict().items()}
    role_counts = {parameter_counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"GTQIM parameter mismatch: {parameter_counts}")

    # Role arms must have identical trainable initialization and exact step-0 logits.
    role_arms = [arm for arm in arms if arm != "TF"]
    step0_error = 0.0
    future_error = 0.0
    if role_arms:
        models = {}
        for arm in role_arms:
            common.seed_all(args.seed)
            models[arm] = build_model(arm, len(chars), role_maps, args).eval()
        probe = torch.arange(2 * args.seq_len, dtype=torch.long).reshape(2, args.seq_len) % len(chars)
        with torch.no_grad():
            outputs = {arm: model(probe) for arm, model in models.items()}
        anchor = outputs[role_arms[0]]
        step0_error = max(float((anchor - outputs[arm]).abs().max()) for arm in role_arms)
        changed = probe.clone()
        changed[:, args.seq_len // 2 :] = torch.flip(changed[:, args.seq_len // 2 :], dims=(1,))
        with torch.no_grad():
            original = models[role_arms[0]](probe)
            perturbed = models[role_arms[0]](changed)
        future_error = float((original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2]).abs().max())
        if step0_error != 0.0 or future_error > 2e-5:
            raise RuntimeError(f"causal/identity audit failed: {step0_error=} {future_error=}")

    results: dict[str, Any] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), role_maps, args)
        results[arm] = train_arm(
            arm, model, initial_states[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )
    bpc = {arm: float(results[arm]["final_bpc"]) for arm in arms}
    gains: dict[str, float] = {}
    if "TRUE" in bpc:
        gains = {f"{arm}_minus_TRUE": score - bpc["TRUE"] for arm, score in bpc.items() if arm != "TRUE"}
    gates = {
        "finite": all(results[arm]["finite"] for arm in arms),
        "role_step0_exact": step0_error == 0.0,
        "future_perturbation_causal": future_error <= 2e-5,
        "role_parameters_equal": len(role_counts) <= 1,
        "true_role_path_used": "TRUE" not in results or results["TRUE"]["role_path_used"],
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "shuffle_ownership_ge_0_03": gains.get("SHUFFLE_minus_TRUE", -math.inf) >= 0.03,
    }
    technical = all(gates[name] for name in (
        "finite", "role_step0_exact", "future_perturbation_causal",
        "role_parameters_equal", "true_role_path_used",
    ))
    if args.smoke:
        verdict = "GTQIM_SMOKE_PASS" if technical else "GTQIM_SMOKE_FAIL"
    elif "TF" in arms and "TRUE" in arms and "SHUFFLE" in arms:
        verdict = "GTQIM_SCREEN_PASS" if technical and gates["tf_gap_ge_0_15"] and gates["shuffle_ownership_ge_0_03"] else "KILL_GTQIM_SCREEN_GATE_FAIL"
    else:
        verdict = "GTQIM_PARTIAL_MEASUREMENT"
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": {
            "code_sha256": common.sha256_file(Path(__file__).resolve()),
            "cache_sha256": common.sha256_file(common.CACHE),
            "train_sha256": common.sha256_array(train),
            "val_sha256": common.sha256_array(val),
            "schedule_sha256": common.sha256_array(schedule),
            "eval_starts_sha256": common.sha256_array(eval_starts),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "role_map_audit": map_audit,
        "audits": {
            "parameter_counts": parameter_counts,
            "role_step0_max_abs_error": step0_error,
            "future_perturbation_prefix_max_abs_error": future_error,
        },
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "Scratch local GTQIM mechanism test; only registered gates permit scale promotion.",
    }
    common.atomic_json(Path(args.output), report)
    print(json.dumps({"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates}, ensure_ascii=False, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(DEFAULT_OUTPUT))
    value.add_argument("--arms", default="TF,TRUE,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=480)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=12)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--tf-ff", type=int, default=1280)
    value.add_argument("--gtqim-ff", type=int, default=1152)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_683_GTQIM_SMOKE_V2.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 16
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.basis = 4
        args.tf_ff = 176
        args.gtqim_ff = 152
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
