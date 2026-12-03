#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-696 GLIM Bit-addressed Successor Recurrence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as glim
import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as common


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_696_GBSR_SCREEN_SEED696101.json"
EXPERIMENT = "GLIM3_696_GLIM_BIT_ADDRESSED_SUCCESSOR_RECURRENCE_V1"
ALL_ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")
SEED = 696_101
CODE_SEED = 696_701


def unique_codes(code_width: int) -> torch.Tensor:
    """Fixed unit-norm bipolar component codes; the last row is a sentinel."""
    sizes = (19, 21, 28)
    result = torch.zeros(3, max(sizes) + 1, code_width, dtype=torch.float32)
    for role, size in enumerate(sizes):
        rng = np.random.default_rng(CODE_SEED + role)
        rows: list[np.ndarray] = []
        seen: set[bytes] = set()
        while len(rows) < size:
            row = rng.integers(0, 2, size=code_width, dtype=np.int8)
            key = row.tobytes()
            inverse = (1 - row).tobytes()
            if key in seen or inverse in seen:
                continue
            seen.add(key)
            rows.append(row.astype(np.float32) * 2.0 - 1.0)
        value = np.stack(rows) / math.sqrt(code_width)
        result[role, :size] = torch.from_numpy(value)
    return result


def canonical_frames(chars: list[str]) -> torch.Tensor:
    value = np.asarray([glim.bits58(character) for character in chars], dtype=np.float32)
    if value.shape != (len(chars), 58):
        raise RuntimeError(f"canonical GLIM58 table shape failure: {value.shape}")
    if not np.isin(value, (0.0, 1.0)).all():
        raise RuntimeError("canonical GLIM58 table is not binary")
    if len(np.unique(value, axis=0)) != len(chars):
        raise RuntimeError("canonical GLIM58 table is not injective on the vocabulary")
    return torch.from_numpy(value)


class SuccessorMixer(nn.Module):
    def __init__(
        self,
        width: int,
        bank_width: int,
        code_width: int,
        basis: int,
        role_map: torch.Tensor,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.width = width
        self.bank_width = bank_width
        self.code_width = code_width
        self.basis = basis
        self.scan_chunk = scan_chunk
        self.register_buffer("role_map", role_map.detach().clone(), persistent=True)
        self.register_buffer("codes", unique_codes(code_width), persistent=True)
        self.register_buffer(
            "generic_code",
            torch.ones(code_width, dtype=torch.float32) / math.sqrt(code_width),
            persistent=True,
        )
        self.value = nn.Linear(width, 4 * bank_width, bias=False)
        self.basis_query = nn.Linear(width, 4 * basis, bias=False)
        half_life = torch.logspace(math.log10(2.0), math.log10(256.0), basis)
        self.log_half_life = nn.Parameter(half_life.log().repeat(4, 1))
        self.role_gate = nn.Parameter(torch.zeros(3))
        self.binder = nn.Linear(7 * bank_width, width, bias=False)

    def decays(self) -> torch.Tensor:
        half_life = self.log_half_life.float().exp().clamp(1.0, 16384.0)
        return torch.exp(-math.log(2.0) / half_life)

    def causal_scan(self, source: torch.Tensor) -> torch.Tensor:
        """Exact chunked parallel scan for s[t]=d*s[t-1]+(1-d)*source[t]."""
        batch, length, roles, code, width = source.shape
        decay = self.decays()
        carry = source.new_zeros(batch, roles, self.basis, code, width).float()
        chunks: list[torch.Tensor] = []
        source32 = source.float()
        for left in range(0, length, self.scan_chunk):
            right = min(length, left + self.scan_chunk)
            size = right - left
            index = torch.arange(size, device=source.device, dtype=torch.float32)
            power = decay.unsqueeze(0).pow(index[:, None, None])
            inverse = power.reciprocal()
            segment = source32[:, left:right].unsqueeze(3)
            local = (segment * inverse[None, :, :, :, None, None]).cumsum(dim=1)
            local = local * power[None, :, :, :, None, None]
            local = local * (1.0 - decay)[None, None, :, :, None, None]
            carry_power = decay.unsqueeze(0).pow((index + 1.0)[:, None, None])
            output = local + carry.unsqueeze(1) * carry_power[None, :, :, :, None, None]
            carry = output[:, -1]
            chunks.append(output)
        return torch.cat(chunks, dim=1)

    def address_codes(self, token_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        route = self.role_map[token_ids]
        codes = self.codes.to(dtype=dtype)
        batch, length = token_ids.shape
        output = torch.zeros(
            batch, length, 4, self.code_width,
            device=token_ids.device, dtype=dtype,
        )
        output[:, :, 0] = self.generic_code.to(dtype=dtype)
        for role in range(3):
            output[:, :, role + 1] = codes[role, route[..., role]]
        return output

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        values = self.value(hidden).reshape(batch, length, 4, self.bank_width)

        # At t, store the already observed relation x[t-1] -> h[t].
        write_codes = self.address_codes(token_ids, hidden.dtype)
        write_codes = torch.roll(write_codes, shifts=1, dims=1)
        write_codes[:, 0] = 0.0
        source = write_codes.unsqueeze(-1) * values.unsqueeze(-2)

        with torch.autocast(device_type=hidden.device.type, enabled=False):
            states = self.causal_scan(source)
            query_codes = self.address_codes(token_ids, torch.float32)
            per_basis = torch.einsum(
                "btrc,btrmcd->btrmd", query_codes, states
            )
            basis_weight = F.softmax(
                self.basis_query(hidden).float().reshape(
                    batch, length, 4, self.basis
                ),
                dim=-1,
            )
            reads = (per_basis * basis_weight.unsqueeze(-1)).sum(dim=3)

        generic, cho, jung, jong = reads.to(hidden.dtype).unbind(dim=2)
        gates = torch.tanh(self.role_gate).to(hidden.dtype)
        cho, jung, jong = cho * gates[0], jung * gates[1], jong * gates[2]
        joined = torch.cat(
            (generic, cho, jung, jong, cho * jung, jung * jong, jong * cho),
            dim=-1,
        )
        return self.binder(joined)


class SuccessorBlock(nn.Module):
    def __init__(
        self,
        width: int,
        bank_width: int,
        code_width: int,
        basis: int,
        expansion: int,
        role_map: torch.Tensor,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.norm1 = g683.RMSNorm(width)
        self.norm2 = g683.RMSNorm(width)
        self.mixer = SuccessorMixer(
            width, bank_width, code_width, basis, role_map, scan_chunk
        )
        self.ffn = g683.SwiGLU(width, expansion)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.mixer(self.norm1(hidden), token_ids)
        return hidden + self.ffn(self.norm2(hidden))


class GBSRLanguageModel(nn.Module):
    def __init__(
        self,
        frame_table: torch.Tensor,
        width: int,
        layers: int,
        basis: int,
        bank_width: int,
        code_width: int,
        expansion: int,
        role_map: torch.Tensor,
        scan_chunk: int,
        checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = "GBSR"
        self.checkpoint_blocks = checkpoint_blocks
        self.register_buffer(
            "frame_table", frame_table.detach().clone(), persistent=True
        )
        self.input_projection = nn.Linear(58, width, bias=False)
        self.blocks = nn.ModuleList([
            SuccessorBlock(
                width, bank_width, code_width, basis, expansion,
                role_map, scan_chunk,
            )
            for _ in range(layers)
        ])
        self.norm = g683.RMSNorm(width)
        self.output = nn.Linear(width, frame_table.shape[0], bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        frames = self.frame_table[token_ids].to(self.input_projection.weight.dtype)
        hidden = self.input_projection(frames)
        for block in self.blocks:
            if self.training and self.checkpoint_blocks:
                hidden = checkpoint(block, hidden, token_ids, use_reentrant=False)
            else:
                hidden = block(hidden, token_ids)
        return self.output(self.norm(hidden))


def build_model(
    arm: str,
    vocab: int,
    frames: torch.Tensor,
    maps: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads,
            args.tf_ff, "TF", None, args.basis, args.checkpoint_blocks,
        )
    return GBSRLanguageModel(
        frames, args.hidden, args.layers, args.basis, args.bank_width,
        args.code_width, args.gbsr_ff, maps[arm], args.scan_chunk,
        args.checkpoint_blocks,
    )


def role_audits(
    arms: tuple[str, ...],
    vocab: int,
    frames: torch.Tensor,
    maps: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    role_arms = [arm for arm in arms if arm != "TF"]
    if not role_arms:
        return 0.0, 0.0
    probe = (
        torch.arange(2 * args.seq_len, dtype=torch.long)
        .reshape(2, args.seq_len)
        .remainder(vocab)
        .to(device)
    )
    outputs: dict[str, torch.Tensor] = {}
    true_model: nn.Module | None = None
    for arm in role_arms:
        common.seed_all(args.seed)
        model = build_model(arm, vocab, frames, maps, args).to(device).eval()
        with torch.no_grad():
            outputs[arm] = model(probe).float().cpu()
        if arm == "TRUE":
            true_model = model
        else:
            model.to("cpu")
    anchor = outputs[role_arms[0]]
    step0 = max(float((anchor - outputs[arm]).abs().max()) for arm in role_arms)
    causal_model = true_model
    if causal_model is None:
        common.seed_all(args.seed)
        causal_model = build_model(role_arms[0], vocab, frames, maps, args).to(device).eval()
    changed = probe.clone()
    changed[:, args.seq_len // 2 :] = torch.flip(
        changed[:, args.seq_len // 2 :], dims=(1,)
    )
    with torch.no_grad():
        original = causal_model(probe)
        perturbed = causal_model(changed)
    future = float(
        (original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2])
        .abs().max().float().cpu()
    )
    causal_model.to("cpu")
    del outputs
    torch.cuda.empty_cache()
    return step0, future


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")

    train, val, chars, frequency = common.load_data(args.train_chars)
    frames = canonical_frames(chars)
    maps, map_audit = g683.build_role_maps(chars, frequency)
    schedule = common.schedule(
        len(train), args.seq_len, args.batch_size, args.steps, args.seed
    )
    eval_starts = np.linspace(
        0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64
    )

    counts: dict[str, int] = {}
    initial: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        counts[arm] = common.trainable_count(model)
        initial[arm] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"GBSR role parameter mismatch: {counts}")

    step0, future = role_audits(
        arms, len(chars), frames, maps, args, device
    )
    if step0 != 0.0 or future > 2e-5:
        raise RuntimeError(f"GBSR identity/causal audit failed: {step0=} {future=}")

    parameter_delta = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]

    provenance = {
        "code_sha256": common.sha256_file(Path(__file__).resolve()),
        "dependency_683_sha256": common.sha256_file(Path(g683.__file__).resolve()),
        "cache_sha256": common.sha256_file(common.CACHE),
        "train_sha256": common.sha256_array(train),
        "val_sha256": common.sha256_array(val),
        "frame_table_sha256": common.sha256_array(frames.numpy()),
        "schedule_sha256": common.sha256_array(schedule),
        "eval_starts_sha256": common.sha256_array(eval_starts),
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    audits = {
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "role_step0_max_abs_error": step0,
        "future_prefix_max_abs_error": future,
        "learned_token_embedding_in_gbsr": False,
        "learned_position_embedding_in_gbsr": False,
        "canonical_glim58_input": True,
        "observed_successor_shift": 1,
    }

    if args.probe_only:
        result = {
            "experiment": EXPERIMENT,
            "verdict": "GBSR_PROBE_PASS",
            "configuration": vars(args) | {"arms_parsed": arms},
            "device": {"name": torch.cuda.get_device_name(0)},
            "provenance": provenance,
            "role_map_audit": map_audit,
            "audits": audits,
            "claim_boundary": "Architecture, parameter, step0, and causal probe only.",
        }
        common.atomic_json(Path(args.output), result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    results: dict[str, Any] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        results[arm] = g683.train_arm(
            arm, model, initial[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )

    bpc = {arm: float(row["final_bpc"]) for arm, row in results.items()}
    gains = {}
    if "TRUE" in bpc:
        gains = {
            f"{arm}_minus_TRUE": score - bpc["TRUE"]
            for arm, score in bpc.items() if arm != "TRUE"
        }
    wall_ratio = None
    if "TF" in results and "TRUE" in results:
        wall_ratio = (
            results["TRUE"]["elapsed_seconds"] / results["TF"]["elapsed_seconds"]
        )
    ownership = min(
        gains.get("TOKEN_minus_TRUE", -math.inf),
        gains.get("SHUFFLE_minus_TRUE", -math.inf),
    )
    gates = {
        "finite": all(row["finite"] for row in results.values()),
        "step0_exact": step0 == 0.0,
        "causal": future <= 2e-5,
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": (
            parameter_delta is None or abs(parameter_delta) <= 0.005
        ),
        "true_role_path_used": (
            "TRUE" not in results or results["TRUE"]["role_path_used"]
        ),
        "wall_time_ratio_le_1_25": wall_ratio is None or wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "gi_successor_gain_ge_0_15": gains.get("GI_minus_TRUE", -math.inf) >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    technical_names = (
        "finite", "step0_exact", "causal", "role_parameters_equal",
        "parameter_delta_abs_le_0_5pct", "true_role_path_used",
    )
    if args.smoke:
        verdict = (
            "GBSR_SMOKE_PASS"
            if all(gates[name] for name in technical_names)
            else "GBSR_SMOKE_FAIL"
        )
    elif all(arm in arms for arm in ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")):
        verdict = (
            "PROMOTE_GBSR_TO_3SEED_4X"
            if all(gates.values())
            else "KILL_GBSR_SCREEN_GATE_FAIL"
        )
    else:
        verdict = "GBSR_PARTIAL_MEASUREMENT"

    audits["wall_time_ratio_true_vs_tf"] = wall_ratio
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": (
                torch.cuda.get_device_properties(0).total_memory
                if device.type == "cuda" else 0
            ),
            "amp_dtype": str(amp_dtype),
        },
        "provenance": provenance,
        "role_map_audit": map_audit,
        "audits": audits,
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": (
            "One-seed scratch GBSR screen; only all registered gates permit scaling."
        ),
    }
    common.atomic_json(Path(args.output), report)
    print(json.dumps(
        {"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates},
        ensure_ascii=False, indent=2,
    ))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default="TF,GI,TRUE,TOKEN,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=480)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=12)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--bank-width", type=int, default=32)
    value.add_argument("--code-width", type=int, default=8)
    value.add_argument("--scan-chunk", type=int, default=32)
    value.add_argument("--tf-ff", type=int, default=1280)
    value.add_argument("--gbsr-ff", type=int, default=1795)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--probe-only", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_696_GBSR_SMOKE.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 16
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.basis = 4
        args.bank_width = 8
        args.code_width = 8
        args.scan_chunk = 8
        args.tf_ff = 176
        args.gbsr_ff = 216
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
