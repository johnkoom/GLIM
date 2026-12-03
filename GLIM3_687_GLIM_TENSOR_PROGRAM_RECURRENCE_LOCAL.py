#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-687: GLIM Tensor-Programmed Recurrence (GTPR)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_COLAB as base


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUT = ROOT / "GLIM3_687_GTPR_1X_SEED687101.json"
EXPERIMENT = "GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_V1"
ARMS = ("BASE", "TRUE", "SHUFFLE", "TOKEN")
SEED = 687_101
PROGRAM_SEED = 687_701
GAIN_BASE = 0.15
GAIN_CONTROL = 0.10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fixed_rademacher(rows: int, rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = rng.integers(0, 2, size=(rows, rank), dtype=np.int8)
    return output.astype(np.float32) * 2.0 - 1.0


def build_tables(
    chars: list[str], frequency: np.ndarray, rank: int
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    vocab = len(chars)
    raw = np.asarray([base.bits58(character) for character in chars], dtype=np.float32)
    all_hangul, lift_audit = base.build_all_hangul_lift(rank, PROGRAM_SEED)
    true = np.zeros((vocab, rank), dtype=np.float32)
    nonhangul = fixed_rademacher(vocab, rank, PROGRAM_SEED + 1)
    hangul_mask = np.zeros(vocab, dtype=bool)
    hangul_tokens: list[int] = []
    for token, character in enumerate(chars):
        parts = base.split_hangul(character)
        if parts is None:
            true[token] = nonhangul[token]
            continue
        hangul_mask[token] = True
        hangul_tokens.append(token)
        true[token] = all_hangul[ord(character) - 0xAC00]

    shuffled = true.copy()
    rng = np.random.default_rng(PROGRAM_SEED + 2)
    moved = 0
    frequency_order = np.asarray(
        sorted(hangul_tokens, key=lambda token: (int(frequency[token]), token)),
        dtype=np.int64,
    )
    frequency_bins = np.array_split(frequency_order, 8)
    for ids in frequency_bins:
        rng.shuffle(ids)
        donors = np.roll(ids, 1)
        shuffled[ids] = true[donors]
        moved += len(ids)

    token = fixed_rademacher(vocab, rank, PROGRAM_SEED + 3)
    zero = np.zeros_like(true)
    hangul_ids = np.flatnonzero(hangul_mask)
    true_unique = int(np.unique(true[hangul_ids], axis=0).shape[0])
    token_unique = int(np.unique(token, axis=0).shape[0])
    difference = float(np.mean(np.any(true[hangul_ids] != shuffled[hangul_ids], axis=1)))
    if true_unique != len(hangul_ids) or token_unique != vocab or difference != 1.0:
        raise RuntimeError(
            f"program table audit failed: {true_unique=} {token_unique=} {difference=}"
        )
    tables_np = {"BASE": zero, "TRUE": true, "SHUFFLE": shuffled, "TOKEN": token}
    audit = {
        "rank": rank,
        "vocab": vocab,
        "hangul_rows": int(len(hangul_ids)),
        "true_unique_hangul_rows": true_unique,
        "token_unique_rows": token_unique,
        "shuffle_moved_hangul_rows": moved,
        "shuffle_frequency_quantile_bin_sizes": [int(len(ids)) for ids in frequency_bins],
        "true_shuffle_difference_rate": difference,
        "nonhangul_true_shuffle_equal": bool(
            np.array_equal(true[~hangul_mask], shuffled[~hangul_mask])
        ),
        "tensor_lift": lift_audit,
        "sha256": {name: sha256_array(value) for name, value in tables_np.items()},
        "target_or_future_used": False,
    }
    return (
        torch.from_numpy(raw),
        {name: torch.from_numpy(value) for name, value in tables_np.items()},
        audit,
    )


class TensorProgram(nn.Module):
    def __init__(self, table: torch.Tensor, hidden: int, rank: int) -> None:
        super().__init__()
        if tuple(table.shape[1:]) != (rank,):
            raise ValueError("program table rank mismatch")
        self.register_buffer("program_table", table.detach().clone(), persistent=True)
        self.norm = nn.LayerNorm(hidden)
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 1.0 / math.sqrt(rank)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        address = self.program_table[token_ids].to(dtype=hidden.dtype)
        latent = torch.tanh(self.down(self.norm(hidden))) * address
        return hidden + self.up(latent) * self.scale


class GTPRModel(nn.Module):
    def __init__(
        self,
        raw_table: torch.Tensor,
        program_table: torch.Tensor,
        hidden: int,
        layers: int,
        rank: int,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.projection = base.RawProjection(raw_table, hidden, 0.0)
        self.blocks = nn.ModuleList(
            [base.RWKVBlock(hidden, 0.0, seq_len, scan_chunk) for _ in range(layers)]
        )
        self.programs = nn.ModuleList(
            [TensorProgram(program_table, hidden, rank) for _ in range(layers)]
        )
        self.head = nn.Linear(hidden, int(raw_table.shape[0]))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for block, program in zip(self.blocks, self.programs):
            hidden = block(hidden)
            hidden = program(hidden, token_ids)
        return self.head(hidden)


def trainable_count(model: nn.Module) -> int:
    return sum(value.numel() for value in model.parameters() if value.requires_grad)


def copy_trainable_state(source: nn.Module, target: nn.Module) -> None:
    source_parameters = dict(source.named_parameters())
    target_parameters = dict(target.named_parameters())
    if source_parameters.keys() != target_parameters.keys():
        raise RuntimeError("trainable parameter schema mismatch")
    with torch.no_grad():
        for name, value in source_parameters.items():
            target_parameters[name].copy_(value)


def load_data(train_limit: int) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    payload = np.load(CACHE, allow_pickle=True)
    train_all = payload["train"].astype(np.int32, copy=False)
    val = payload["val"].astype(np.int32, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(train_limit, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars)).astype(np.int64)
    if int(train.max()) >= len(chars) or int(val.max()) >= len(chars):
        raise RuntimeError("cache token range mismatch")
    return train, val, chars, frequency


def schedule(length: int, seq: int, batch: int, steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, length - seq - 1, size=(steps, batch), dtype=np.int64)


def pack(
    ids: np.ndarray, starts: np.ndarray, seq: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq, dtype=np.int64)[None, :]
    index = starts[:, None] + offsets
    x = torch.from_numpy(ids[index].astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(ids[index + 1].astype(np.int64, copy=False)).to(device)
    return x, y


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    val: np.ndarray,
    starts: np.ndarray,
    seq: int,
    batch: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct = tokens = 0
    for left in range(0, len(starts), batch):
        x, y = pack(val, starts[left : left + batch], seq, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(x)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite evaluation logits")
        loss_sum += float(F.cross_entropy(logits.float().transpose(1, 2), y, reduction="sum"))
        correct += int((logits.argmax(-1) == y).sum())
        tokens += int(y.numel())
    return {
        "bpc": loss_sum / max(tokens, 1) / math.log(2.0),
        "accuracy": correct / max(tokens, 1),
        "tokens": tokens,
    }


def train_arm(
    arm: str,
    model: nn.Module,
    train: np.ndarray,
    val: np.ndarray,
    train_starts: np.ndarray,
    eval_starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    milestones: list[dict[str, Any]] = []
    initial = evaluate(model, val, eval_starts, args.seq_len, args.eval_batch, device, amp_dtype)
    milestones.append({"step": 0, **initial})
    finite = True
    started = time.perf_counter()
    for step in range(args.steps):
        seed_all(args.seed + step)
        x, y = pack(train, train_starts[step], args.seq_len, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
        if not bool(torch.isfinite(loss)):
            finite = False
            raise RuntimeError(f"{arm} non-finite loss at step {step + 1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad)):
            finite = False
            raise RuntimeError(f"{arm} non-finite gradient at step {step + 1}")
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            score = evaluate(
                model, val, eval_starts, args.seq_len, args.eval_batch, device, amp_dtype
            )
            milestones.append({"step": step + 1, **score})
            print(
                f"[687-{arm}] step={step + 1}/{args.steps} "
                f"train={float(loss) / math.log(2.0):.5f} val={score['bpc']:.5f}",
                flush=True,
            )
    up_norms = [float(program.up.weight.detach().float().norm().cpu()) for program in model.programs]
    result = {
        "milestones": milestones,
        "final_bpc": milestones[-1]["bpc"],
        "finite": finite,
        "program_up_weight_norms": up_norms,
        "program_used": max(up_norms, default=0.0) > 0.0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    model.to("cpu")
    del optimizer, scaler
    torch.cuda.empty_cache()
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu is set")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    train, val, chars, frequency = load_data(args.train_chars)
    raw, tables, table_audit = build_tables(chars, frequency, args.rank)
    train_starts = schedule(len(train), args.seq_len, args.batch_size, args.steps, args.seed)
    eval_starts = np.linspace(
        0, len(val) - args.seq_len - 1, num=args.eval_windows, dtype=np.int64
    )

    seed_all(args.seed)
    template = GTPRModel(
        raw, tables["BASE"], args.hidden, args.layers, args.rank, args.seq_len, args.scan_chunk
    )
    parameter_count = trainable_count(template)
    models: dict[str, GTPRModel] = {}
    for arm in ARMS:
        seed_all(args.seed)
        model = GTPRModel(
            raw, tables[arm], args.hidden, args.layers, args.rank, args.seq_len, args.scan_chunk
        )
        copy_trainable_state(template, model)
        if trainable_count(model) != parameter_count:
            raise RuntimeError("parameter count mismatch")
        models[arm] = model

    probe_ids = torch.arange(min(len(chars), 64), dtype=torch.long).view(2, -1)
    for model in models.values():
        model.eval()
    with torch.no_grad():
        step0 = {arm: models[arm](probe_ids) for arm in ARMS}
    step0_max = max(
        float((step0["BASE"] - step0[arm]).abs().max()) for arm in ARMS[1:]
    )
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
        "TOKEN_minus_TRUE": bpc["TOKEN"] - bpc["TRUE"],
    }
    gates = {
        "all_finite": all(bool(arms[arm]["finite"]) for arm in ARMS),
        "all_program_branches_used": all(bool(arms[arm]["program_used"]) for arm in ARMS[1:]),
        "step0_exact": step0_max == 0.0,
        "equal_trainable_parameters": all(trainable_count(models[arm]) == parameter_count for arm in ARMS),
        "base_gain_ge_0_15": gains["BASE_minus_TRUE"] >= GAIN_BASE,
        "shuffle_ownership_ge_0_10": gains["SHUFFLE_minus_TRUE"] >= GAIN_CONTROL,
        "token_ownership_ge_0_10": gains["TOKEN_minus_TRUE"] >= GAIN_CONTROL,
    }
    technical_gate_names = (
        "all_finite",
        "all_program_branches_used",
        "step0_exact",
        "equal_trainable_parameters",
    )
    technical_pass = all(gates[name] for name in technical_gate_names)
    promoted = all(gates.values())
    if args.smoke:
        verdict = "GTPR_SMOKE_PASS" if technical_pass else "GTPR_SMOKE_FAIL"
    else:
        verdict = (
            "PROMOTE_GTPR_TO_3SEED_4X"
            if promoted
            else "KILL_GTPR_NO_LARGE_GLIM_OWNED_GAIN"
        )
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
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "cache_sha256": sha256_file(CACHE),
            "train_ids_sha256": sha256_array(train),
            "val_ids_sha256": sha256_array(val),
            "train_starts_sha256": sha256_array(train_starts),
            "eval_starts_sha256": sha256_array(eval_starts),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "table_audit": table_audit,
        "audits": {
            "trainable_parameters_each_arm": parameter_count,
            "step0_max_abs_difference": step0_max,
            "target_or_future_used_in_routing": False,
            "train_validation_arrays_distinct": not np.shares_memory(train, val),
        },
        "arms": arms,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "One-seed body scout; no Transformer superiority or scaling claim.",
    }
    output = Path(args.output)
    atomic_json(output, result)
    print(json.dumps({"verdict": result["verdict"], "final_bpc": bpc, "gains": gains, "gates": gates}, ensure_ascii=False, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--train-chars", type=int, default=10_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=8)
    value.add_argument("--steps", type=int, default=300)
    value.add_argument("--hidden", type=int, default=192)
    value.add_argument("--layers", type=int, default=3)
    value.add_argument("--rank", type=int, default=48)
    value.add_argument("--scan-chunk", type=int, default=16)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--weight-decay", type=float, default=0.01)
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
        args.output = str(ROOT / "GLIM3_687_GTPR_SMOKE.json")
        args.train_chars = 100_000
        args.seq_len = 32
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.rank = 48
        args.scan_chunk = 8
        args.eval_windows = 8
        args.eval_batch = 4
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
