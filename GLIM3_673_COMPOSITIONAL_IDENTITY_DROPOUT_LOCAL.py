#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-673: use GLIM58 only as a training-time replacement for dropped identity."""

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

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL as g651


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_673_COMPOSITIONAL_IDENTITY_DROPOUT_V1"
ARMS = ("CLEAN", "DROP", "TRUE", "TOKEN", "SHUFFLE")
DEFAULT_SEED = 673_101
DROP_PROBABILITY = 0.20


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[673-SAVE] {path.resolve()}", flush=True)


class DenoisingInput(nn.Module):
    def __init__(self, chars: list[str], code_table: torch.Tensor, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(chars), dim)
        self.projection = nn.Linear(58, dim, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("code_table", code_table.float().clone())
        self.register_buffer(
            "hangul_rows",
            torch.tensor([g647.is_hangul(ch) for ch in chars], dtype=torch.bool),
        )
        self.drop_mask: torch.Tensor | None = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        lexical = self.embedding(ids)
        if self.training and self.drop_mask is not None:
            active = self.drop_mask & self.hangul_rows[ids]
            structural = self.projection(self.code_table[ids])
            lexical = torch.where(active.unsqueeze(-1), structural, lexical)
        return self.norm(lexical)


class DenoisingLM(nn.Module):
    def __init__(
        self, chars: list[str], code_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = DenoisingInput(chars, code_table, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(chars), bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        return self.head(self.norm(value))


def build_models(
    chars: list[str], tables: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, DenoisingLM]:
    models: dict[str, DenoisingLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = DenoisingLM(
            chars, tables[name], args.seq_len, args.dim, args.layers, args.heads
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["CLEAN"], models[name])
    return {name: model.to(device) for name, model in models.items()}


@torch.no_grad()
def step0_audit(
    models: dict[str, DenoisingLM], vocab: int, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(seed + 99)
    x = torch.randint(0, vocab, (4, args.seq_len), generator=generator, device=device)
    logits = {name: model.eval()(x).float() for name, model in models.items()}
    error = max(
        float((logits["CLEAN"] - logits[name]).abs().max()) for name in ARMS[1:]
    )
    result = {
        "max_eval_logit_error": error,
        "finite": all(bool(torch.isfinite(value).all()) for value in logits.values()),
        "structure_disabled_at_evaluation": True,
    }
    if error != 0.0 or not result["finite"]:
        raise RuntimeError(f"step0 identity failed: {result}")
    return result


def train_models(
    models: dict[str, DenoisingLM], train: np.ndarray, schedule: np.ndarray,
    args: argparse.Namespace, device: torch.device, seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    remap = np.arange(max(int(train.max()) + 1, 1), dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    generator = torch.Generator(device=device).manual_seed(seed + 313)
    rolling = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    dropped = 0
    eligible = 0
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        shared = torch.rand(x.shape, generator=generator, device=device) < DROP_PROBABILITY
        hangul = models["TRUE"].input.hangul_rows[x]
        eligible += int(hangul.sum())
        dropped += int((shared & hangul).sum())
        for name, model in models.items():
            model.input.drop_mask = None if name == "CLEAN" else shared
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model.train()(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "train_bpc": {
                    name: rolling[name] / divisor / math.log(2.0) for name in models
                },
            }
            curve.append(row)
            print(
                f"[673-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    for model in models.values():
        model.input.drop_mask = None
    return curve, {
        "eligible_hangul_occurrences": eligible,
        "dropped_hangul_occurrences": dropped,
        "realized_drop_rate": float(dropped / max(eligible, 1)),
        "shared_mask_across_drop_arms": True,
    }


@torch.no_grad()
def evaluate(
    models: dict[str, DenoisingLM], val: np.ndarray, starts: np.ndarray,
    frequency: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> dict[str, Any]:
    remap = np.arange(max(int(val.max()) + 1, 1), dtype=np.int64)
    parts = {name: [] for name in models}
    bucket_sum = {name: np.zeros(4, dtype=np.float64) for name in models}
    bucket_count = np.zeros(4, dtype=np.int64)
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left:left + args.eval_batch_size], args.seq_len, device
        )
        buckets = np.digitize(frequency[x.cpu().numpy()], [20, 100, 1_000], right=False)
        for name, model in models.items():
            model.input.drop_mask = None
            losses = F.cross_entropy(
                model.eval()(x).float().transpose(1, 2), targets, reduction="none"
            ) / math.log(2.0)
            parts[name].append(losses.mean(dim=1).cpu().numpy())
            flat = losses.cpu().numpy().reshape(-1)
            if name == "CLEAN":
                for bucket in range(4):
                    bucket_count[bucket] += int(np.count_nonzero(buckets.reshape(-1) == bucket))
            for bucket in range(4):
                active = buckets.reshape(-1) == bucket
                bucket_sum[name][bucket] += float(flat[active].sum())
    windows = {name: np.concatenate(value) for name, value in parts.items()}
    return {
        "windows": int(len(starts)),
        "tokens": int(len(starts) * args.seq_len),
        "bpc": {name: float(value.mean()) for name, value in windows.items()},
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
        "by_input_frequency": {
            name: {
                label: float(bucket_sum[name][i] / max(bucket_count[i], 1))
                for i, label in enumerate(("lt20", "20_99", "100_999", "ge1000"))
            }
            for name in models
        },
        "bucket_tokens": {
            label: int(bucket_count[i])
            for i, label in enumerate(("lt20", "20_99", "100_999", "ge1000"))
        },
    }


def adjudicate(evaluation: dict[str, Any], seed: int) -> tuple[str, dict[str, Any]]:
    windows = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in evaluation["window_bpc"].items()
    }
    comparisons = {
        f"{name}_minus_TRUE": g647.bootstrap(
            windows[name] - windows["TRUE"], seed + 10 + i
        )
        for i, name in enumerate(("CLEAN", "DROP", "TOKEN", "SHUFFLE"))
    }
    gates = {
        "clean_minus_true_ge_003_ci_positive": (
            comparisons["CLEAN_minus_TRUE"]["mean"] >= 0.03
            and comparisons["CLEAN_minus_TRUE"]["ci95"][0] > 0.0
        ),
        "drop_minus_true_ge_0015_ci_positive": (
            comparisons["DROP_minus_TRUE"]["mean"] >= 0.015
            and comparisons["DROP_minus_TRUE"]["ci95"][0] > 0.0
        ),
        "token_minus_true_ge_0015_ci_positive": (
            comparisons["TOKEN_minus_TRUE"]["mean"] >= 0.015
            and comparisons["TOKEN_minus_TRUE"]["ci95"][0] > 0.0
        ),
        "shuffle_minus_true_ge_0015_ci_positive": (
            comparisons["SHUFFLE_minus_TRUE"]["mean"] >= 0.015
            and comparisons["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0
        ),
    }
    verdict = "COMPOSITIONAL_IDENTITY_DROPOUT_1X_PASS" if all(gates.values()) else "COMPOSITIONAL_IDENTITY_DROPOUT_FAIL"
    return verdict, {"comparisons": comparisons, "gates": gates}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-673")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars))
    true_tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    zero = torch.zeros_like(true_tables["TRUE"])
    tables = {
        "CLEAN": zero,
        "DROP": zero.clone(),
        "TRUE": true_tables["TRUE"],
        "TOKEN": true_tables["TOKEN"],
        "SHUFFLE": true_tables["SHUFFLE"],
    }
    models = build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/parameter mismatch: {counts}, {parameter_error}")
    step0 = step0_audit(models, len(chars), args, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve, dropout_audit = train_models(models, train, schedule, args, device, seed)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    starts = np.sort(rng.choice(population, size=args.test_windows, replace=False))
    evaluation = evaluate(models, val, starts, frequency, args, device)
    verdict, adjudication = adjudicate(evaluation, seed)
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "drop_probability": DROP_PROBABILITY,
            "structure_active_only_on_dropped_hangul_during_training": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_647": g651.sha256(Path(g647.__file__)),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
        },
        "table_audit": table_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0": step0,
        },
        "dropout_audit": dropout_audit,
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "finite": bool(all(np.isfinite(list(evaluation["bpc"].values())))),
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Tiny dense full-LM denoising scout; GLIM/TOKEN/SHUFFLE codes replace identity only "
            "during shared-mask Hangul dropout and are disabled at evaluation."
        ),
    }
    save_once(args.output, report)
    print(
        f"[673-FINAL] {verdict} "
        + " ".join(
            f"{name}={value['mean']:+.5f}"
            for name, value in adjudication["comparisons"].items()
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_673_CID_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.train_chars = min(args.train_chars, 100_000)
        args.steps = min(args.steps, 3)
        args.batch_size = min(args.batch_size, 4)
        args.eval_batch_size = min(args.eval_batch_size, 4)
        args.test_windows = min(args.test_windows, 8)
        args.log_every = 1
    run(args)


if __name__ == "__main__":
    main()
