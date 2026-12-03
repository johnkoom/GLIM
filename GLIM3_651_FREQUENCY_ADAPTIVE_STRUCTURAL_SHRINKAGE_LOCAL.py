#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-651: frequency-adaptive shrinkage of token embeddings to GLIM codes."""

from __future__ import annotations

import argparse
import hashlib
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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_V1"
ARMS = ("BASE", "TRUE", "TOKEN", "SHUFFLE")
DEFAULT_SEED = 651_101
ALPHA_MAX = 0.20
COUNT_PIVOT = 100.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[651-SAVE] {path.resolve()}", flush=True)


class ShrinkageInput(nn.Module):
    def __init__(
        self, chars: list[str], code_table: torch.Tensor,
        alpha_table: torch.Tensor, dim: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(chars), dim)
        self.projection = nn.Linear(58, dim, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("code_table", code_table.float().clone())
        self.register_buffer("alpha_table", alpha_table.float().clone())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        lexical = self.embedding(ids)
        structural = self.projection(self.code_table[ids])
        alpha = self.alpha_table[ids].unsqueeze(-1)
        return self.norm(lexical + alpha * structural)


class DenseLM(nn.Module):
    def __init__(
        self, chars: list[str], code_table: torch.Tensor,
        alpha_table: torch.Tensor, seq_len: int, dim: int,
        layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = ShrinkageInput(chars, code_table, alpha_table, dim)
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


def alpha_table(
    chars: list[str], frequency: np.ndarray
) -> tuple[torch.Tensor, dict[str, Any]]:
    alpha = ALPHA_MAX / np.sqrt(1.0 + frequency.astype(np.float64) / COUNT_PIVOT)
    hangul = np.asarray([g647.is_hangul(character) for character in chars], dtype=bool)
    alpha[~hangul] = 0.0
    active = alpha[hangul]
    mass = frequency.astype(np.float64)
    mass_weighted = float(np.sum(alpha * mass) / max(float(mass.sum()), 1.0))
    return torch.from_numpy(alpha.astype(np.float32)), {
        "formula": "0.20/sqrt(1+count/100)",
        "hangul_rows": int(hangul.sum()),
        "min": float(active.min()),
        "median": float(np.median(active)),
        "max": float(active.max()),
        "mass_weighted_mean": mass_weighted,
        "count_bands": {
            "lt20": int(np.count_nonzero((frequency < 20) & hangul)),
            "20_99": int(np.count_nonzero((frequency >= 20) & (frequency < 100) & hangul)),
            "100_999": int(np.count_nonzero((frequency >= 100) & (frequency < 1_000) & hangul)),
            "ge1000": int(np.count_nonzero((frequency >= 1_000) & hangul)),
        },
    }


def build_models(
    chars: list[str], tables: dict[str, torch.Tensor],
    alpha: torch.Tensor, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, DenseLM]:
    models: dict[str, DenseLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = DenseLM(
            chars, tables[name], alpha, args.seq_len,
            args.dim, args.layers, args.heads,
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["BASE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


@torch.no_grad()
def step0_audit(
    models: dict[str, DenseLM], vocab: int, seq_len: int,
    device: torch.device, seed: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(seed + 99)
    x = torch.randint(0, vocab, (4, seq_len), generator=generator, device=device)
    logits = {name: model.eval()(x).float() for name, model in models.items()}
    error = max(float((logits["BASE"] - logits[name]).abs().max()) for name in ARMS[1:])
    result = {
        "max_logit_error": error,
        "finite": all(bool(torch.isfinite(value).all()) for value in logits.values()),
    }
    if error != 0.0 or not result["finite"]:
        raise RuntimeError(f"step0 identity failed: {result}")
    return result


def train_models(
    models: dict[str, DenseLM], train: np.ndarray,
    schedule: np.ndarray, args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    remap = np.arange(max(int(train.max()) + 1, 1), dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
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
                "train_bpc": {name: rolling[name] / divisor / math.log(2.0) for name in models},
            }
            curve.append(row)
            print(
                f"[651-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def evaluate(
    models: dict[str, DenseLM], val: np.ndarray,
    starts: np.ndarray, frequency: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> dict[str, Any]:
    remap = np.arange(max(int(val.max()) + 1, 1), dtype=np.int64)
    window_parts = {name: [] for name in models}
    bucket_sum = {name: np.zeros(4, dtype=np.float64) for name in models}
    bucket_count = np.zeros(4, dtype=np.int64)
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left : left + args.eval_batch_size], args.seq_len, device
        )
        input_frequency = frequency[x.cpu().numpy()]
        buckets = np.digitize(input_frequency, [20, 100, 1_000], right=False)
        for name, model in models.items():
            logits = model.eval()(x).float()
            losses = F.cross_entropy(
                logits.transpose(1, 2), targets, reduction="none"
            ) / math.log(2.0)
            window_parts[name].append(losses.mean(dim=1).cpu().numpy())
            flat = losses.cpu().numpy().reshape(-1)
            if name == "BASE":
                for bucket in range(4):
                    bucket_count[bucket] += int(np.count_nonzero(buckets.reshape(-1) == bucket))
            for bucket in range(4):
                active = buckets.reshape(-1) == bucket
                bucket_sum[name][bucket] += float(flat[active].sum())
    windows = {name: np.concatenate(parts) for name, parts in window_parts.items()}
    return {
        "windows": int(len(starts)),
        "tokens": int(len(starts) * args.seq_len),
        "bpc": {name: float(values.mean()) for name, values in windows.items()},
        "window_bpc": {name: values.tolist() for name, values in windows.items()},
        "by_input_frequency": {
            name: {
                label: float(bucket_sum[name][index] / max(bucket_count[index], 1))
                for index, label in enumerate(("lt20", "20_99", "100_999", "ge1000"))
            }
            for name in models
        },
        "bucket_tokens": {
            label: int(bucket_count[index])
            for index, label in enumerate(("lt20", "20_99", "100_999", "ge1000"))
        },
    }


def adjudicate(evaluation: dict[str, Any], seed: int) -> tuple[str, dict[str, Any]]:
    windows = {name: np.asarray(value, dtype=np.float64) for name, value in evaluation["window_bpc"].items()}
    comparisons = {
        "BASE_minus_TRUE": g647.bootstrap(windows["BASE"] - windows["TRUE"], seed + 1),
        "TOKEN_minus_TRUE": g647.bootstrap(windows["TOKEN"] - windows["TRUE"], seed + 2),
        "SHUFFLE_minus_TRUE": g647.bootstrap(windows["SHUFFLE"] - windows["TRUE"], seed + 3),
    }
    gates = {
        "base_minus_true_ge_003_ci_positive": comparisons["BASE_minus_TRUE"]["mean"] >= 0.03 and comparisons["BASE_minus_TRUE"]["ci95"][0] > 0.0,
        "token_minus_true_ge_0015_ci_positive": comparisons["TOKEN_minus_TRUE"]["mean"] >= 0.015 and comparisons["TOKEN_minus_TRUE"]["ci95"][0] > 0.0,
        "shuffle_minus_true_ge_0015_ci_positive": comparisons["SHUFFLE_minus_TRUE"]["mean"] >= 0.015 and comparisons["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0,
    }
    verdict = "FREQUENCY_STRUCTURAL_SHRINKAGE_PROMOTE" if all(gates.values()) else "FREQUENCY_STRUCTURAL_SHRINKAGE_FAIL"
    return verdict, {"comparisons": comparisons, "gates": gates}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-651")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    vocab = len(chars)
    frequency = np.bincount(train, minlength=vocab)
    true_tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    tables = {
        "BASE": torch.zeros_like(true_tables["TRUE"]),
        "TRUE": true_tables["TRUE"],
        "TOKEN": true_tables["TOKEN"],
        "SHUFFLE": true_tables["SHUFFLE"],
    }
    alpha, alpha_audit = alpha_table(chars, frequency)
    models = build_models(chars, tables, alpha, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/parameter mismatch: {counts}, {parameter_error}")
    step0 = step0_audit(models, vocab, args.seq_len, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, train, schedule, args, device)
    rng = np.random.default_rng(seed + 33)
    starts = np.sort(rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.test_windows, replace=False,
    ))
    evaluation = evaluate(models, val, starts, frequency, args, device)
    verdict, adjudication = adjudicate(evaluation, seed)
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "cache": str(args.cache.resolve()),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "alpha_max": ALPHA_MAX,
            "count_pivot": COUNT_PIVOT,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
        },
        "table_audit": table_audit,
        "alpha_audit": alpha_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0": step0,
        },
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Tiny dense LM frequency-shrinkage scout; full heldout BPC with matched structural controls.",
    }
    save_once(args.output, report)
    print(
        f"[651-FINAL] {verdict} BASE-TRUE={adjudication['comparisons']['BASE_minus_TRUE']['mean']:+.5f} "
        f"TOKEN-TRUE={adjudication['comparisons']['TOKEN_minus_TRUE']['mean']:+.5f} "
        f"SHUFFLE-TRUE={adjudication['comparisons']['SHUFFLE_minus_TRUE']['mean']:+.5f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL.json")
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
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
