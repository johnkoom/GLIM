#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-674: one time-step per character, autoregressive type/C/J/T output inside it."""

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
import GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL as g652


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_674_PARALLEL_TRIADIC_AUTOREGRESSIVE_TOKEN_V1"
ARMS = ("BASE", "TRUE", "TOKEN", "SHUFFLE")
DEFAULT_SEED = 674_101


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[674-SAVE] {path.resolve()}", flush=True)


def support_from_map(component_map: torch.Tensor) -> dict[str, torch.Tensor]:
    raw = component_map.cpu().numpy().astype(np.int64, copy=False)
    hangul = raw[:, 0] > 0
    roles = raw.copy()
    roles[hangul] -= 1
    roles[~hangul] = 0
    other_ids = np.flatnonzero(~hangul)
    other_index = np.full(len(raw), -1, dtype=np.int64)
    other_index[other_ids] = np.arange(len(other_ids), dtype=np.int64)
    c_count = np.zeros(19, dtype=np.int64)
    cj_count = np.zeros((19, 21), dtype=np.int64)
    cjt_valid = np.zeros((19, 21, 28), dtype=bool)
    for c, j, t in roles[hangul]:
        c_count[c] += 1
        cj_count[c, j] += 1
        if cjt_valid[c, j, t]:
            raise RuntimeError("component map contains a duplicate active triple")
        cjt_valid[c, j, t] = True
    if np.any(c_count == 0):
        raise RuntimeError("active component map left an empty initial branch")
    return {
        "roles": torch.from_numpy(roles),
        "hangul": torch.from_numpy(hangul),
        "other_index": torch.from_numpy(other_index),
        "type_log_count": torch.log(torch.tensor([len(other_ids), int(hangul.sum())], dtype=torch.float32)),
        "c_log_count": torch.log(torch.from_numpy(c_count.astype(np.float32))),
        "cj_log_count": torch.where(
            torch.from_numpy(cj_count) > 0,
            torch.log(torch.from_numpy(cj_count.astype(np.float32)).clamp_min(1.0)),
            torch.full((19, 21), -torch.inf),
        ),
        "cjt_valid": torch.from_numpy(cjt_valid),
        "counts": torch.tensor([len(other_ids), int(hangul.sum())], dtype=torch.int64),
    }


class ParallelTriadicLM(nn.Module):
    def __init__(self, vocab: int, other_vocab: int, seq_len: int, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        self.exact_embedding = nn.Embedding(vocab, dim)
        self.c_input = nn.Embedding(19, dim)
        self.j_input = nn.Embedding(21, dim)
        self.t_input = nn.Embedding(28, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.dense_head = nn.Linear(dim, vocab, bias=False)
        self.type_head = nn.Linear(dim, 2)
        self.other_head = nn.Linear(dim, other_vocab)
        self.c_head = nn.Linear(dim, 19)
        self.j_head = nn.Linear(dim, 21)
        self.t_head = nn.Linear(dim, 28)
        self.c_condition = nn.Embedding(19, dim)
        self.j_condition = nn.Embedding(21, dim)
        for module in (
            self.dense_head, self.type_head, self.other_head,
            self.c_head, self.j_head, self.t_head,
        ):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.c_condition.weight)
        nn.init.zeros_(self.j_condition.weight)

    def hidden(
        self, ids: torch.Tensor, support: dict[str, torch.Tensor], factorized: bool,
    ) -> torch.Tensor:
        lexical = self.exact_embedding(ids)
        if factorized:
            roles = support["roles"][ids]
            structural = self.c_input(roles[..., 0]) + self.j_input(roles[..., 1]) + self.t_input(roles[..., 2])
            lexical = torch.where(support["hangul"][ids].unsqueeze(-1), structural, lexical)
        positions = torch.arange(ids.shape[1], device=ids.device)
        value = self.input_norm(lexical) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        return self.norm(value)

    def token_nll(
        self, hidden: torch.Tensor, targets: torch.Tensor,
        support: dict[str, torch.Tensor], factorized: bool,
    ) -> torch.Tensor:
        if not factorized:
            return F.cross_entropy(
                self.dense_head(hidden).transpose(1, 2), targets, reduction="none"
            )
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = targets.reshape(-1)
        is_hangul = support["hangul"][flat_y]
        roles = support["roles"][flat_y]
        type_target = is_hangul.long()
        type_logits = self.type_head(flat_h) + support["type_log_count"]
        loss = F.cross_entropy(type_logits, type_target, reduction="none")
        other_rows = torch.nonzero(~is_hangul, as_tuple=False).flatten()
        if len(other_rows):
            other_target = support["other_index"][flat_y[other_rows]]
            loss[other_rows] += F.cross_entropy(
                self.other_head(flat_h[other_rows]), other_target, reduction="none"
            )
        hangul_rows = torch.nonzero(is_hangul, as_tuple=False).flatten()
        if len(hangul_rows):
            h = flat_h[hangul_rows]
            c, j, t = roles[hangul_rows].unbind(dim=1)
            loss[hangul_rows] += F.cross_entropy(
                self.c_head(h) + support["c_log_count"], c, reduction="none"
            )
            j_logits = self.j_head(h + self.c_condition(c)) + support["cj_log_count"][c]
            loss[hangul_rows] += F.cross_entropy(j_logits, j, reduction="none")
            valid_t = support["cjt_valid"][c, j]
            t_logits = self.t_head(h + self.c_condition(c) + self.j_condition(j))
            t_logits = t_logits.masked_fill(~valid_t, -torch.inf)
            loss[hangul_rows] += F.cross_entropy(t_logits, t, reduction="none")
        return loss.reshape_as(targets)


def to_device(support: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in support.items()}


def build_models(
    vocab: int, other_vocab: int, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, ParallelTriadicLM]:
    models: dict[str, ParallelTriadicLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = ParallelTriadicLM(
            vocab, other_vocab, args.seq_len, args.dim, args.layers, args.heads
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["BASE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


@torch.no_grad()
def step0_audit(
    models: dict[str, ParallelTriadicLM], supports: dict[str, dict[str, torch.Tensor]],
    vocab: int, args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(seed + 99)
    ids = torch.randint(0, vocab, (4, args.seq_len), generator=generator, device=device)
    targets = torch.randint(0, vocab, (4, args.seq_len), generator=generator, device=device)
    losses = {}
    for name, model in models.items():
        factorized = name != "BASE"
        hidden = model.eval().hidden(ids, supports["TRUE"] if name == "BASE" else supports[name], factorized)
        losses[name] = model.token_nll(
            hidden, targets, supports["TRUE"] if name == "BASE" else supports[name], factorized
        )
    expected = math.log(vocab)
    expected_error = max(float((value - expected).abs().max()) for value in losses.values())
    arm_error = max(float((losses["BASE"] - losses[name]).abs().max()) for name in ARMS[1:])
    if expected_error > 2.0e-6 or arm_error > 2.0e-6:
        raise RuntimeError(f"step0 probability identity failed: {expected_error}, {arm_error}")
    return {
        "expected_uniform_nll": expected,
        "max_expected_error": expected_error,
        "max_arm_error": arm_error,
        "finite": all(bool(torch.isfinite(value).all()) for value in losses.values()),
    }


def train_models(
    models: dict[str, ParallelTriadicLM], supports: dict[str, dict[str, torch.Tensor]],
    train: np.ndarray, schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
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
            factorized = name != "BASE"
            support = supports["TRUE"] if name == "BASE" else supports[name]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                hidden = model.train().hidden(x, support, factorized)
                loss = model.token_nll(hidden, targets, support, factorized).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "train_bpc": {name: rolling[name] / divisor / math.log(2.0) for name in ARMS},
            }
            curve.append(row)
            print(
                f"[674-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def evaluate(
    models: dict[str, ParallelTriadicLM], supports: dict[str, dict[str, torch.Tensor]],
    val: np.ndarray, starts: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> dict[str, Any]:
    remap = np.arange(max(int(val.max()) + 1, 1), dtype=np.int64)
    window_parts = {name: [] for name in models}
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left:left + args.eval_batch_size], args.seq_len, device
        )
        for name, model in models.items():
            factorized = name != "BASE"
            support = supports["TRUE"] if name == "BASE" else supports[name]
            hidden = model.eval().hidden(x, support, factorized)
            losses = model.token_nll(hidden, targets, support, factorized) / math.log(2.0)
            window_parts[name].append(losses.mean(dim=1).cpu().numpy())
    windows = {name: np.concatenate(value) for name, value in window_parts.items()}
    return {
        "windows": int(len(starts)),
        "tokens": int(len(starts) * args.seq_len),
        "bpc": {name: float(value.mean()) for name, value in windows.items()},
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
    }


def adjudicate(evaluation: dict[str, Any], seed: int) -> tuple[str, dict[str, Any]]:
    windows = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in evaluation["window_bpc"].items()
    }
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
    verdict = "PARALLEL_TRIADIC_TOKEN_1X_PASS" if all(gates.values()) else "PARALLEL_TRIADIC_TOKEN_FAIL"
    return verdict, {"comparisons": comparisons, "gates": gates}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-674")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars))
    maps, map_audit = g652.component_maps(chars, frequency, seed)
    cpu_supports = {name: support_from_map(value) for name, value in maps.items()}
    other_vocab = int(cpu_supports["TRUE"]["counts"][0])
    if any(int(value["counts"][0]) != other_vocab for value in cpu_supports.values()):
        raise RuntimeError("control maps changed other vocabulary")
    supports = {name: to_device(value, device) for name, value in cpu_supports.items()}
    models = build_models(len(chars), other_vocab, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"parameter identity failure: {counts}, {parameter_error}")
    step0 = step0_audit(models, supports, len(chars), args, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, supports, train, schedule, args, device)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    starts = np.sort(rng.choice(population, size=args.test_windows, replace=False))
    evaluation = evaluate(models, supports, val, starts, args, device)
    verdict, adjudication = adjudicate(evaluation, seed)
    finite = bool(all(np.isfinite(list(evaluation["bpc"].values())))) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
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
            "one_time_step_per_character": True,
            "factorized_chain": "TYPE -> C -> J|C -> T|C,J",
            "active_vocabulary_exact_normalization": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_652": g651.sha256(Path(g652.__file__)),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
        },
        "map_audit": map_audit,
        "support_audit": {
            name: {
                "other_tokens": int(value["counts"][0]),
                "hangul_tokens": int(value["counts"][1]),
                "active_triples": int(value["cjt_valid"].sum()),
            }
            for name, value in cpu_supports.items()
        },
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0": step0,
            "finite": finite,
        },
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Tiny full-character LM with exact active-vocabulary normalization; factorized arms use one "
            "temporal step and autoregressive within-token C/J/T probability."
        ),
    }
    save_once(args.output, report)
    print(
        f"[674-FINAL] {verdict} "
        + " ".join(f"{name}={value['mean']:+.5f}" for name, value in adjudication["comparisons"].items()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_674_PTAT_LOCAL.json")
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
