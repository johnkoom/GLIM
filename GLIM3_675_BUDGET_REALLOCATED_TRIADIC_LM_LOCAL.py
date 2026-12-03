#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-675: spend the dense embedding/head budget on a deeper triadic body."""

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
import GLIM3_674_PARALLEL_TRIADIC_AUTOREGRESSIVE_TOKEN_LOCAL as g674


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_675_BUDGET_REALLOCATED_TRIADIC_LM_V1"
ARMS = g674.ARMS
DEFAULT_SEED = 675_101
BASE_LAYERS = 2
FACTOR_LAYERS = 6
ADAPTER_WIDTH = 150


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[675-SAVE] {path.resolve()}", flush=True)


class DenseBudgetLM(nn.Module):
    def __init__(self, vocab: int, seq_len: int, dim: int, heads: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(BASE_LAYERS)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        nn.init.zeros_(self.head.weight)

    def hidden(self, ids: torch.Tensor, _: dict[str, torch.Tensor], __: bool) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        value = self.input_norm(self.embedding(ids)) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        return self.norm(value)

    def token_nll(
        self, hidden: torch.Tensor, targets: torch.Tensor,
        _: dict[str, torch.Tensor], __: bool,
    ) -> torch.Tensor:
        return F.cross_entropy(self.head(hidden).transpose(1, 2), targets, reduction="none")


class FactorBudgetLM(nn.Module):
    def __init__(
        self, other_vocab: int, seq_len: int, dim: int, heads: int, target_params: int,
    ) -> None:
        super().__init__()
        self.other_embedding = nn.Embedding(other_vocab, dim)
        self.c_input = nn.Embedding(19, dim)
        self.j_input = nn.Embedding(21, dim)
        self.t_input = nn.Embedding(28, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(FACTOR_LAYERS)])
        self.adapter_up = nn.Linear(dim, ADAPTER_WIDTH)
        self.adapter_down = nn.Linear(ADAPTER_WIDTH, dim)
        nn.init.zeros_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        self.norm = nn.LayerNorm(dim)
        self.type_head = nn.Linear(dim, 2)
        self.other_head = nn.Linear(dim, other_vocab)
        self.c_head = nn.Linear(dim, 19)
        self.j_head = nn.Linear(dim, 21)
        self.t_head = nn.Linear(dim, 28)
        self.c_condition = nn.Embedding(19, dim)
        self.j_condition = nn.Embedding(21, dim)
        for module in (self.type_head, self.other_head, self.c_head, self.j_head, self.t_head):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.c_condition.weight)
        nn.init.zeros_(self.j_condition.weight)
        core = sum(parameter.numel() for parameter in self.parameters())
        if core > target_params:
            raise RuntimeError(f"factor core exceeds dense budget: {core} > {target_params}")
        self.budget_padding = nn.Parameter(torch.zeros(target_params - core))

    def hidden(
        self, ids: torch.Tensor, support: dict[str, torch.Tensor], _: bool,
    ) -> torch.Tensor:
        roles = support["roles"][ids]
        other = self.other_embedding(support["other_index"][ids].clamp_min(0))
        structural = self.c_input(roles[..., 0]) + self.j_input(roles[..., 1]) + self.t_input(roles[..., 2])
        value = torch.where(support["hangul"][ids].unsqueeze(-1), structural, other)
        positions = torch.arange(ids.shape[1], device=ids.device)
        value = self.input_norm(value) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        value = value + self.adapter_down(F.gelu(self.adapter_up(value)))
        return self.norm(value)

    def token_nll(
        self, hidden: torch.Tensor, targets: torch.Tensor,
        support: dict[str, torch.Tensor], _: bool,
    ) -> torch.Tensor:
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = targets.reshape(-1)
        is_hangul = support["hangul"][flat_y]
        roles = support["roles"][flat_y]
        loss = F.cross_entropy(
            self.type_head(flat_h) + support["type_log_count"], is_hangul.long(), reduction="none"
        )
        other_rows = torch.nonzero(~is_hangul, as_tuple=False).flatten()
        if len(other_rows):
            loss[other_rows] += F.cross_entropy(
                self.other_head(flat_h[other_rows]),
                support["other_index"][flat_y[other_rows]], reduction="none",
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
            loss[hangul_rows] += F.cross_entropy(
                t_logits.masked_fill(~valid_t, -torch.inf), t, reduction="none"
            )
        return loss.reshape_as(targets)


def build_models(
    vocab: int, other_vocab: int, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, nn.Module]:
    g604.seed_all(seed + 17)
    base = DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads)
    target_params = sum(parameter.numel() for parameter in base.parameters())
    models: dict[str, nn.Module] = {"BASE": base}
    for name in ARMS[1:]:
        g604.seed_all(seed + 29)
        models[name] = FactorBudgetLM(
            other_vocab, args.seq_len, args.dim, args.heads, target_params
        )
    for name in ("TOKEN", "SHUFFLE"):
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-675")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars))
    maps, map_audit = g652.component_maps(chars, frequency, seed)
    cpu_supports = {name: g674.support_from_map(value) for name, value in maps.items()}
    supports = {name: g674.to_device(value, device) for name, value in cpu_supports.items()}
    other_vocab = int(cpu_supports["TRUE"]["counts"][0])
    models = build_models(len(chars), other_vocab, args, device, seed)
    counts = {name: sum(parameter.numel() for parameter in model.parameters()) for name, model in models.items()}
    factor_reference = dict(models["TRUE"].named_parameters())
    factor_error = max(
        float((factor_reference[key] - value).abs().max())
        for name in ("TOKEN", "SHUFFLE")
        for key, value in models[name].named_parameters()
    )
    if len(set(counts.values())) != 1 or factor_error != 0.0:
        raise RuntimeError(f"budget/identity failure: {counts}, {factor_error}")
    step0 = g674.step0_audit(models, supports, len(chars), args, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = g674.train_models(models, supports, train, schedule, args, device)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    starts = np.sort(rng.choice(population, size=args.test_windows, replace=False))
    evaluation = g674.evaluate(models, supports, val, starts, args, device)
    verdict, adjudication = g674.adjudicate(evaluation, seed)
    verdict = verdict.replace("PARALLEL_TRIADIC_TOKEN", "BUDGET_REALLOCATED_TRIADIC")
    finite = bool(all(np.isfinite(list(evaluation["bpc"].values())))) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    factor = models["TRUE"]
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
            "base_layers": BASE_LAYERS,
            "factor_layers": FACTOR_LAYERS,
            "factor_adapter_width": ADAPTER_WIDTH,
            "heads": args.heads,
            "learning_rate": args.lr,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_674": g651.sha256(Path(g674.__file__)),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
        },
        "map_audit": map_audit,
        "budget_audit": {
            "parameter_counts": counts,
            "factor_parameter_identity_max_error": factor_error,
            "factor_padding_parameters": int(factor.budget_padding.numel()),
            "factor_useful_parameters": int(counts["TRUE"] - factor.budget_padding.numel()),
            "base_useful_parameters": int(counts["BASE"]),
            "step0": step0,
            "finite": finite,
        },
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Equal-total-parameter tiny full LM: dense 2-layer token baseline versus 6-layer "
            "parallel triadic arms using the embedding/head savings."
        ),
    }
    save_once(args.output, report)
    print(
        f"[675-FINAL] {verdict} "
        + " ".join(f"{name}={value['mean']:+.5f}" for name, value in adjudication["comparisons"].items()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_675_BRTL_LOCAL.json")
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
