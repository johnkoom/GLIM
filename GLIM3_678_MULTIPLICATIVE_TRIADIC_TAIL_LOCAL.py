#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-678: low-rank multiplicative C/CJ conditioning for the 95%-exact hybrid."""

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
import GLIM3_674_PARALLEL_TRIADIC_AUTOREGRESSIVE_TOKEN_LOCAL as g674
import GLIM3_675_BUDGET_REALLOCATED_TRIADIC_LM_LOCAL as g675
import GLIM3_676_MASS_SPLIT_EXACT_TRIADIC_HYBRID_LOCAL as g676


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_678_MULTIPLICATIVE_TRIADIC_TAIL_V1"
DEFAULT_SEED = 678_101
HEAD_MASS = 0.95
RANK = 8
UTILITY_GATE = 0.09455
BILINEAR_PARAMS_PER_RANK = 2 * 64 + 19 + 21 + 19 * 21 + 28


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[678-SAVE] {path.resolve()}", flush=True)


class MultiplicativeHybridLM(g676.MassSplitHybridLM):
    def __init__(
        self, head_vocab: int, tail_other_vocab: int, seq_len: int,
        dim: int, heads: int, target_params: int,
    ) -> None:
        if dim != 64:
            raise RuntimeError("678 pre-registration requires dim=64")
        bilinear_params = RANK * BILINEAR_PARAMS_PER_RANK
        super().__init__(
            head_vocab, tail_other_vocab, seq_len, dim, heads,
            target_params - bilinear_params,
        )
        self.j_query = nn.Linear(dim, RANK, bias=False)
        self.j_context = nn.Embedding(19, RANK)
        self.j_product = nn.Linear(RANK, 21, bias=False)
        self.t_query = nn.Linear(dim, RANK, bias=False)
        self.t_context = nn.Embedding(19 * 21, RANK)
        self.t_product = nn.Linear(RANK, 28, bias=False)
        nn.init.zeros_(self.j_context.weight)
        nn.init.zeros_(self.t_context.weight)
        total = sum(parameter.numel() for parameter in self.parameters())
        if total != target_params:
            raise RuntimeError(f"multiplicative budget mismatch: {total} != {target_params}")

    def token_nll(
        self, hidden: torch.Tensor, targets: torch.Tensor,
        support: dict[str, torch.Tensor], _: bool,
    ) -> torch.Tensor:
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = targets.reshape(-1)
        branch = support["branch"][flat_y]
        loss = F.cross_entropy(
            self.branch_head(flat_h) + support["type_log_count"], branch, reduction="none"
        )
        rows = torch.nonzero(branch == 0, as_tuple=False).flatten()
        if len(rows):
            loss[rows] += F.cross_entropy(
                self.exact_head(flat_h[rows]), support["head_index"][flat_y[rows]], reduction="none"
            )
        rows = torch.nonzero(branch == 2, as_tuple=False).flatten()
        if len(rows):
            loss[rows] += F.cross_entropy(
                self.tail_other_head(flat_h[rows]), support["other_index"][flat_y[rows]], reduction="none"
            )
        rows = torch.nonzero(branch == 1, as_tuple=False).flatten()
        if len(rows):
            h = flat_h[rows]
            c, j, t = support["roles"][flat_y[rows]].unbind(dim=1)
            loss[rows] += F.cross_entropy(
                self.c_head(h) + support["c_log_count"], c, reduction="none"
            )
            j_base = self.j_head(h + self.c_condition(c))
            j_interaction = self.j_product(self.j_query(h) * self.j_context(c))
            loss[rows] += F.cross_entropy(
                j_base + j_interaction + support["cj_log_count"][c], j, reduction="none"
            )
            cj = c * 21 + j
            t_base = self.t_head(h + self.c_condition(c) + self.j_condition(j))
            t_interaction = self.t_product(self.t_query(h) * self.t_context(cj))
            t_logits = t_base + t_interaction
            loss[rows] += F.cross_entropy(
                t_logits.masked_fill(~support["cjt_valid"][c, j], -torch.inf),
                t, reduction="none",
            )
        return loss.reshape_as(targets)


def build_models(
    vocab: int, head_vocab: int, tail_other_vocab: int,
    args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, nn.Module]:
    g604.seed_all(seed + 17)
    base = g675.DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads)
    target_params = sum(parameter.numel() for parameter in base.parameters())
    g604.seed_all(seed + 29)
    additive = g676.MassSplitHybridLM(
        head_vocab, tail_other_vocab, args.seq_len, args.dim, args.heads, target_params
    )
    models: dict[str, nn.Module] = {"BASE": base, "ADDITIVE": additive}
    for name in ("TRUE", "TOKEN", "SHUFFLE"):
        g604.seed_all(seed + 29)
        models[name] = MultiplicativeHybridLM(
            head_vocab, tail_other_vocab, args.seq_len, args.dim, args.heads, target_params
        )
    for name in ("TOKEN", "SHUFFLE"):
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def adjudicate(evaluation: dict[str, Any], seed: int) -> tuple[str, dict[str, Any]]:
    windows = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in evaluation["window_bpc"].items()
    }
    true = windows["TRUE"]
    result = {
        "BASE_minus_TRUE": g647.bootstrap(windows["BASE"] - true, seed + 1),
        "ADDITIVE_minus_TRUE": g647.bootstrap(windows["ADDITIVE"] - true, seed + 2),
        "TOKEN_minus_TRUE": g647.bootstrap(windows["TOKEN"] - true, seed + 3),
        "SHUFFLE_minus_TRUE": g647.bootstrap(windows["SHUFFLE"] - true, seed + 4),
    }
    gates = {
        "utility_ge_009455_ci_positive": result["BASE_minus_TRUE"]["mean"] >= UTILITY_GATE and result["BASE_minus_TRUE"]["ci95"][0] > 0.0,
        "beats_additive_ge_002_ci_positive": result["ADDITIVE_minus_TRUE"]["mean"] >= 0.02 and result["ADDITIVE_minus_TRUE"]["ci95"][0] > 0.0,
        "token_ownership_ge_0015_ci_positive": result["TOKEN_minus_TRUE"]["mean"] >= 0.015 and result["TOKEN_minus_TRUE"]["ci95"][0] > 0.0,
        "shuffle_ownership_ge_0015_ci_positive": result["SHUFFLE_minus_TRUE"]["mean"] >= 0.015 and result["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0,
    }
    verdict = "MULTIPLICATIVE_TRIADIC_4X_PASS" if all(gates.values()) else "MULTIPLICATIVE_TRIADIC_FAIL"
    return verdict, {"comparisons": result, "gates": gates}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-678")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars))
    order = np.lexsort((np.arange(len(chars)), -frequency))
    cumulative = np.cumsum(frequency[order], dtype=np.int64) / max(int(frequency.sum()), 1)
    head_count = int(np.searchsorted(cumulative, HEAD_MASS) + 1)
    head_mask = np.zeros(len(chars), dtype=bool)
    head_mask[order[:head_count]] = True
    maps, map_audit = g676.tail_maps(chars, frequency, head_mask, seed)
    cpu_supports = {
        name: g676.hybrid_support(chars, component_map, head_mask)
        for name, component_map in maps.items()
    }
    supports = {name: g674.to_device(value, device) for name, value in cpu_supports.items()}
    supports["ADDITIVE"] = supports["TRUE"]
    counts_branch = cpu_supports["TRUE"]["counts"].tolist()
    models = build_models(
        len(chars), int(counts_branch[0]), int(counts_branch[2]), args, device, seed
    )
    counts = {name: sum(parameter.numel() for parameter in model.parameters()) for name, model in models.items()}
    reference = dict(models["TRUE"].named_parameters())
    identity_error = max(
        float((reference[key] - value).abs().max())
        for name in ("TOKEN", "SHUFFLE") for key, value in models[name].named_parameters()
    )
    if len(set(counts.values())) != 1 or identity_error != 0.0:
        raise RuntimeError(f"budget/identity failure: {counts}, {identity_error}")
    step0 = g674.step0_audit(models, supports, len(chars), args, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = g674.train_models(models, supports, train, schedule, args, device)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    starts = np.sort(rng.choice(population, size=args.test_windows, replace=False))
    evaluation = g674.evaluate(models, supports, val, starts, args, device)
    verdict, adjudication = adjudicate(evaluation, seed)
    finite = bool(all(np.isfinite(list(evaluation["bpc"].values())))) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    true_model = models["TRUE"]
    additive_model = models["ADDITIVE"]
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "head_mass": HEAD_MASS,
            "head_count": head_count,
            "head_train_mass_realized": float(cumulative[head_count - 1]),
            "rank": RANK,
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "base_layers": g675.BASE_LAYERS,
            "hybrid_layers": g676.HYBRID_LAYERS,
            "heads": args.heads,
            "learning_rate": args.lr,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_676": g651.sha256(Path(g676.__file__)),
            "reference_677": g651.sha256(args.reference_677),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
            "head_ids": g647.array_sha256(np.sort(np.flatnonzero(head_mask)).astype(np.int64)),
        },
        "map_audit": map_audit,
        "support_audit": {"branch_counts": counts_branch},
        "budget_audit": {
            "parameter_counts": counts,
            "multiplicative_identity_error": identity_error,
            "true_padding": int(true_model.budget_padding.numel()),
            "additive_padding": int(additive_model.budget_padding.numel()),
            "true_adapter_width": int(true_model.adapter_up.out_features),
            "additive_adapter_width": int(additive_model.adapter_up.out_features),
            "bilinear_parameters": RANK * BILINEAR_PARAMS_PER_RANK,
            "step0": step0,
            "finite": finite,
        },
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "One-seed fixed-95%-mass 40M full-LM scout of rank-8 multiplicative tail conditioning; "
            "requires 3-seed replication if all gates pass."
        ),
    }
    save_once(args.output, report)
    cmp = adjudication["comparisons"]
    print(
        f"[678-FINAL] {verdict} utility={cmp['BASE_minus_TRUE']['mean']:+.5f} "
        f"additive={cmp['ADDITIVE_minus_TRUE']['mean']:+.5f} "
        f"token={cmp['TOKEN_minus_TRUE']['mean']:+.5f} "
        f"shuffle={cmp['SHUFFLE_minus_TRUE']['mean']:+.5f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--reference-677", type=Path, default=ROOT / "GLIM3_677_CMF_4X_SEED677101_20260823.json")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_678_MTT_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--test-windows", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=100)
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
