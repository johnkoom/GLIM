#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-676: exact high-mass tokens plus triadic low-mass Hangul in one normalized LM."""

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
import GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL as g651
import GLIM3_674_PARALLEL_TRIADIC_AUTOREGRESSIVE_TOKEN_LOCAL as g674
import GLIM3_675_BUDGET_REALLOCATED_TRIADIC_LM_LOCAL as g675


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_676_MASS_SPLIT_EXACT_TRIADIC_HYBRID_V1"
ARMS = g674.ARMS
DEFAULT_SEED = 676_101
HEAD_MASS = 0.90
HYBRID_LAYERS = 5


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[676-SAVE] {path.resolve()}", flush=True)


def tail_maps(
    chars: list[str], frequency: np.ndarray, head_mask: np.ndarray, seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    vocab = len(chars)
    true = np.zeros((vocab, 3), dtype=np.int64)
    tail_hangul: list[int] = []
    for token_id, character in enumerate(chars):
        if not head_mask[token_id] and g647.is_hangul(character):
            offset = ord(character) - 0xAC00
            true[token_id] = (offset // 588 + 1, (offset % 588) // 28 + 1, offset % 28 + 1)
            tail_hangul.append(token_id)
    active = np.asarray(tail_hangul, dtype=np.int64)
    ordered = active[np.lexsort((active, frequency[active]))]
    rng = np.random.default_rng(seed + 77)
    shuffled = true.copy()
    bins: list[int] = []
    for bucket in np.array_split(ordered, 8):
        target = bucket.copy()
        rng.shuffle(target)
        donor = np.roll(target, 1)
        shuffled[target] = true[donor]
        bins.append(int(len(bucket)))
    triples = np.stack(np.meshgrid(
        np.arange(1, 20), np.arange(1, 22), np.arange(1, 29), indexing="ij"
    ), axis=-1).reshape(-1, 3)
    rng.shuffle(triples)
    token = np.zeros_like(true)
    token[active] = triples[:len(active)]
    digest = lambda rows: hashlib.sha256(
        rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))].tobytes()
    ).hexdigest()
    audit = {
        "tail_hangul_rows": int(len(active)),
        "frequency_bins": bins,
        "shuffle_moved_rate": float(np.any(true[active] != shuffled[active], axis=1).mean()),
        "true_tuple_multiset_sha256": digest(true[active]),
        "shuffle_tuple_multiset_sha256": digest(shuffled[active]),
        "token_unique_triples": int(len(np.unique(token[active], axis=0))),
        "maps_sha256": {
            "TRUE": g647.array_sha256(true),
            "TOKEN": g647.array_sha256(token),
            "SHUFFLE": g647.array_sha256(shuffled),
        },
    }
    if audit["true_tuple_multiset_sha256"] != audit["shuffle_tuple_multiset_sha256"]:
        raise RuntimeError("tail shuffle changed tuple multiset")
    if audit["shuffle_moved_rate"] < 0.95 or audit["token_unique_triples"] != len(active):
        raise RuntimeError(f"invalid tail controls: {audit}")
    return {
        "TRUE": torch.from_numpy(true),
        "TOKEN": torch.from_numpy(token),
        "SHUFFLE": torch.from_numpy(shuffled),
    }, audit


def hybrid_support(
    chars: list[str], component_map: torch.Tensor, head_mask: np.ndarray,
) -> dict[str, torch.Tensor]:
    raw = component_map.cpu().numpy().astype(np.int64, copy=False)
    roles = raw.copy()
    tail_hangul = raw[:, 0] > 0
    tail_other = ~head_mask & ~tail_hangul
    roles[tail_hangul] -= 1
    roles[~tail_hangul] = 0
    branch = np.zeros(len(chars), dtype=np.int64)
    branch[tail_hangul] = 1
    branch[tail_other] = 2
    head_index = np.full(len(chars), -1, dtype=np.int64)
    head_index[np.flatnonzero(head_mask)] = np.arange(int(head_mask.sum()))
    other_index = np.full(len(chars), -1, dtype=np.int64)
    other_index[np.flatnonzero(tail_other)] = np.arange(int(tail_other.sum()))
    c_count = np.zeros(19, dtype=np.int64)
    cj_count = np.zeros((19, 21), dtype=np.int64)
    cjt_valid = np.zeros((19, 21, 28), dtype=bool)
    for c, j, t in roles[tail_hangul]:
        c_count[c] += 1
        cj_count[c, j] += 1
        if cjt_valid[c, j, t]:
            raise RuntimeError("duplicate tail triple")
        cjt_valid[c, j, t] = True
    if np.any(c_count == 0):
        raise RuntimeError("tail map has empty initial branch")
    counts = np.asarray([head_mask.sum(), tail_hangul.sum(), tail_other.sum()], dtype=np.int64)
    if np.any(counts == 0) or int(counts.sum()) != len(chars):
        raise RuntimeError(f"invalid branch counts: {counts}")
    return {
        "roles": torch.from_numpy(roles),
        "hangul": torch.from_numpy(tail_hangul),
        "tail_other": torch.from_numpy(tail_other),
        "branch": torch.from_numpy(branch),
        "head_index": torch.from_numpy(head_index),
        "other_index": torch.from_numpy(other_index),
        "type_log_count": torch.log(torch.from_numpy(counts.astype(np.float32))),
        "c_log_count": torch.log(torch.from_numpy(c_count.astype(np.float32))),
        "cj_log_count": torch.where(
            torch.from_numpy(cj_count) > 0,
            torch.log(torch.from_numpy(cj_count.astype(np.float32)).clamp_min(1.0)),
            torch.full((19, 21), -torch.inf),
        ),
        "cjt_valid": torch.from_numpy(cjt_valid),
        "counts": torch.from_numpy(counts),
    }


class MassSplitHybridLM(nn.Module):
    def __init__(
        self, head_vocab: int, tail_other_vocab: int, seq_len: int,
        dim: int, heads: int, target_params: int,
    ) -> None:
        super().__init__()
        self.head_embedding = nn.Embedding(head_vocab, dim)
        self.tail_other_embedding = nn.Embedding(tail_other_vocab, dim)
        self.c_input = nn.Embedding(19, dim)
        self.j_input = nn.Embedding(21, dim)
        self.t_input = nn.Embedding(28, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(HYBRID_LAYERS)])
        self.norm = nn.LayerNorm(dim)
        self.branch_head = nn.Linear(dim, 3)
        self.exact_head = nn.Linear(dim, head_vocab)
        self.tail_other_head = nn.Linear(dim, tail_other_vocab)
        self.c_head = nn.Linear(dim, 19)
        self.j_head = nn.Linear(dim, 21)
        self.t_head = nn.Linear(dim, 28)
        self.c_condition = nn.Embedding(19, dim)
        self.j_condition = nn.Embedding(21, dim)
        for module in (
            self.branch_head, self.exact_head, self.tail_other_head,
            self.c_head, self.j_head, self.t_head,
        ):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.c_condition.weight)
        nn.init.zeros_(self.j_condition.weight)
        core = sum(parameter.numel() for parameter in self.parameters())
        available = target_params - core
        width = max((available - dim) // (2 * dim + 1), 1)
        self.adapter_up = nn.Linear(dim, width)
        self.adapter_down = nn.Linear(width, dim)
        nn.init.zeros_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        used = sum(parameter.numel() for parameter in self.parameters())
        if used > target_params:
            raise RuntimeError(f"hybrid core exceeds budget: {used} > {target_params}")
        self.budget_padding = nn.Parameter(torch.zeros(target_params - used))

    def hidden(
        self, ids: torch.Tensor, support: dict[str, torch.Tensor], _: bool,
    ) -> torch.Tensor:
        branch = support["branch"][ids]
        head = self.head_embedding(support["head_index"][ids].clamp_min(0))
        other = self.tail_other_embedding(support["other_index"][ids].clamp_min(0))
        roles = support["roles"][ids]
        structural = self.c_input(roles[..., 0]) + self.j_input(roles[..., 1]) + self.t_input(roles[..., 2])
        value = torch.where((branch == 1).unsqueeze(-1), structural, head)
        value = torch.where((branch == 2).unsqueeze(-1), other, value)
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
            loss[rows] += F.cross_entropy(self.c_head(h) + support["c_log_count"], c, reduction="none")
            loss[rows] += F.cross_entropy(
                self.j_head(h + self.c_condition(c)) + support["cj_log_count"][c], j, reduction="none"
            )
            valid_t = support["cjt_valid"][c, j]
            t_logits = self.t_head(h + self.c_condition(c) + self.j_condition(j))
            loss[rows] += F.cross_entropy(t_logits.masked_fill(~valid_t, -torch.inf), t, reduction="none")
        return loss.reshape_as(targets)


def build_models(
    vocab: int, head_vocab: int, tail_other_vocab: int,
    args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, nn.Module]:
    g604.seed_all(seed + 17)
    base = g675.DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads)
    target_params = sum(parameter.numel() for parameter in base.parameters())
    models: dict[str, nn.Module] = {"BASE": base}
    for name in ARMS[1:]:
        g604.seed_all(seed + 29)
        models[name] = MassSplitHybridLM(
            head_vocab, tail_other_vocab, args.seq_len, args.dim,
            args.heads, target_params,
        )
    for name in ("TOKEN", "SHUFFLE"):
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-676")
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
    maps, map_audit = tail_maps(chars, frequency, head_mask, seed)
    cpu_supports = {
        name: hybrid_support(chars, component_map, head_mask)
        for name, component_map in maps.items()
    }
    supports = {name: g674.to_device(value, device) for name, value in cpu_supports.items()}
    branch_counts = cpu_supports["TRUE"]["counts"].numpy()
    models = build_models(
        len(chars), int(branch_counts[0]), int(branch_counts[2]), args, device, seed
    )
    counts = {name: sum(parameter.numel() for parameter in model.parameters()) for name, model in models.items()}
    reference = dict(models["TRUE"].named_parameters())
    factor_error = max(
        float((reference[key] - value).abs().max())
        for name in ("TOKEN", "SHUFFLE") for key, value in models[name].named_parameters()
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
    verdict = verdict.replace("PARALLEL_TRIADIC_TOKEN", "MASS_SPLIT_TRIADIC")
    finite = bool(all(np.isfinite(list(evaluation["bpc"].values())))) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    hybrid = models["TRUE"]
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
            "base_layers": g675.BASE_LAYERS,
            "hybrid_layers": HYBRID_LAYERS,
            "hybrid_adapter_width": int(hybrid.adapter_up.out_features),
            "head_train_mass_target": HEAD_MASS,
            "head_train_mass_realized": float(cumulative[head_count - 1]),
            "heads": args.heads,
            "learning_rate": args.lr,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_674": g651.sha256(Path(g674.__file__)),
            "dependency_675": g651.sha256(Path(g675.__file__)),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
            "head_ids": g647.array_sha256(np.sort(np.flatnonzero(head_mask)).astype(np.int64)),
        },
        "map_audit": map_audit,
        "split_audit": {
            "branch_counts_head_tail_hangul_tail_other": branch_counts.tolist(),
            "head_count": head_count,
            "head_selection_uses_validation_or_losses": False,
        },
        "budget_audit": {
            "parameter_counts": counts,
            "hybrid_parameter_identity_max_error": factor_error,
            "hybrid_padding_parameters": int(hybrid.budget_padding.numel()),
            "hybrid_useful_parameters": int(counts["TRUE"] - hybrid.budget_padding.numel()),
            "base_useful_parameters": int(counts["BASE"]),
            "step0": step0,
            "finite": finite,
        },
        "training_curve": curve,
        "evaluation": evaluation,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Equal-total-parameter tiny full LM with frequency-only 90%-mass exact branch and "
            "exact-normalized triadic tail; one temporal step per character."
        ),
    }
    save_once(args.output, report)
    print(
        f"[676-FINAL] {verdict} "
        + " ".join(f"{name}={value['mean']:+.5f}" for name, value in adjudication["comparisons"].items()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_676_MSETH_LOCAL.json")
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
