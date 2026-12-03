#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-646: conditional triadic shortlist router for an unchanged joint head."""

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

import GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL as g624
import GLIM3_625_627_MATH_BRAIN_COMMON as common


EXPERIMENT = "GLIM3_646_CONDITIONAL_TRIADIC_EXACT_ROUTER_V1"
SEED = 646_101
KS = (32, 64, 128, 256)
REFERENCE_645_PARAMETERS = 36_423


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
    print(f"[646-SAVE] {path.resolve()}", flush=True)


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def copy_trainable_parameters(source: nn.Module, destination: nn.Module) -> None:
    source_parameters = dict(source.named_parameters())
    destination_parameters = dict(destination.named_parameters())
    if source_parameters.keys() != destination_parameters.keys():
        raise RuntimeError("router parameter schemas differ")
    with torch.no_grad():
        for name, value in source_parameters.items():
            destination_parameters[name].copy_(value)


def make_router(hidden: int, rank: int, triples: np.ndarray) -> g624.ContextualTriadicField:
    router = g624.ContextualTriadicField(hidden, rank, triples, "triadic")
    with torch.no_grad():
        router.scale.fill_(1.0)
    return router


def train(
    cache: g624.FrozenCache,
    routers: dict[str, g624.ContextualTriadicField],
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
) -> list[dict[str, Any]]:
    parameters = [parameter for router in routers.values() for parameter in router.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(SEED + 11)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        total = {name: 0.0 for name in routers}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            targets = cache.targets[indices].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    router.train()(states).reshape(-1, cache.logits.shape[-1]),
                    targets.reshape(-1),
                )
                for name, router in routers.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for router in routers.values():
                    router.scale.clamp_(0.05, 4.0)
            active = int(targets.numel())
            for name, loss in losses.items():
                total[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_router_bpc": {
                name: total[name] / seen / math.log(2.0) for name in routers
            },
            "scale": {
                name: float(router.scale.detach().cpu()) for name, router in routers.items()
            },
        }
        curve.append(row)
        print(
            f"[646-TRAIN {epoch}/{epochs}] TRUE={row['train_router_bpc']['TRUE']:.4f} "
            f"SHUFFLE={row['train_router_bpc']['SHUFFLE']:.4f}",
            flush=True,
        )
    return curve


@torch.no_grad()
def evaluate_router(
    cache: g624.FrozenCache,
    router: g624.ContextualTriadicField,
    triples: np.ndarray,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    hangul = torch.from_numpy(triples[:, 0] >= 0).to(device)
    hangul_count = int(hangul.sum())
    nonhangul_count = int((~hangul).sum())
    totals = {k: {"gold": 0, "dense_top1": 0, "count": 0} for k in KS}
    router_top1 = 0
    router_nll = 0.0
    tokens = 0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        score = router.eval()(states).reshape(-1, base.shape[-1])
        flat_targets = targets.reshape(-1)
        active = int(flat_targets.numel())
        router_nll += float(F.cross_entropy(score, flat_targets, reduction="sum"))
        router_top1 += int(torch.count_nonzero(score.argmax(-1) == flat_targets))
        routing_score = score.clone()
        routing_score[:, ~hangul] = -torch.inf
        dense_top1 = base.argmax(-1).reshape(-1)
        gold_nonhangul = ~hangul[flat_targets]
        dense_nonhangul = ~hangul[dense_top1]
        for k in KS:
            active_k = min(k, hangul_count)
            chosen = torch.topk(routing_score, active_k, dim=-1).indices
            gold_hit = gold_nonhangul | (chosen == flat_targets[:, None]).any(dim=-1)
            dense_hit = dense_nonhangul | (chosen == dense_top1[:, None]).any(dim=-1)
            totals[k]["gold"] += int(torch.count_nonzero(gold_hit))
            totals[k]["dense_top1"] += int(torch.count_nonzero(dense_hit))
            totals[k]["count"] += active
        tokens += active
    result = {
        "tokens": tokens,
        "router_bpc": router_nll / tokens / math.log(2.0),
        "router_joint_top1_accuracy": router_top1 / tokens,
        "hangul_vocab": hangul_count,
        "nonhangul_vocab": nonhangul_count,
        "by_k": {},
    }
    vocab = len(triples)
    for k, values in totals.items():
        candidate_count = min(k, hangul_count) + nonhangul_count
        result["by_k"][str(k)] = {
            "gold_target_recall": values["gold"] / values["count"],
            "dense_top1_retention": values["dense_top1"] / values["count"],
            "candidate_count": candidate_count,
            "candidate_fraction": candidate_count / vocab,
            "theoretical_dense_row_reduction": vocab / candidate_count,
        }
    return result


def self_test() -> dict[str, Any]:
    triples_true = np.asarray([[-1, -1, -1], [0, 0, 0], [1, 2, 3], [2, 1, 4]], dtype=np.int16)
    triples_shuffle = np.asarray([[-1, -1, -1], [2, 1, 4], [0, 0, 0], [1, 2, 3]], dtype=np.int16)
    torch.manual_seed(SEED)
    left = make_router(8, 4, triples_true)
    torch.manual_seed(SEED + 1)
    right = make_router(8, 4, triples_shuffle)
    copy_trainable_parameters(left, right)
    parameter_error = max(
        float((dict(left.named_parameters())[name] - value).abs().max())
        for name, value in right.named_parameters()
    )
    states = torch.randn(2, 3, 8)
    output = left(states)
    loss = F.cross_entropy(output.reshape(-1, 4), torch.tensor([1, 2, 3, 1, 2, 3]))
    loss.backward()
    gradients = {
        name: float(parameter.grad.abs().sum())
        for name, parameter in left.named_parameters()
        if parameter.grad is not None
    }
    result = {
        "parameter_identity": parameter_error == 0.0,
        "shape": list(output.shape),
        "finite": bool(torch.isfinite(output).all()),
        "gradient_l1": gradients,
        "ordered_interaction": left.composition == "triadic",
    }
    required = ("query.weight", "cho", "jung", "jong")
    if (
        not result["parameter_identity"]
        or not result["finite"]
        or any(gradients.get(name, 0.0) <= 0.0 for name in required)
    ):
        raise RuntimeError(f"router self-test failed: {result}")
    return result


def run(args: argparse.Namespace) -> None:
    audit = self_test()
    started = time.time()
    data = common.prepare_arena(args, SEED)
    true_triples, shuffled_triples, tuple_audit = g624.component_maps(
        data.char2idx, data.vocab, data.frequency
    )
    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(SEED)
    routers = {
        "TRUE": make_router(hidden, args.rank, true_triples).to(data.device),
        "SHUFFLE": make_router(hidden, args.rank, shuffled_triples).to(data.device),
    }
    copy_trainable_parameters(routers["TRUE"], routers["SHUFFLE"])
    if parameter_count(routers["TRUE"]) != parameter_count(routers["SHUFFLE"]):
        raise RuntimeError("TRUE and SHUFFLE parameter counts differ")
    curve = train(
        data.train, routers, data.device,
        args.epochs, args.train_batch_windows, args.lr,
    )
    triples = {"TRUE": true_triples, "SHUFFLE": shuffled_triples}
    evaluations = {
        name: evaluate_router(
            data.test, router, triples[name], data.device, args.train_batch_windows
        )
        for name, router in routers.items()
    }
    true_128 = evaluations["TRUE"]["by_k"]["128"]
    shuffle_128 = evaluations["SHUFFLE"]["by_k"]["128"]
    ownership = true_128["gold_target_recall"] - shuffle_128["gold_target_recall"]
    gates = {
        "gold_target_recall_ge_098": true_128["gold_target_recall"] >= 0.98,
        "dense_top1_retention_ge_0995": true_128["dense_top1_retention"] >= 0.995,
        "true_minus_shuffle_recall_ge_002": ownership >= 0.02,
        "candidate_fraction_le_008": true_128["candidate_fraction"] <= 0.08,
    }
    verdict = "CONDITIONAL_TRIADIC_ROUTER_PROMOTE" if all(gates.values()) else "CONDITIONAL_TRIADIC_ROUTER_FAIL"
    each_parameters = parameter_count(routers["TRUE"])
    payload = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, SEED),
            "rank": args.rank,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "composition": "ordered_triadic",
            "k_values": list(KS),
            "router_only_final_dense_logits_unchanged": True,
            "external_pretrained_weights_embeddings_teachers": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "checkpoint": common.sha256(data.checkpoint),
            "corpus": common.sha256(data.corpus),
        },
        "self_test": audit,
        "tuple_shuffle_audit": tuple_audit,
        "starts_audit": data.starts_audit,
        "parameters_each": each_parameters,
        "reference_645_parameters": REFERENCE_645_PARAMETERS,
        "parameter_ratio_vs_645": each_parameters / REFERENCE_645_PARAMETERS,
        "training_curve": curve,
        "evaluation": evaluations,
        "k128_true_minus_shuffle_gold_recall": ownership,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Frozen-101 conditional shortlist recall scout; no realized kernel speed or exact-BPC claim.",
    }
    save_once(Path(args.output), payload)
    print(
        f"[646-FINAL] {verdict} TRUE@128={true_128['gold_target_recall']:.4f} "
        f"top1={true_128['dense_top1_retention']:.4f} ownership={ownership:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_646_CONDITIONAL_TRIADIC_EXACT_ROUTER_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--rank", type=int, default=64)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
