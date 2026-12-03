#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-645: C/J/T product shortlist router for an unchanged joint head."""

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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_645_CJT_PRODUCT_ROUTER_V1"
SEED = 645_101
GROUPS = (20, 22, 29)  # shared non-Hangul zero + 19/21/28 Hangul values
KS = (32, 64, 128, 256)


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
    print(f"[645-SAVE] {path.resolve()}", flush=True)


def normalized_groups(triples: np.ndarray) -> torch.Tensor:
    result = triples.astype(np.int64, copy=True) + 1
    result[triples[:, 0] < 0] = 0
    tensor = torch.from_numpy(result)
    for role, size in enumerate(GROUPS):
        if int(tensor[:, role].min()) < 0 or int(tensor[:, role].max()) >= size:
            raise RuntimeError("component group out of range")
    return tensor


class CJTProductRouter(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.heads = nn.ModuleList([nn.Linear(hidden, groups) for groups in GROUPS])

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        value = self.norm(states.float())
        return tuple(head(value) for head in self.heads)


def copy_parameters(source: nn.Module, destination: nn.Module) -> None:
    left = source.state_dict()
    right = destination.state_dict()
    if left.keys() != right.keys():
        raise RuntimeError("router schemas differ")
    destination.load_state_dict(left, strict=True)


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def train(
    cache: g624.FrozenCache,
    routers: dict[str, CJTProductRouter],
    maps: dict[str, torch.Tensor],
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
            losses = {}
            for name, router in routers.items():
                role_targets = maps[name][targets]
                role_logits = router(states)
                losses[name] = sum(
                    F.cross_entropy(logit.reshape(-1, logit.shape[-1]), role_targets[..., role].reshape(-1))
                    for role, logit in enumerate(role_logits)
                )
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            active = int(targets.numel())
            for name, loss in losses.items():
                total[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_role_nll": {name: total[name] / seen for name in routers},
        }
        curve.append(row)
        print(
            f"[645-TRAIN {epoch}/{epochs}] TRUE={row['train_role_nll']['TRUE']:.4f} "
            f"SHUFFLE={row['train_role_nll']['SHUFFLE']:.4f}",
            flush=True,
        )
    return curve


@torch.no_grad()
def evaluate_router(
    cache: g624.FrozenCache,
    router: CJTProductRouter,
    groups: torch.Tensor,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    groups = groups.to(device)
    hangul = groups[:, 0] > 0
    hangul_count = int(hangul.sum())
    nonhangul_count = int((~hangul).sum())
    totals = {
        k: {"gold": 0, "dense_top1": 0, "count": 0}
        for k in KS
    }
    role_correct = np.zeros(3, dtype=np.int64)
    role_total = 0
    router_top1 = 0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        shape = targets.shape
        flat_targets = targets.reshape(-1)
        role_logits = router(states)
        target_roles = groups[targets]
        for role, logits in enumerate(role_logits):
            role_correct[role] += int(torch.count_nonzero(logits.argmax(-1) == target_roles[..., role]))
        role_total += int(targets.numel())
        log_prob = [F.log_softmax(logits.float(), dim=-1).reshape(-1, logits.shape[-1]) for logits in role_logits]
        score = sum(values[:, groups[:, role]] for role, values in enumerate(log_prob))
        score[:, ~hangul] = -torch.inf
        router_top1 += int(torch.count_nonzero(score.argmax(-1) == flat_targets))
        dense_top1 = base.argmax(-1).reshape(-1)
        gold_nonhangul = ~hangul[flat_targets]
        dense_nonhangul = ~hangul[dense_top1]
        for k in KS:
            active_k = min(k, hangul_count)
            chosen = torch.topk(score, active_k, dim=-1).indices
            gold_hit = gold_nonhangul | (chosen == flat_targets[:, None]).any(dim=-1)
            dense_hit = dense_nonhangul | (chosen == dense_top1[:, None]).any(dim=-1)
            totals[k]["gold"] += int(torch.count_nonzero(gold_hit))
            totals[k]["dense_top1"] += int(torch.count_nonzero(dense_hit))
            totals[k]["count"] += int(flat_targets.numel())
    result = {
        "tokens": role_total,
        "role_accuracy": [float(value / role_total) for value in role_correct],
        "router_joint_top1_accuracy": router_top1 / role_total,
        "hangul_vocab": hangul_count,
        "nonhangul_vocab": nonhangul_count,
        "by_k": {},
    }
    vocab = groups.shape[0]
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
    torch.manual_seed(SEED)
    left = CJTProductRouter(8)
    torch.manual_seed(SEED + 1)
    right = CJTProductRouter(8)
    copy_parameters(left, right)
    state_error = max(
        float((left.state_dict()[name] - right.state_dict()[name]).abs().max())
        for name in left.state_dict()
    )
    states = torch.randn(2, 3, 8)
    outputs = left(states)
    loss = sum(value.square().mean() for value in outputs)
    loss.backward()
    gradient = sum(float(parameter.grad.abs().sum()) for parameter in left.parameters() if parameter.grad is not None)
    result = {
        "schema_identity": state_error == 0.0,
        "shapes": [list(value.shape) for value in outputs],
        "finite": all(bool(torch.isfinite(value).all()) for value in outputs),
        "gradient_l1": gradient,
    }
    if not result["schema_identity"] or not result["finite"] or gradient <= 0.0:
        raise RuntimeError(f"router self-test failed: {result}")
    return result


def run(args: argparse.Namespace) -> None:
    audit = self_test()
    started = time.time()
    data = common.prepare_arena(args, SEED)
    true_triples, shuffled_triples, tuple_audit = g624.component_maps(
        data.char2idx, data.vocab, data.frequency
    )
    maps = {
        "TRUE": normalized_groups(true_triples).to(data.device),
        "SHUFFLE": normalized_groups(shuffled_triples).to(data.device),
    }
    for role in range(3):
        if not torch.equal(
            torch.bincount(maps["TRUE"][:, role], minlength=GROUPS[role]),
            torch.bincount(maps["SHUFFLE"][:, role], minlength=GROUPS[role]),
        ):
            raise RuntimeError("role group count mismatch")
    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(SEED)
    routers = {
        "TRUE": CJTProductRouter(hidden).to(data.device),
        "SHUFFLE": CJTProductRouter(hidden).to(data.device),
    }
    copy_parameters(routers["TRUE"], routers["SHUFFLE"])
    curve = train(
        data.train, routers, maps, data.device,
        args.epochs, args.train_batch_windows, args.lr,
    )
    evaluations = {
        name: evaluate_router(
            data.test, router.eval(), maps[name], data.device, args.train_batch_windows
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
    verdict = "CJT_PRODUCT_ROUTER_PROMOTE" if all(gates.values()) else "CJT_PRODUCT_ROUTER_FAIL"
    payload = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, SEED),
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "groups": list(GROUPS),
            "k_values": list(KS),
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
        "parameters_each": parameter_count(routers["TRUE"]),
        "training_curve": curve,
        "evaluation": evaluations,
        "k128_true_minus_shuffle_gold_recall": ownership,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Frozen-101 shortlist recall scout; no realized kernel speed or exact-BPC claim.",
    }
    save_once(Path(args.output), payload)
    print(
        f"[645-FINAL] {verdict} TRUE@128={true_128['gold_target_recall']:.4f} "
        f"top1={true_128['dense_top1_retention']:.4f} ownership={ownership:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_645_CJT_PRODUCT_ROUTER_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
