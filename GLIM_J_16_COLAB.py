#!/usr/bin/env python3
"""GLIM-J16: cumulative ordinal head for competition-required integer scores.

Experiment card
---------------
Question:
    Can a cumulative ordinal readout reduce J15's continuous-to-integer loss
    under true leave-one-prompt-out evaluation?
Invariant:
    J15 frozen GLIM+J08 fused inputs, fold-only rule normalization, nine LOPO
    folds, hidden width, dropout, optimizer, epoch budget, seed, and metrics.
Single change:
    Replace each sigmoid scalar score head plus validation-fitted thresholds
    with four ordered cumulative boundaries trained from soft cumulative human
    targets. Integer output is 1 plus the number of positive boundary logits.
Control:
    J15 aligned-fusion OOF predictions.
Pre-registered gate:
    Integer joint gain >= 0.010, neither RMSE nor Spearman regresses by more
    than 0.005, and at least 6/9 held-out prompts improve.
Claim boundary:
    This tests one integer readout on the fixed J15 representation. It does not
    establish a hidden-test or general GLIM language-model improvement.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from GLIM_J_00_COLAB import (
    compute_metrics,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file


CODE_VERSION = "GLIM_J_16"
DOMAINS = ("content", "organization", "expression")
ORDINAL_BOUNDARIES = (1.0, 2.0, 3.0, 4.0)


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


class CumulativeAxisHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        inner = max(32, hidden // 2)
        self.location = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, 1),
        )
        self.cutpoint_base = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        gap_raw = math.log(math.expm1(1.0))
        self.cutpoint_gap_raw = nn.Parameter(
            torch.full((3,), gap_raw, dtype=torch.float32)
        )

    def cutpoints(self) -> torch.Tensor:
        gaps = F.softplus(self.cutpoint_gap_raw)
        offsets = torch.cat(
            [
                torch.zeros(1, dtype=gaps.dtype, device=gaps.device),
                torch.cumsum(gaps, dim=0),
            ]
        )
        return self.cutpoint_base + offsets

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        location = self.location(features)
        return location - self.cutpoints().unsqueeze(0)


class CumulativeOrdinalHeads(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                domain: CumulativeAxisHead(input_dim, hidden, dropout)
                for domain in DOMAINS
            }
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.heads[domain](features) for domain in DOMAINS], dim=1
        )

    @staticmethod
    def expected_scores(logits: torch.Tensor) -> torch.Tensor:
        return 1.0 + torch.sigmoid(logits).sum(dim=-1)

    @staticmethod
    def integer_scores(logits: torch.Tensor) -> torch.Tensor:
        return 1 + (logits >= 0.0).sum(dim=-1)

    def cutpoint_values(self) -> dict[str, list[float]]:
        return {
            domain: self.heads[domain].cutpoints().detach().cpu().tolist()
            for domain in DOMAINS
        }


def soft_cumulative_targets(targets: torch.Tensor) -> torch.Tensor:
    boundaries = torch.tensor(
        ORDINAL_BOUNDARIES, dtype=targets.dtype, device=targets.device
    )
    return (targets.unsqueeze(-1) - boundaries).clamp(0.0, 1.0)


@torch.no_grad()
def predict(
    model: CumulativeOrdinalHeads,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    tensor = torch.from_numpy(features.astype(np.float32, copy=False))
    expected = []
    integer = []
    for start in range(0, len(tensor), batch_size):
        logits = model(tensor[start : start + batch_size].to(device))
        expected.append(model.expected_scores(logits).float().cpu())
        integer.append(model.integer_scores(logits).long().cpu())
    return torch.cat(expected).numpy(), torch.cat(integer).numpy()


def train_fold(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    inner_features: np.ndarray,
    inner_targets: np.ndarray,
    outer_features: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    set_seed(args.seed)
    device = torch.device(args.head_device)
    model = CumulativeOrdinalHeads(
        train_features.shape[1], args.hidden, args.dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    dataset = TensorDataset(
        torch.from_numpy(train_features.astype(np.float32, copy=False)),
        torch.from_numpy(train_targets.astype(np.float32, copy=False)),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
    )
    best_proxy = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        ordinal_loss_total = 0.0
        rank_loss_total = 0.0
        steps = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(feature_batch)
            expected = model.expected_scores(logits)
            ordinal_loss = F.binary_cross_entropy_with_logits(
                logits, soft_cumulative_targets(target_batch)
            )
            rank_loss = pairwise_rank_loss(
                expected, target_batch, args.rank_minimum_gap
            )
            loss = ordinal_loss + args.rank_lambda * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            total_loss += float(loss.item())
            ordinal_loss_total += float(ordinal_loss.item())
            rank_loss_total += float(rank_loss.item())
            steps += 1
        inner_continuous, inner_integer = predict(model, inner_features, device)
        metrics = compute_metrics(inner_targets, inner_integer)
        history.append(
            {
                "epoch": epoch,
                "loss": total_loss / max(steps, 1),
                "ordinal_loss": ordinal_loss_total / max(steps, 1),
                "rank_loss": rank_loss_total / max(steps, 1),
                "inner_continuous": compute_metrics(inner_targets, inner_continuous),
                "inner_integer": metrics,
                "cutpoints": model.cutpoint_values(),
            }
        )
        if metrics["joint_proxy"] < best_proxy:
            best_proxy = metrics["joint_proxy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise AssertionError("ordinal fold selected no checkpoint")
    model.load_state_dict(best_state)
    outer_continuous, outer_integer = predict(model, outer_features, device)
    return {
        "best_epoch": best_epoch,
        "outer_continuous": outer_continuous,
        "outer_integer": outer_integer,
        "cutpoints": model.cutpoint_values(),
        "history": history,
    }


def standardize_rules(
    train_rules: np.ndarray,
    val_rules: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_rules[train_mask].mean(axis=0)
    scale = train_rules[train_mask].std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (
        (train_rules[train_mask] - mean) / scale,
        (val_rules - mean) / scale,
        mean,
        scale,
    )


def prompt_comparison(
    targets: np.ndarray,
    groups: np.ndarray,
    prompt_groups: Sequence[str],
    candidate: np.ndarray,
    control: np.ndarray,
) -> tuple[list[dict], int]:
    rows = []
    wins = 0
    for heldout in prompt_groups:
        mask = groups == heldout
        candidate_metrics = compute_metrics(targets[mask], candidate[mask])
        control_metrics = compute_metrics(targets[mask], control[mask])
        gain = control_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
        improved = gain > 0.0
        wins += int(improved)
        rows.append(
            {
                "heldout_prompt": heldout,
                "candidate": candidate_metrics,
                "control": control_metrics,
                "joint_gain": gain,
                "candidate_improved": improved,
            }
        )
    return rows, wins


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j12 = np.load(args.j12_feature_cache)
    j15a = np.load(args.j15a_feature_cache)
    j15 = np.load(args.j15_predictions)

    glim_train = j12["train_features"].astype(np.float32, copy=False)
    train_targets = j12["train_targets"].astype(np.float32, copy=False)
    train_groups = j12["train_groups"].astype(str)
    glim_val = j12["val_features"].astype(np.float32, copy=False)
    val_targets = j12["val_targets"].astype(np.float32, copy=False)
    val_groups = j12["val_groups"].astype(str)
    train_rules = j15a["train_features"].astype(np.float32, copy=False)
    val_rules = j15a["val_features"].astype(np.float32, copy=False)
    feature_names = tuple(j15a["feature_names"].astype(str).tolist())
    if feature_names != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")
    if not np.allclose(train_targets, j15a["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("train target order mismatch")
    if not np.allclose(val_targets, j15a["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("validation target order mismatch")
    if not np.array_equal(train_groups, j15a["train_groups"].astype(str)):
        raise AssertionError("train prompt order mismatch")
    if not np.array_equal(val_groups, j15a["val_groups"].astype(str)):
        raise AssertionError("validation prompt order mismatch")
    if not np.allclose(val_targets, j15["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("J15 target order mismatch")
    if not np.array_equal(val_groups, j15["val_groups"].astype(str)):
        raise AssertionError("J15 prompt order mismatch")

    control_continuous = j15["aligned_continuous"].astype(np.float64)
    control_integer = j15["aligned_integer"].astype(np.int64)
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    candidate_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    candidate_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    for fold_index, heldout in enumerate(prompt_groups, start=1):
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        standardized_train, standardized_val, rule_mean, rule_scale = standardize_rules(
            train_rules, val_rules, train_mask
        )
        fused_train = np.concatenate(
            [glim_train[train_mask], standardized_train], axis=1
        ).astype(np.float32, copy=False)
        fused_inner = np.concatenate(
            [glim_val[inner_mask], standardized_val[inner_mask]], axis=1
        ).astype(np.float32, copy=False)
        fused_outer = np.concatenate(
            [glim_val[outer_mask], standardized_val[outer_mask]], axis=1
        ).astype(np.float32, copy=False)
        result = train_fold(
            fused_train,
            train_targets[train_mask],
            fused_inner,
            val_targets[inner_mask],
            fused_outer,
            args,
        )
        candidate_continuous[outer_mask] = result["outer_continuous"]
        candidate_integer[outer_mask] = result["outer_integer"]
        metrics = {
            "continuous": compute_metrics(
                val_targets[outer_mask], result["outer_continuous"]
            ),
            "integer": compute_metrics(
                val_targets[outer_mask], result["outer_integer"]
            ),
        }
        folds.append(
            {
                "fold": fold_index,
                "heldout_prompt": heldout,
                "train_examples": int(train_mask.sum()),
                "inner_validation_examples": int(inner_mask.sum()),
                "outer_test_examples": int(outer_mask.sum()),
                "best_epoch": result["best_epoch"],
                "cutpoints": result["cutpoints"],
                "metrics": metrics,
                "rule_standardization": {
                    "mean": rule_mean.tolist(),
                    "scale": rule_scale.tolist(),
                },
                "history": result["history"],
            }
        )
        print(
            json.dumps(
                {
                    "heldout": heldout,
                    "fold": fold_index,
                    "best_epoch": result["best_epoch"],
                    "integer": metrics["integer"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if np.isnan(candidate_continuous).any():
        raise AssertionError("ordinal OOF predictions are incomplete")

    metrics = {
        "j15_control": {
            "continuous": compute_metrics(val_targets, control_continuous),
            "integer": compute_metrics(val_targets, control_integer),
        },
        "j16_ordinal": {
            "continuous": compute_metrics(val_targets, candidate_continuous),
            "integer": compute_metrics(val_targets, candidate_integer),
        },
    }
    control_metrics = metrics["j15_control"]["integer"]
    candidate_metrics = metrics["j16_ordinal"]["integer"]
    joint_gain = control_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    rmse_regression = candidate_metrics["mean_rmse"] - control_metrics["mean_rmse"]
    spearman_regression = (
        control_metrics["mean_spearman"] - candidate_metrics["mean_spearman"]
    )
    by_prompt, prompt_wins = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        control_integer,
    )
    checks = {
        "joint_gain_at_least_0.010": joint_gain >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression
        <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression
        <= args.maximum_metric_regression,
        "prompt_wins_at_least_6": prompt_wins >= args.minimum_prompt_wins,
    }
    passed = all(checks.values())

    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Can a cumulative ordinal readout reduce J15's integer loss "
                "under true prompt holdout?"
            ),
            "invariant": (
                "J15 fused inputs, fold normalization, nine LOPO folds, hidden "
                "width, dropout, optimizer, epoch budget, seed, and metrics."
            ),
            "single_change": (
                "Four ordered cumulative boundaries per axis replace scalar "
                "sigmoid scores plus validation-fitted thresholds."
            ),
            "control": "Recorded J15 aligned-fusion OOF predictions.",
            "claim_boundary": (
                "One fixed-representation integer readout audit; no hidden-test "
                "or general language-model claim."
            ),
        },
        "competition_constraint": {
            "requirement": "All scores must be integers from 1 to 5.",
            "source": (
                "Task specification appendix 9-1, page 5, participant-provided PDF."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "j15a_feature_cache_sha256": sha256_file(args.j15a_feature_cache),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "glim_feature_dim": int(glim_train.shape[1]),
            "rule_feature_dim": int(train_rules.shape[1]),
            "fused_feature_dim": int(glim_train.shape[1] + train_rules.shape[1]),
            "feature_names": list(FEATURE_NAMES),
            "ordinal_boundaries": list(ORDINAL_BOUNDARIES),
            "hidden": args.hidden,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "rank_lambda": args.rank_lambda,
            "rank_minimum_gap": args.rank_minimum_gap,
            "train_batch_size": args.train_batch_size,
            "head_device": args.head_device,
            "seed": args.seed,
        },
        "metrics": metrics,
        "folds": folds,
        "comparison": {
            "joint_gain": joint_gain,
            "rmse_regression": rmse_regression,
            "spearman_regression": spearman_regression,
            "prompt_wins": prompt_wins,
            "by_prompt": by_prompt,
        },
        "gate": {
            "thresholds": {
                "minimum_joint_gain": args.minimum_joint_gain,
                "maximum_metric_regression": args.maximum_metric_regression,
                "minimum_prompt_wins": args.minimum_prompt_wins,
            },
            "checks": checks,
            "passed": passed,
            "verdict": (
                "CUMULATIVE_ORDINAL_HEAD_PROMOTED"
                if passed
                else "CUMULATIVE_ORDINAL_HEAD_REJECTED"
            ),
            "next": (
                "Promote J16 as the integer scorer for J17."
                if passed
                else "Retain J15; count one failed successor after J15 promotion."
            ),
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j15_continuous": control_continuous[index].tolist(),
            "j15_integer": control_integer[index].tolist(),
            "j16_continuous": candidate_continuous[index].tolist(),
            "j16_integer": candidate_integer[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    np.savez_compressed(
        output_dir / "glim_j_16_ordinal_predictions.npz",
        val_targets=val_targets,
        val_groups=val_groups,
        j15_continuous=control_continuous,
        j15_integer=control_integer,
        j16_continuous=candidate_continuous,
        j16_integer=candidate_integer,
    )
    audit_path = output_dir / "glim_j_16_ordinal_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_16_ordinal_predictions.json")
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "metrics": metrics,
                "comparison": report["comparison"],
                "gate": report["gate"],
                "output": str(audit_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--j12-feature-cache", required=True)
    audit.add_argument("--j15a-feature-cache", required=True)
    audit.add_argument("--j15-predictions", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--head-device", default="cuda")
    audit.add_argument("--train-batch-size", type=int, default=32)
    audit.add_argument("--epochs", type=int, default=12)
    audit.add_argument("--head-lr", type=float, default=1e-3)
    audit.add_argument("--weight-decay", type=float, default=0.01)
    audit.add_argument("--rank-lambda", type=float, default=0.05)
    audit.add_argument("--rank-minimum-gap", type=float, default=0.5)
    audit.add_argument("--max-grad-norm", type=float, default=1.0)
    audit.add_argument("--hidden", type=int, default=512)
    audit.add_argument("--dropout", type=float, default=0.1)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
