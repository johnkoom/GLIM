#!/usr/bin/env python3
"""GLIM-J24: direct pair-comparison auxiliary learning for a single-item scorer.

Experiment card
---------------
Question:
    Does directly supervising which of two essays is better improve the shared
    scalar-scoring representation and prompt-held-out rank discrimination?
Invariant:
    Frozen J06 combined representation, J20 25 rules, scalar ScoreHead weights
    and initialization order, MSE plus existing scalar pairwise-rank loss,
    training budget, nine LOPO folds, thresholds, seed and metrics.
Single change:
    Add a per-domain linear pair classifier over differences between the two
    scalar-head hidden representations, weighted by a fixed 0.05 auxiliary loss.
    Serving still scores exactly one essay and never requires a reference essay.
Matched controls:
    Re-run the identical augmented architecture with auxiliary weight zero, and
    with the same selected training pairs but cyclically shuffled preference
    directions at the fixed 0.05 weight.
Pre-registered gate:
    Integer joint gain over the zero-auxiliary baseline >=0.010; RMSE/Spearman
    regression <=0.005; >=6/9 prompt wins; shuffled-label gain >=0.010; and
    >=6/9 wins over the shuffled-label control.
Claim boundary:
    A pass validates this scorer-training auxiliary only. It does not make pair
    inputs part of serving and does not establish a general ranking result.
"""

from __future__ import annotations

import argparse
import copy
import json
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
    DOMAINS,
    ScoreHead,
    apply_thresholds,
    compute_metrics,
    fit_thresholds,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_15A_COLAB import FEATURE_NAMES, extract_j08_features, sha256_file
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison, standardized_rules


CODE_VERSION = "GLIM_J_24_PAIR_AUXILIARY"


class PairAuxiliaryScoreHeads(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        # Instantiate all scalar heads first so their initialization is exactly
        # the same as the J20/CachedScoreHeads ModuleDict construction order.
        self.score_heads = nn.ModuleDict({
            domain: ScoreHead(input_dim, hidden, dropout) for domain in DOMAINS
        })
        inner = max(32, hidden // 2)
        self.pair_heads = nn.ModuleDict({
            domain: nn.Linear(inner, 1, bias=False) for domain in DOMAINS
        })

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            self.score_heads[domain](features) for domain in DOMAINS
        ], dim=-1)

    def scores_and_latents(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        scores = []
        latents = {}
        for domain in DOMAINS:
            head = self.score_heads[domain]
            latent = head.net[:-1](features)
            logit = head.net[-1](latent).squeeze(-1)
            scores.append(1.0 + 4.0 * torch.sigmoid(logit))
            latents[domain] = latent
        return torch.stack(scores, dim=-1), latents


def direct_pair_loss(
    model: PairAuxiliaryScoreHeads,
    latents: dict[str, torch.Tensor],
    targets: torch.Tensor,
    minimum_gap: float,
    label_mode: str,
) -> tuple[torch.Tensor, int]:
    losses = []
    pair_count = 0
    for domain_index, domain in enumerate(DOMAINS):
        target = targets[:, domain_index]
        difference = target[:, None] - target[None, :]
        upper = torch.triu(
            torch.ones_like(difference, dtype=torch.bool), diagonal=1
        )
        selected = upper & (difference.abs() >= minimum_gap)
        if not selected.any():
            continue
        left, right = selected.nonzero(as_tuple=True)
        direction = difference[left, right].sign()
        if label_mode == "cyclic_shuffle":
            direction = direction.roll(1)
        elif label_mode != "correct":
            raise ValueError(f"unknown pair label mode: {label_mode}")
        latent_difference = latents[domain][left] - latents[domain][right]
        logits = model.pair_heads[domain](latent_difference).squeeze(-1)
        losses.append(F.softplus(-direction * logits).mean())
        pair_count += int(len(left))
    if not losses:
        return targets.sum() * 0.0, 0
    return torch.stack(losses).mean(), pair_count


@torch.no_grad()
def predict(
    model: PairAuxiliaryScoreHeads,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(features.astype(np.float32, copy=False))
    outputs = []
    for start in range(0, len(tensor), batch_size):
        outputs.append(model(tensor[start:start + batch_size].to(device)))
    return torch.cat(outputs).float().cpu().numpy()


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
    model = PairAuxiliaryScoreHeads(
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
    best_thresholds = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "score": 0.0, "rank": 0.0, "pair": 0.0}
        pair_count = 0
        steps = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.pair_lambda > 0:
                prediction, latents = model.scores_and_latents(feature_batch)
                pair_loss, selected_pairs = direct_pair_loss(
                    model,
                    latents,
                    target_batch,
                    args.pair_minimum_gap,
                    args.pair_label_mode,
                )
            else:
                prediction = model(feature_batch)
                pair_loss = prediction.sum() * 0.0
                selected_pairs = 0
            score_loss = F.mse_loss(prediction, target_batch)
            rank_loss = pairwise_rank_loss(
                prediction, target_batch, args.rank_minimum_gap
            )
            loss = (
                score_loss
                + args.rank_lambda * rank_loss
                + args.pair_lambda * pair_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            totals["loss"] += float(loss.item())
            totals["score"] += float(score_loss.item())
            totals["rank"] += float(rank_loss.item())
            totals["pair"] += float(pair_loss.item())
            pair_count += selected_pairs
            steps += 1
        inner_prediction = predict(model, inner_features, device)
        thresholds = fit_thresholds(inner_targets, inner_prediction)
        integer = apply_thresholds(inner_prediction, thresholds)
        metrics = compute_metrics(inner_targets, integer)
        history.append({
            "epoch": epoch,
            "loss": totals["loss"] / max(steps, 1),
            "score_loss": totals["score"] / max(steps, 1),
            "scalar_rank_loss": totals["rank"] / max(steps, 1),
            "direct_pair_loss": totals["pair"] / max(steps, 1),
            "selected_pairs": pair_count,
            "inner_integer": metrics,
        })
        if metrics["joint_proxy"] < best_proxy:
            best_proxy = metrics["joint_proxy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = thresholds.copy()
    if best_state is None or best_thresholds is None:
        raise AssertionError("J24 fold selected no checkpoint")
    model.load_state_dict(best_state)
    outer_continuous = predict(model, outer_features, device)
    outer_integer = apply_thresholds(outer_continuous, best_thresholds)
    return {
        "best_epoch": best_epoch,
        "thresholds": best_thresholds,
        "outer_continuous": outer_continuous,
        "outer_integer": outer_integer,
        "history": history,
    }


def run_lopo(
    glim_train: np.ndarray,
    train_targets: np.ndarray,
    train_groups: np.ndarray,
    glim_val: np.ndarray,
    val_targets: np.ndarray,
    val_groups: np.ndarray,
    train_rules: np.ndarray,
    val_rules: np.ndarray,
    prompt_groups: Sequence[str],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    for fold_index, heldout in enumerate(prompt_groups, start=1):
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        standardized_train, standardized_val, rule_mean, rule_scale = standardized_rules(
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
        continuous[outer_mask] = result["outer_continuous"]
        integer[outer_mask] = result["outer_integer"]
        fold_metrics = {
            "continuous": compute_metrics(val_targets[outer_mask], result["outer_continuous"]),
            "integer": compute_metrics(val_targets[outer_mask], result["outer_integer"]),
        }
        folds.append({
            "fold": fold_index,
            "heldout_prompt": heldout,
            "train_examples": int(train_mask.sum()),
            "inner_validation_examples": int(inner_mask.sum()),
            "outer_test_examples": int(outer_mask.sum()),
            "best_epoch": int(result["best_epoch"]),
            "thresholds": result["thresholds"].tolist(),
            "metrics": fold_metrics,
            "rule_standardization": {
                "mean": rule_mean.tolist(), "scale": rule_scale.tolist()
            },
            "history": result["history"],
        })
        print(json.dumps({
            "branch": args.active_branch,
            "heldout": heldout,
            "fold": fold_index,
            "best_epoch": result["best_epoch"],
            "integer": fold_metrics["integer"],
        }, ensure_ascii=False), flush=True)
    if np.isnan(continuous).any():
        raise AssertionError("J24 OOF predictions incomplete")
    return continuous, integer, folds


def branch_metrics(targets, continuous, integer) -> dict:
    return {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.j12_feature_cache)
    required = {
        "train_features", "train_targets", "train_groups",
        "val_features", "val_targets", "val_groups",
    }
    if not required.issubset(cache.files):
        raise AssertionError("J12 cache fields missing")
    glim_train = cache["train_features"].astype(np.float32, copy=False)
    train_targets = cache["train_targets"].astype(np.float32, copy=False)
    train_groups = cache["train_groups"].astype(str)
    glim_val = cache["val_features"].astype(np.float32, copy=False)
    val_targets = cache["val_targets"].astype(np.float32, copy=False)
    val_groups = cache["val_groups"].astype(str)
    with open(args.train_data, "r", encoding="utf-8-sig") as handle:
        train_rows = [json.loads(line) for line in handle if line.strip()]
    with open(args.validation_data, "r", encoding="utf-8-sig") as handle:
        val_rows = [json.loads(line) for line in handle if line.strip()]
    base_train = np.stack([
        extract_j08_features(str(row.get("essay_text", row.get("essay", ""))))
        for row in train_rows
    ]).astype(np.float32)
    base_val = np.stack([
        extract_j08_features(str(row.get("essay_text", row.get("essay", ""))))
        for row in val_rows
    ]).astype(np.float32)
    if base_train.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule schema changed")
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt-group count")

    args.active_branch = "j20_matched_zero_pair_auxiliary"
    args.pair_lambda = 0.0
    args.pair_label_mode = "correct"
    base_continuous, base_integer, base_folds = run_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )
    args.active_branch = "j24_correct_pair_auxiliary"
    args.pair_lambda = args.fixed_pair_lambda
    args.pair_label_mode = "correct"
    candidate_continuous, candidate_integer, candidate_folds = run_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )
    args.active_branch = "j24_matched_shuffled_pair_labels"
    args.pair_lambda = args.fixed_pair_lambda
    args.pair_label_mode = "cyclic_shuffle"
    control_continuous, control_integer, control_folds = run_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )

    metrics = {
        "j20_matched_zero_pair_auxiliary": branch_metrics(val_targets, base_continuous, base_integer),
        "j24_correct_pair_auxiliary": branch_metrics(val_targets, candidate_continuous, candidate_integer),
        "j24_matched_shuffled_pair_labels": branch_metrics(val_targets, control_continuous, control_integer),
    }
    baseline = metrics["j20_matched_zero_pair_auxiliary"]["integer"]
    candidate = metrics["j24_correct_pair_auxiliary"]["integer"]
    control = metrics["j24_matched_shuffled_pair_labels"]["integer"]
    joint_gain = baseline["joint_proxy"] - candidate["joint_proxy"]
    control_gain = control["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    versus_baseline, wins = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, base_integer
    )
    versus_control, control_wins = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, control_integer
    )
    checks = {
        "zero_auxiliary_baseline_reproduces_j20_rmse": abs(baseline["mean_rmse"] - args.expected_j20_rmse) <= args.reproduction_tolerance,
        "zero_auxiliary_baseline_reproduces_j20_spearman": abs(baseline["mean_spearman"] - args.expected_j20_spearman) <= args.reproduction_tolerance,
        "joint_gain_over_j20_at_least_0.010": joint_gain >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_j20_at_least_6": wins >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_pair_control_at_least_0.010": control_gain >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_pair_control_at_least_6": control_wins >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does direct pair-comparison supervision improve single-item prompt-held-out scoring?",
            "invariant": "Frozen J06 plus J20 rules and scalar head, existing losses, head budget, nine LOPO folds.",
            "single_change": "Add a 0.05 direct pair-classification auxiliary on shared scalar-head latents.",
            "matched_controls": "Same architecture with zero auxiliary and with cyclically shuffled pair labels.",
            "serving_contract": "One essay per request; pair head is training-only.",
            "claim_boundary": "A pass is scorer-training evidence only.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "input_dim": int(glim_train.shape[1] + base_train.shape[1]),
            "fixed_pair_lambda": args.fixed_pair_lambda,
            "pair_minimum_gap": args.pair_minimum_gap,
            "head": {
                "hidden": args.hidden, "dropout": args.dropout,
                "epochs": args.epochs, "head_lr": args.head_lr,
                "weight_decay": args.weight_decay,
                "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "train_batch_size": args.train_batch_size,
                "head_device": args.head_device, "seed": args.seed,
            },
        },
        "metrics": metrics,
        "folds": {
            "j20_matched_zero_pair_auxiliary": base_folds,
            "j24_correct_pair_auxiliary": candidate_folds,
            "j24_matched_shuffled_pair_labels": control_folds,
        },
        "comparison": {
            "joint_gain_over_j20": joint_gain,
            "rmse_regression_vs_j20": rmse_regression,
            "spearman_regression_vs_j20": spearman_regression,
            "prompt_wins_over_j20": wins,
            "versus_j20_by_prompt": versus_baseline,
            "joint_gain_over_shuffled_pair_control": control_gain,
            "prompt_wins_over_shuffled_pair_control": control_wins,
            "versus_shuffled_pair_control_by_prompt": versus_control,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "J24_PAIR_AUXILIARY_PROMOTED" if passed else "J24_PAIR_AUXILIARY_REJECTED",
            "next": "Promote the fixed training-only pair auxiliary into the 2G successor." if passed else "Keep J20 training objective; do not tune pair-auxiliary weight on these folds.",
        },
    }
    predictions = [{
        "index": index,
        "prompt_num": str(val_groups[index]),
        "target": val_targets[index].tolist(),
        "j20_integer": base_integer[index].tolist(),
        "j24_integer": candidate_integer[index].tolist(),
        "shuffled_pair_control_integer": control_integer[index].tolist(),
        "j20_continuous": base_continuous[index].tolist(),
        "j24_continuous": candidate_continuous[index].tolist(),
        "shuffled_pair_control_continuous": control_continuous[index].tolist(),
    } for index in range(len(val_targets))]
    audit_path = output_dir / "glim_j_24_pair_auxiliary_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_24_pair_auxiliary_predictions.json")
    atomic_json_dump(report, audit_path)
    print(json.dumps({
        "code_version": CODE_VERSION,
        "metrics": metrics,
        "comparison": report["comparison"],
        "gate": report["gate"],
        "output": str(audit_path),
    }, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    set_seed(42)
    model = PairAuxiliaryScoreHeads(4, 64, 0.0)
    features = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
    scores, latents = model.scores_and_latents(features)
    direct = model(features)
    if not torch.equal(scores, direct):
        raise AssertionError("single-item score path changed in latent read")
    targets = torch.tensor([[5., 4., 3.], [1., 2., 2.]])
    correct, count = direct_pair_loss(model, latents, targets, 0.5, "correct")
    shuffled, shuffled_count = direct_pair_loss(
        model, latents, targets, 0.5, "cyclic_shuffle"
    )
    if count != shuffled_count or count == 0:
        raise AssertionError("pair selection self-test failed")
    if not torch.isfinite(correct) or not torch.isfinite(shuffled):
        raise AssertionError("pair loss self-test failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS pairs={count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--j12-feature-cache", required=True)
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--head-device", default="cuda")
    audit.add_argument("--train-batch-size", type=int, default=32)
    audit.add_argument("--epochs", type=int, default=12)
    audit.add_argument("--head-lr", type=float, default=1e-3)
    audit.add_argument("--weight-decay", type=float, default=0.01)
    audit.add_argument("--rank-lambda", type=float, default=0.05)
    audit.add_argument("--rank-minimum-gap", type=float, default=0.5)
    audit.add_argument("--fixed-pair-lambda", type=float, default=0.05)
    audit.add_argument("--pair-minimum-gap", type=float, default=0.5)
    audit.add_argument("--max-grad-norm", type=float, default=1.0)
    audit.add_argument("--hidden", type=int, default=512)
    audit.add_argument("--dropout", type=float, default=0.1)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-control-gain", type=float, default=0.010)
    audit.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    audit.add_argument("--expected-j20-rmse", type=float, default=0.8575059041855925)
    audit.add_argument("--expected-j20-spearman", type=float, default=0.3509880888540084)
    audit.add_argument("--reproduction-tolerance", type=float, default=1e-9)
    audit.set_defaults(function=audit_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
