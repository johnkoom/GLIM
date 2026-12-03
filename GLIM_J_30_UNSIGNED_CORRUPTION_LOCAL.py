"""GLIM-J30: direction-free, axis-specific corruption sensitivity.

J30 uses the locked J29 pair-feature cache but never assigns a synthetic
quality direction. It learns only that a known corruption changed one rubric
axis and lets the unchanged J20 human-score readout learn the sign.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from GLIM_J_00_COLAB import compute_metrics, set_seed
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix
from GLIM_J_27_J26_BODY_SWAP_LOCAL import (
    HIDDEN,
    assert_locked_inputs,
    branch_metrics,
    load_feature_cache,
)
from GLIM_J_29_CORRUPTION_ADAPTER_LOCAL import (
    AXES,
    AXIS_TO_INDEX,
    EXPECTED_J27_FEATURE_CACHE_SHA256,
    AxisAdapter,
    load_j27_baselines,
    load_pair_feature_cache,
    score_one_fold,
    transform_scoring_features,
)


CODE_VERSION = "GLIM_J_30_UNSIGNED_CORRUPTION"
SCREENING_SEED = 30042


class BoundedAxisAdapter(AxisAdapter):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(super().forward(features))


def cycle_axis_indices(indices: np.ndarray) -> np.ndarray:
    return (indices + 1) % len(AXES)


def train_unsigned_adapter(
    original: np.ndarray,
    corrupted: np.ndarray,
    control: np.ndarray,
    true_axis_indices: np.ndarray,
    *,
    cycle_axes: bool,
    seed: int,
    args: argparse.Namespace,
) -> tuple[BoundedAxisAdapter, dict[str, Any]]:
    set_seed(seed)
    device = torch.device(args.adapter_device)
    model = BoundedAxisAdapter(HIDDEN, args.adapter_hidden).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.adapter_lr,
        weight_decay=args.adapter_weight_decay,
    )
    original_t = torch.from_numpy(original.astype(np.float32, copy=False)).to(device)
    corrupted_t = torch.from_numpy(corrupted.astype(np.float32, copy=False)).to(device)
    control_t = torch.from_numpy(control.astype(np.float32, copy=False)).to(device)
    training_axis_indices = (
        cycle_axis_indices(true_axis_indices)
        if cycle_axes
        else true_axis_indices.copy()
    )
    axis_t = torch.from_numpy(training_axis_indices.astype(np.int64)).to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    for epoch in range(1, args.adapter_epochs + 1):
        order = torch.randperm(len(original), generator=generator)
        totals = np.zeros(5, dtype=np.float64)
        steps = 0
        model.train()
        for start in range(0, len(order), args.adapter_batch_size):
            batch = order[start : start + args.adapter_batch_size].to(device)
            q_original = model(original_t[batch])
            q_corrupted = model(corrupted_t[batch])
            q_control = model(control_t[batch])
            axis_batch = axis_t[batch]
            difference = (q_original - q_corrupted).abs()
            selected = difference.gather(1, axis_batch[:, None]).squeeze(1)
            separation_loss = F.softplus(
                args.adapter_margin - selected
            ).mean()
            control_loss = F.mse_loss(q_original, q_control)
            off_axis = 1.0 - F.one_hot(
                axis_batch, num_classes=len(AXES)
            ).to(q_original.dtype)
            off_axis_loss = (
                (difference.square() * off_axis).sum()
                / off_axis.sum().clamp_min(1.0)
            )
            output_std = q_original.std(dim=0, unbiased=False)
            variance_loss = F.relu(
                args.minimum_output_std - output_std
            ).square().mean()
            loss = (
                separation_loss
                + args.control_weight * control_loss
                + args.off_axis_weight * off_axis_loss
                + args.variance_weight * variance_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.adapter_max_grad_norm
            )
            optimizer.step()
            totals += (
                float(loss.item()),
                float(separation_loss.item()),
                float(control_loss.item()),
                float(off_axis_loss.item()),
                float(variance_loss.item()),
            )
            steps += 1
        if epoch in {1, args.adapter_epochs} or epoch % 40 == 0:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(totals[0] / max(steps, 1)),
                    "separation_loss": float(totals[1] / max(steps, 1)),
                    "control_loss": float(totals[2] / max(steps, 1)),
                    "off_axis_loss": float(totals[3] / max(steps, 1)),
                    "variance_loss": float(totals[4] / max(steps, 1)),
                }
            )
    return model, {
        "cycled_axis_control": cycle_axes,
        "history": history,
    }


@torch.no_grad()
def sensitivity_metrics(
    model: BoundedAxisAdapter,
    original: np.ndarray,
    corrupted: np.ndarray,
    true_axis_indices: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    original_t = torch.from_numpy(original.astype(np.float32, copy=False)).to(device)
    corrupted_t = torch.from_numpy(corrupted.astype(np.float32, copy=False)).to(device)
    difference = (model(original_t) - model(corrupted_t)).abs()
    axes = torch.from_numpy(true_axis_indices.astype(np.int64)).to(device)
    selected = difference.gather(1, axes[:, None]).squeeze(1)
    mask = 1.0 - F.one_hot(axes, num_classes=len(AXES)).to(difference.dtype)
    largest_other = (difference * mask - (1.0 - mask)).max(dim=1).values
    return {
        "true_axis_top1_accuracy": float(
            (selected > largest_other).float().mean().item()
        ),
        "true_axis_mean_absolute_change": float(selected.mean().item()),
        "other_axis_mean_absolute_change": float(
            (difference * mask).sum().item() / mask.sum().clamp_min(1.0).item()
        ),
    }


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked_inputs = assert_locked_inputs(args.train_data, args.validation_data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_cache = load_pair_feature_cache(args.pair_feature_cache)
    pair_cache_hash = sha256_file(args.pair_feature_cache)
    if sha256_file(args.j26_original_cache) != EXPECTED_J27_FEATURE_CACHE_SHA256:
        raise AssertionError("locked J26 original-feature cache changed")
    j26, _ = load_feature_cache(
        args.j26_original_cache, require_metadata=True
    )
    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    train_targets = train_targets.astype(np.float32, copy=False)
    val_targets = val_targets.astype(np.float32, copy=False)
    train_groups = train_groups.astype(str)
    val_groups = val_groups.astype(str)
    train_features = j26["train_features"].astype(np.float32, copy=False)
    val_features = j26["val_features"].astype(np.float32, copy=False)
    if train_features.shape != (len(train_rows), HIDDEN):
        raise AssertionError("J26 train feature shape changed")
    if val_features.shape != (len(val_rows), HIDDEN):
        raise AssertionError("J26 validation feature shape changed")
    if not np.allclose(j26["train_targets"], train_targets, atol=1e-6, rtol=0):
        raise AssertionError("J26 train target order changed")
    if not np.allclose(j26["val_targets"], val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J26 validation target order changed")
    if not np.array_equal(j26["train_groups"].astype(str), train_groups):
        raise AssertionError("J26 train prompt order changed")
    if not np.array_equal(j26["val_groups"].astype(str), val_groups):
        raise AssertionError("J26 validation prompt order changed")

    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    if train_rules.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule dimension changed")
    baselines = load_j27_baselines(
        args.j27_predictions, val_targets, val_groups
    )
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    axes = pair_cache["axes"].astype(str)
    true_axis_indices = np.asarray(
        [AXIS_TO_INDEX[axis] for axis in axes], dtype=np.int64
    )
    source_prompts = pair_cache["source_prompts"].astype(str)
    corruption_donor_prompts = pair_cache[
        "corruption_donor_prompts"
    ].astype(str)
    control_donor_prompts = pair_cache[
        "control_donor_prompts"
    ].astype(str)
    candidate_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    candidate_integer = np.zeros_like(val_targets, dtype=np.int64)
    cycled_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    cycled_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    adapter_device = torch.device(args.adapter_device)

    for fold_index, heldout in enumerate(prompt_groups, start=1):
        fold_started = time.time()
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        pair_mask = (
            (source_prompts != heldout)
            & (corruption_donor_prompts != heldout)
            & (control_donor_prompts != heldout)
        )
        heldout_references = int(
            np.sum(source_prompts[pair_mask] == heldout)
            + np.sum(corruption_donor_prompts[pair_mask] == heldout)
            + np.sum(control_donor_prompts[pair_mask] == heldout)
        )
        if heldout_references != 0 or int(pair_mask.sum()) < 500:
            raise AssertionError(f"fold firewall failed for {heldout}")
        if set(axes[pair_mask].tolist()) != set(AXES):
            raise AssertionError(f"axis coverage failed for {heldout}")

        feature_mean = train_features[train_mask].mean(axis=0)
        feature_scale = train_features[train_mask].std(axis=0)
        feature_scale[feature_scale < 1e-8] = 1.0
        pair_original = (
            pair_cache["original_features"][pair_mask] - feature_mean
        ) / feature_scale
        pair_corrupted = (
            pair_cache["corrupted_features"][pair_mask] - feature_mean
        ) / feature_scale
        pair_control = (
            pair_cache["control_features"][pair_mask] - feature_mean
        ) / feature_scale
        fold_axes = true_axis_indices[pair_mask]
        fold_seed = args.adapter_seed + fold_index * 101
        candidate_adapter, candidate_fit = train_unsigned_adapter(
            pair_original,
            pair_corrupted,
            pair_control,
            fold_axes,
            cycle_axes=False,
            seed=fold_seed,
            args=args,
        )
        cycled_adapter, cycled_fit = train_unsigned_adapter(
            pair_original,
            pair_corrupted,
            pair_control,
            fold_axes,
            cycle_axes=True,
            seed=fold_seed,
            args=args,
        )
        candidate_sensitivity = sensitivity_metrics(
            candidate_adapter,
            pair_original,
            pair_corrupted,
            fold_axes,
            adapter_device,
        )
        cycled_sensitivity = sensitivity_metrics(
            cycled_adapter,
            pair_original,
            pair_corrupted,
            fold_axes,
            adapter_device,
        )
        sensitivity_gap = (
            candidate_sensitivity["true_axis_top1_accuracy"]
            - cycled_sensitivity["true_axis_top1_accuracy"]
        )

        aligned_train, aligned_val, candidate_transform = (
            transform_scoring_features(
                candidate_adapter,
                train_features,
                val_features,
                train_mask,
                feature_mean,
                feature_scale,
                args.injection_scale,
                adapter_device,
            )
        )
        cycled_train, cycled_val, cycled_transform = (
            transform_scoring_features(
                cycled_adapter,
                train_features,
                val_features,
                train_mask,
                feature_mean,
                feature_scale,
                args.injection_scale,
                adapter_device,
            )
        )
        candidate_result = score_one_fold(
            aligned_train,
            aligned_val,
            train_targets,
            val_targets,
            train_rules,
            val_rules,
            train_mask,
            inner_mask,
            outer_mask,
            args,
        )
        cycled_result = score_one_fold(
            cycled_train,
            cycled_val,
            train_targets,
            val_targets,
            train_rules,
            val_rules,
            train_mask,
            inner_mask,
            outer_mask,
            args,
        )
        candidate_continuous[outer_mask] = candidate_result["outer_continuous"]
        candidate_integer[outer_mask] = candidate_result["outer_integer"]
        cycled_continuous[outer_mask] = cycled_result["outer_continuous"]
        cycled_integer[outer_mask] = cycled_result["outer_integer"]
        candidate_metrics = branch_metrics(
            val_targets[outer_mask],
            candidate_result["outer_continuous"],
            candidate_result["outer_integer"],
        )
        cycled_metrics = branch_metrics(
            val_targets[outer_mask],
            cycled_result["outer_continuous"],
            cycled_result["outer_integer"],
        )
        fold_record = {
            "fold": fold_index,
            "heldout_prompt": heldout,
            "alignment_records": int(pair_mask.sum()),
            "heldout_source_or_donor_references": heldout_references,
            "axis_counts": {
                axis: int(np.sum(pair_mask & (axes == axis))) for axis in AXES
            },
            "candidate_fit": candidate_fit,
            "cycled_fit": cycled_fit,
            "candidate_sensitivity": candidate_sensitivity,
            "cycled_sensitivity": cycled_sensitivity,
            "true_axis_accuracy_gap": sensitivity_gap,
            "candidate_transform": candidate_transform,
            "cycled_transform": cycled_transform,
            "candidate_readout": {
                "best_epoch": int(candidate_result["best_epoch"]),
                "thresholds": candidate_result["thresholds"].tolist(),
                "history": candidate_result["history"],
                "metrics": candidate_metrics,
            },
            "cycled_readout": {
                "best_epoch": int(cycled_result["best_epoch"]),
                "thresholds": cycled_result["thresholds"].tolist(),
                "history": cycled_result["history"],
                "metrics": cycled_metrics,
            },
            "runtime_seconds": time.time() - fold_started,
        }
        folds.append(fold_record)
        print(
            json.dumps(
                {
                    "stage": "fold_complete",
                    "fold": fold_index,
                    "heldout": heldout,
                    "candidate_true_axis_accuracy": candidate_sensitivity[
                        "true_axis_top1_accuracy"
                    ],
                    "cycled_true_axis_accuracy": cycled_sensitivity[
                        "true_axis_top1_accuracy"
                    ],
                    "accuracy_gap": sensitivity_gap,
                    "candidate_integer": candidate_metrics["integer"],
                    "cycled_integer": cycled_metrics["integer"],
                    "runtime_seconds": fold_record["runtime_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if np.isnan(candidate_continuous).any() or np.isnan(cycled_continuous).any():
        raise AssertionError("J30 OOF predictions are incomplete")
    metrics = {
        "j20_mainline": branch_metrics(
            val_targets,
            baselines["j20_continuous"],
            baselines["j20_integer"],
        ),
        "j26_unaligned": branch_metrics(
            val_targets,
            baselines["j26_continuous"],
            baselines["j26_integer"],
        ),
        "j30_unsigned_axis": branch_metrics(
            val_targets, candidate_continuous, candidate_integer
        ),
        "j30_cycled_axis_control": branch_metrics(
            val_targets, cycled_continuous, cycled_integer
        ),
    }
    j20_metrics = metrics["j20_mainline"]["integer"]
    candidate_metrics = metrics["j30_unsigned_axis"]["integer"]
    cycled_metrics = metrics["j30_cycled_axis_control"]["integer"]
    gain_over_j20 = (
        j20_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    gain_over_cycled = (
        cycled_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    versus_j20, wins_over_j20 = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        baselines["j20_integer"],
    )
    versus_cycled, wins_over_cycled = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        cycled_integer,
    )
    minimum_accuracy = min(
        fold["candidate_sensitivity"]["true_axis_top1_accuracy"]
        for fold in folds
    )
    minimum_accuracy_gap = min(
        fold["true_axis_accuracy_gap"] for fold in folds
    )
    checks = {
        "all_fold_firewalls_pass": all(
            fold["heldout_source_or_donor_references"] == 0
            and fold["alignment_records"] >= 500
            and set(fold["axis_counts"]) == set(AXES)
            for fold in folds
        ),
        "true_axis_accuracy_each_fold_at_least_0.55": (
            minimum_accuracy >= 0.55
        ),
        "true_axis_accuracy_gap_each_fold_at_least_0.05": (
            minimum_accuracy_gap >= 0.05
        ),
        "integer_joint_gain_over_j20_positive": gain_over_j20 > 0.0,
        "prompt_wins_over_j20_at_least_5": wins_over_j20 >= 5,
        "integer_joint_gain_over_cycled_control_positive": (
            gain_over_cycled > 0.0
        ),
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Does axis-specific corruption sensitivity transfer when "
                "synthetic pairs provide no score direction?"
            ),
            "candidate": (
                "Bounded 512-to-64-to-3 adapter trained on unsigned target-axis "
                "change, injected into fixed J26 features."
            ),
            "control": (
                "Identical adapter with every target axis deterministically cycled."
            ),
            "claim_boundary": (
                "Stage-A scorer screening only; no Docker or hidden-test claim."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "locked_input_sha256": locked_inputs,
            "pair_feature_cache": str(Path(args.pair_feature_cache).resolve()),
            "pair_feature_cache_sha256": pair_cache_hash,
            "adapter": {
                "seed": args.adapter_seed,
                "hidden": args.adapter_hidden,
                "epochs": args.adapter_epochs,
                "batch_size": args.adapter_batch_size,
                "lr": args.adapter_lr,
                "weight_decay": args.adapter_weight_decay,
                "margin": args.adapter_margin,
                "control_weight": args.control_weight,
                "off_axis_weight": args.off_axis_weight,
                "minimum_output_std": args.minimum_output_std,
                "variance_weight": args.variance_weight,
                "max_grad_norm": args.adapter_max_grad_norm,
                "injection_scale": args.injection_scale,
                "device": args.adapter_device,
            },
            "readout": {
                "seed": args.seed,
                "hidden": args.hidden,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "batch_size": args.train_batch_size,
                "lr": args.head_lr,
                "weight_decay": args.weight_decay,
                "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "max_grad_norm": args.max_grad_norm,
                "device": args.head_device,
            },
        },
        "metrics": metrics,
        "folds": folds,
        "comparison": {
            "integer_joint_gain_over_j20": gain_over_j20,
            "integer_joint_gain_over_cycled_control": gain_over_cycled,
            "prompt_wins_over_j20": wins_over_j20,
            "prompt_wins_over_cycled_control": wins_over_cycled,
            "minimum_true_axis_accuracy": minimum_accuracy,
            "minimum_true_axis_accuracy_gap": minimum_accuracy_gap,
            "versus_j20_by_prompt": versus_j20,
            "versus_cycled_by_prompt": versus_cycled,
        },
        "stage_a_gate": {
            "checks": checks,
            "passed": passed,
            "verdict": (
                "J30_STAGE_A_PASS_MULTISEED_REQUIRED"
                if passed
                else "J30_UNSIGNED_CORRUPTION_REJECTED"
            ),
            "next": (
                "Run the registered three-seed confirmation; do not package yet."
                if passed
                else "Keep J20 mainline and do not tune J30 on these results."
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_integer": baselines["j20_integer"][index].tolist(),
            "j30_continuous": candidate_continuous[index].tolist(),
            "j30_integer": candidate_integer[index].tolist(),
            "cycled_continuous": cycled_continuous[index].tolist(),
            "cycled_integer": cycled_integer[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_30_unsigned_corruption_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_30_unsigned_corruption_predictions.json"
    )
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "metrics": metrics,
                "comparison": report["comparison"],
                "stage_a_gate": report["stage_a_gate"],
                "output": str(audit_path.resolve()),
                "runtime_seconds": report["runtime_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(SCREENING_SEED)
    original = rng.normal(size=(300, HIDDEN)).astype(np.float32)
    axes = np.arange(len(original), dtype=np.int64) % len(AXES)
    corrupted = original.copy()
    for index, axis in enumerate(axes):
        corrupted[index, axis] += 1.5
    control = original.copy()
    args.adapter_device = "cpu"
    args.adapter_epochs = 30
    args.adapter_batch_size = 100
    candidate, _ = train_unsigned_adapter(
        original,
        corrupted,
        control,
        axes,
        cycle_axes=False,
        seed=SCREENING_SEED,
        args=args,
    )
    cycled, _ = train_unsigned_adapter(
        original,
        corrupted,
        control,
        axes,
        cycle_axes=True,
        seed=SCREENING_SEED,
        args=args,
    )
    candidate_metrics = sensitivity_metrics(
        candidate, original, corrupted, axes, torch.device("cpu")
    )
    cycled_metrics = sensitivity_metrics(
        cycled, original, corrupted, axes, torch.device("cpu")
    )
    assert candidate_metrics["true_axis_top1_accuracy"] > 0.80
    assert candidate_metrics["true_axis_top1_accuracy"] > (
        cycled_metrics["true_axis_top1_accuracy"] + 0.20
    )
    assert np.array_equal(
        cycle_axis_indices(np.asarray([0, 1, 2])), np.asarray([1, 2, 0])
    )
    print(
        "[SELF-TEST] J30 PASS "
        f"candidate={candidate_metrics['true_axis_top1_accuracy']:.3f} "
        f"cycled={cycled_metrics['true_axis_top1_accuracy']:.3f}"
    )


def add_adapter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--adapter-device", default="cuda")
    parser.add_argument("--adapter-seed", type=int, default=SCREENING_SEED)
    parser.add_argument("--adapter-hidden", type=int, default=64)
    parser.add_argument("--adapter-epochs", type=int, default=160)
    parser.add_argument("--adapter-batch-size", type=int, default=256)
    parser.add_argument("--adapter-lr", type=float, default=1e-3)
    parser.add_argument("--adapter-weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-margin", type=float, default=0.5)
    parser.add_argument("--control-weight", type=float, default=0.25)
    parser.add_argument("--off-axis-weight", type=float, default=0.25)
    parser.add_argument("--minimum-output-std", type=float, default=0.25)
    parser.add_argument("--variance-weight", type=float, default=0.10)
    parser.add_argument("--adapter-max-grad-norm", type=float, default=1.0)
    parser.add_argument("--injection-scale", type=float, default=1.0)


def add_readout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head-device", default="cuda")
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rank-lambda", type=float, default=0.05)
    parser.add_argument("--rank-minimum-gap", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument("--validation-data", default="glim_j_validation.jsonl")
    audit.add_argument(
        "--pair-feature-cache",
        default=".codex_tmp/GLIM_J_29_RESULTS/glim_j_29_pair_feature_cache.npz",
    )
    audit.add_argument(
        "--j26-original-cache",
        default=".codex_tmp/GLIM_J_27_RESULTS/glim_j_27_j26_feature_cache.npz",
    )
    audit.add_argument(
        "--j27-predictions",
        default=(
            ".codex_tmp/GLIM_J_27_RESULTS/"
            "glim_j_27_j26_body_swap_predictions.json"
        ),
    )
    audit.add_argument(
        "--output-dir", default=".codex_tmp/GLIM_J_30_RESULTS"
    )
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    add_adapter_arguments(audit)
    add_readout_arguments(audit)
    audit.set_defaults(function=audit_command)

    self_test = subparsers.add_parser("self-test")
    add_adapter_arguments(self_test)
    add_readout_arguments(self_test)
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
