#!/usr/bin/env python3
"""GLIM-J15: fuse fixed J08 rubric observables into the frozen GLIM readout.

Experiment card
---------------
Question:
    Does appending the J15A-validated deterministic rubric feature vector to
    the frozen GLIM mean representation improve true prompt-held-out scoring?
Invariant:
    J12 cached GLIM representation, train/validation rows, nine LOPO folds,
    score-head architecture and budget, integer thresholds, seed, and metrics.
Single change:
    Append 25 training-fold-standardized J08 observables to the 512-dimensional
    frozen GLIM representation before the unchanged score heads.
Controls:
    The recorded J12 GLIM-only OOF predictions, plus an exactly parameter-
    matched fusion whose complete J08 feature rows are shuffled within prompt.
Pre-registered promotion gate:
    Integer joint gain over J12 >= 0.010, neither RMSE nor Spearman regresses by
    more than 0.005, at least 6/9 held-out prompts improve, joint gain over the
    matched shuffled fusion >= 0.010, and at least 6/9 prompts beat that control.
Claim boundary:
    A pass establishes usefulness for this scorer/readout protocol only. It is
    not a general GLIM language-model or hidden-test claim.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

# Required by PyTorch for deterministic CUDA GEMM on CUDA >= 10.2. This must
# be set before importing the torch-backed J12 training module.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from GLIM_J_00_COLAB import compute_metrics
from GLIM_J_12_COLAB import train_fold
from GLIM_J_15A_COLAB import (
    CODE_VERSION as J15A_CODE_VERSION,
    FEATURE_NAMES,
    sha256_file,
    shuffled_within_groups,
)


CODE_VERSION = "GLIM_J_15"
DOMAINS = ("content", "organization", "expression")


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def load_j12_predictions(path: str | Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8-sig") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise AssertionError("J12 predictions must be a non-empty list")
    continuous = np.asarray([row["continuous"] for row in rows], dtype=np.float64)
    integer = np.asarray([row["integer"] for row in rows], dtype=np.int64)
    return rows, continuous, integer


def standardized_rules(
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


def run_fusion_lopo(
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
            fused_train.shape[1],
            args.hidden,
            args.dropout,
            args,
        )
        continuous[outer_mask] = result["outer_continuous"]
        integer[outer_mask] = result["outer_integer"]
        fold_metrics = {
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
                "best_epoch": int(result["best_epoch"]),
                "thresholds": result["thresholds"].tolist(),
                "metrics": fold_metrics,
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
                    "branch": args.active_branch,
                    "heldout": heldout,
                    "fold": fold_index,
                    "best_epoch": result["best_epoch"],
                    "integer": fold_metrics["integer"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if np.isnan(continuous).any():
        raise AssertionError("fusion OOF predictions are incomplete")
    return continuous, integer, folds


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
    j12_cache = np.load(args.j12_feature_cache)
    j15a_cache = np.load(args.j15a_feature_cache)
    required_j12 = {
        "train_features",
        "train_targets",
        "train_groups",
        "val_features",
        "val_targets",
        "val_groups",
    }
    required_j15a = {
        "train_features",
        "train_targets",
        "train_groups",
        "val_features",
        "val_targets",
        "val_groups",
        "feature_names",
    }
    if not required_j12.issubset(j12_cache.files):
        raise AssertionError("J12 cache fields missing")
    if not required_j15a.issubset(j15a_cache.files):
        raise AssertionError("J15A cache fields missing")

    glim_train = j12_cache["train_features"].astype(np.float32, copy=False)
    train_targets = j12_cache["train_targets"].astype(np.float32, copy=False)
    train_groups = j12_cache["train_groups"].astype(str)
    glim_val = j12_cache["val_features"].astype(np.float32, copy=False)
    val_targets = j12_cache["val_targets"].astype(np.float32, copy=False)
    val_groups = j12_cache["val_groups"].astype(str)
    train_rules = j15a_cache["train_features"].astype(np.float32, copy=False)
    val_rules = j15a_cache["val_features"].astype(np.float32, copy=False)

    if not np.allclose(
        train_targets, j15a_cache["train_targets"], atol=1e-6, rtol=0
    ):
        raise AssertionError("train target order differs between caches")
    if not np.allclose(
        val_targets, j15a_cache["val_targets"], atol=1e-6, rtol=0
    ):
        raise AssertionError("validation target order differs between caches")
    if not np.array_equal(train_groups, j15a_cache["train_groups"].astype(str)):
        raise AssertionError("train prompt order differs between caches")
    if not np.array_equal(val_groups, j15a_cache["val_groups"].astype(str)):
        raise AssertionError("validation prompt order differs between caches")
    cached_feature_names = tuple(j15a_cache["feature_names"].astype(str).tolist())
    if cached_feature_names != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")

    j12_rows, j12_continuous, j12_integer = load_j12_predictions(
        args.j12_predictions
    )
    if len(j12_rows) != len(val_targets):
        raise AssertionError("J12 prediction count differs from cache")
    for index, row in enumerate(j12_rows):
        if str(row["prompt_num"]) != str(val_groups[index]):
            raise AssertionError(f"J12 prompt order mismatch at row {index}")
        if not np.allclose(row["target"], val_targets[index], atol=1e-6, rtol=0):
            raise AssertionError(f"J12 target order mismatch at row {index}")

    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt-group count")

    args.active_branch = "aligned_j08_features"
    candidate_continuous, candidate_integer, candidate_folds = run_fusion_lopo(
        glim_train,
        train_targets,
        train_groups,
        glim_val,
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompt_groups,
        args,
    )

    shuffled_train = shuffled_within_groups(
        train_rules, train_groups, args.shuffle_seed
    )
    shuffled_val = shuffled_within_groups(
        val_rules, val_groups, args.shuffle_seed + 1
    )
    args.active_branch = "within_prompt_shuffled_j08_features"
    shuffled_continuous, shuffled_integer, shuffled_folds = run_fusion_lopo(
        glim_train,
        train_targets,
        train_groups,
        glim_val,
        val_targets,
        val_groups,
        shuffled_train,
        shuffled_val,
        prompt_groups,
        args,
    )

    metrics = {
        "j12_glim_only": {
            "continuous": compute_metrics(val_targets, j12_continuous),
            "integer": compute_metrics(val_targets, j12_integer),
        },
        "aligned_fusion": {
            "continuous": compute_metrics(val_targets, candidate_continuous),
            "integer": compute_metrics(val_targets, candidate_integer),
        },
        "shuffled_fusion": {
            "continuous": compute_metrics(val_targets, shuffled_continuous),
            "integer": compute_metrics(val_targets, shuffled_integer),
        },
    }
    baseline_integer_metrics = metrics["j12_glim_only"]["integer"]
    candidate_integer_metrics = metrics["aligned_fusion"]["integer"]
    shuffled_integer_metrics = metrics["shuffled_fusion"]["integer"]
    joint_gain_over_j12 = (
        baseline_integer_metrics["joint_proxy"]
        - candidate_integer_metrics["joint_proxy"]
    )
    rmse_regression = (
        candidate_integer_metrics["mean_rmse"]
        - baseline_integer_metrics["mean_rmse"]
    )
    spearman_regression = (
        baseline_integer_metrics["mean_spearman"]
        - candidate_integer_metrics["mean_spearman"]
    )
    joint_gain_over_shuffled = (
        shuffled_integer_metrics["joint_proxy"]
        - candidate_integer_metrics["joint_proxy"]
    )
    versus_j12, wins_over_j12 = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        j12_integer,
    )
    versus_shuffled, wins_over_shuffled = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        shuffled_integer,
    )
    checks = {
        "joint_gain_over_j12_at_least_0.010": joint_gain_over_j12
        >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression
        <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression
        <= args.maximum_metric_regression,
        "prompt_wins_over_j12_at_least_6": wins_over_j12
        >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_at_least_0.010": joint_gain_over_shuffled
        >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_at_least_6": wins_over_shuffled
        >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())

    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Does appending J15A-validated J08 observables improve frozen "
                "GLIM scoring under true prompt holdout?"
            ),
            "invariant": (
                "J12 cached GLIM representation, data order, nine LOPO folds, "
                "unchanged score heads and budget, integer thresholds, seed, metrics."
            ),
            "single_change": (
                "Append 25 fold-standardized J08 observables to the 512-dimensional "
                "frozen GLIM representation."
            ),
            "controls": (
                "Recorded J12 GLIM-only OOF and parameter-matched within-prompt "
                "shuffled-feature fusion."
            ),
            "claim_boundary": (
                "This tests one scorer/readout protocol; it does not establish a "
                "general language-model or hidden-test improvement."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache": str(Path(args.j12_feature_cache).resolve()),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "j12_predictions": str(Path(args.j12_predictions).resolve()),
            "j12_predictions_sha256": sha256_file(args.j12_predictions),
            "j15a_feature_cache": str(Path(args.j15a_feature_cache).resolve()),
            "j15a_feature_cache_sha256": sha256_file(args.j15a_feature_cache),
            "j15a_code_version": J15A_CODE_VERSION,
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "glim_feature_dim": int(glim_train.shape[1]),
            "rule_feature_dim": int(train_rules.shape[1]),
            "fused_feature_dim": int(glim_train.shape[1] + train_rules.shape[1]),
            "feature_names": list(FEATURE_NAMES),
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
            "shuffle_seed": args.shuffle_seed,
        },
        "metrics": metrics,
        "folds": {
            "aligned_fusion": candidate_folds,
            "shuffled_fusion": shuffled_folds,
        },
        "comparison": {
            "joint_gain_over_j12": joint_gain_over_j12,
            "rmse_regression_vs_j12": rmse_regression,
            "spearman_regression_vs_j12": spearman_regression,
            "prompt_wins_over_j12": wins_over_j12,
            "versus_j12_by_prompt": versus_j12,
            "joint_gain_over_shuffled": joint_gain_over_shuffled,
            "prompt_wins_over_shuffled": wins_over_shuffled,
            "versus_shuffled_by_prompt": versus_shuffled,
        },
        "gate": {
            "thresholds": {
                "minimum_joint_gain_over_j12": args.minimum_joint_gain,
                "maximum_metric_regression": args.maximum_metric_regression,
                "minimum_prompt_wins_over_j12": args.minimum_prompt_wins,
                "minimum_joint_gain_over_shuffled": args.minimum_control_gain,
                "minimum_prompt_wins_over_shuffled": args.minimum_control_prompt_wins,
            },
            "checks": checks,
            "passed": passed,
            "verdict": (
                "J08_FEATURE_FUSION_PROMOTED"
                if passed
                else "J08_FEATURE_FUSION_REJECTED"
            ),
            "next": (
                "Promote the aligned fusion to J16 and train a final exportable head."
                if passed
                else "Do not inherit this fusion; count one failed successor after the reset."
            ),
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j12_continuous": j12_continuous[index].tolist(),
            "j12_integer": j12_integer[index].tolist(),
            "aligned_continuous": candidate_continuous[index].tolist(),
            "aligned_integer": candidate_integer[index].tolist(),
            "shuffled_continuous": shuffled_continuous[index].tolist(),
            "shuffled_integer": shuffled_integer[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    np.savez_compressed(
        output_dir / "glim_j_15_fusion_predictions.npz",
        val_targets=val_targets,
        val_groups=val_groups,
        j12_continuous=j12_continuous,
        j12_integer=j12_integer,
        aligned_continuous=candidate_continuous,
        aligned_integer=candidate_integer,
        shuffled_continuous=shuffled_continuous,
        shuffled_integer=shuffled_integer,
    )
    audit_path = output_dir / "glim_j_15_fusion_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_15_fusion_predictions.json")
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
    audit.add_argument("--j12-predictions", required=True)
    audit.add_argument("--j15a-feature-cache", required=True)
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
    audit.add_argument("--shuffle-seed", type=int, default=151542)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-control-gain", type=float, default=0.010)
    audit.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
