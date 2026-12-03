#!/usr/bin/env python3
"""GLIM-J19: multi-seed stability audit of the promoted J15 fusion.

Experiment card
---------------
Question:
    Was J15's prompt-held-out improvement stable or a lucky seed-42 outcome?
Invariant:
    J15 mechanism, J12/J15A caches, nine LOPO folds, score-head architecture,
    training budget, integer threshold fitting, data order, and metrics.
Single change:
    Repeat the aligned J15 fusion at seeds 17 and 73. Reuse the already twice-
    reproduced seed-42 J15 artifact as the preregistered center seed.
Control:
    J12 GLIM-only OOF predictions on the same 400 rows.
Pre-registered gate:
    Every seed must independently pass the original J15-vs-J12 gate: integer
    joint gain >= 0.010, neither metric regresses by more than 0.005, and at
    least 6/9 prompts improve. Across-seed integer joint standard deviation
    must be <= 0.030. Seed 42 remains the final seed; no best-seed cherry-pick.
Claim boundary:
    A pass establishes training-seed stability on provided prompt holdouts only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from GLIM_J_00_COLAB import compute_metrics
from GLIM_J_15_COLAB import (
    CODE_VERSION as J15_CODE_VERSION,
    load_j12_predictions,
    run_fusion_lopo,
)
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file


CODE_VERSION = "GLIM_J_19"


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def prompt_wins(
    targets: np.ndarray,
    groups: np.ndarray,
    prompt_groups: list[str],
    candidate: np.ndarray,
    control: np.ndarray,
) -> tuple[int, list[dict]]:
    wins = 0
    rows = []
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
    return wins, rows


def summarize_seed(
    seed: int,
    targets: np.ndarray,
    groups: np.ndarray,
    prompt_groups: list[str],
    continuous: np.ndarray,
    integer: np.ndarray,
    control_continuous: np.ndarray,
    control_integer: np.ndarray,
    folds: list[dict],
    args: argparse.Namespace,
) -> dict:
    candidate_metrics = {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }
    control_metrics = {
        "continuous": compute_metrics(targets, control_continuous),
        "integer": compute_metrics(targets, control_integer),
    }
    wins, by_prompt = prompt_wins(
        targets, groups, prompt_groups, integer, control_integer
    )
    joint_gain = (
        control_metrics["integer"]["joint_proxy"]
        - candidate_metrics["integer"]["joint_proxy"]
    )
    rmse_regression = (
        candidate_metrics["integer"]["mean_rmse"]
        - control_metrics["integer"]["mean_rmse"]
    )
    spearman_regression = (
        control_metrics["integer"]["mean_spearman"]
        - candidate_metrics["integer"]["mean_spearman"]
    )
    checks = {
        "joint_gain_at_least_0.010": joint_gain >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression
        <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression
        <= args.maximum_metric_regression,
        "prompt_wins_at_least_6": wins >= args.minimum_prompt_wins,
    }
    return {
        "seed": seed,
        "metrics": candidate_metrics,
        "j12_control": control_metrics,
        "comparison": {
            "joint_gain": joint_gain,
            "rmse_regression": rmse_regression,
            "spearman_regression": spearman_regression,
            "prompt_wins": wins,
            "by_prompt": by_prompt,
        },
        "checks": checks,
        "passed_original_j15_gate": all(checks.values()),
        "folds": folds,
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.center_seed not in args.seeds:
        raise AssertionError("center seed must be included in seed set")
    if len(set(args.seeds)) != len(args.seeds):
        raise AssertionError("seed list contains duplicates")

    j12_cache = np.load(args.j12_feature_cache)
    j15a_cache = np.load(args.j15a_feature_cache)
    j15_predictions = np.load(args.j15_predictions)
    with open(args.j15_audit, "r", encoding="utf-8-sig") as handle:
        j15_audit = json.load(handle)
    if j15_audit.get("code_version") != J15_CODE_VERSION:
        raise AssertionError("unexpected J15 audit version")

    glim_train = j12_cache["train_features"].astype(np.float32, copy=False)
    train_targets = j12_cache["train_targets"].astype(np.float32, copy=False)
    train_groups = j12_cache["train_groups"].astype(str)
    glim_val = j12_cache["val_features"].astype(np.float32, copy=False)
    val_targets = j12_cache["val_targets"].astype(np.float32, copy=False)
    val_groups = j12_cache["val_groups"].astype(str)
    train_rules = j15a_cache["train_features"].astype(np.float32, copy=False)
    val_rules = j15a_cache["val_features"].astype(np.float32, copy=False)
    if tuple(j15a_cache["feature_names"].astype(str).tolist()) != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")
    if not np.allclose(train_targets, j15a_cache["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("train target order mismatch")
    if not np.allclose(val_targets, j15a_cache["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("validation target order mismatch")
    if not np.array_equal(train_groups, j15a_cache["train_groups"].astype(str)):
        raise AssertionError("train prompt order mismatch")
    if not np.array_equal(val_groups, j15a_cache["val_groups"].astype(str)):
        raise AssertionError("validation prompt order mismatch")

    _, control_continuous, control_integer = load_j12_predictions(
        args.j12_predictions
    )
    if not np.allclose(
        val_targets, j15_predictions["val_targets"], atol=1e-6, rtol=0
    ):
        raise AssertionError("J15 target order mismatch")
    if not np.array_equal(
        val_groups, j15_predictions["val_groups"].astype(str)
    ):
        raise AssertionError("J15 prompt order mismatch")
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    seed_predictions = {}
    seed_summaries = []
    for seed in args.seeds:
        if seed == args.center_seed:
            continuous = j15_predictions["aligned_continuous"].astype(np.float32)
            integer = j15_predictions["aligned_integer"].astype(np.int64)
            folds = j15_audit["folds"]["aligned_fusion"]
            source = "reused twice-reproduced J15 artifact"
        else:
            args.seed = seed
            args.active_branch = f"aligned_j08_features_seed_{seed}"
            continuous, integer, folds = run_fusion_lopo(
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
            source = "fresh J19 rerun through J15 mechanism"
        summary = summarize_seed(
            seed,
            val_targets,
            val_groups,
            prompt_groups,
            continuous,
            integer,
            control_continuous,
            control_integer,
            folds,
            args,
        )
        summary["source"] = source
        seed_summaries.append(summary)
        seed_predictions[seed] = {
            "continuous": continuous,
            "integer": integer,
        }

    integer_joint = np.asarray(
        [item["metrics"]["integer"]["joint_proxy"] for item in seed_summaries]
    )
    integer_rmse = np.asarray(
        [item["metrics"]["integer"]["mean_rmse"] for item in seed_summaries]
    )
    integer_spearman = np.asarray(
        [item["metrics"]["integer"]["mean_spearman"] for item in seed_summaries]
    )
    stability_checks = {
        "every_seed_passes_original_j15_gate": all(
            item["passed_original_j15_gate"] for item in seed_summaries
        ),
        "integer_joint_std_at_most_0.030": float(integer_joint.std())
        <= args.maximum_joint_std,
        "center_seed_fixed_to_42": args.center_seed == 42,
    }
    passed = all(stability_checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Was J15's improvement stable across training seeds?",
            "invariant": (
                "J15 mechanism, caches, nine LOPO folds, architecture, budget, "
                "integer calibration, data order, and metrics."
            ),
            "single_change": "Repeat J15 at seeds 17 and 73 around fixed seed 42.",
            "control": "J12 GLIM-only OOF predictions on identical rows.",
            "claim_boundary": (
                "Training-seed stability on provided prompt holdouts only; no "
                "hidden-test or final-serving claim."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j15_source_code_version": J15_CODE_VERSION,
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "j12_predictions_sha256": sha256_file(args.j12_predictions),
            "j15a_feature_cache_sha256": sha256_file(args.j15a_feature_cache),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "j15_audit_sha256": sha256_file(args.j15_audit),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "seeds": args.seeds,
            "center_seed": args.center_seed,
            "best_seed_selection_allowed": False,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "rank_lambda": args.rank_lambda,
            "rank_minimum_gap": args.rank_minimum_gap,
            "train_batch_size": args.train_batch_size,
            "head_device": args.head_device,
        },
        "seeds": seed_summaries,
        "stability": {
            "integer_joint": {
                "values": integer_joint.tolist(),
                "mean": float(integer_joint.mean()),
                "std": float(integer_joint.std()),
                "minimum": float(integer_joint.min()),
                "maximum": float(integer_joint.max()),
            },
            "integer_rmse": {
                "values": integer_rmse.tolist(),
                "mean": float(integer_rmse.mean()),
                "std": float(integer_rmse.std()),
            },
            "integer_spearman": {
                "values": integer_spearman.tolist(),
                "mean": float(integer_spearman.mean()),
                "std": float(integer_spearman.std()),
            },
            "checks": stability_checks,
        },
        "gate": {
            "thresholds": {
                "per_seed_minimum_joint_gain_vs_j12": args.minimum_joint_gain,
                "per_seed_maximum_metric_regression": args.maximum_metric_regression,
                "per_seed_minimum_prompt_wins": args.minimum_prompt_wins,
                "maximum_integer_joint_std": args.maximum_joint_std,
            },
            "passed": passed,
            "verdict": (
                "J15_MULTI_SEED_STABLE"
                if passed
                else "J15_MULTI_SEED_UNSTABLE"
            ),
            "selected_seed": args.center_seed if passed else None,
            "next": (
                "Train/export fixed seed-42 J15 final scorer in J20."
                if passed
                else "Do not export J15; J18/J19 are consecutive failures, stop for meeting."
            ),
        },
    }

    ordered_seeds = np.asarray(args.seeds, dtype=np.int64)
    continuous_stack = np.stack(
        [seed_predictions[seed]["continuous"] for seed in args.seeds]
    )
    integer_stack = np.stack(
        [seed_predictions[seed]["integer"] for seed in args.seeds]
    )
    np.savez_compressed(
        output_dir / "glim_j_19_multiseed_predictions.npz",
        seeds=ordered_seeds,
        val_targets=val_targets,
        val_groups=val_groups,
        j12_continuous=control_continuous,
        j12_integer=control_integer,
        continuous=continuous_stack,
        integer=integer_stack,
    )
    prediction_rows = []
    for index in range(len(val_targets)):
        prediction_rows.append(
            {
                "index": index,
                "prompt_num": str(val_groups[index]),
                "target": val_targets[index].tolist(),
                "j12_integer": control_integer[index].tolist(),
                "seeds": {
                    str(seed): {
                        "continuous": seed_predictions[seed]["continuous"][
                            index
                        ].tolist(),
                        "integer": seed_predictions[seed]["integer"][index].tolist(),
                    }
                    for seed in args.seeds
                },
            }
        )
    audit_path = output_dir / "glim_j_19_multiseed_audit.json"
    atomic_json_dump(
        prediction_rows, output_dir / "glim_j_19_multiseed_predictions.json"
    )
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "seed_metrics": [
                    {
                        "seed": item["seed"],
                        "integer": item["metrics"]["integer"],
                        "prompt_wins": item["comparison"]["prompt_wins"],
                        "passed": item["passed_original_j15_gate"],
                    }
                    for item in seed_summaries
                ],
                "stability": report["stability"],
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
    audit.add_argument("--j15-predictions", required=True)
    audit.add_argument("--j15-audit", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    audit.add_argument("--center-seed", type=int, default=42)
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
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--maximum-joint-std", type=float, default=0.030)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
