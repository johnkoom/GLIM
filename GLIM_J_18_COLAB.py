#!/usr/bin/env python3
"""GLIM-J18: rank-preserving distribution-matched integerization.

Experiment card
---------------
Question:
    Can J15's compressed score occupancy be repaired without changing its
    continuous ordering?
Invariant:
    J15 aligned-fusion continuous OOF scores, targets, prompt groups, 1..5
    integer output, and evaluation metrics.
Single change:
    For each held-out prompt and axis, round targets from the other eight
    prompts half-up to 1..5, measure their class proportions, and place the four
    score boundaries at matching quantiles of the other prompts' continuous
    predictions. Applying monotone thresholds preserves the score ordering.
Controls:
    J15 recorded integers and J17 prompt-balanced calibration on the same rows.
Pre-registered gate:
    Versus J15: integer joint gain >= 0.010, neither primary metric regresses by
    more than 0.005, and at least 6/9 prompts improve. Candidate joint must also
    beat J17 by >= 0.005.
Claim boundary:
    A pass validates one integerization rule on simulated unseen provided
    prompts only; it does not prove hidden-test or general GLIM improvement.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from GLIM_J_00_COLAB import apply_thresholds, compute_metrics
from GLIM_J_15A_COLAB import sha256_file


CODE_VERSION = "GLIM_J_18"
DOMAINS = ("content", "organization", "expression")


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def half_up_integer(targets: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(np.asarray(targets) + 0.5), 1, 5).astype(np.int64)


def class_histogram(values: np.ndarray) -> list[int]:
    return [int((values == score).sum()) for score in range(1, 6)]


def fit_distribution_thresholds(
    targets: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, dict]:
    rounded = half_up_integer(targets)
    thresholds = np.empty((len(DOMAINS), 4), dtype=np.float64)
    diagnostics = {}
    for domain_index, domain in enumerate(DOMAINS):
        labels = rounded[:, domain_index]
        scores = predictions[:, domain_index].astype(np.float64)
        histogram = class_histogram(labels)
        cumulative_quantiles = np.cumsum(histogram)[:-1] / len(labels)
        domain_thresholds = []
        for quantile in cumulative_quantiles:
            if quantile <= 0.0:
                value = float(scores.min() - 1e-6)
            elif quantile >= 1.0:
                value = float(scores.max() + 1e-6)
            else:
                value = float(np.quantile(scores, quantile, method="linear"))
            if domain_thresholds and value <= domain_thresholds[-1]:
                value = domain_thresholds[-1] + 1e-8
            domain_thresholds.append(value)
        thresholds[domain_index] = domain_thresholds
        diagnostics[domain] = {
            "rounded_target_histogram_1_to_5": histogram,
            "rounded_target_proportions_1_to_5": [
                count / len(labels) for count in histogram
            ],
            "cumulative_quantiles": cumulative_quantiles.tolist(),
            "thresholds": domain_thresholds,
            "fit_prediction_range": [float(scores.min()), float(scores.max())],
        }
    return thresholds, diagnostics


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


def axis_histograms(values: np.ndarray) -> dict:
    return {
        domain: {
            str(score): int((values[:, index] == score).sum())
            for score in range(1, 6)
        }
        for index, domain in enumerate(DOMAINS)
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j15 = np.load(args.j15_predictions)
    j17 = np.load(args.j17_predictions)
    targets = j15["val_targets"].astype(np.float64)
    groups = j15["val_groups"].astype(str)
    continuous = j15["aligned_continuous"].astype(np.float64)
    j15_integer = j15["aligned_integer"].astype(np.int64)
    if not np.allclose(targets, j17["targets"], atol=1e-6, rtol=0):
        raise AssertionError("J15/J17 target order mismatch")
    if not np.array_equal(groups, j17["groups"].astype(str)):
        raise AssertionError("J15/J17 prompt order mismatch")
    if not np.allclose(continuous, j17["continuous"], atol=1e-6, rtol=0):
        raise AssertionError("J15/J17 continuous score order mismatch")
    if not np.array_equal(j15_integer, j17["j15_integer"].astype(np.int64)):
        raise AssertionError("J15 integer control changed")
    j17_integer = j17["balanced_integer"].astype(np.int64)
    prompt_groups = sorted(set(groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    candidate_integer = np.zeros_like(j15_integer)
    folds = []
    fold_thresholds = []
    for heldout in prompt_groups:
        fit_mask = groups != heldout
        test_mask = groups == heldout
        thresholds, fit_diagnostics = fit_distribution_thresholds(
            targets[fit_mask], continuous[fit_mask]
        )
        candidate_integer[test_mask] = apply_thresholds(
            continuous[test_mask], thresholds
        )
        fold_thresholds.append(thresholds)
        folds.append(
            {
                "heldout_prompt": heldout,
                "fit_examples": int(fit_mask.sum()),
                "test_examples": int(test_mask.sum()),
                "thresholds": thresholds.tolist(),
                "fit_diagnostics": fit_diagnostics,
                "candidate_histograms": axis_histograms(
                    candidate_integer[test_mask]
                ),
                "candidate": compute_metrics(
                    targets[test_mask], candidate_integer[test_mask]
                ),
                "j15_control": compute_metrics(
                    targets[test_mask], j15_integer[test_mask]
                ),
                "j17_control": compute_metrics(
                    targets[test_mask], j17_integer[test_mask]
                ),
            }
        )

    metrics = {
        "j15_control": compute_metrics(targets, j15_integer),
        "j17_control": compute_metrics(targets, j17_integer),
        "j18_distribution_matched": compute_metrics(targets, candidate_integer),
    }
    baseline = metrics["j15_control"]
    prior = metrics["j17_control"]
    candidate = metrics["j18_distribution_matched"]
    joint_gain_vs_j15 = baseline["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    joint_gain_vs_j17 = prior["joint_proxy"] - candidate["joint_proxy"]
    versus_j15, wins_vs_j15 = prompt_comparison(
        targets, groups, prompt_groups, candidate_integer, j15_integer
    )
    versus_j17, wins_vs_j17 = prompt_comparison(
        targets, groups, prompt_groups, candidate_integer, j17_integer
    )
    checks = {
        "joint_gain_vs_j15_at_least_0.010": joint_gain_vs_j15
        >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression
        <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression
        <= args.maximum_metric_regression,
        "prompt_wins_vs_j15_at_least_6": wins_vs_j15
        >= args.minimum_prompt_wins,
        "joint_gain_vs_j17_at_least_0.005": joint_gain_vs_j17
        >= args.minimum_prior_gain,
    }
    passed = all(checks.values())
    threshold_array = np.asarray(fold_thresholds)
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Can distribution-matched monotone thresholds repair J15's "
                "compressed integer occupancy without changing continuous ranks?"
            ),
            "invariant": (
                "J15 continuous OOF scores, targets, prompt groups, integer "
                "range, and metrics."
            ),
            "single_change": (
                "Use other-prompt rounded-target class proportions to place "
                "thresholds at matching score quantiles."
            ),
            "controls": "J15 recorded integers and J17 balanced calibration.",
            "claim_boundary": (
                "Simulated unseen provided-prompt integerization only; no "
                "hidden-test or representation claim."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j15_predictions": str(Path(args.j15_predictions).resolve()),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "j17_predictions": str(Path(args.j17_predictions).resolve()),
            "j17_predictions_sha256": sha256_file(args.j17_predictions),
            "examples": len(targets),
            "prompt_groups": prompt_groups,
            "target_rounding": "floor(target + 0.5), clipped to 1..5",
            "quantile_method": "numpy linear",
            "heldout_labels_used_for_thresholds": False,
        },
        "metrics": metrics,
        "folds": folds,
        "aggregate_histograms": {
            "rounded_targets": axis_histograms(half_up_integer(targets)),
            "j15_control": axis_histograms(j15_integer),
            "j17_control": axis_histograms(j17_integer),
            "j18_candidate": axis_histograms(candidate_integer),
        },
        "threshold_stability": {
            "mean": threshold_array.mean(axis=0).tolist(),
            "std": threshold_array.std(axis=0).tolist(),
            "minimum": threshold_array.min(axis=0).tolist(),
            "maximum": threshold_array.max(axis=0).tolist(),
        },
        "comparison": {
            "joint_gain_vs_j15": joint_gain_vs_j15,
            "rmse_regression_vs_j15": rmse_regression,
            "spearman_regression_vs_j15": spearman_regression,
            "prompt_wins_vs_j15": wins_vs_j15,
            "versus_j15_by_prompt": versus_j15,
            "joint_gain_vs_j17": joint_gain_vs_j17,
            "prompt_wins_vs_j17": wins_vs_j17,
            "versus_j17_by_prompt": versus_j17,
        },
        "gate": {
            "thresholds": {
                "minimum_joint_gain_vs_j15": args.minimum_joint_gain,
                "maximum_metric_regression": args.maximum_metric_regression,
                "minimum_prompt_wins_vs_j15": args.minimum_prompt_wins,
                "minimum_joint_gain_vs_j17": args.minimum_prior_gain,
            },
            "checks": checks,
            "passed": passed,
            "verdict": (
                "DISTRIBUTION_MATCHED_INTEGERIZATION_PROMOTED"
                if passed
                else "DISTRIBUTION_MATCHED_INTEGERIZATION_REJECTED"
            ),
            "next": (
                "Promote J18 integerization to J19 stability audit."
                if passed
                else "Retain J15; count one failed successor after the second meeting."
            ),
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(groups[index]),
            "target": targets[index].tolist(),
            "continuous": continuous[index].tolist(),
            "j15_integer": j15_integer[index].tolist(),
            "j17_integer": j17_integer[index].tolist(),
            "j18_integer": candidate_integer[index].tolist(),
        }
        for index in range(len(targets))
    ]
    np.savez_compressed(
        output_dir / "glim_j_18_distribution_predictions.npz",
        targets=targets,
        groups=groups,
        continuous=continuous,
        j15_integer=j15_integer,
        j17_integer=j17_integer,
        j18_integer=candidate_integer,
    )
    audit_path = output_dir / "glim_j_18_distribution_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_18_distribution_predictions.json"
    )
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
    audit.add_argument("--j15-predictions", required=True)
    audit.add_argument("--j17-predictions", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-prior-gain", type=float, default=0.005)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
