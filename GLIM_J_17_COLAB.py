#!/usr/bin/env python3
"""GLIM-J17: prompt-balanced cross-prompt integer calibration for J15.

Experiment card
---------------
Question:
    Does equal prompt weighting prevent large prompt groups from steering J15's
    integer thresholds away from unseen-prompt generalization?
Invariant:
    J15 aligned-fusion continuous OOF predictions, targets, prompt groups,
    integer range, threshold grid, coordinate-search passes, and metrics.
Single change:
    For each held-out prompt and score axis, choose thresholds by the unweighted
    mean of per-prompt RMSE-minus-Spearman over the other eight prompts.
Controls:
    J15's recorded per-fold integers and the J13-style pooled cross-prompt fit on
    the same J15 continuous predictions.
Pre-registered gate:
    Versus J15, integer joint gain >= 0.010, neither primary metric regresses by
    more than 0.005, and at least 6/9 prompts improve. To attribute the result
    to prompt balancing, joint must also beat pooled cross-prompt calibration by
    >= 0.005 and improve at least 5/9 prompts versus pooled.
Claim boundary:
    This changes only calibration of fixed J15 OOF scores on provided prompts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from GLIM_J_00_COLAB import (
    DEFAULT_THRESHOLDS,
    apply_thresholds,
    compute_metrics,
    fit_thresholds,
    spearman,
)
from GLIM_J_15A_COLAB import sha256_file


CODE_VERSION = "GLIM_J_17"
DOMAINS = ("content", "organization", "expression")


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def prompt_balanced_domain_objective(
    targets: np.ndarray,
    predictions: np.ndarray,
    groups: np.ndarray,
    thresholds: np.ndarray,
) -> float:
    integer = np.digitize(predictions, thresholds) + 1
    prompt_values = []
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        rmse = float(np.sqrt(np.mean((targets[mask] - integer[mask]) ** 2)))
        rho = spearman(targets[mask], integer[mask])
        prompt_values.append(rmse - rho)
    return float(np.mean(prompt_values))


def fit_prompt_balanced_thresholds(
    targets: np.ndarray,
    predictions: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    thresholds = DEFAULT_THRESHOLDS.copy()
    candidates = np.arange(1.05, 4.96, 0.05)
    for domain_index in range(len(DOMAINS)):
        domain_thresholds = thresholds[domain_index].copy()
        for _ in range(3):
            for boundary in range(4):
                lower = (
                    1.0
                    if boundary == 0
                    else domain_thresholds[boundary - 1] + 0.05
                )
                upper = (
                    5.0
                    if boundary == 3
                    else domain_thresholds[boundary + 1] - 0.05
                )
                best_value = domain_thresholds[boundary]
                best_objective = float("inf")
                for candidate in candidates[
                    (candidates >= lower) & (candidates <= upper)
                ]:
                    trial = domain_thresholds.copy()
                    trial[boundary] = candidate
                    objective = prompt_balanced_domain_objective(
                        targets[:, domain_index],
                        predictions[:, domain_index],
                        groups,
                        trial,
                    )
                    key = (objective, float(candidate))
                    if key < (best_objective, float(best_value)):
                        best_objective = objective
                        best_value = candidate
                domain_thresholds[boundary] = best_value
        thresholds[domain_index] = domain_thresholds
    return thresholds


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
    cache = np.load(args.j15_predictions)
    targets = cache["val_targets"].astype(np.float64)
    groups = cache["val_groups"].astype(str)
    continuous = cache["aligned_continuous"].astype(np.float64)
    baseline_integer = cache["aligned_integer"].astype(np.int64)
    if not (
        targets.shape == continuous.shape == baseline_integer.shape
        and targets.shape[1] == len(DOMAINS)
    ):
        raise AssertionError("J15 prediction matrices are inconsistent")
    prompt_groups = sorted(set(groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    balanced_integer = np.zeros_like(baseline_integer)
    pooled_integer = np.zeros_like(baseline_integer)
    folds = []
    balanced_thresholds = []
    pooled_thresholds = []
    for heldout in prompt_groups:
        fit_mask = groups != heldout
        test_mask = groups == heldout
        balanced = fit_prompt_balanced_thresholds(
            targets[fit_mask], continuous[fit_mask], groups[fit_mask]
        )
        pooled = fit_thresholds(targets[fit_mask], continuous[fit_mask])
        balanced_integer[test_mask] = apply_thresholds(
            continuous[test_mask], balanced
        )
        pooled_integer[test_mask] = apply_thresholds(continuous[test_mask], pooled)
        balanced_thresholds.append(balanced)
        pooled_thresholds.append(pooled)
        folds.append(
            {
                "heldout_prompt": heldout,
                "fit_examples": int(fit_mask.sum()),
                "test_examples": int(test_mask.sum()),
                "balanced_thresholds": balanced.tolist(),
                "pooled_thresholds": pooled.tolist(),
                "baseline": compute_metrics(
                    targets[test_mask], baseline_integer[test_mask]
                ),
                "balanced": compute_metrics(
                    targets[test_mask], balanced_integer[test_mask]
                ),
                "pooled": compute_metrics(
                    targets[test_mask], pooled_integer[test_mask]
                ),
            }
        )

    metrics = {
        "j15_baseline": compute_metrics(targets, baseline_integer),
        "pooled_cross_prompt": compute_metrics(targets, pooled_integer),
        "prompt_balanced_cross_prompt": compute_metrics(targets, balanced_integer),
    }
    baseline = metrics["j15_baseline"]
    pooled = metrics["pooled_cross_prompt"]
    candidate = metrics["prompt_balanced_cross_prompt"]
    joint_gain_vs_j15 = baseline["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    joint_gain_vs_pooled = pooled["joint_proxy"] - candidate["joint_proxy"]
    versus_j15, wins_vs_j15 = prompt_comparison(
        targets,
        groups,
        prompt_groups,
        balanced_integer,
        baseline_integer,
    )
    versus_pooled, wins_vs_pooled = prompt_comparison(
        targets,
        groups,
        prompt_groups,
        balanced_integer,
        pooled_integer,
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
        "joint_gain_vs_pooled_at_least_0.005": joint_gain_vs_pooled
        >= args.minimum_attribution_gain,
        "prompt_wins_vs_pooled_at_least_5": wins_vs_pooled
        >= args.minimum_attribution_prompt_wins,
    }
    passed = all(checks.values())
    balanced_threshold_array = np.asarray(balanced_thresholds)
    pooled_threshold_array = np.asarray(pooled_thresholds)

    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Does equal prompt weighting improve J15 integer calibration "
                "for an unseen prompt?"
            ),
            "invariant": (
                "J15 continuous OOF predictions, targets, prompt groups, integer "
                "range, threshold grid, search passes, and metrics."
            ),
            "single_change": (
                "Optimize the unweighted mean of per-prompt RMSE-minus-Spearman."
            ),
            "controls": (
                "J15 recorded integers and pooled cross-prompt calibration on "
                "the same J15 continuous predictions."
            ),
            "claim_boundary": (
                "Calibration-only audit on provided prompt groups; no hidden-test "
                "or representation claim."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j15_predictions": str(Path(args.j15_predictions).resolve()),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "examples": len(targets),
            "prompt_groups": prompt_groups,
            "threshold_grid_start": 1.05,
            "threshold_grid_stop": 4.95,
            "threshold_grid_step": 0.05,
            "coordinate_passes": 3,
        },
        "metrics": metrics,
        "folds": folds,
        "threshold_stability": {
            "balanced_mean": balanced_threshold_array.mean(axis=0).tolist(),
            "balanced_std": balanced_threshold_array.std(axis=0).tolist(),
            "pooled_mean": pooled_threshold_array.mean(axis=0).tolist(),
            "pooled_std": pooled_threshold_array.std(axis=0).tolist(),
        },
        "comparison": {
            "joint_gain_vs_j15": joint_gain_vs_j15,
            "rmse_regression_vs_j15": rmse_regression,
            "spearman_regression_vs_j15": spearman_regression,
            "prompt_wins_vs_j15": wins_vs_j15,
            "versus_j15_by_prompt": versus_j15,
            "joint_gain_vs_pooled": joint_gain_vs_pooled,
            "prompt_wins_vs_pooled": wins_vs_pooled,
            "versus_pooled_by_prompt": versus_pooled,
        },
        "gate": {
            "thresholds": {
                "minimum_joint_gain_vs_j15": args.minimum_joint_gain,
                "maximum_metric_regression": args.maximum_metric_regression,
                "minimum_prompt_wins_vs_j15": args.minimum_prompt_wins,
                "minimum_joint_gain_vs_pooled": args.minimum_attribution_gain,
                "minimum_prompt_wins_vs_pooled": args.minimum_attribution_prompt_wins,
            },
            "checks": checks,
            "passed": passed,
            "verdict": (
                "PROMPT_BALANCED_CALIBRATION_PROMOTED"
                if passed
                else "PROMPT_BALANCED_CALIBRATION_REJECTED"
            ),
            "next": (
                "Promote balanced thresholds to J18."
                if passed
                else "Retain J15. With J16 also rejected, stop for a new meeting."
            ),
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(groups[index]),
            "target": targets[index].tolist(),
            "continuous": continuous[index].tolist(),
            "j15_integer": baseline_integer[index].tolist(),
            "pooled_integer": pooled_integer[index].tolist(),
            "balanced_integer": balanced_integer[index].tolist(),
        }
        for index in range(len(targets))
    ]
    np.savez_compressed(
        output_dir / "glim_j_17_balanced_calibration_predictions.npz",
        targets=targets,
        groups=groups,
        continuous=continuous,
        j15_integer=baseline_integer,
        pooled_integer=pooled_integer,
        balanced_integer=balanced_integer,
    )
    audit_path = output_dir / "glim_j_17_balanced_calibration_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_17_balanced_calibration_predictions.json"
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
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-attribution-gain", type=float, default=0.005)
    audit.add_argument("--minimum-attribution-prompt-wins", type=int, default=5)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
