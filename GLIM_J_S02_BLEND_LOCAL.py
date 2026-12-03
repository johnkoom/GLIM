#!/usr/bin/env python3
"""GLIM-J S02: nested prompt-held-out blend of J15 and S01 auxiliary predictions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from GLIM_J_00_COLAB import apply_thresholds, compute_metrics, fit_thresholds
from GLIM_J_15A_COLAB import sha256_file
from GLIM_J_15_COLAB import prompt_comparison
from GLIM_R_02_LOCAL import atomic_json_dump


CODE_VERSION = "GLIM_J_S02"


def nested_blend(
    targets: np.ndarray,
    groups: np.ndarray,
    baseline: np.ndarray,
    auxiliary: np.ndarray,
    alphas: list[float],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    prompt_groups = sorted(set(groups.tolist()))
    continuous = np.full_like(targets, np.nan, dtype=np.float32)
    integer = np.zeros_like(targets, dtype=np.int64)
    folds = []
    for heldout in prompt_groups:
        inner = groups != heldout
        outer = groups == heldout
        candidates = []
        for alpha in alphas:
            inner_prediction = (1.0 - alpha) * baseline[inner] + alpha * auxiliary[inner]
            thresholds = fit_thresholds(targets[inner], inner_prediction)
            inner_integer = apply_thresholds(inner_prediction, thresholds)
            inner_metrics = compute_metrics(targets[inner], inner_integer)
            candidates.append(
                {
                    "alpha": alpha,
                    "thresholds": thresholds,
                    "inner_metrics": inner_metrics,
                }
            )
        selected = min(
            candidates,
            key=lambda row: (
                row["inner_metrics"]["joint_proxy"],
                row["inner_metrics"]["mean_rmse"],
                row["alpha"],
            ),
        )
        outer_prediction = (
            (1.0 - selected["alpha"]) * baseline[outer]
            + selected["alpha"] * auxiliary[outer]
        )
        outer_integer = apply_thresholds(outer_prediction, selected["thresholds"])
        continuous[outer] = outer_prediction
        integer[outer] = outer_integer
        folds.append(
            {
                "heldout_prompt": heldout,
                "selected_alpha": selected["alpha"],
                "thresholds": selected["thresholds"].tolist(),
                "inner_metrics": selected["inner_metrics"],
                "outer_metrics": compute_metrics(targets[outer], outer_integer),
            }
        )
    if np.isnan(continuous).any():
        raise AssertionError("nested blend predictions incomplete")
    return continuous, integer, folds


def run_command(args: argparse.Namespace) -> None:
    cache = np.load(args.s01_predictions)
    required = {
        "val_targets",
        "val_groups",
        "j15_continuous",
        "j15_integer",
        "aligned_continuous",
        "aligned_integer",
        "shuffled_continuous",
        "shuffled_integer",
    }
    if not required.issubset(cache.files):
        raise AssertionError("S01 prediction fields missing")
    targets = cache["val_targets"].astype(np.float32)
    groups = cache["val_groups"].astype(str)
    j15_continuous = cache["j15_continuous"].astype(np.float32)
    j15_integer = cache["j15_integer"].astype(np.int64)
    aligned = cache["aligned_continuous"].astype(np.float32)
    shuffled = cache["shuffled_continuous"].astype(np.float32)
    alphas = [float(value) for value in args.alphas.split(",")]
    baseline_continuous, baseline_integer, baseline_folds = nested_blend(
        targets, groups, j15_continuous, j15_continuous, [0.0]
    )
    candidate_continuous, candidate_integer, candidate_folds = nested_blend(
        targets, groups, j15_continuous, aligned, alphas
    )
    control_continuous, control_integer, control_folds = nested_blend(
        targets, groups, j15_continuous, shuffled, alphas
    )
    metric_table = {
        "recorded_j15": {
            "continuous": compute_metrics(targets, j15_continuous),
            "integer": compute_metrics(targets, j15_integer),
        },
        "nested_recalibrated_j15": {
            "continuous": compute_metrics(targets, baseline_continuous),
            "integer": compute_metrics(targets, baseline_integer),
        },
        "aligned_aux_blend": {
            "continuous": compute_metrics(targets, candidate_continuous),
            "integer": compute_metrics(targets, candidate_integer),
        },
        "shuffled_aux_blend": {
            "continuous": compute_metrics(targets, control_continuous),
            "integer": compute_metrics(targets, control_integer),
        },
    }
    baseline = metric_table["nested_recalibrated_j15"]["integer"]
    candidate = metric_table["aligned_aux_blend"]["integer"]
    control = metric_table["shuffled_aux_blend"]["integer"]
    gain_baseline = baseline["joint_proxy"] - candidate["joint_proxy"]
    gain_control = control["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    prompt_groups = sorted(set(groups.tolist()))
    versus_baseline, wins_baseline = prompt_comparison(
        targets, groups, prompt_groups, candidate_integer, baseline_integer
    )
    versus_control, wins_control = prompt_comparison(
        targets, groups, prompt_groups, candidate_integer, control_integer
    )
    checks = {
        "joint_gain_over_nested_j15_at_least_0.010": gain_baseline >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_nested_j15_at_least_6": wins_baseline >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_blend_at_least_0.010": gain_control >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_blend_at_least_6": wins_control >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / (
        "glim_j_s02_PROMOTED_predictions.npz"
        if passed
        else "glim_j_s02_BLOCKED_predictions.npz"
    )
    np.savez_compressed(
        prediction_path,
        val_targets=targets,
        val_groups=groups,
        nested_j15_continuous=baseline_continuous,
        nested_j15_integer=baseline_integer,
        candidate_continuous=candidate_continuous,
        candidate_integer=candidate_integer,
        control_continuous=control_continuous,
        control_integer=control_integer,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Can conservative nested blending retain label-aligned NLI auxiliary signal while removing its RMSE shift?",
            "invariant": "S01 OOF predictions, nine prompt groups, integer metrics and threshold fitter.",
            "single_change": "Choose J15/aux blend alpha and thresholds on the other eight prompts, then apply to the held-out prompt.",
            "control": "Nested recalibrated J15 and an identical blend with shuffled-label auxiliary predictions.",
            "claim_boundary": "A pass is still provided-prompt OOF evidence, not hidden-test proof.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "s01_predictions_sha256": sha256_file(args.s01_predictions),
        },
        "alphas": alphas,
        "metrics": metric_table,
        "comparison": {
            "joint_gain_over_nested_j15": gain_baseline,
            "rmse_regression_vs_nested_j15": rmse_regression,
            "spearman_regression_vs_nested_j15": spearman_regression,
            "prompt_wins_over_nested_j15": wins_baseline,
            "joint_gain_over_shuffled_blend": gain_control,
            "prompt_wins_over_shuffled_blend": wins_control,
            "versus_nested_j15_by_prompt": versus_baseline,
            "versus_shuffled_by_prompt": versus_control,
        },
        "folds": {
            "nested_j15": baseline_folds,
            "aligned_aux_blend": candidate_folds,
            "shuffled_aux_blend": control_folds,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "S02_AUX_BLEND_PROMOTED" if passed else "S02_AUX_BLEND_REJECTED",
            "eligible_for_j20_inheritance": passed,
        },
        "artifacts": {
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
        },
    }
    audit_path = output_dir / "glim_j_s02_audit.json"
    atomic_json_dump(report, audit_path)
    print(json.dumps({"verdict": report["gate"]["verdict"], "metrics": metric_table, "comparison": report["comparison"], "checks": checks, "prediction": str(prediction_path), "audit": str(audit_path)}, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    assert [float(value) for value in "0,0.5,1".split(",")] == [0.0, 0.5, 1.0]
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--s01-predictions", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--alphas", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    run.add_argument("--minimum-joint-gain", type=float, default=0.010)
    run.add_argument("--maximum-metric-regression", type=float, default=0.005)
    run.add_argument("--minimum-prompt-wins", type=int, default=6)
    run.add_argument("--minimum-control-gain", type=float, default=0.010)
    run.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    run.set_defaults(function=run_command)
    test = sub.add_parser("self-test")
    test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
