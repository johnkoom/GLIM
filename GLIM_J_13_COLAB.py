#!/usr/bin/env python3
"""GLIM-J13: cross-prompt integer calibration on J12 OOF predictions.

Question:
    Can thresholds learned from simulated unseen prompts recover integer RMSE
    without using labels from the prompt being evaluated?
Invariant:
    J12 fold heads and continuous predictions, validation examples, prompt
    groups, integer 1..5 output, and all model parameters.
Branch:
    For each held-out prompt, fit the three ordinal threshold sets using only
    J12 OOF predictions from the other eight prompts.
Control:
    Compare against the original per-fold J12 integers on the same 400 essays.
Metrics:
    Aggregate/per-prompt RMSE, Spearman, joint proxy, threshold stability, and
    number of improved held-out prompts.
Gate:
    Joint proxy improves >=0.010, neither primary metric regresses >0.005, and
    at least six of nine held-out prompts improve.
Claim boundary:
    A pass validates cross-prompt integer calibration on the nine provided
    prompts only. It does not establish a stronger GLIM representation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


if Path("/app").is_dir():
    sys.path.insert(0, "/app")

from GLIM_J_00_COLAB import apply_thresholds, compute_metrics, fit_thresholds  # noqa: E402
from GLIM_J_08_COLAB import DOMAINS  # noqa: E402
from GLIM_J_09_COLAB import atomic_json_dump  # noqa: E402


CODE_VERSION = "GLIM_J_13"


def read_predictions(path: str | Path):
    with open(path, "r", encoding="utf-8-sig") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise AssertionError("J12 prediction file must be a non-empty list")
    ids = [str(row["essay_id"]) for row in rows]
    groups = np.asarray([str(row["prompt_num"]) for row in rows])
    targets = np.asarray([row["target"] for row in rows], dtype=np.float64)
    continuous = np.asarray([row["continuous"] for row in rows], dtype=np.float64)
    baseline_integer = np.asarray([row["integer"] for row in rows], dtype=np.int64)
    if targets.shape != continuous.shape or targets.shape != baseline_integer.shape:
        raise AssertionError("prediction matrices have inconsistent shapes")
    if targets.shape[1] != len(DOMAINS):
        raise AssertionError("prediction matrices must have three domains")
    return rows, ids, groups, targets, continuous, baseline_integer


def prompt_metrics(
    groups: np.ndarray, targets: np.ndarray, predictions: np.ndarray
) -> dict:
    return {
        group: compute_metrics(targets[groups == group], predictions[groups == group])
        for group in sorted(set(groups.tolist()))
    }


def audit_command(args: argparse.Namespace) -> None:
    rows, ids, groups, targets, continuous, baseline_integer = read_predictions(
        args.j12_predictions
    )
    prompt_groups = sorted(set(groups.tolist()))
    if len(prompt_groups) < 2:
        raise AssertionError("cross-prompt calibration requires multiple prompts")

    candidate_integer = np.zeros_like(baseline_integer)
    fold_thresholds = {}
    fold_records = []
    baseline_by_prompt = prompt_metrics(groups, targets, baseline_integer)
    for heldout in prompt_groups:
        fit_mask = groups != heldout
        test_mask = groups == heldout
        thresholds = fit_thresholds(targets[fit_mask], continuous[fit_mask])
        candidate_integer[test_mask] = apply_thresholds(
            continuous[test_mask], thresholds
        )
        fold_thresholds[heldout] = thresholds.tolist()
        baseline_metrics = baseline_by_prompt[heldout]
        candidate_metrics = compute_metrics(
            targets[test_mask], candidate_integer[test_mask]
        )
        fold_records.append(
            {
                "heldout_prompt": heldout,
                "examples": int(test_mask.sum()),
                "thresholds": thresholds.tolist(),
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "joint_improvement": (
                    baseline_metrics["joint_proxy"]
                    - candidate_metrics["joint_proxy"]
                ),
            }
        )

    baseline_metrics = compute_metrics(targets, baseline_integer)
    candidate_metrics = compute_metrics(targets, candidate_integer)
    joint_improvement = (
        baseline_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    rmse_change = (
        candidate_metrics["mean_rmse"] - baseline_metrics["mean_rmse"]
    )
    spearman_change = (
        candidate_metrics["mean_spearman"]
        - baseline_metrics["mean_spearman"]
    )
    improved_prompts = sum(record["joint_improvement"] > 0 for record in fold_records)
    gate_pass = (
        joint_improvement >= args.minimum_joint_gain
        and rmse_change <= args.maximum_metric_regression
        and spearman_change >= -args.maximum_metric_regression
        and improved_prompts >= args.minimum_improved_prompts
    )
    final_thresholds = fit_thresholds(targets, continuous)
    threshold_array = np.asarray(
        [fold_thresholds[group] for group in prompt_groups], dtype=np.float64
    )
    report = {
        "code_version": CODE_VERSION,
        "question": "Does cross-prompt OOF calibration repair integerization?",
        "invariants": {
            "j12_predictions": str(args.j12_predictions),
            "examples": len(rows),
            "prompt_groups": prompt_groups,
            "model_parameters_changed": False,
            "continuous_predictions_changed": False,
        },
        "baseline": baseline_metrics,
        "cross_prompt_calibrated": candidate_metrics,
        "changes": {
            "joint_improvement": joint_improvement,
            "rmse_change": rmse_change,
            "spearman_change": spearman_change,
            "improved_prompts": improved_prompts,
            "total_prompts": len(prompt_groups),
        },
        "fold_thresholds": fold_thresholds,
        "threshold_stability": {
            "mean": threshold_array.mean(axis=0).tolist(),
            "std": threshold_array.std(axis=0).tolist(),
            "final_fit_all_oof": final_thresholds.tolist(),
        },
        "folds": fold_records,
        "gate": {
            "minimum_joint_gain": args.minimum_joint_gain,
            "maximum_metric_regression": args.maximum_metric_regression,
            "minimum_improved_prompts": args.minimum_improved_prompts,
            "pass": gate_pass,
            "verdict": (
                "CROSS_PROMPT_CALIBRATION_PROMOTED"
                if gate_pass
                else "CROSS_PROMPT_CALIBRATION_REJECTED"
            ),
            "next": (
                "Carry final OOF thresholds into J14 scorer experiments."
                if gate_pass
                else "Keep J12 integer rule and move to representation/head changes."
            ),
        },
        "claim_boundary": (
            "This result changes only integer calibration on provided prompt "
            "groups; it is not evidence of a stronger GLIM representation."
        ),
    }
    output_rows = []
    for index, row in enumerate(rows):
        output_rows.append(
            {
                "essay_id": ids[index],
                "prompt_num": str(groups[index]),
                "target": targets[index].tolist(),
                "continuous": continuous[index].tolist(),
                "j12_integer": baseline_integer[index].tolist(),
                "j13_integer": candidate_integer[index].tolist(),
            }
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(output_rows, output_dir / "glim_j_13_predictions.json")
    atomic_json_dump(report, output_dir / "glim_j_13_calibration_audit.json")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(
        f"[J13-{'PASS' if gate_pass else 'REJECT'}] "
        f"output={output_dir / 'glim_j_13_calibration_audit.json'}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--j12-predictions", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-improved-prompts", type=int, default=6)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
