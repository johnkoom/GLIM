#!/usr/bin/env python3
"""Post-stop diagnostic for the J16/J17 meeting; never promotes a model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from GLIM_J_00_COLAB import DEFAULT_THRESHOLDS, apply_thresholds, compute_metrics
from GLIM_J_15A_COLAB import sha256_file


CODE_VERSION = "GLIM_J_17_MEETING_DIAGNOSTIC"
DOMAINS = ("content", "organization", "expression")


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def histograms(values: np.ndarray) -> dict:
    return {
        domain: {
            str(score): int((values[:, index] == score).sum())
            for score in range(1, 6)
        }
        for index, domain in enumerate(DOMAINS)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--j15-predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cache = np.load(args.j15_predictions)
    targets = cache["val_targets"].astype(np.float64)
    groups = cache["val_groups"].astype(str)
    continuous = cache["aligned_continuous"].astype(np.float64)
    j15_integer = cache["aligned_integer"].astype(np.int64)
    fixed_integer = apply_thresholds(continuous, DEFAULT_THRESHOLDS)
    nearest_target_integer = np.clip(np.floor(targets + 0.5), 1, 5).astype(np.int64)
    prompt_groups = sorted(set(groups.tolist()))
    fixed_prompt_wins = sum(
        compute_metrics(targets[groups == group], fixed_integer[groups == group])[
            "joint_proxy"
        ]
        < compute_metrics(targets[groups == group], j15_integer[groups == group])[
            "joint_proxy"
        ]
        for group in prompt_groups
    )
    report = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Post-stop diagnosis after two consecutive rejected successors. "
            "These values are not a promotion experiment."
        ),
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j15_predictions": str(Path(args.j15_predictions).resolve()),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "examples": len(targets),
            "prompt_groups": prompt_groups,
            "fixed_thresholds": DEFAULT_THRESHOLDS.tolist(),
        },
        "metrics": {
            "j15_continuous": compute_metrics(targets, continuous),
            "j15_integer": compute_metrics(targets, j15_integer),
            "fixed_rounding_diagnostic": compute_metrics(targets, fixed_integer),
            "nearest_target_integer_oracle": compute_metrics(
                targets, nearest_target_integer
            ),
        },
        "fixed_prompt_wins_vs_j15": fixed_prompt_wins,
        "histograms": {
            "j15": histograms(j15_integer),
            "fixed_rounding": histograms(fixed_integer),
            "nearest_target_integer": histograms(nearest_target_integer),
        },
        "continuous_ranges": {
            domain: [
                float(continuous[:, index].min()),
                float(continuous[:, index].max()),
            ]
            for index, domain in enumerate(DOMAINS)
        },
        "claim_boundary": (
            "The nearest-target result is an oracle ceiling diagnostic using "
            "labels and cannot be used at inference. Fixed rounding was examined "
            "post hoc and is not a pre-registered candidate."
        ),
    }
    atomic_json_dump(report, args.output)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
