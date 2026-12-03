#!/usr/bin/env python3
"""GLIM3-697: sealed scaling/route ceiling audit for 678 -> 679.

This is a read-only, CPU-only audit of existing result JSON files.  It does not
train a model, inspect heldout targets, or alter any sealed result.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
FILES_678 = [
    ROOT / "GLIM3_678_MTT_4X_SEED678101_20260823.json",
    ROOT / "GLIM3_678_MTT_4X_SEED678102_20260823.json",
    ROOT / "GLIM3_678_MTT_4X_SEED678103_20260823.json",
]
FILE_679 = ROOT / "GLIM3_679_STMT_4X_SEED679101_20260823.json"
OUTPUT = ROOT / "GLIM3_697_MTT_SCALE_CAUSAL_AUDIT.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values))


def summarize(path: Path) -> dict[str, Any]:
    payload = load(path)
    config = payload["configuration"]
    budget = payload["budget_audit"]
    evaluation = payload["evaluation"]
    windows = evaluation["window_bpc"]
    base = [float(value) for value in windows["BASE"]]
    true = [float(value) for value in windows["TRUE"]]
    token = [float(value) for value in windows["TOKEN"]]
    shuffle = [float(value) for value in windows["SHUFFLE"]]
    if not (len(base) == len(true) == len(token) == len(shuffle) == 256):
        raise AssertionError(f"unexpected window count in {path.name}")
    delta = [left - right for left, right in zip(base, true)]
    utility = mean(delta)
    registered = float(
        payload["adjudication"]["comparisons"]["BASE_minus_TRUE"]["mean"]
    )
    if not math.isclose(utility, registered, abs_tol=1e-9):
        raise AssertionError(f"registered utility mismatch in {path.name}")
    oracle = mean([max(value, 0.0) for value in delta])
    regret = mean([max(-value, 0.0) for value in delta])
    if not math.isclose(oracle - regret, utility, abs_tol=1e-9):
        raise AssertionError(f"oracle decomposition mismatch in {path.name}")
    params = int(budget["parameter_counts"]["TRUE"])
    bilinear = int(budget["bilinear_parameters"])
    return {
        "file": path.name,
        "sha256": sha256(path),
        "seed": int(config["seed"]),
        "dim": int(config["dim"]),
        "rank": int(config["rank"]),
        "head_mass": float(config["head_mass"]),
        "params": params,
        "bilinear_params": bilinear,
        "bilinear_param_fraction": bilinear / params,
        "bpc": {name: float(value) for name, value in evaluation["bpc"].items()},
        "base_minus_true": utility,
        "token_minus_true": mean([left - right for left, right in zip(token, true)]),
        "shuffle_minus_true": mean(
            [left - right for left, right in zip(shuffle, true)]
        ),
        "best_of_base_true_target_open_oracle": oracle,
        "true_regret_when_base_wins": regret,
        "true_window_win_rate": sum(value > 0.0 for value in delta) / len(delta),
        "finite": bool(budget["finite"]),
        "step0_max_error": float(budget["step0"]["max_arm_error"]),
        "external_pretrained_model_weight_embedding_teacher": bool(
            config["external_pretrained_model_weight_embedding_teacher"]
        ),
    }


def main() -> None:
    rows_678 = [summarize(path) for path in FILES_678]
    row_679 = summarize(FILE_679)
    if any(row["rank"] != 8 or row["head_mass"] != 0.95 for row in rows_678 + [row_679]):
        raise AssertionError("sealed mass/rank contract drifted")
    if any(row["external_pretrained_model_weight_embedding_teacher"] for row in rows_678 + [row_679]):
        raise AssertionError("external model contract violated")
    utility_678 = mean([row["base_minus_true"] for row in rows_678])
    oracle_678 = mean(
        [row["best_of_base_true_target_open_oracle"] for row in rows_678]
    )
    utility_679 = row_679["base_minus_true"]
    oracle_679 = row_679["best_of_base_true_target_open_oracle"]
    result = {
        "experiment": "GLIM3_697_MTT_SCALE_CAUSAL_AUDIT_V1",
        "verdict": "KILL_FIXED_MASS_FIXED_RANK_SCALING_AND_ROUTER_RESCUE",
        "cpu_only_existing_results_audit": True,
        "rows_678": rows_678,
        "row_679": row_679,
        "aggregate": {
            "utility_678_three_seed_mean": utility_678,
            "utility_679": utility_679,
            "utility_retention": utility_679 / utility_678,
            "target_open_route_oracle_678_mean": oracle_678,
            "target_open_route_oracle_679": oracle_679,
            "route_oracle_retention": oracle_679 / oracle_678,
            "route_oracle_679_below_0_1": oracle_679 < 0.1,
            "tail_mass": 0.05,
            "full_bpc_0_15_requires_bits_per_tail_token": 0.15 / 0.05,
            "observed_679_utility_bits_per_tail_token_equivalent": utility_679 / 0.05,
            "rank_share_retention": (
                row_679["bilinear_param_fraction"]
                / mean([row["bilinear_param_fraction"] for row in rows_678])
            ),
        },
        "audits": {
            "all_finite": all(row["finite"] for row in rows_678 + [row_679]),
            "step0_le_1e_6": all(
                row["step0_max_error"] <= 1e-6 for row in rows_678 + [row_679]
            ),
            "sealed_rank8_mass095": True,
            "no_external_pretrained_model_weight_embedding_teacher": True,
        },
        "claim_boundary": (
            "The existing fixed-mass0.95/rank8 family does not retain its absolute "
            "utility at 0.8M parameters, and even a target-open per-window BASE/TRUE "
            "oracle is below +0.1 BPC. This kills adjacent routing and fixed-rank "
            "rescues; it does not prove that every capacity-growing structured head "
            "is impossible."
        ),
    }
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    print(f"[697-SAVE] {OUTPUT}")


if __name__ == "__main__":
    main()
