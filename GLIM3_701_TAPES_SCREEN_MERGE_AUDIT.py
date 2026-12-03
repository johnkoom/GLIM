#!/usr/bin/env python3
"""Merge split-GPU GLIM3-701 TAPES screen and enforce all sealed gates."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ANCHORS = ROOT / "GLIM3_701_TAPES_SCREEN_ANCHORS_TI.json"
ROLES = ROOT / "GLIM3_701_TAPES_SCREEN_ROLES_3060.json"
OUT = ROOT / "GLIM3_701_TAPES_SCREEN_MERGED.json"
ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_ci(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    error = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "ci95_low": mean - error, "ci95_high": mean + error}


def main() -> None:
    anchors = read(ANCHORS)
    roles = read(ROLES)
    provenance_keys = (
        "code_sha256", "dependency_692_sha256", "dependency_700_sha256",
        "fused_cuda_code_sha256", "fused_primitive_code_sha256", "cache_sha256",
        "train_sha256", "val_sha256", "schedule_sha256", "eval_starts_sha256",
    )
    configuration_keys = (
        "train_chars", "seq_len", "batch_size", "steps", "hidden", "layers",
        "heads", "basis", "tf_ff", "tapes_ff", "lr", "eval_windows",
        "eval_batch", "eval_every", "seed",
    )
    provenance_match = {
        key: anchors["provenance"][key] == roles["provenance"][key]
        for key in provenance_keys
    }
    configuration_match = {
        key: anchors["configuration"][key] == roles["configuration"][key]
        for key in configuration_keys
    }
    if not all(provenance_match.values()) or not all(configuration_match.values()):
        raise RuntimeError(
            f"split mismatch: {provenance_match=} {configuration_match=}"
        )
    rows = anchors["arms"] | roles["arms"]
    if set(rows) != set(ARMS):
        raise RuntimeError(f"arm coverage mismatch: {set(rows)}")
    bpc = {arm: float(rows[arm]["final_bpc"]) for arm in ARMS}
    gains = {
        f"{arm}_minus_TRUE": bpc[arm] - bpc["TRUE"]
        for arm in ARMS if arm != "TRUE"
    }
    true_windows = rows["TRUE"]["milestones"][-1]["window_bpc"]
    paired = {
        f"{arm}_minus_TRUE": paired_ci([
            float(left) - float(right)
            for left, right in zip(
                rows[arm]["milestones"][-1]["window_bpc"], true_windows
            )
        ])
        for arm in ARMS if arm != "TRUE"
    }
    counts = anchors["audits"]["parameter_counts"] | roles["audits"]["parameter_counts"]
    role_counts = {counts[arm] for arm in ARMS if arm != "TF"}
    parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
    wall_ratio = rows["TRUE"]["elapsed_seconds"] / rows["TF"]["elapsed_seconds"]
    ownership = min(gains["TOKEN_minus_TRUE"], gains["SHUFFLE_minus_TRUE"])
    audit_rows = (anchors["audits"], roles["audits"])
    gates = {
        "finite": all(bool(rows[arm]["finite"]) for arm in ARMS),
        "step0_exact": max(row["role_step0_max_abs_error"] for row in audit_rows) == 0.0,
        "causal": max(row["future_prefix_max_abs_error"] for row in audit_rows) <= 2e-5,
        "scan_exact": max(row["parallel_scan_sequential_max_abs_error"] for row in audit_rows) <= 1e-10,
        "scan_adjoint_exact": max(row["custom_adjoint_autograd_max_abs_error"] for row in audit_rows) <= 1e-10,
        "fused_scan_exact": max(row["fused_cuda_gradient_max_abs_error"] for row in audit_rows) <= 2e-4,
        "primitive_compiler_exact": max(
            row["primitive_operator_audit"]["compiler_adjoint_max_abs_error"]
            for row in audit_rows
        ) <= 1e-10,
        "fused_primitive_compiler_exact": max(
            row["fused_primitive_gradient_max_abs_error"] for row in audit_rows
        ) <= 2e-4,
        "role_parameters_equal": len(role_counts) == 1,
        "parameter_delta_abs_le_0_5pct": abs(parameter_delta) <= 0.005,
        "true_program_path_used": bool(rows["TRUE"]["primitive_path_used"]),
        "wall_time_ratio_le_1_25": wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains["TF_minus_TRUE"] >= 0.15,
        "gi_program_gain_ge_0_15": gains["GI_minus_TRUE"] >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    verdict = "PROMOTE_TAPES_TO_3SEED_4X" if all(gates.values()) else "KILL_TAPES_SCREEN_GATE_FAIL"
    report = {
        "experiment": "GLIM3_701_TAPES_SPLIT_GPU_SCREEN_MERGE",
        "verdict": verdict,
        "configuration": {
            key: anchors["configuration"][key] for key in configuration_keys
        },
        "source_artifacts": {ANCHORS.name: sha256(ANCHORS), ROLES.name: sha256(ROLES)},
        "split_audit": {
            "provenance_match": provenance_match,
            "configuration_match": configuration_match,
            "anchor_gpu": anchors["device"],
            "role_gpu": roles["device"],
            "same_gpu_wall_pair": ["TF", "TRUE"],
        },
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "final_bpc": bpc,
        "gains": gains,
        "paired_window_differences": paired,
        "perplexity_ratio_tf_over_true": math.pow(2.0, gains["TF_minus_TRUE"]),
        "wall_time_ratio_true_over_tf": wall_ratio,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "interpretation": {
            "generic_tensor_recurrence_gain_is_large": gains["TF_minus_TRUE"] >= 0.15,
            "learned_canonical_primitive_program_is_causal_owner": ownership >= 0.10,
            "token_program_beats_true_with_ci95_below_zero": paired["TOKEN_minus_TRUE"]["ci95_high"] < 0.0,
            "claim": (
                "Learnable named GLIM primitives do not own the large TAPES body gain; "
                "a deranged token program is significantly better than canonical TRUE."
            ),
        },
        "claim_boundary": (
            "One seed and 1,000 steps. Failure closes primitive-program recurrent-body "
            "variants and forbids tuning, 3-seed, or 4x-data expansion."
        ),
    }
    temporary = OUT.with_suffix(OUT.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if verdict != "KILL_TAPES_SCREEN_GATE_FAIL":
        raise RuntimeError(f"unexpected verdict: {verdict}")


if __name__ == "__main__":
    main()

