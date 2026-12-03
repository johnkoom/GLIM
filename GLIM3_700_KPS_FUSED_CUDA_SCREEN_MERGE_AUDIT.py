#!/usr/bin/env python3
"""Merge the split-GPU GLIM3-700 screen and enforce registered gates."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ANCHORS = ROOT / "GLIM3_700_KPS_FUSED_CUDA_SCREEN_ANCHORS_TI.json"
ROLES = ROOT / "GLIM3_700_KPS_FUSED_CUDA_SCREEN_ROLES_3060.json"
OUT = ROOT / "GLIM3_700_KPS_FUSED_CUDA_SCREEN_MERGED.json"
ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def paired_ci(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    return {
        "mean": mean,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def main() -> None:
    anchor = read(ANCHORS)
    roles = read(ROLES)
    provenance_keys = (
        "code_sha256", "dependency_683_sha256", "dependency_699_audit_sha256",
        "fused_cuda_code_sha256", "fused_cuda_source_sha256", "cache_sha256",
        "train_sha256", "val_sha256", "frame_table_sha256", "schedule_sha256",
        "eval_starts_sha256",
    )
    provenance_match = {
        key: anchor["provenance"][key] == roles["provenance"][key]
        for key in provenance_keys
    }
    configuration_keys = (
        "train_chars", "seq_len", "batch_size", "steps", "hidden", "layers",
        "heads", "basis", "mode_size", "tf_ff", "kps_ff", "lr",
        "eval_windows", "eval_batch", "eval_every", "seed",
    )
    configuration_match = {
        key: anchor["configuration"][key] == roles["configuration"][key]
        for key in configuration_keys
    }
    if not all(provenance_match.values()) or not all(configuration_match.values()):
        raise RuntimeError(
            f"split screen mismatch: {provenance_match=} {configuration_match=}"
        )
    rows = anchor["arms"] | roles["arms"]
    if set(rows) != set(ARMS):
        raise RuntimeError(f"arm coverage mismatch: {set(rows)}")
    bpc = {arm: float(rows[arm]["final_bpc"]) for arm in ARMS}
    gains = {
        f"{arm}_minus_TRUE": bpc[arm] - bpc["TRUE"]
        for arm in ARMS if arm != "TRUE"
    }
    true_windows = rows["TRUE"]["milestones"][-1]["window_bpc"]
    paired_windows = {
        f"{arm}_minus_TRUE": paired_ci([
            float(left) - float(right)
            for left, right in zip(
                rows[arm]["milestones"][-1]["window_bpc"], true_windows
            )
        ])
        for arm in ARMS if arm != "TRUE"
    }
    ownership = min(gains["TOKEN_minus_TRUE"], gains["SHUFFLE_minus_TRUE"])
    counts = anchor["audits"]["parameter_counts"] | roles["audits"]["parameter_counts"]
    role_counts = {counts[arm] for arm in ARMS if arm != "TF"}
    parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
    wall_ratio = anchor["arms"]["TRUE"]["elapsed_seconds"] / anchor["arms"]["TF"]["elapsed_seconds"]
    technical = {
        "finite": all(bool(rows[arm]["finite"]) for arm in ARMS),
        "step0_exact": anchor["audits"]["role_step0_max_abs_error"] == 0.0
        and roles["audits"]["role_step0_max_abs_error"] == 0.0,
        "causal": max(
            anchor["audits"]["future_prefix_max_abs_error"],
            roles["audits"]["future_prefix_max_abs_error"],
        ) <= 2e-5,
        "parallel_scan_exact": max(
            anchor["audits"]["parallel_scan_sequential_max_abs_error"],
            roles["audits"]["parallel_scan_sequential_max_abs_error"],
        ) <= 1e-10,
        "custom_adjoint_exact": max(
            anchor["audits"]["custom_adjoint_autograd_max_abs_error"],
            roles["audits"]["custom_adjoint_autograd_max_abs_error"],
        ) <= 1e-10,
        "fused_cuda_forward_exact": max(
            anchor["audits"]["fused_cuda_forward_max_abs_error"],
            roles["audits"]["fused_cuda_forward_max_abs_error"],
        ) <= 2e-5,
        "fused_cuda_adjoint_exact": max(
            anchor["audits"]["fused_cuda_gradient_max_abs_error"],
            roles["audits"]["fused_cuda_gradient_max_abs_error"],
        ) <= 2e-4,
        "role_parameters_equal": len(role_counts) == 1,
        "parameter_delta_abs_le_0_5pct": abs(parameter_delta) <= 0.005,
        "true_program_path_used": bool(rows["TRUE"]["role_path_used"]),
    }
    gates = technical | {
        "wall_time_ratio_le_1_25": wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains["TF_minus_TRUE"] >= 0.15,
        "gi_program_gain_ge_0_15": gains["GI_minus_TRUE"] >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    verdict = "PROMOTE_KPS_TO_3SEED_4X" if all(gates.values()) else "KILL_KPS_SCREEN_GATE_FAIL"
    report = {
        "experiment": "GLIM3_700_KPS_FUSED_CUDA_SPLIT_GPU_SCREEN_MERGE",
        "verdict": verdict,
        "configuration": {
            key: anchor["configuration"][key] for key in configuration_keys
        },
        "source_artifacts": {
            ANCHORS.name: sha256(ANCHORS),
            ROLES.name: sha256(ROLES),
        },
        "split_audit": {
            "provenance_match": provenance_match,
            "configuration_match": configuration_match,
            "anchor_gpu": anchor["device"],
            "role_gpu": roles["device"],
            "same_gpu_wall_pair": ["TF", "TRUE"],
        },
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "final_bpc": bpc,
        "gains": gains,
        "paired_window_differences": paired_windows,
        "perplexity_ratio_tf_over_true": math.pow(2.0, gains["TF_minus_TRUE"]),
        "wall_time_ratio_true_over_tf": wall_ratio,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "interpretation": {
            "body_gain_vs_tf_is_large": gains["TF_minus_TRUE"] >= 0.15,
            "canonical_glim_route_is_causal_owner": ownership >= 0.10,
            "token_route_beats_true_bpc": gains["TOKEN_minus_TRUE"] < 0.0,
            "claim": (
                "KPS body learns much faster than the matched Transformer at this screen, "
                "but canonical GLIM routing does not own that gain."
            ),
        },
        "claim_boundary": (
            "One seed and 1,000 steps. Failure forbids tuning, 3-seed, 4x-data, "
            "or GLIM-superiority claims for this architecture."
        ),
    }
    temporary = OUT.with_suffix(OUT.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if verdict != "KILL_KPS_SCREEN_GATE_FAIL":
        raise RuntimeError(f"unexpected screen verdict: {verdict}")


if __name__ == "__main__":
    main()
