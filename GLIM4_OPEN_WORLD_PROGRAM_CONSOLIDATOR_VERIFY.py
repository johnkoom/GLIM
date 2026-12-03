#!/usr/bin/env python3
"""Independent current-state verifier for the sealed GLIM4 GOPC algorithm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULTS = (
    "GLIM3_667_ICPF_4X_SEED667101_20260823.json",
    "GLIM3_667_ICPF_4X_SEED667102_20260823.json",
    "GLIM3_667_ICPF_4X_SEED667103_20260823.json",
)
CURRENT_FILES = {
    "code_667": "GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL.py",
    "dependency_666": "GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL.py",
    "dependency_648": "GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL.py",
    "dependency_647": "GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL.py",
    "dependency_663": "GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL.py",
    "cache": "glim_61_corpus_cache_50m.npz",
}
BOUNDARY_FILES = (
    "GLIM4_BASE_HYPOTHESIS_DIRECTION_AUDIT_2026-08-26.md",
    "GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md",
    "GLIM4_GOPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md",
    "GLIM4_OPEN_WORLD_PROGRAM_CONSOLIDATOR_FINAL_SPEC_2026-08-26.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def all_true(mapping: dict[str, Any]) -> bool:
    return bool(mapping) and all(value is True for value in mapping.values())


def contains_zero(interval: list[float]) -> bool:
    return float(interval[0]) <= 0.0 <= float(interval[1])


def verify_seed(path: Path, current_hashes: dict[str, str]) -> dict[str, Any]:
    result = read_json(path)
    final = result["final_test"]
    true = final["arms"]["TRUE"]
    versus_token = final["true_advantage"]["TRUE_vs_TOKEN"]
    versus_shuffle = final["true_advantage"]["TRUE_vs_SHUFFLE"]
    split_overlaps = result["fresh_character_split_audit"]["overlaps"]
    position_overlaps = result["position_audit"]["overlaps"]
    parameter_counts = result["identity_audit"]["parameter_counts"]
    hashes = result["hashes"]
    checks = {
        "sealed_verdict": result["verdict"] == "IRREDUCIBLE_PRIOR_FLOOR_1X_PASS",
        "all_preregistered_gates": all_true(result["gates"]),
        "final_evaluated": result["position_audit"]["final_targets_evaluated"] is True,
        "fresh_character_overlaps_zero": all(int(value) == 0 for value in split_overlaps.values()),
        "position_overlaps_zero": all(int(value) == 0 for value in position_overlaps.values()),
        "parameter_counts_equal": len(set(map(int, parameter_counts.values()))) == 1,
        "parameter_identity_exact": float(result["identity_audit"]["parameter_identity_max_error"]) == 0.0,
        "all_unk_identity_exact": float(result["identity_audit"]["all_unk"]["all_unk_step0_max_error"]) == 0.0,
        "finite": result["identity_audit"]["finite"] is True,
        "external_pretrained_absent": result["configuration"]["external_pretrained_model_weight_embedding_teacher"] is False,
        "memory_mix_cap_060": float(result["configuration"]["memory_probability_cap"]) == 0.60,
        "body_floor_040": float(result["configuration"]["irreducible_compositional_body_probability_floor"]) == 0.40,
        "code_sha_current": hashes["code"] == current_hashes["code_667"],
        "dependency_666_sha_current": hashes["dependency_666"] == current_hashes["dependency_666"],
        "dependency_648_sha_current": hashes["dependency_648"] == current_hashes["dependency_648"],
        "dependency_647_sha_current": hashes["dependency_647"] == current_hashes["dependency_647"],
        "dependency_663_sha_current": hashes["dependency_663"] == current_hashes["dependency_663"],
        "cache_sha_current": hashes["cache"] == current_hashes["cache"],
        "true_gain_gate_recomputed": float(true["gain"]["mean"]) >= 0.50 and float(true["gain"]["ci95"][0]) > 0.0,
        "token_ownership_gate_recomputed": float(versus_token["mean"]) >= 0.03 and float(versus_token["ci95"][0]) > 0.0,
        "shuffle_ownership_gate_recomputed": float(versus_shuffle["mean"]) >= 0.03 and float(versus_shuffle["ci95"][0]) > 0.0,
        "matched_memory_shared": "identical_probability_sha256" in final["shared_memory"],
    }
    return {
        "file": path.name,
        "file_sha256": sha256(path),
        "seed": int(result["configuration"]["seed"]),
        "checks": checks,
        "pass": all(checks.values()),
        "metrics": {
            "true_combined_bpc": float(true["combined_bpc"]),
            "true_body_gain_bpc": float(true["gain"]["mean"]),
            "true_minus_token_bpc": float(versus_token["mean"]),
            "true_minus_token_ci95": list(map(float, versus_token["ci95"])),
            "true_minus_shuffle_bpc": float(versus_shuffle["mean"]),
            "true_minus_shuffle_ci95": list(map(float, versus_shuffle["ci95"])),
            "final_events": int(result["position_audit"]["counts"]["final"]),
            "matched_memory_rate": float(final["shared_memory"]["matched_rate"]),
            "holdout_train_mass": float(result["fresh_character_split_audit"]["holdout_train_rate"]),
        },
    }


def verify_boundary(current_hashes: dict[str, str]) -> dict[str, Any]:
    gops_path = ROOT / "GLIM4_GOPS_40M_SEED4040001_20260826.json"
    gops = read_json(gops_path)
    far = gops["development"]["arms"]["TRUE"]["lag4_8_gain"]
    shuffle = gops["development"]["ownership"]["TRUE_minus_SHUFFLE"]["lag1_8"]
    checks = {
        "gops_killed": gops["verdict"] == "KILL_GOPS_DEV_GATE_FAIL_FINAL_UNTOUCHED",
        "gops_final_untouched": gops["final"]["status"] == "UNTOUCHED_DEV_GATE_FAIL",
        "gops_final_losses_not_evaluated": gops["positions"]["final"]["target_losses_evaluated"] is False,
        "far_state_ci_contains_zero": contains_zero(list(map(float, far["ci95"]))),
        "canonical_ownership_ci_contains_zero": contains_zero(list(map(float, shuffle["ci95"]))),
        "gops_code_sha_current": gops["provenance"]["code_sha256"] == current_hashes["gops_code"],
        "all_boundary_files_exist": all((ROOT / name).is_file() for name in BOUNDARY_FILES),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "gops_result_sha256": sha256(gops_path),
        "measured_boundary": {
            "true_lag4_8_gain_bpc": float(far["mean"]),
            "true_lag4_8_ci95": list(map(float, far["ci95"])),
            "true_minus_shuffle_lag1_8_bpc": float(shuffle["mean"]),
            "true_minus_shuffle_lag1_8_ci95": list(map(float, shuffle["ci95"])),
        },
    }


def run(output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    missing = [name for name in CURRENT_FILES.values() if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing authoritative files: {missing}")
    current_hashes = {
        key: sha256(ROOT / name) for key, name in CURRENT_FILES.items()
    }
    current_hashes["gops_code"] = sha256(ROOT / "GLIM4_GOPS_ONE_EXPERIMENT_LOCAL.py")
    seeds = [verify_seed(ROOT / name, current_hashes) for name in RESULTS]
    boundary = verify_boundary(current_hashes)
    aggregate = {
        "seed_count": len(seeds),
        "passed_seed_count": sum(item["pass"] for item in seeds),
        "mean_true_combined_bpc": mean(item["metrics"]["true_combined_bpc"] for item in seeds),
        "mean_true_minus_token_bpc": mean(item["metrics"]["true_minus_token_bpc"] for item in seeds),
        "mean_true_minus_shuffle_bpc": mean(item["metrics"]["true_minus_shuffle_bpc"] for item in seeds),
        "minimum_token_ci95_lower": min(item["metrics"]["true_minus_token_ci95"][0] for item in seeds),
        "minimum_shuffle_ci95_lower": min(item["metrics"]["true_minus_shuffle_ci95"][0] for item in seeds),
        "final_events_per_seed": sorted({item["metrics"]["final_events"] for item in seeds}),
        "holdout_train_mass": sorted({item["metrics"]["holdout_train_mass"] for item in seeds}),
    }
    final_checks = {
        "three_of_three_seeds_pass": len(seeds) == 3 and all(item["pass"] for item in seeds),
        "aggregate_token_ownership_ge_003": aggregate["mean_true_minus_token_bpc"] >= 0.03,
        "aggregate_shuffle_ownership_ge_003": aggregate["mean_true_minus_shuffle_bpc"] >= 0.03,
        "all_control_ci_lowers_positive": aggregate["minimum_token_ci95_lower"] > 0.0 and aggregate["minimum_shuffle_ci95_lower"] > 0.0,
        "program_predictive_boundary_verified": boundary["pass"],
    }
    passed = all(final_checks.values())
    report = {
        "schema": "GLIM4_GOPC_FINAL_VERIFICATION_V1",
        "verdict": "GOPC_OPEN_WORLD_ALGORITHM_VERIFIED" if passed else "GOPC_VERIFICATION_FAIL",
        "claim": "unseen-Hangul input next-known-character compositional cold start plus causal identity consolidation",
        "not_claimed": [
            "full-LM superiority",
            "unseen-output generation",
            "persistent GLIM-owned long-range semantic state",
            "storage latency or energy superiority",
            "Transformer RWKV or xLSTM superiority",
        ],
        "current_hashes": current_hashes,
        "result_seeds": seeds,
        "aggregate": aggregate,
        "boundary": boundary,
        "final_checks": final_checks,
        "verifier_sha256": sha256(Path(__file__)),
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "aggregate": aggregate}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "GLIM4_GOPC_FINAL_VERIFICATION_20260826.json",
    )
    raise SystemExit(run(parser.parse_args().output.resolve()))


if __name__ == "__main__":
    main()

