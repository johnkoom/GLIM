#!/usr/bin/env python3
"""Aggregate the three sealed CEPS natural-experiment arms exactly once."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ORDER64_10M_BPC = 4.096600


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--true", type=Path, required=True)
    parser.add_argument("--shuffle", type=Path, required=True)
    parser.add_argument("--flat", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    rows = {
        "CEPS_TRUE": load(args.true),
        "CEPS_SHUFFLE": load(args.shuffle),
        "FLAT_FULL": load(args.flat),
    }
    for name, row in rows.items():
        if row["arm"] != name or row["verdict"] != "ARM_COMPLETE":
            raise RuntimeError(f"arm identity or completion mismatch: {name}")
    code_hashes = {row["provenance"]["code_sha256"] for row in rows.values()}
    cache_hashes = {row["provenance"]["cache_sha256"] for row in rows.values()}
    train_hashes = {row["provenance"]["train_sha256"] for row in rows.values()}
    validation_hashes = {row["provenance"]["validation_sha256"] for row in rows.values()}
    true = rows["CEPS_TRUE"]
    shuffle = rows["CEPS_SHUFFLE"]
    flat = rows["FLAT_FULL"]
    bench = load(args.bench)
    if bench["experiment"] != "GLIM4_01_CEPS_MATCHED_INFERENCE_BENCH_V1":
        raise RuntimeError("matched benchmark identity mismatch")
    true_bpc = float(true["metrics"]["evaluation"]["bpc"])
    shuffle_bpc = float(shuffle["metrics"]["evaluation"]["bpc"])
    flat_bpc = float(flat["metrics"]["evaluation"]["bpc"])
    true_bytes = int(true["metrics"]["parameter_bytes"])
    flat_bytes = int(flat["metrics"]["parameter_bytes"])
    mac_ratio = float(true["metrics"]["mac_estimate"]["ceps_over_flat_full"])
    time_ratio = float(bench["summary"]["true_over_flat_time"])
    gates = {
        "all_code_sha_equal": len(code_hashes) == 1,
        "all_cache_sha_equal": len(cache_hashes) == 1,
        "all_train_sha_equal": len(train_hashes) == 1,
        "all_validation_sha_equal": len(validation_hashes) == 1,
        "all_exact_gates": all(all(row["exact_gates"].values()) for row in rows.values()),
        "all_finite": all(bool(row["metrics"]["evaluation"]["finite"]) for row in rows.values()),
        "all_strict_replay_le_1e_8": all(
            float(row["metrics"]["strict_reload_bpc_error"]) <= 1.0e-8
            for row in rows.values()
        ),
        "matched_benchmark_bpc_reproducible": bool(bench["summary"]["bpc_reproducible"]),
        "true_bpc_le_order64_10m": true_bpc <= ORDER64_10M_BPC,
        "shuffle_minus_true_ge_0_05": shuffle_bpc - true_bpc >= 0.05,
        "true_minus_flat_le_0_10": true_bpc - flat_bpc <= 0.10,
        "ceps_parameter_bytes_le_10pct_flat": true_bytes <= 0.10 * flat_bytes,
        "ceps_macs_le_1_10x_flat": mac_ratio <= 1.10,
        "ceps_inference_time_le_2x_flat": time_ratio <= 2.0,
    }
    result = {
        "experiment": "GLIM4_01_CEPS_ONE_NATURAL_EXPERIMENT_V1",
        "verdict": "PROMOTE_CEPS" if all(gates.values()) else "KILL_CEPS_ONE_EXPERIMENT_GATE_FAIL",
        "scores": {
            "ceps_true_bpc": true_bpc,
            "ceps_shuffle_bpc": shuffle_bpc,
            "flat_full_bpc": flat_bpc,
            "shuffle_minus_true_bpc": shuffle_bpc - true_bpc,
            "true_minus_flat_bpc": true_bpc - flat_bpc,
            "order64_10m_bpc": ORDER64_10M_BPC,
            "true_minus_order64_bpc": true_bpc - ORDER64_10M_BPC,
        },
        "resources": {
            "ceps_parameters": int(true["metrics"]["parameters"]),
            "flat_full_parameters": int(flat["metrics"]["parameters"]),
            "ceps_parameter_bytes": true_bytes,
            "flat_full_parameter_bytes": flat_bytes,
            "ceps_over_flat_parameter_bytes": true_bytes / flat_bytes,
            "ceps_over_flat_analytic_macs": mac_ratio,
            "ceps_over_flat_inference_time": time_ratio,
            "true_choice_events_per_character": float(
                true["metrics"]["mean_train_choice_events_per_character"]
            ),
        },
        "gates": gates,
        "provenance": {
            "aggregate_code_sha256": sha256_file(Path(__file__)),
            "arm_code_sha256": next(iter(code_hashes)) if len(code_hashes) == 1 else sorted(code_hashes),
            "inputs": {
                str(args.true): sha256_file(args.true),
                str(args.shuffle): sha256_file(args.shuffle),
                str(args.flat): sha256_file(args.flat),
                str(args.bench): sha256_file(args.bench),
            },
            "checkpoints": {
                name: row["provenance"]["checkpoint_sha256"] for name, row in rows.items()
            },
        },
        "claim_boundary": (
            "One fixed 10M/200K/seed experiment. A pass would establish the exact GLIM-choice-program "
            "interface and measured resource separation, not ownership of the generic GRU recurrence."
        ),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
