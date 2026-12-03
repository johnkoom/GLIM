#!/usr/bin/env python3
"""Aggregate the leakage-free GLIM4-01 versus Transformer 100M scaling run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_TRANSFORMER_FAR_HELDOUT_100M_RESULTS.json"
MARKERS = (100_000, 400_000, 1_000_000, 2_000_000, 4_000_000, 10_000_000, 40_000_000, 100_000_000)
LABELS = ("100K", "400K", "1M", "2M", "4M", "10M", "40M", "100M")
GLIM_FILES = {
    marker: f"GLIM4_01_TRUE_FAR_HELDOUT_SCALE_{label}.json"
    for marker, label in zip(MARKERS, LABELS, strict=True)
}
TRANSFORMER_FILES = {
    "T64": (
        "GLIM4_01_TRANSFORMER_T64_SEED40101_FAR_100M.json",
        "GLIM4_01_TRANSFORMER_T64_SEED40102_FAR_100M.json",
    ),
    "T2": (
        "GLIM4_01_TRANSFORMER_T2_SEED40101_FAR_100M.json",
        "GLIM4_01_TRANSFORMER_T2_SEED40102_FAR_100M.json",
    ),
}
CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"


def load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def std(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=0))


def slope(markers: list[int], values: list[float]) -> float:
    return float(np.polyfit(np.log10(np.asarray(markers, dtype=np.float64)), values, 1)[0])


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")

    glim = {marker: load(name) for marker, name in GLIM_FILES.items()}
    transformers = {
        lane: [load(name) for name in names]
        for lane, names in TRANSFORMER_FILES.items()
    }

    curves: list[dict[str, Any]] = []
    for index, marker in enumerate(MARKERS):
        glim_bpc = float(glim[marker]["scores"]["projected_sample_bpc"])
        row: dict[str, Any] = {
            "train_chars": marker,
            "GLIM4_01_projected_bpc": glim_bpc,
        }
        for lane, runs in transformers.items():
            values = [float(run["scale"][index]["sampled_validation_bpc"]) for run in runs]
            lane_mean = mean(values)
            row[lane] = {
                "seed_bpc": values,
                "mean_bpc": lane_mean,
                "population_std_bpc": std(values),
                "GLIM_minus_Transformer_bpc": glim_bpc - lane_mean,
            }
        curves.append(row)

    series = {
        "GLIM4_01": [float(row["GLIM4_01_projected_bpc"]) for row in curves],
        "T64": [float(row["T64"]["mean_bpc"]) for row in curves],
        "T2": [float(row["T2"]["mean_bpc"]) for row in curves],
    }
    windows = {
        "all_100K_to_100M": list(range(8)),
        "tail_4M_to_100M": [4, 5, 6, 7],
        "tail_10M_to_100M": [5, 6, 7],
        "tail_40M_to_100M": [6, 7],
    }
    slopes: dict[str, Any] = {
        "definition": "linear slope of BPC versus log10(train characters); more negative is steeper improvement"
    }
    for name, indices in windows.items():
        selected_markers = [MARKERS[index] for index in indices]
        slopes[name] = {
            series_name: slope(selected_markers, [values[index] for index in indices])
            for series_name, values in series.items()
        }

    cache_sha = sha256(CACHE)
    with np.load(CACHE, allow_pickle=True) as payload:
        validation_i32 = np.asarray(payload["val"][:200_000], dtype=np.int32)
        validation_i64 = validation_i32.astype(np.int64)
    validation_i32_sha = array_sha256(validation_i32)
    validation_i64_sha = array_sha256(validation_i64)

    glim_cache_hashes = {run["provenance"]["cache_sha256"] for run in glim.values()}
    transformer_cache_hashes = {
        run["provenance"]["cache_sha256"]
        for runs in transformers.values() for run in runs
    }
    glim_sample_hashes = {run["provenance"]["sample_positions_sha256"] for run in glim.values()}
    transformer_sample_hashes = {
        run["provenance"]["sample_positions_sha256"]
        for runs in transformers.values() for run in runs
    }
    glim_validation_hashes = {run["provenance"]["validation_sha256"] for run in glim.values()}
    transformer_validation_hashes = {
        run["provenance"]["validation_sha256"]
        for runs in transformers.values() for run in runs
    }

    table_bits = int(glim[100_000_000]["configuration"]["table_bits"])
    long_table_bytes = (1 << table_bits) * (8 + 1 + 4 + 4)
    short_table_bytes = (1 << 20) * (4 + 4)
    t64_checkpoint_bytes = [int(run["model"]["checkpoint_bytes"]) for run in transformers["T64"]]

    final = curves[-1]
    gates = {
        "all_glim_runs_pass": all(
            run["verdict"] == "PASS_TRUE_FAR_HELDOUT_SCALE" and all(run["gates"].values())
            for run in glim.values()
        ),
        "all_transformer_runs_pass": all(
            run["verdict"] == "PASS_MATCHED_TRANSFORMER_RUN" and all(run["gates"].values())
            for runs in transformers.values() for run in runs
        ),
        "same_cache_sha": glim_cache_hashes == transformer_cache_hashes == {cache_sha},
        "same_sample_positions_sha": glim_sample_hashes == transformer_sample_hashes and len(glim_sample_hashes) == 1,
        "same_validation_values_dtype_contract": (
            glim_validation_hashes == {validation_i64_sha}
            and transformer_validation_hashes == {validation_i32_sha}
        ),
        "two_seeds_per_transformer_lane": all(len(runs) == 2 for runs in transformers.values()),
        "T64_wins_both_seeds_at_100M": all(
            float(run["scale"][-1]["sampled_validation_bpc"]) < final["GLIM4_01_projected_bpc"]
            for run in transformers["T64"]
        ),
        "GLIM_wins_both_T2_seeds_at_100M": all(
            float(run["scale"][-1]["sampled_validation_bpc"]) > final["GLIM4_01_projected_bpc"]
            for run in transformers["T2"]
        ),
    }
    result = {
        "schema": "GLIM4_01_TRANSFORMER_FAR_HELDOUT_100M_AGGREGATE_V1",
        "verdict": {
            "overall": "PASS_AUDIT_T64_TRANSFORMER_WINS_CURRENT_IMPLEMENTATION" if all(gates.values()) else "AUDIT_GATE_FAILED",
            "at_100M": {
                "GLIM4_01_bpc": final["GLIM4_01_projected_bpc"],
                "T64_mean_bpc": final["T64"]["mean_bpc"],
                "T64_advantage_bpc": final["GLIM4_01_projected_bpc"] - final["T64"]["mean_bpc"],
                "T2_mean_bpc": final["T2"]["mean_bpc"],
                "GLIM_advantage_over_T2_bpc": final["T2"]["mean_bpc"] - final["GLIM4_01_projected_bpc"],
            },
            "interpretation": (
                "Direct GLIM bitstream learning is viable and beats the approximate two-character Transformer control, "
                "but the 64-character Transformer has lower 100M BPC and a steeper 40M-to-100M tail slope."
            ),
        },
        "curves": curves,
        "slopes_bpc_per_log10_train_chars": slopes,
        "resources": {
            "GLIM4_01_100M": {
                "table_bits": table_bits,
                "estimated_live_hash_arrays_bytes": long_table_bytes + short_table_bytes,
                "estimated_live_hash_arrays_gib": (long_table_bytes + short_table_bytes) / (1024 ** 3),
                "inserted_entries": int(glim[100_000_000]["hash_table"]["inserted"]),
                "load": float(glim[100_000_000]["hash_table"]["load"]),
                "drop_rate": float(glim[100_000_000]["hash_table"]["drop_rate"]),
                "combined_train_build_and_1024_projection_seconds": float(glim[100_000_000]["elapsed_seconds"]),
                "note": "Prototype table is in-memory and not serialized; byte count follows uint64 key, uint8 used, two uint32 counters plus two 2^20 uint32 short tables."
            },
            "T64": {
                "parameter_count": [int(run["model"]["parameter_count"]) for run in transformers["T64"]],
                "checkpoint_bytes": t64_checkpoint_bytes,
                "checkpoint_bytes_mean": mean(t64_checkpoint_bytes),
                "training_seconds": [float(run["timing"]["training_seconds"]) for run in transformers["T64"]],
                "sample_eval_seconds_at_100M": [float(run["scale"][-1]["sample_eval_seconds"]) for run in transformers["T64"]],
            },
            "T2": {
                "parameter_count": [int(run["model"]["parameter_count"]) for run in transformers["T2"]],
                "checkpoint_bytes": [int(run["model"]["checkpoint_bytes"]) for run in transformers["T2"]],
                "training_seconds": [float(run["timing"]["training_seconds"]) for run in transformers["T2"]],
                "sample_eval_seconds_at_100M": [float(run["scale"][-1]["sample_eval_seconds"]) for run in transformers["T2"]],
            },
        },
        "gates": gates,
        "provenance": {
            "aggregate_code_sha256": sha256(Path(__file__).resolve()),
            "cache_sha256": cache_sha,
            "validation_int32_sha256": validation_i32_sha,
            "validation_int64_sha256": validation_i64_sha,
            "source_files": {
                name: sha256(ROOT / name)
                for name in list(GLIM_FILES.values())
                + [item for names in TRANSFORMER_FILES.values() for item in names]
            },
        },
        "claim_boundary": (
            "One fixed 7.6M-parameter Transformer family, two seeds per context lane, one corpus pass, "
            "one frozen-vocabulary far-held-out split. T2 is an approximate mean-horizon control. "
            "This tests language-model scaling, not downstream reasoning or hardware energy."
        ),
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "verdict": result["verdict"], "gates": gates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
