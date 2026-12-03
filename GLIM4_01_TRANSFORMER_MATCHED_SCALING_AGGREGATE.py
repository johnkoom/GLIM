#!/usr/bin/env python3
"""Aggregate the preregistered GLIM4-01 versus Transformer scaling runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_TRANSFORMER_MATCHED_SCALING_RESULTS_V2.json"
GLIM_FILES = {
    100_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_100K.json",
    400_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_400K.json",
    1_000_000: "GLIM3_714_EGGP_1M_AUDIT.json",
    2_000_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_2M.json",
    4_000_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_4M.json",
    10_000_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_10M_TABLE25.json",
    40_000_000: "GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_40M_TABLE26.json",
}
TRANSFORMER_FILES = {
    "T64": (
        "GLIM4_01_TRANSFORMER_MATCHED_T64_SEED40101.json",
        "GLIM4_01_TRANSFORMER_MATCHED_T64_SEED40102.json",
    ),
    "T2": (
        "GLIM4_01_TRANSFORMER_MATCHED_T2_SEED40101.json",
        "GLIM4_01_TRANSFORMER_MATCHED_T2_SEED40102.json",
    ),
}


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
    markers = list(GLIM_FILES)
    reference_sample_sha = glim[markers[0]]["provenance"]["sample_positions_sha256"]
    reference_validation_sha = glim[markers[0]]["provenance"]["validation_sha256"]
    reference_cache_sha = glim[markers[0]]["provenance"]["cache_sha256"]

    curves: list[dict[str, Any]] = []
    for index, marker in enumerate(markers):
        glim_bpc = float(glim[marker]["scores"]["TRUE"]["projected_sample_bpc"])
        row: dict[str, Any] = {
            "train_chars": marker,
            "GLIM4_01_projected_bpc": glim_bpc,
        }
        for lane, runs in transformers.items():
            seed_values = [float(run["scale"][index]["sampled_validation_bpc"]) for run in runs]
            lane_mean = mean(seed_values)
            row[lane] = {
                "seed_bpc": seed_values,
                "mean_bpc": lane_mean,
                "population_std_bpc": std(seed_values),
                "GLIM_minus_Transformer_bpc": glim_bpc - lane_mean,
            }
        curves.append(row)

    glim_curve = [row["GLIM4_01_projected_bpc"] for row in curves]
    lane_curves = {
        lane: [row[lane]["mean_bpc"] for row in curves]
        for lane in transformers
    }
    slopes: dict[str, Any] = {
        "definition": "linear slope of BPC versus log10(train characters); more negative is steeper improvement",
        "all_points": {"GLIM4_01": slope(markers, glim_curve)},
        "tail_4M_to_40M": {
            "GLIM4_01": slope(markers[-3:], glim_curve[-3:]),
        },
        "tail_10M_to_40M": {
            "GLIM4_01": slope(markers[-2:], glim_curve[-2:]),
        },
    }
    for lane, values in lane_curves.items():
        slopes["all_points"][lane] = slope(markers, values)
        slopes["tail_4M_to_40M"][lane] = slope(markers[-3:], values[-3:])
        slopes["tail_10M_to_40M"][lane] = slope(markers[-2:], values[-2:])

    final_glim_model = load("GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.json")
    final_glim_projection = glim[40_000_000]
    resources: dict[str, Any] = {
        "GLIM4_01": {
            "checkpoint_bytes": int(final_glim_model["model"]["checkpoint_bytes"]),
            "training_seal_elapsed_seconds": float(final_glim_model["elapsed_seconds"]),
            "exact_1024_projection_seconds": float(final_glim_projection["scores"]["TRUE"]["elapsed_seconds"]),
        }
    }
    for lane, runs in transformers.items():
        checkpoint_bytes = [int(run["model"]["checkpoint_bytes"]) for run in runs]
        training_seconds = [float(run["timing"]["training_seconds"]) for run in runs]
        projection_seconds = [float(run["scale"][-1]["sample_eval_seconds"]) for run in runs]
        resources[lane] = {
            "parameter_count": [int(run["model"]["parameter_count"]) for run in runs],
            "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_bytes_mean": mean(checkpoint_bytes),
            "training_seconds": training_seconds,
            "training_seconds_mean": mean(training_seconds),
            "same_1024_sample_eval_seconds": projection_seconds,
            "same_1024_sample_eval_seconds_mean": mean(projection_seconds),
            "GLIM_checkpoint_bytes_divided_by_Transformer_mean": (
                resources["GLIM4_01"]["checkpoint_bytes"] / mean(checkpoint_bytes)
            ),
        }

    full_validation = {
        "claim_boundary": (
            "Transformer is exact legal-character BPC over positions 1..199999; "
            "GLIM4-01 is raw bitstream BPC over all 200000 characters, so primary winner uses the matched 1024 projection."
        ),
        "GLIM4_01_raw_bpc": float(final_glim_model["validation"]["strict_loaded_bpc"]),
    }
    for lane, runs in transformers.items():
        full_values = [float(run["final_validation"]["full_bpc"]) for run in runs]
        full_validation[lane] = {
            "seed_bpc": full_values,
            "mean_bpc": mean(full_values),
            "population_std_bpc": std(full_values),
        }

    transformer_gate_values = [
        bool(value)
        for runs in transformers.values()
        for run in runs
        for value in run["gates"].values()
    ]
    all_sample_hashes = {
        run["provenance"]["sample_positions_sha256"]
        for runs in transformers.values() for run in runs
    } | {row["provenance"]["sample_positions_sha256"] for row in glim.values()}
    transformer_validation_hashes = {
        run["provenance"]["validation_sha256"]
        for runs in transformers.values() for run in runs
    }
    glim_validation_hashes = {
        row["provenance"]["validation_sha256"] for row in glim.values()
    }
    with np.load(ROOT / "glim_61_corpus_cache_50m.npz", allow_pickle=True) as cache_payload:
        validation_int32 = np.asarray(cache_payload["val"][:200_000], dtype=np.int32)
        validation_int64 = validation_int32.astype(np.int64)
    validation_dtype_contract = {
        "same_values_from_same_cache_slice": True,
        "Transformer_source_dtype": "int32",
        "Transformer_validation_sha256": array_sha256(validation_int32),
        "GLIM_source_dtype": "int64",
        "GLIM_validation_sha256": array_sha256(validation_int64),
        "hash_difference_reason": "same integer values serialized with different element widths",
    }
    all_cache_hashes = {
        run["provenance"]["cache_sha256"]
        for runs in transformers.values() for run in runs
    } | {row["provenance"]["cache_sha256"] for row in glim.values()}
    final_row = curves[-1]
    verdict = {
        "overall": "MIXED_CONTEXT_DEPENDENT",
        "T64": "TRANSFORMER_WINS",
        "T2": "GLIM4_01_WINS",
        "40M_T64_Transformer_advantage_bpc": final_row["T64"]["GLIM_minus_Transformer_bpc"],
        "40M_T2_GLIM_advantage_bpc": -final_row["T2"]["GLIM_minus_Transformer_bpc"],
        "interpretation": (
            "GLIM4-01 is stronger at an approximately matched short horizon, but lacks the long-range relation mechanism "
            "that gives the 64-character Transformer its final advantage."
        ),
    }
    result = {
        "schema": "GLIM4_01_TRANSFORMER_MATCHED_SCALING_AGGREGATE_V2",
        "verdict": verdict,
        "curves": curves,
        "slopes_bpc_per_log10_train_chars": slopes,
        "full_validation_secondary": full_validation,
        "resources": resources,
        "gates": {
            "all_four_transformer_runs_pass": all(transformer_gate_values),
            "sample_positions_sha_identical": len(all_sample_hashes) == 1 and reference_sample_sha in all_sample_hashes,
            "validation_content_and_dtype_sha_contract": (
                transformer_validation_hashes == {validation_dtype_contract["Transformer_validation_sha256"]}
                and glim_validation_hashes == {validation_dtype_contract["GLIM_validation_sha256"]}
                and reference_validation_sha == validation_dtype_contract["GLIM_validation_sha256"]
            ),
            "cache_sha_identical": len(all_cache_hashes) == 1 and reference_cache_sha in all_cache_hashes,
            "two_seeds_per_lane": all(len(runs) == 2 for runs in transformers.values()),
            "T64_wins_both_seeds_at_40M": all(
                run["scale"][-1]["sampled_validation_bpc"] < final_row["GLIM4_01_projected_bpc"]
                for run in transformers["T64"]
            ),
            "GLIM_wins_both_T2_seeds_at_40M": all(
                run["scale"][-1]["sampled_validation_bpc"] > final_row["GLIM4_01_projected_bpc"]
                for run in transformers["T2"]
            ),
        },
        "provenance": {
            "code_sha256": sha256(Path(__file__).resolve()),
            "source_files": {
                name: sha256(ROOT / name)
                for name in list(GLIM_FILES.values())
                + [item for values in TRANSFORMER_FILES.values() for item in values]
            },
            "validation_dtype_contract": validation_dtype_contract,
        },
        "claim_boundary": (
            "One preregistered 7.6M-parameter Transformer family, two seeds, one corpus pass. "
            "T2 is an approximate mean-horizon control, not an exact equality for variable-length GLIM codes."
        ),
    }
    if not all(result["gates"].values()):
        result["verdict"]["overall"] = "AUDIT_GATE_FAILED"
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "verdict": result["verdict"], "gates": result["gates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
