#!/usr/bin/env python3
"""Seal the matched TRUE/SHUFFLE/TOKEN persistent-resonance result."""

from __future__ import annotations

import json
from pathlib import Path

import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT.json"
PATHS = {
    "TRUE": {
        "resonance": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_RESONANCE.json",
        "local": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_LOCAL_CONTROL.json",
    },
    "SHUFFLE": {
        "resonance": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_SHUFFLE_10M_RESONANCE.json",
        "local": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_SHUFFLE_10M_LOCAL.json",
    },
    "TOKEN": {
        "resonance": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_TOKEN_10M_RESONANCE.json",
        "local": ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_TOKEN_10M_LOCAL.json",
    },
}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    arms = {}
    all_finite = True
    controls_valid = True
    provenance_rows = {}
    for arm, paths in PATHS.items():
        resonance = json.loads(paths["resonance"].read_text(encoding="utf-8"))
        local = json.loads(paths["local"].read_text(encoding="utf-8"))
        unique = float(local["final_bpc"] - resonance["final_bpc"])
        arms[arm] = {
            "base_bpc": resonance["base_bpc"],
            "local_bpc": local["final_bpc"],
            "resonance_bpc": resonance["final_bpc"],
            "total_gain_bpc": resonance["gain_over_base_bpc"],
            "local_gain_bpc": local["gain_over_base_bpc"],
            "long_range_unique_gain_bpc": unique,
            "parameters": resonance["parameters"],
            "circuit_train_bits": resonance["configuration"]["circuit_train_bits"],
        }
        all_finite &= bool(resonance["finite"] and local["finite"])
        if arm != "TRUE":
            audit = resonance["provenance"]["code_audit"]["control"]
            controls_valid &= bool(audit["moved_rate"] == 1.0 and audit["pair_multiset_equal"])
        provenance_rows[arm] = {
            name: {
                "path": str(path.resolve()),
                "sha256": provenance.sha256_file(path),
            }
            for name, path in paths.items()
        }

    shuffle_margin = arms["TRUE"]["long_range_unique_gain_bpc"] - arms["SHUFFLE"]["long_range_unique_gain_bpc"]
    token_margin = arms["TRUE"]["long_range_unique_gain_bpc"] - arms["TOKEN"]["long_range_unique_gain_bpc"]
    gates = {
        "true_total_gain_ge_0_10": arms["TRUE"]["total_gain_bpc"] >= 0.10,
        "true_unique_gain_ge_0_05": arms["TRUE"]["long_range_unique_gain_bpc"] >= 0.05,
        "true_minus_shuffle_unique_ge_0_02": shuffle_margin >= 0.02,
        "true_minus_token_unique_ge_0_05": token_margin >= 0.05,
        "controls_moved_and_pair_multiset_equal": controls_valid,
        "matched_parameters_storage_query": len({
            json.dumps(row["parameters"], sort_keys=True) for row in arms.values()
        }) == 1,
        "all_finite": all_finite,
    }
    verdict = (
        "PASS_PERSISTENT_RESONANCE_COUNTERFACTUAL_TO_40M"
        if all(gates.values())
        else "KILL_PERSISTENT_RESONANCE_AS_GLIM_SPECIFIC_LONG_RANGE"
    )
    result = {
        "schema": "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT_V1",
        "verdict": verdict,
        "arms": arms,
        "comparisons": {
            "true_unique_minus_shuffle_unique_bpc": shuffle_margin,
            "true_unique_minus_token_unique_bpc": token_margin,
        },
        "gates": gates,
        "interpretation": (
            "persistent diagonal tracking is a real long-range mechanism, but the global-token "
            "permutation preserves nearly all of its unique gain; it is generic sequence copying, "
            "not yet a canonical-GLIM structural-address victory"
        ),
        "provenance": {
            "audit_code_sha256": provenance.sha256_file(Path(__file__)),
            "inputs": provenance_rows,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PRT-CF] true={arms['TRUE']['long_range_unique_gain_bpc']:+.6f} "
        f"shuffle={arms['SHUFFLE']['long_range_unique_gain_bpc']:+.6f} "
        f"token={arms['TOKEN']['long_range_unique_gain_bpc']:+.6f} "
        f"margins={shuffle_margin:+.6f}/{token_margin:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
