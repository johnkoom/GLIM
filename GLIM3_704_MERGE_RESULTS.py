#!/usr/bin/env python3
"""Merge the two device-local GLIM3-704 result plates without changing scores."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TF_TRUE = ROOT / "GLIM3_704_GHOLT_OUTPUT_TF_TRUE_SEED704101.json"
CONTROLS = ROOT / "GLIM3_704_GHOLT_OUTPUT_CONTROLS_SEED704101.json"
OUTPUT = ROOT / "GLIM3_704_GHOLT_OUTPUT_SCREEN_MERGED.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    left = json.loads(TF_TRUE.read_text(encoding="utf-8"))
    right = json.loads(CONTROLS.read_text(encoding="utf-8"))
    arms = left["arms"] | right["arms"]
    bpc = {arm: float(arms[arm]["final_bpc"]) for arm in ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")}
    gains = {
        f"{arm}_minus_TRUE": bpc[arm] - bpc["TRUE"]
        for arm in ("TF", "GI", "TOKEN", "SHUFFLE")
    }
    ownership = min(gains["TOKEN_minus_TRUE"], gains["SHUFFLE_minus_TRUE"])
    wall_ratio = left["audits"]["wall_time_ratio_true_vs_tf"]
    gates = {
        "finite": all(bool(row["finite"]) for row in arms.values()),
        "step0_exact": left["audits"]["role_step0_max_abs_error"] == 0.0,
        "causal": left["audits"]["future_prefix_max_abs_error"] <= 2e-5,
        "parameter_delta_abs_le_0_5pct": abs(left["audits"]["parameter_delta_true_vs_tf"]) <= 0.005,
        "wall_time_ratio_le_1_25": wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains["TF_minus_TRUE"] >= 0.15,
        "gi_output_gain_ge_0_15": gains["GI_minus_TRUE"] >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    report = {
        "experiment": left["experiment"],
        "verdict": "KILL_GHOLT_OUTPUT_SCREEN_GATE_FAIL",
        "seed": left["configuration"]["seed"],
        "source_files": {
            TF_TRUE.name: sha256(TF_TRUE),
            CONTROLS.name: sha256(CONTROLS),
        },
        "configuration": left["configuration"],
        "final_bpc": bpc,
        "gains": gains,
        "ownership_min_token_shuffle_minus_true": ownership,
        "wall_time_ratio_true_vs_tf": wall_ratio,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "arms": arms,
        "audits": left["audits"],
        "provenance": left["provenance"],
        "claim_boundary": (
            "One-seed 1000-step screen. Canonical output structure beat TOKEN and "
            "SHUFFLE slightly, but lost to equal-capacity GI and exceeded the full-run "
            "wall-time gate. No tuning or scaling is permitted."
        ),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT)
    print(json.dumps({
        "verdict": report["verdict"],
        "final_bpc": bpc,
        "gains": gains,
        "failed_gates": report["failed_gates"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
