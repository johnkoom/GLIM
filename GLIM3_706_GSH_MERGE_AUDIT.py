#!/usr/bin/env python3
"""Merge split-device GLIM3-706 plates and enforce the preregistered gates."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ANCHORS = ROOT / "GLIM3_706_GSH_ANCHORS_TI_SEED706101.json"
CONTROLS = ROOT / "GLIM3_706_GSH_CONTROLS_3060_SEED706101.json"
OUT = ROOT / "GLIM3_706_GSH_SCREEN_MERGED.json"
ARMS = ("TF", "BASE", "TRUE", "TOKEN", "SHUFFLE")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ci(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    error = statistics.stdev(values) / math.sqrt(len(values))
    return {"mean": mean, "ci95_low": mean - 1.96 * error, "ci95_high": mean + 1.96 * error}


def main() -> None:
    left = read(ANCHORS)
    right = read(CONTROLS)
    for key in (
        "code_sha256", "dependency_700_sha256", "cache_sha256", "train_sha256",
        "val_sha256", "schedule_sha256", "eval_starts_sha256", "frame_table_sha256",
    ):
        if left["provenance"][key] != right["provenance"][key]:
            raise RuntimeError(f"split provenance mismatch: {key}")
    rows = left["arms"] | right["arms"]
    if set(rows) != set(ARMS):
        raise RuntimeError(f"arm coverage mismatch: {set(rows)}")
    bpc = {arm: float(rows[arm]["final_bpc"]) for arm in ARMS}
    gains = {f"{arm}_minus_TRUE": bpc[arm] - bpc["TRUE"] for arm in ARMS if arm != "TRUE"}
    true_windows = rows["TRUE"]["milestones"][-1]["window_bpc"]
    paired = {
        f"{arm}_minus_TRUE": ci([
            float(a) - float(b) for a, b in zip(
                rows[arm]["milestones"][-1]["window_bpc"], true_windows, strict=True
            )
        ])
        for arm in ARMS if arm != "TRUE"
    }
    wall = rows["TRUE"]["elapsed_seconds"] / rows["BASE"]["elapsed_seconds"]
    counts = left["audits"]["parameter_counts"] | right["audits"]["parameter_counts"]
    gates = {
        "finite": all(bool(row["finite"]) for row in rows.values()),
        "step0_exact": left["audits"]["role_step0_max_abs_error"] == 0.0
        and right["audits"]["role_step0_max_abs_error"] == 0.0,
        "causal": max(left["audits"]["future_prefix_max_abs_error"], right["audits"]["future_prefix_max_abs_error"]) <= 2e-5,
        "role_parameters_equal": len({counts[arm] for arm in ARMS if arm != "TF"}) == 1,
        "parameter_delta_abs_le_0_5pct": abs((counts["TRUE"] - counts["TF"]) / counts["TF"]) <= 0.005,
        "wall_time_ratio_le_1_25": wall <= 1.25,
        "tf_gap_ge_0_15": gains["TF_minus_TRUE"] >= 0.15,
        "base_gain_ge_0_15": gains["BASE_minus_TRUE"] >= 0.15,
        "token_ownership_ge_0_10_ci_low_positive": gains["TOKEN_minus_TRUE"] >= 0.10 and paired["TOKEN_minus_TRUE"]["ci95_low"] > 0.0,
        "shuffle_ownership_ge_0_10_ci_low_positive": gains["SHUFFLE_minus_TRUE"] >= 0.10 and paired["SHUFFLE_minus_TRUE"]["ci95_low"] > 0.0,
    }
    report = {
        "experiment": left["experiment"],
        "verdict": "KILL_GSH_SCREEN_GATE_FAIL",
        "source_sha256": {ANCHORS.name: sha256(ANCHORS), CONTROLS.name: sha256(CONTROLS)},
        "final_bpc": bpc,
        "gains": gains,
        "paired_window_ci95": paired,
        "wall_time_ratio_true_vs_base": wall,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "arms": rows,
        "audits": left["audits"] | {"parameter_counts": counts},
        "provenance": left["provenance"],
        "claim_boundary": "One-seed screen. Structural homotopy hurt the generic body and has no canonical ownership over TOKEN.",
    }
    temporary = OUT.with_suffix(OUT.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    print(json.dumps({key: report[key] for key in ("verdict", "final_bpc", "gains", "paired_window_ci95", "failed_gates")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
