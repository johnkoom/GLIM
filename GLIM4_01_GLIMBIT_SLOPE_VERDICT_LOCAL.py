#!/usr/bin/env python3
"""Aggregate GLIM-bit matched TF arms vs locked T64 slope sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
T64 = {1_000_000: 5.2907, 10_000_000: 3.9898, 30_000_000: 3.6492}
T64_DROP_1_10 = T64[1_000_000] - T64[10_000_000]
T64_DROP_10_30 = T64[10_000_000] - T64[30_000_000]
DEFAULTS = {
    "true": ROOT / "GLIM4_01_GLIMBIT_TRUE_SEED40201_FAR_30M.json",
    "shuffle": ROOT / "GLIM4_01_GLIMBIT_SHUFFLE_SEED40201_FAR_30M.json",
    "token": ROOT / "GLIM4_01_GLIMBIT_TOKEN_SEED40201_FAR_30M.json",
}


def bpc_at(path: Path) -> dict[int, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(row["train_prefix_chars"]): float(row["sampled_validation_bpc"])
        for row in payload["scale"]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--true", type=Path, default=DEFAULTS["true"])
    parser.add_argument("--shuffle", type=Path, default=DEFAULTS["shuffle"])
    parser.add_argument("--token", type=Path, default=DEFAULTS["token"])
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM4_01_GLIMBIT_SLOPE_VERDICT.json")
    args = parser.parse_args()

    missing = [str(path) for path in (args.true, args.shuffle, args.token) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing arms: {missing}")

    arms = {
        "true": bpc_at(args.true),
        "shuffle": bpc_at(args.shuffle),
        "token": bpc_at(args.token),
    }
    markers = (1_000_000, 10_000_000, 30_000_000)
    for name, series in arms.items():
        for marker in markers:
            if marker not in series:
                raise RuntimeError(f"{name} missing marker {marker}")

    drop_1_10 = arms["true"][1_000_000] - arms["true"][10_000_000]
    drop_10_30 = arms["true"][10_000_000] - arms["true"][30_000_000]
    ownership = {
        str(marker): {
            "true": arms["true"][marker],
            "shuffle": arms["shuffle"][marker],
            "token": arms["token"][marker],
            "true_beats_shuffle": arms["true"][marker] < arms["shuffle"][marker],
            "true_beats_token": arms["true"][marker] < arms["token"][marker],
        }
        for marker in markers
    }
    ownership_pass = all(
        row["true_beats_shuffle"] and row["true_beats_token"] for row in ownership.values()
    )
    slope_pass = drop_1_10 > T64_DROP_1_10 and drop_10_30 > T64_DROP_10_30
    payload: dict[str, Any] = {
        "schema": "GLIM4_01_GLIMBIT_SLOPE_VERDICT_V1",
        "t64_sheet": T64,
        "t64_drops": {"1_to_10": T64_DROP_1_10, "10_to_30": T64_DROP_10_30},
        "true_drops": {"1_to_10": drop_1_10, "10_to_30": drop_10_30},
        "shortfall": {
            "1_to_10": T64_DROP_1_10 - drop_1_10,
            "10_to_30": T64_DROP_10_30 - drop_10_30,
        },
        "ownership": ownership,
        "gates": {
            "both_slopes_beat_t64": slope_pass,
            "ownership_true_best_at_1_10_30": ownership_pass,
        },
        "verdict": (
            "GOAL_SLOPES_ACHIEVED"
            if slope_pass and ownership_pass
            else "GOAL_NOT_ACHIEVED"
        ),
        "claim_boundary": (
            "Both character-BPC slopes must beat locked T64; absolute BPC wins not required; "
            "TRUE must beat SHUFFLE and TOKEN at 1M/10M/30M."
        ),
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "gates": payload["gates"],
                      "true_drops": payload["true_drops"], "shortfall": payload["shortfall"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
