#!/usr/bin/env python3
"""GLIM3_00-A: synthetic memory and interference arena."""

from __future__ import annotations

import argparse
from pathlib import Path

import glim3_00_lab_common as lab


def run(output: Path, smoke: bool = False) -> dict:
    records = []
    seeds = lab.seed_candidates(limit_old=3 if smoke else 10)
    for record in seeds:
        candidate = lab.candidate_from(record["config"])
        evaluated = dict(record)
        evaluated["axes"] = lab.memory_and_interference_metrics(candidate, smoke=smoke)
        records.append(lab.compact_record(evaluated))
        lab.print_record("00-A", evaluated)
    payload = {
        "experiment": "GLIM3_00A_SYNTHETIC_MEMORY",
        "smoke": smoke,
        "axes": list(lab.PARETO_AXES),
        "records": records,
    }
    lab.atomic_json(output, payload)
    print(f"[00-A/SAVE] {output}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=lab.STAGE_A_RESULTS)
    args, _ = parser.parse_known_args()
    run(args.output, args.smoke)


if __name__ == "__main__":
    main()

