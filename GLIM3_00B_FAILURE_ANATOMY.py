#!/usr/bin/env python3
"""GLIM3_00-B: structural failure and tiny closed-loop grammar anatomy."""

from __future__ import annotations

import argparse
from pathlib import Path

import glim3_00_lab_common as lab


def run(input_path: Path, output: Path, smoke: bool = False) -> dict:
    source = lab.load_json(input_path)
    ranked = sorted(
        source["records"],
        key=lambda row: (
            row["axes"]["memory_accuracy"] + row["axes"]["interference_resistance"]
        ),
        reverse=True,
    )
    limit = 5 if smoke else len(ranked)
    selected = ranked[:limit]
    rejected_control = next(
        (row for row in source["records"] if row.get("name") == "rejected_glim3_01"),
        None,
    )
    if rejected_control is not None and all(row["key"] != rejected_control["key"] for row in selected):
        selected.append(rejected_control)

    records = []
    for record in selected:
        evaluated = lab.evaluate_candidate(record, smoke=smoke, include_memory=False)
        records.append(lab.compact_record(evaluated))
        lab.print_record("00-B", evaluated)
        for prompt, item in list(evaluated["grammar"]["generations"].items())[:2]:
            print(f"[00-B/GRAMMAR/{record['name']}] {prompt}{item['generated']} | target={prompt}{item['expected']}")
    payload = {
        "experiment": "GLIM3_00B_STRUCTURAL_FAILURE_ANATOMY",
        "smoke": smoke,
        "records": records,
    }
    lab.atomic_json(output, payload)
    print(f"[00-B/SAVE] {output}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path, default=lab.STAGE_A_RESULTS)
    parser.add_argument("--output", type=Path, default=lab.STAGE_B_RESULTS)
    args, _ = parser.parse_known_args()
    run(args.input, args.output, args.smoke)


if __name__ == "__main__":
    main()
