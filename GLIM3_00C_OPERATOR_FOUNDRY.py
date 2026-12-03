#!/usr/bin/env python3
"""GLIM3_00-C: generate operator variants from diagnosed failures."""

from __future__ import annotations

import argparse
from pathlib import Path

import glim3_00_lab_common as lab


def run(input_path: Path, output: Path, smoke: bool = False, children: int | None = None) -> dict:
    source = lab.load_json(input_path)
    count = children if children is not None else (6 if smoke else 24)
    generated = lab.generate_children(source["records"], count=count)
    payload = {
        "experiment": "GLIM3_00C_FAILURE_DIRECTED_OPERATOR_FOUNDRY",
        "smoke": smoke,
        "parent_count": len(source["records"]),
        "generated_count": len(generated),
        "records": generated,
    }
    for record in generated:
        print(
            f"[00-C/{record['name']}] key={record['key']} "
            f"method={record['generation_method']} parents={','.join(record['lineage'])}"
        )
    lab.atomic_json(output, payload)
    print(f"[00-C/SAVE] {output}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path, default=lab.STAGE_B_RESULTS)
    parser.add_argument("--output", type=Path, default=lab.STAGE_C_RESULTS)
    parser.add_argument("--children", type=int)
    args, _ = parser.parse_known_args()
    run(args.input, args.output, args.smoke, args.children)


if __name__ == "__main__":
    main()

