#!/usr/bin/env python3
"""GLIM3_00-D: evaluate generated candidates and authorize GLIM3_01 only by Pareto survival."""

from __future__ import annotations

import argparse
from pathlib import Path

import glim3_00_lab_common as lab


def run(
    anatomy_path: Path,
    generated_path: Path,
    output: Path,
    authorization: Path,
    smoke: bool = False,
) -> dict:
    anatomy = lab.load_json(anatomy_path)
    generated = lab.load_json(generated_path)
    records_by_key = {record["key"]: record for record in anatomy["records"]}
    for record in generated["records"]:
        if record["key"] in records_by_key:
            continue
        evaluated = lab.evaluate_candidate(record, smoke=smoke, include_memory=True)
        records_by_key[record["key"]] = lab.compact_record(evaluated)
        lab.print_record("00-D", evaluated)
    records = list(records_by_key.values())

    raw_front = lab.pareto_front(records)
    rejected_control = next(
        (record for record in records if record.get("name") == "rejected_glim3_01"),
        None,
    )
    control_decision = (
        0.0
        if rejected_control is None
        else rejected_control["grammar"]["closed_loop_decision_accuracy"]
    )
    language_qualified = [
        record
        for record in records
        if lab.passes_language_veto(record)
        and record["grammar"]["closed_loop_decision_accuracy"]
        >= control_decision + lab.LANGUAGE_CONTROL_MARGIN
    ]
    front = lab.pareto_front(language_qualified) if language_qualified else []
    eligible = sorted(front, key=lab.preliminary_score, reverse=True)
    control_rejected = bool(
        rejected_control is not None
        and not lab.passes_language_veto(rejected_control)
    )
    authorized = bool(eligible and control_rejected and not smoke)
    winner = eligible[0] if authorized else None
    verdict = "COLAB_01_AUTHORIZED" if authorized else "NO_LANGUAGE_READY_OPERATOR"

    payload = {
        "experiment": "GLIM3_00D_FOUR_AXIS_PARETO_SELECTION",
        "smoke": smoke,
        "pareto_axes": list(lab.PARETO_AXES),
        "candidate_count": len(records),
        "raw_pareto_keys": [record["key"] for record in raw_front],
        "pareto_keys": [record["key"] for record in front],
        "language_qualified_keys": [record["key"] for record in language_qualified],
        "eligible_keys": [record["key"] for record in eligible],
        "rejected_glim3_01_control_rejected": control_rejected,
        "rejected_glim3_01_decision_accuracy": control_decision,
        "required_decision_margin": lab.LANGUAGE_CONTROL_MARGIN,
        "verdict": verdict,
        "winner": None if winner is None else lab.compact_record(winner),
        "records": records,
    }
    lab.atomic_json(output, payload)
    lab.atomic_json(
        authorization,
        {
            "authorized": authorized,
            "verdict": verdict,
            "candidate": None if winner is None else lab.compact_record(winner),
            "requirements": {
                "pareto_axes": list(lab.PARETO_AXES),
                "language_veto": True,
                "failed_01_control_must_be_rejected": True,
                "smoke_run_cannot_authorize": True,
            },
        },
    )
    print("\n" + "=" * 112)
    print("GLIM3 00-D - FOUR-AXIS PARETO VERDICT")
    print("=" * 112)
    print(
        f"candidates={len(records)} pareto={len(front)} eligible={len(eligible)} "
        f"failed01_rejected={control_rejected}"
    )
    print(f"[VERDICT] {verdict}")
    if winner is not None:
        lab.print_record("WINNER", winner)
    print(f"[00-D/SAVE] {output}")
    print(f"[00-D/SAVE] {authorization}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--anatomy", type=Path, default=lab.STAGE_B_RESULTS)
    parser.add_argument("--generated", type=Path, default=lab.STAGE_C_RESULTS)
    parser.add_argument("--output", type=Path, default=lab.STAGE_D_RESULTS)
    parser.add_argument("--authorization", type=Path, default=lab.AUTHORIZATION_RESULTS)
    args, _ = parser.parse_known_args()
    run(args.anatomy, args.generated, args.output, args.authorization, args.smoke)


if __name__ == "__main__":
    main()
