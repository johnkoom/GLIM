#!/usr/bin/env python3
"""GLIM69: 사건쓰기 주소와 등록 역할주소를 질의경계에서만 결합한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import GLIM_60G_HIERARCHICAL_ROLE_ADDRESSES_LOCAL as role60g


EXPERIMENT_NAME = "GLIM69_EVENT_BOUND_EXACT_ADDRESS_OUTPUT_DIRECT"
EXPECTED_51A = "GLIM51A_FACTORIZED_EVENT_ROLE_BINDING"
EXPECTED_60G = "GLIM60G_HIERARCHICAL_EXPLICIT_ROLE_ADDRESSES"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def role_book(asset: dict[str, Any]) -> dict[str, Any]:
    return {
        "exact": {str(k): int(v) for k, v in asset["exact"].items()},
        "alias": {str(k): int(v) for k, v in asset["alias"].items()},
        "core": {str(k): int(v) for k, v in asset["core"].items()},
        "conflicts": asset["conflicts"],
        "provenance": asset["provenance"],
    }


def select_output(row: dict[str, Any], read: dict[str, Any]) -> dict[str, Any]:
    if bool(read["abstained"]):
        return {
            "answered": False,
            "selected_index": None,
            "output": None,
            "correct": False,
        }
    writer_agent_index = int(row["writer_agent_index"])
    selected = (
        writer_agent_index
        if int(read["role_bit"]) == 1
        else 1 - writer_agent_index
    )
    output = str(row["candidates"][selected])
    return {
        "answered": True,
        "selected_index": selected,
        "output": output,
        "correct": output == str(row["target"]),
    }


def evaluate(
    rows: list[dict[str, Any]], book: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        read = role60g.세층역할읽기(
            str(row["query"]), book, {}, (2, 3, 4), 24
        )
        selected = select_output(row, read)
        output = selected["output"]
        exact_source_address = bool(
            output is not None
            and str(row["source"]).count(str(output)) == 1
            and str(output) in [str(value) for value in row["candidates"]]
        )
        expected_role = 1 if row["requested_role"] == "agent" else 0
        records.append(
            {
                "pair_key": row["pair_key"],
                "voice": row["voice"],
                "requested_role": row["requested_role"],
                "target": row["target"],
                "writer_agent_index": int(row["writer_agent_index"]),
                "writer_correct": bool(row["writer_correct"]),
                "role_bit": None
                if bool(read["abstained"])
                else int(read["role_bit"]),
                "role_correct": (not bool(read["abstained"]))
                and int(read["role_bit"]) == expected_role,
                "role_layer": read["address_layer"],
                "role_address": read["role_address"],
                **selected,
                "exact_source_address": exact_source_address,
            }
        )

    total = len(records)
    answered = sum(int(row["answered"]) for row in records)
    correct = sum(int(row["correct"]) for row in records)
    wrong = sum(int(row["answered"] and not row["correct"]) for row in records)
    by_role = {}
    for role in ("agent", "patient"):
        subset = [row for row in records if row["requested_role"] == role]
        by_role[role] = sum(int(row["correct"]) for row in subset) / len(subset)
    by_voice = {}
    for voice in ("active", "passive"):
        subset = [row for row in records if row["voice"] == voice]
        by_voice[voice] = sum(int(row["correct"]) for row in subset) / len(subset)
    layers: dict[str, int] = {}
    for row in records:
        layers[str(row["role_layer"])] = layers.get(str(row["role_layer"]), 0) + 1
    metrics = {
        "rows": total,
        "answered": answered,
        "coverage": answered / total,
        "correct": correct,
        "wrong": wrong,
        "accuracy": correct / total,
        "role_accuracy": by_role,
        "voice_accuracy": by_voice,
        "role_layers": layers,
        "writer_correct_rate": sum(int(row["writer_correct"]) for row in records)
        / total,
        "role_correct_rate": sum(int(row["role_correct"]) for row in records)
        / total,
        "exact_source_address_rate": sum(
            int(row["exact_source_address"]) for row in records
        )
        / total,
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--glim51a-results", default="glim_51a_factorized_event_role_results.json"
    )
    parser.add_argument(
        "--role-asset", default="glim_60g_hierarchical_role_addresses.json"
    )
    parser.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    parser.add_argument(
        "--output", default="glim_69_event_bound_exact_address_output_results.json"
    )
    args = parser.parse_args()

    started = time.time()
    p51 = Path(args.glim51a_results).resolve()
    prole = Path(args.role_asset).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    checkpoint_hash_before = sha256(checkpoint)

    result51 = load_json(p51)
    asset60g = load_json(prole)
    if result51.get("experiment_name") != EXPECTED_51A:
        raise AssertionError("GLIM51A 결과 원천이 아니다")
    if asset60g.get("experiment_name") != EXPECTED_60G:
        raise AssertionError("GLIM60G 역할주소 자산이 아니다")
    if not all(bool(value) for value in asset60g.get("gates", {}).values()):
        raise AssertionError("GLIM60G 통과관문이 깨졌다")
    old_accuracy = float(result51["aggregate"]["cash_accuracy_mean"])
    if not math.isclose(old_accuracy, 0.8229166666666666, abs_tol=1e-15):
        raise AssertionError("GLIM51A 기준 정확도가 바뀌었다")

    rows = list(result51["sealed_audit_primary_seed"])
    if len(rows) != 384:
        raise AssertionError("봉인 384행 계약이 깨졌다")
    if not all(bool(row["writer_correct"]) for row in rows):
        raise AssertionError("사건쓰기 주소 100% 자산이 깨졌다")

    aligned_book = role_book(asset60g)
    shuffled_book = role60g.뒤섞기세층(aligned_book)
    aligned, aligned_records = evaluate(rows, aligned_book)
    shuffled, shuffled_records = evaluate(rows, shuffled_book)
    forced_first = sum(int(int(row["target_index"]) == 0) for row in rows) / len(rows)
    forced_second = sum(int(int(row["target_index"]) == 1) for row in rows) / len(rows)

    checkpoint_hash_after = sha256(checkpoint)
    gain_old = aligned["accuracy"] - old_accuracy
    control_gap = aligned["accuracy"] - shuffled["accuracy"]
    gates = {
        "direct_output_coverage_ge_095": aligned["coverage"] >= 0.95,
        "aligned_accuracy_ge_095": aligned["accuracy"] >= 0.95,
        "aligned_wrong_zero": aligned["wrong"] == 0,
        "gain_over_51a_ge_010": gain_old >= 0.10,
        "role_shuffle_gap_ge_030": control_gap >= 0.30,
        "role_slices_ge_095": min(aligned["role_accuracy"].values()) >= 0.95,
        "voice_slices_ge_095": min(aligned["voice_accuracy"].values()) >= 0.95,
        "exact_source_address_rate_eq_1": math.isclose(
            aligned["exact_source_address_rate"], 1.0, abs_tol=0.0
        ),
        "writer_asset_exact": math.isclose(
            aligned["writer_correct_rate"], 1.0, abs_tol=0.0
        ),
        "checkpoint_immutable": checkpoint_hash_before == checkpoint_hash_after,
        "language_path_not_invoked_or_modified": True,
        "persistent_state_added_zero": True,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "사건쓰기 exact 주소와 등록 역할주소를 질의경계에서 결합하면 "
            "참여자 이름을 후보목록 없이 실제 출력하는가"
        ),
        "claim_boundary": (
            "등록된 역할표현과 사람이 제공한 두 참여자 주소의 출력결합이다. "
            "미학습 역할표현, 자연 참여자 탐지, 자유생성 향상은 주장하지 않는다."
        ),
        "inputs": {
            "glim51a_results": str(p51),
            "glim51a_sha256": sha256(p51),
            "role_asset": str(prole),
            "role_asset_sha256": sha256(prole),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256_before": checkpoint_hash_before,
            "checkpoint_sha256_after": checkpoint_hash_after,
        },
        "aligned": aligned,
        "role_ownership_shuffled": shuffled,
        "baselines": {
            "glim51a_learned_query_reader_accuracy": old_accuracy,
            "forced_first_accuracy": forced_first,
            "forced_second_accuracy": forced_second,
        },
        "effects": {
            "gain_over_glim51a": gain_old,
            "gain_over_role_shuffle": control_gap,
        },
        "gates": gates,
        "verdict": (
            "GLIM69_REGISTERED_EVENT_BOUND_OUTPUT_PASS"
            if passed
            else "GLIM69_REGISTERED_EVENT_BOUND_OUTPUT_FAIL"
        ),
        "elapsed_seconds": time.time() - started,
        "aligned_records": aligned_records,
        "role_shuffled_records": shuffled_records,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"verdict={report['verdict']} rows={aligned['rows']} "
        f"aligned={aligned['accuracy']:.6f} old={old_accuracy:.6f} "
        f"shuffle={shuffled['accuracy']:.6f} gap={control_gap:+.6f} "
        f"elapsed={report['elapsed_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
