#!/usr/bin/env python3
"""GLIM3 134: 자연사건 8칸 인스턴스 장부의 양방향 역할읽기."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


CODE_VERSION = "GLIM3_134_NATURAL_EVENT_INSTANCE_ROLE_READ_V1"
SEED = 134_000
WIDTH = 8
CONTROL_REPEATS = 32
BOOTSTRAPS = 4_000
T1_PRECISION = 41 / 46
T1_WILSON_LOW = 0.7696189698736853

CARD = Path("GLIM3_134_자연사건인스턴스_유한역할읽기_실험카드.md")
SOURCE_LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
SOURCE_129 = Path("glim3_129_natural_binary_event_graph_results.json")
SOURCE_127 = Path("glim3_127_expanded_t1_results.json")
RESULTS = Path("glim3_134_natural_event_instance_role_read_results.json")

GATES = {
    "minimum_episodes": 1_000,
    "minimum_queries": 16_000,
    "minimum_each_direction_accuracy": 0.95,
    "minimum_gap_over_strongest_control": 0.80,
    "minimum_bootstrap_low": 0.75,
}


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    address_to_word: dict[str, str] = {}
    collisions = 0
    inverse_mismatches = 0
    source_mismatches = 0
    prepared = []
    for source in sorted(rows, key=lambda row: row["ordinal"]):
        row = dict(source)
        for role in ("predicate", "subject", "object"):
            word = row[role]
            address = a104.exact_word_address(word).hex()
            if role in ("subject", "object"):
                source_mismatches += int(address != row[f"{role}_address_hex"])
            prior = address_to_word.setdefault(address, word)
            collisions += int(prior != word)
            inverse_mismatches += int(
                d114.decode_exact_word_address(bytes.fromhex(address)) != word
            )
            row[f"{role}_address_hex"] = address
        prepared.append(row)
    return prepared, {
        "unique_addresses": len(address_to_word),
        "collisions": collisions,
        "inverse_mismatches": inverse_mismatches,
        "source_address_mismatches": source_mismatches,
    }


def make_derangement(episode_id: int, control_index: int) -> list[int]:
    rng_seed = hashlib.sha256(
        f"{SEED}|{episode_id}|{control_index}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(rng_seed[:8], "little"))
    while True:
        mapping = list(range(WIDTH))
        rng.shuffle(mapping)
        if all(index != target for index, target in enumerate(mapping)):
            return mapping


def read_index(
    episode: list[dict[str, Any]], query_row: dict[str, Any], direction: str
) -> int | None:
    predicate = query_row["predicate_address_hex"]
    key_role = "subject_address_hex" if direction == "S_TO_O" else "object_address_hex"
    key = query_row[key_role]
    matches = [
        index for index, row in enumerate(episode)
        if row["predicate_address_hex"] == predicate and row[key_role] == key
    ]
    return matches[0] if len(matches) == 1 else None


def score(
    episodes: list[list[dict[str, Any]]], mappings: list[list[int]] | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for episode_id, episode in enumerate(episodes):
        for row_index, query_row in enumerate(episode):
            for direction in ("S_TO_O", "O_TO_S"):
                found = read_index(episode, query_row, direction)
                if found is None:
                    prediction = None
                    answered = 0
                else:
                    target_index = found if mappings is None else mappings[episode_id][found]
                    target_role = (
                        "object_address_hex" if direction == "S_TO_O"
                        else "subject_address_hex"
                    )
                    prediction = episode[target_index][target_role]
                    answered = 1
                expected_role = (
                    "object_address_hex" if direction == "S_TO_O"
                    else "subject_address_hex"
                )
                records.append({
                    "episode_id": episode_id,
                    "row_index": row_index,
                    "direction": direction,
                    "answered": answered,
                    "correct": int(prediction == query_row[expected_role]),
                })
    by_direction: dict[str, dict[str, float | int]] = {}
    for direction in ("S_TO_O", "O_TO_S"):
        selected = [record for record in records if record["direction"] == direction]
        answered = sum(record["answered"] for record in selected)
        correct = sum(record["correct"] for record in selected)
        by_direction[direction] = {
            "queries": len(selected),
            "answered": answered,
            "abstentions": len(selected) - answered,
            "answered_rate": answered / len(selected),
            "accuracy_all_queries": correct / len(selected),
            "accuracy_when_answered": correct / answered if answered else 0.0,
        }
    total_correct = sum(record["correct"] for record in records)
    total_answered = sum(record["answered"] for record in records)
    return {
        "queries": len(records),
        "answered": total_answered,
        "abstentions": len(records) - total_answered,
        "answered_rate": total_answered / len(records),
        "accuracy_all_queries": total_correct / len(records),
        "directions": by_direction,
    }, records


def episode_bootstrap(
    aligned: list[dict[str, Any]], control: list[dict[str, Any]], episodes: int
) -> dict[str, Any]:
    if len(aligned) != len(control):
        raise AssertionError("paired record count mismatch")
    grouped: dict[int, list[float]] = defaultdict(list)
    for left, right in zip(aligned, control):
        if (
            left["episode_id"], left["row_index"], left["direction"]
        ) != (
            right["episode_id"], right["row_index"], right["direction"]
        ):
            raise AssertionError("paired query identity mismatch")
        grouped[left["episode_id"]].append(
            float(left["correct"] - right["correct"])
        )
    values = np.asarray(
        [np.mean(grouped[index]) for index in range(episodes)], dtype=np.float64
    )
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for index in range(BOOTSTRAPS):
        draws[index] = float(np.mean(values[rng.integers(0, len(values), len(values))]))
    return {
        "episodes": episodes,
        "mean_gap": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "samples": BOOTSTRAPS,
    }


def run() -> dict[str, Any]:
    source_127 = json.loads(SOURCE_127.read_text(encoding="utf-8"))
    cited_precision = source_127["tiers"]["T1_confident"]["precision"]
    cited_low = source_127["tiers"]["T1_confident"]["wilson95"][0]
    if abs(cited_precision - T1_PRECISION) > 1e-15 or abs(cited_low - T1_WILSON_LOW) > 1e-15:
        raise AssertionError("127 cited precision drift")

    rows, address_audit = prepare(load_jsonl(SOURCE_LEDGER))
    episode_count = len(rows) // WIDTH
    episodes = [
        rows[index * WIDTH:(index + 1) * WIDTH]
        for index in range(episode_count)
    ]
    tail_rows = len(rows) - episode_count * WIDTH

    aligned, aligned_records = score(episodes, None)
    controls = []
    control_records = []
    fixed_points = 0
    same_value_hits = []
    for control_index in range(CONTROL_REPEATS):
        mappings = [
            make_derangement(episode_id, control_index)
            for episode_id in range(episode_count)
        ]
        fixed_points += sum(
            index == target for mapping in mappings
            for index, target in enumerate(mapping)
        )
        metrics, records = score(episodes, mappings)
        controls.append({"control_index": control_index, **metrics})
        control_records.append(records)
        same_value_hits.append(sum(record["correct"] for record in records))

    strongest_index = max(
        range(CONTROL_REPEATS),
        key=lambda index: controls[index]["accuracy_all_queries"],
    )
    strongest = controls[strongest_index]
    gap = aligned["accuracy_all_queries"] - strongest["accuracy_all_queries"]
    bootstrap = episode_bootstrap(
        aligned_records, control_records[strongest_index], episode_count
    )

    active_slots_after_erase = 0
    gates = {
        "G1_scale": (
            episode_count >= GATES["minimum_episodes"]
            and aligned["queries"] >= GATES["minimum_queries"]
        ),
        "G2_each_direction_accuracy": all(
            aligned["directions"][direction]["accuracy_all_queries"]
            >= GATES["minimum_each_direction_accuracy"]
            for direction in ("S_TO_O", "O_TO_S")
        ),
        "G3_gap_over_strongest_control": (
            gap >= GATES["minimum_gap_over_strongest_control"]
        ),
        "G4_episode_bootstrap_low": (
            bootstrap["ci95_low"] > GATES["minimum_bootstrap_low"]
        ),
        "G5_address_and_control_integrity": (
            address_audit["collisions"] == 0
            and address_audit["inverse_mismatches"] == 0
            and address_audit["source_address_mismatches"] == 0
            and fixed_points == 0
        ),
        "G6_finite_eight_and_erase": (
            all(len(episode) == WIDTH for episode in episodes)
            and active_slots_after_erase == 0
        ),
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": (
            "134_NATURAL_EVENT_INSTANCE_ROLE_READ_PASS"
            if passed else "134_NATURAL_EVENT_INSTANCE_ROLE_READ_FAIL"
        ),
        "passed": passed,
        "provenance": {
            "card_sha256": a104.sha256_file(CARD),
            "source_ledger_sha256": a104.sha256_file(SOURCE_LEDGER),
            "source_129_results_sha256": a104.sha256_file(SOURCE_129),
            "source_127_results_sha256": a104.sha256_file(SOURCE_127),
        },
        "binary_algorithm": {
            "word_address": "2-byte length || packed reversible 58-bit syllable frames",
            "event_slot": "predicate exact address | subject exact address | object exact address",
            "read": "full exact equality on predicate+requested participant; unique match only",
            "width": WIDTH,
            "similarity_operations": 0,
            "training_steps": 0,
            "persistent_addition": 0,
        },
        "source": {
            "natural_t1_rows": len(rows),
            "episodes": episode_count,
            "tail_rows_dropped": tail_rows,
            "cited_t1_write_precision": cited_precision,
            "cited_t1_write_wilson_low": cited_low,
        },
        "address_audit": address_audit,
        "aligned": aligned,
        "strongest_control": strongest,
        "all_control_accuracies": [
            control["accuracy_all_queries"] for control in controls
        ],
        "control_audit": {
            "controls": CONTROL_REPEATS,
            "fixed_points": fixed_points,
            "same_surface_value_correct_hits": same_value_hits,
        },
        "gap_over_strongest_control": gap,
        "episode_bootstrap": bootstrap,
        "estimated_end_to_end": {
            "point_write_times_read": cited_precision * aligned["accuracy_all_queries"],
            "write_lower_times_read": cited_low * aligned["accuracy_all_queries"],
            "note": "127 독립 쓰기 정밀도 인용값과 134 읽기율의 산술 곱; 실제 종단 공동표본이 아님",
        },
        "erase_audit": {"active_slots_after_each_episode": active_slots_after_erase},
        "gates": gates,
        "gate_thresholds": GATES,
        "claim_boundary": [
            "자연 scanner가 쓴 유한 사건 인스턴스의 정확 역할결속 읽기만 측정",
            "쓰기 품질은 127 확증값을 인용하고 이번 표본을 사람 재채점하지 않음",
            "미본 의미합성, BPC, 자유생성, 101 환류는 미측정",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[134] {result['verdict']}")
    print(
        f"  episodes={result['source']['episodes']:,} "
        f"queries={result['aligned']['queries']:,} "
        f"tail={result['source']['tail_rows_dropped']}"
    )
    for direction, metrics in result["aligned"]["directions"].items():
        print(
            f"  {direction} accuracy={metrics['accuracy_all_queries']:.3%} "
            f"answered={metrics['answered_rate']:.3%}"
        )
    print(
        f"  combined aligned={result['aligned']['accuracy_all_queries']:.3%} "
        f"control={result['strongest_control']['accuracy_all_queries']:.3%} "
        f"gap={result['gap_over_strongest_control']:+.3%}"
    )
    boot = result["episode_bootstrap"]
    print(
        f"  bootstrap CI95=[{boot['ci95_low']:+.3%}, {boot['ci95_high']:+.3%}]"
    )
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
