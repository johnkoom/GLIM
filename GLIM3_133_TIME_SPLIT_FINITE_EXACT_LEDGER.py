#!/usr/bin/env python3
"""GLIM3 133: 시간분할 유한 정확주소 관계장부.

앞 절반 자연사건의 (술어주소, 주어주소) 열쇠마다 목적어주소를 최대 8칸
기록하고, 뒤 절반의 정확 목적어를 읽는다. 글몸 비트 사이 유사도는 계산하지
않는다. 술어 안 목적어 주변분포를 보존한 32개 뒤섞기 장부와 비교한다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


CODE_VERSION = "GLIM3_133_TIME_SPLIT_FINITE_EXACT_LEDGER_V1"
SEED = 133_000
TOTAL_FINITE_SENTENCES = 669_462
SPLIT_ORDINAL = TOTAL_FINITE_SENTENCES // 2
SLOTS_PER_KEY = 8
COUNT_CEILING = 65_535
CONTROL_REPEATS = 32
BOOTSTRAPS = 4_000

CARD = Path("GLIM3_133_시간분할_유한정확주소장부_실험카드.md")
SOURCE_LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
SOURCE_129 = Path("glim3_129_natural_binary_event_graph_results.json")
RESULTS = Path("glim3_133_time_split_finite_exact_ledger_results.json")
FINITE_LEDGER = Path("glim3_133_time_split_finite_exact_ledger.jsonl")

GATES = {
    "minimum_readable_queries": 64,
    "minimum_aligned_accuracy": 0.25,
    "minimum_gap_over_strongest_control": 0.05,
}


def atomic_text(text: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(payload: Any, path: Path) -> None:
    atomic_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def exact_address(word: str) -> str:
    return a104.exact_word_address(word).hex()


def stable_rng(*parts: object) -> random.Random:
    digest = hashlib.sha256(
        "\x1f".join(str(part) for part in (SEED, *parts)).encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


class FiniteLedger:
    """열쇠당 최대 8개 목적어와 16비트 포화 횟수만 보관한다."""

    def __init__(self) -> None:
        self.slots: dict[tuple[str, str], dict[str, int]] = {}
        self.overflow_rows = 0
        self.saturated_increments = 0

    def write(self, predicate: str, subject: str, object_: str) -> None:
        key = (predicate, subject)
        values = self.slots.setdefault(key, {})
        if object_ in values:
            if values[object_] < COUNT_CEILING:
                values[object_] += 1
            else:
                self.saturated_increments += 1
            return
        if len(values) < SLOTS_PER_KEY:
            values[object_] = 1
        else:
            self.overflow_rows += 1

    def read(self, predicate: str, subject: str) -> tuple[str | None, str]:
        values = self.slots.get((predicate, subject))
        if values is None:
            return None, "missing_key"
        best = max(values.values())
        winners = [object_ for object_, count in values.items() if count == best]
        if len(winners) != 1:
            return None, "tie_abstain"
        return winners[0], "answered"


def prepare_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    address_to_word: dict[str, str] = {}
    collisions = 0
    inverse_mismatches = 0
    source_address_mismatches = 0
    prepared: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        for role in ("predicate", "subject", "object"):
            word = row[role]
            address = exact_address(word)
            if role in ("subject", "object"):
                source_address_mismatches += int(
                    address != row[f"{role}_address_hex"]
                )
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
        "source_address_mismatches": source_address_mismatches,
    }


def write_ledger(rows: Iterable[dict[str, Any]]) -> FiniteLedger:
    ledger = FiniteLedger()
    for row in rows:
        ledger.write(
            row["predicate_address_hex"],
            row["subject_address_hex"],
            row["object_address_hex"],
        )
    return ledger


def derange_within_predicate(
    rows: list[dict[str, Any]], control_index: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    by_predicate: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_predicate[row["predicate_address_hex"]].append(index)
    replacements = [row["object_address_hex"] for row in rows]
    positional_fixed_points = 0
    same_value_assignments = 0
    singleton_rows = 0
    for predicate, indices in sorted(by_predicate.items()):
        if len(indices) == 1:
            singleton_rows += 1
            continue
        order = list(indices)
        stable_rng(control_index, predicate).shuffle(order)
        shift = 1 + stable_rng("shift", control_index, predicate).randrange(len(order) - 1)
        for position, destination in enumerate(order):
            source = order[(position + shift) % len(order)]
            positional_fixed_points += int(source == destination)
            replacements[destination] = rows[source]["object_address_hex"]
            same_value_assignments += int(
                replacements[destination] == rows[destination]["object_address_hex"]
            )
    deranged = [
        {**row, "object_address_hex": replacements[index]}
        for index, row in enumerate(rows)
    ]
    return deranged, {
        "positional_fixed_points": positional_fixed_points,
        "same_value_assignments": same_value_assignments,
        "singleton_rows": singleton_rows,
    }


def object_marginals(rows: Iterable[dict[str, Any]]) -> Counter[tuple[str, str]]:
    return Counter(
        (row["predicate_address_hex"], row["object_address_hex"])
        for row in rows
    )


def evaluate(
    ledger: FiniteLedger, test_rows: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for row in test_rows:
        prediction, state = ledger.read(
            row["predicate_address_hex"], row["subject_address_hex"]
        )
        if state == "missing_key":
            continue
        records.append({
            "predicate": row["predicate"],
            "predicate_address_hex": row["predicate_address_hex"],
            "correct": int(prediction == row["object_address_hex"]),
            "answered": int(state == "answered"),
            "state": state,
        })
    answered = sum(record["answered"] for record in records)
    correct = sum(record["correct"] for record in records)
    answered_correct = sum(
        record["correct"] for record in records if record["answered"]
    )
    return {
        "readable_queries": len(records),
        "readable_coverage_of_test_t1": len(records) / len(test_rows) if test_rows else 0.0,
        "answered_queries": answered,
        "abstentions": len(records) - answered,
        "answered_rate": answered / len(records) if records else 0.0,
        "accuracy_all_readable": correct / len(records) if records else 0.0,
        "accuracy_when_answered": answered_correct / answered if answered else 0.0,
    }, records


def bracket_bootstrap(
    aligned: list[dict[str, Any]], control: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(aligned) != len(control):
        raise AssertionError("paired query count mismatch")
    groups: dict[str, list[float]] = defaultdict(list)
    for left, right in zip(aligned, control):
        if left["predicate_address_hex"] != right["predicate_address_hex"]:
            raise AssertionError("paired predicate mismatch")
        groups[left["predicate_address_hex"]].append(
            float(left["correct"] - right["correct"])
        )
    bracket_values = np.asarray(
        [np.mean(groups[key]) for key in sorted(groups)], dtype=np.float64
    )
    if len(bracket_values) == 0:
        return {
            "predicate_brackets": 0,
            "mean_equal_bracket_gap": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "samples": BOOTSTRAPS,
        }
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for index in range(BOOTSTRAPS):
        draws[index] = float(np.mean(
            bracket_values[rng.integers(0, len(bracket_values), len(bracket_values))]
        ))
    return {
        "predicate_brackets": len(bracket_values),
        "mean_equal_bracket_gap": float(bracket_values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "samples": BOOTSTRAPS,
    }


def ledger_audit(ledger: FiniteLedger) -> dict[str, Any]:
    used_slots = sum(len(values) for values in ledger.slots.values())
    maximum = max((len(values) for values in ledger.slots.values()), default=0)
    address_payload = sum(
        len(bytes.fromhex(predicate)) + len(bytes.fromhex(subject))
        + sum(len(bytes.fromhex(object_)) + 2 for object_ in values)
        for (predicate, subject), values in ledger.slots.items()
    )
    return {
        "keys": len(ledger.slots),
        "slot_capacity": len(ledger.slots) * SLOTS_PER_KEY,
        "used_slots": used_slots,
        "maximum_slots_on_any_key": maximum,
        "overflow_rows": ledger.overflow_rows,
        "saturated_increments": ledger.saturated_increments,
        "address_and_count_payload_bytes": address_payload,
    }


def save_finite_ledger(ledger: FiniteLedger, rows: list[dict[str, Any]]) -> None:
    word_by_address: dict[str, str] = {}
    for row in rows:
        for role in ("predicate", "subject", "object"):
            word_by_address[row[f"{role}_address_hex"]] = row[role]
    lines = []
    for (predicate, subject), values in sorted(ledger.slots.items()):
        lines.append(json.dumps({
            "predicate": word_by_address[predicate],
            "predicate_address_hex": predicate,
            "subject": word_by_address[subject],
            "subject_address_hex": subject,
            "objects": [
                {
                    "object": word_by_address[object_],
                    "object_address_hex": object_,
                    "count": count,
                }
                for object_, count in values.items()
            ],
        }, ensure_ascii=False, sort_keys=True))
    atomic_text("\n".join(lines) + "\n", FINITE_LEDGER)


def run() -> dict[str, Any]:
    raw_rows = load_jsonl(SOURCE_LEDGER)
    rows, address_audit = prepare_rows(raw_rows)
    write_rows = [row for row in rows if row["ordinal"] < SPLIT_ORDINAL]
    test_rows = [row for row in rows if row["ordinal"] >= SPLIT_ORDINAL]

    write_hashes = {row["sentence_sha256"] for row in write_rows}
    test_hashes = {row["sentence_sha256"] for row in test_rows}
    time_leaks = len(write_hashes & test_hashes)

    aligned_ledger = write_ledger(write_rows)
    aligned_metrics, aligned_records = evaluate(aligned_ledger, test_rows)

    natural_marginals = object_marginals(write_rows)
    controls: list[dict[str, Any]] = []
    control_records: list[list[dict[str, Any]]] = []
    marginal_mismatches = 0
    positional_fixed_points = 0
    for control_index in range(CONTROL_REPEATS):
        deranged, derangement_audit = derange_within_predicate(
            write_rows, control_index
        )
        marginal_mismatches += int(object_marginals(deranged) != natural_marginals)
        positional_fixed_points += derangement_audit["positional_fixed_points"]
        control_ledger = write_ledger(deranged)
        metrics, records = evaluate(control_ledger, test_rows)
        controls.append({
            "control_index": control_index,
            **metrics,
            "derangement_audit": derangement_audit,
            "ledger_audit": ledger_audit(control_ledger),
        })
        control_records.append(records)

    strongest_index = max(
        range(len(controls)),
        key=lambda index: controls[index]["accuracy_all_readable"],
    )
    strongest = controls[strongest_index]
    accuracy_gap = (
        aligned_metrics["accuracy_all_readable"]
        - strongest["accuracy_all_readable"]
    )
    bootstrap = bracket_bootstrap(
        aligned_records, control_records[strongest_index]
    )
    aligned_audit = ledger_audit(aligned_ledger)

    gates = {
        "G1_readable_queries": (
            aligned_metrics["readable_queries"]
            >= GATES["minimum_readable_queries"]
        ),
        "G2_aligned_accuracy": (
            aligned_metrics["accuracy_all_readable"]
            >= GATES["minimum_aligned_accuracy"]
        ),
        "G3_gap_over_strongest_control": (
            accuracy_gap >= GATES["minimum_gap_over_strongest_control"]
        ),
        "G4_bracket_bootstrap_low_gt_zero": bootstrap["ci95_low"] > 0.0,
        "G5_address_and_time_integrity": (
            address_audit["collisions"] == 0
            and address_audit["inverse_mismatches"] == 0
            and address_audit["source_address_mismatches"] == 0
            and time_leaks == 0
        ),
        "G6_finite_bound_and_matched_controls": (
            aligned_audit["maximum_slots_on_any_key"] <= SLOTS_PER_KEY
            and marginal_mismatches == 0
            and positional_fixed_points == 0
        ),
    }
    passed = all(gates.values())
    save_finite_ledger(aligned_ledger, write_rows)

    payload = {
        "code_version": CODE_VERSION,
        "verdict": (
            "133_TIME_SPLIT_FINITE_EXACT_LEDGER_PASS"
            if passed else "133_TIME_SPLIT_FINITE_EXACT_LEDGER_FAIL"
        ),
        "passed": passed,
        "provenance": {
            "card_sha256": a104.sha256_file(CARD),
            "source_ledger_sha256": a104.sha256_file(SOURCE_LEDGER),
            "source_129_results_sha256": a104.sha256_file(SOURCE_129),
        },
        "binary_algorithm": {
            "word_address": "2-byte length || packed reversible 58-bit syllable frames",
            "key": "predicate exact address || subject exact address",
            "value": "at most 8 object exact addresses + uint16 saturating counts",
            "similarity_operations": 0,
        },
        "split": {
            "total_finite_sentence_ordinals": TOTAL_FINITE_SENTENCES,
            "split_ordinal": SPLIT_ORDINAL,
            "write_rows": len(write_rows),
            "test_rows": len(test_rows),
            "write_sentence_hashes": len(write_hashes),
            "test_sentence_hashes": len(test_hashes),
            "cross_split_sentence_hash_leaks": time_leaks,
        },
        "address_audit": address_audit,
        "aligned": aligned_metrics,
        "aligned_ledger_audit": aligned_audit,
        "strongest_control": strongest,
        "all_control_accuracies": [
            control["accuracy_all_readable"] for control in controls
        ],
        "accuracy_gap_over_strongest_control": accuracy_gap,
        "bracket_bootstrap": bootstrap,
        "control_audit": {
            "controls": CONTROL_REPEATS,
            "predicate_object_marginal_mismatches": marginal_mismatches,
            "positional_fixed_points": positional_fixed_points,
            "same_value_assignments": [
                control["derangement_audit"]["same_value_assignments"]
                for control in controls
            ],
            "singleton_rows": [
                control["derangement_audit"]["singleton_rows"]
                for control in controls
            ],
        },
        "gates": gates,
        "gate_thresholds": GATES,
        "finite_ledger": str(FINITE_LEDGER.resolve()),
        "claim_boundary": [
            "시간을 건넌 정확 (술어, 주어) 열쇠의 목적어 재등장 기억만 측정",
            "미본 참여자 합성, 유사성 일반화, 자유생성, 101 BPC는 미측정",
            "통과하더라도 독립 재현과 101 환류 전에는 통합 자산으로 승격하지 않음",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[133] {result['verdict']}")
    split = result["split"]
    print(
        f"  write={split['write_rows']:,} test={split['test_rows']:,} "
        f"leaks={split['cross_split_sentence_hash_leaks']}"
    )
    aligned = result["aligned"]
    print(
        f"  readable={aligned['readable_queries']:,} "
        f"coverage={aligned['readable_coverage_of_test_t1']:.3%} "
        f"answered={aligned['answered_rate']:.3%}"
    )
    print(
        f"  accuracy aligned={aligned['accuracy_all_readable']:.3%} "
        f"control={result['strongest_control']['accuracy_all_readable']:.3%} "
        f"gap={result['accuracy_gap_over_strongest_control']:+.3%}"
    )
    boot = result["bracket_bootstrap"]
    print(
        f"  bracket gap={boot['mean_equal_bracket_gap']:+.3%} "
        f"CI95=[{boot['ci95_low']:+.3%}, {boot['ci95_high']:+.3%}]"
    )
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
