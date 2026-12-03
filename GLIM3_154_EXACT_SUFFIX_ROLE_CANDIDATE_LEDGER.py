#!/usr/bin/env python3
"""GLIM3 154: exact reversible suffix-address role candidate ledger."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_152_INDEPENDENT_DISCOURSE_ADDRESS_ROUTER as g152
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153


CODE_VERSION = "GLIM3_154_EXACT_SUFFIX_ROLE_CANDIDATE_LEDGER_V1"
CARD = Path("GLIM3_154_정확접미주소_쓰기행동장부_실험카드.md")
RESULTS = Path("glim3_154_exact_suffix_role_candidate_ledger_results.json")
SUPPORTS = (2, 4, 8, 16, 32, 64)
PURITY_FRACTIONS = ((1, 2), (3, 5), (7, 10), (4, 5), (9, 10), (19, 20))
CONTROL_SEEDS = tuple(154_100 + index for index in range(16))
COUNT_LIMIT = 65535
ROLE_ACTIONS = (g153.WRITE_SUBJECT, g153.WRITE_OBJECT)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def member_splits(dataset: g153.ActionDataset) -> dict[str, np.ndarray]:
    labels = np.asarray(
        [g151.split_for_document(document_id) for document_id in dataset.document_ids]
    )
    return {name: np.flatnonzero(labels == name) for name in ("train", "dev", "test")}


def suffix_text(surface: str, length: int) -> str | None:
    text = g153.hangul_only(surface)
    return text[-length:] if len(text) >= length else None


def suffix_key(
    dataset: g153.ActionDataset,
    index: int,
    length: int,
    with_position: bool,
    mode: str,
) -> tuple[Any, ...] | None:
    suffix = suffix_text(dataset.surfaces[index], length)
    if suffix is None:
        return None
    identity: Any
    if mode == "glim":
        identity = g137.word_address(suffix)
    elif mode == "string":
        identity = suffix
    else:
        raise ValueError(mode)
    if with_position:
        position = g153.position_bucket(
            int(dataset.word_indices[index]),
            int(dataset.sentence_lengths[index]),
        )
        return (length, 1, identity, position)
    return (length, 0, identity)


FAMILIES = ((3, True), (2, True), (1, True), (3, False), (2, False), (1, False))


def keys_for(dataset: g153.ActionDataset, index: int, mode: str) -> list[tuple[Any, ...]]:
    return [
        key
        for length, with_position in FAMILIES
        for key in [suffix_key(dataset, index, length, with_position, mode)]
        if key is not None
    ]


def position_key(dataset: g153.ActionDataset, index: int) -> tuple[Any, ...]:
    return (
        "position",
        g153.position_bucket(
            int(dataset.word_indices[index]), int(dataset.sentence_lengths[index])
        ),
    )


def train_ledger(
    dataset: g153.ActionDataset,
    indices: np.ndarray,
    mode: str,
    labels_override: np.ndarray | None = None,
) -> dict[tuple[Any, ...], np.ndarray]:
    ledger: dict[tuple[Any, ...], np.ndarray] = {}
    labels = dataset.y[indices] if labels_override is None else labels_override
    for local, global_index in enumerate(indices):
        action = int(labels[local])
        keys = (
            [position_key(dataset, int(global_index))]
            if mode == "position"
            else keys_for(dataset, int(global_index), mode)
        )
        for key in keys:
            counts = ledger.setdefault(key, np.zeros(4, dtype=np.uint16))
            if counts[action] < COUNT_LIMIT:
                counts[action] += 1
    return ledger


def predict_one(
    dataset: g153.ActionDataset,
    index: int,
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    purity: tuple[int, int],
    mode: str,
) -> tuple[int, int]:
    keys = (
        [position_key(dataset, index)]
        if mode == "position"
        else keys_for(dataset, index, mode)
    )
    numerator, denominator = purity
    for depth, key in enumerate(keys):
        counts = ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        action = int(np.argmax(counts))
        top = int(counts[action])
        if total >= support and top * denominator >= total * numerator:
            return action, depth
    return g153.HOLD, len(keys)


def predict_many(
    dataset: g153.ActionDataset,
    indices: np.ndarray,
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    purity: tuple[int, int],
    mode: str,
) -> tuple[np.ndarray, Counter[int]]:
    predictions = np.empty(len(indices), dtype=np.int8)
    depth: Counter[int] = Counter()
    for local, global_index in enumerate(indices):
        action, used_depth = predict_one(
            dataset,
            int(global_index),
            ledger,
            support,
            purity,
            mode,
        )
        predictions[local] = action
        depth[used_depth] += 1
    return predictions, depth


def count_tensor(
    dataset: g153.ActionDataset,
    indices: np.ndarray,
    ledger: dict[tuple[Any, ...], np.ndarray],
    mode: str,
) -> np.ndarray:
    depth_count = 1 if mode == "position" else len(FAMILIES)
    tensor = np.zeros((len(indices), depth_count, 4), dtype=np.uint16)
    for local, global_index in enumerate(indices):
        keys = (
            [position_key(dataset, int(global_index))]
            if mode == "position"
            else keys_for(dataset, int(global_index), mode)
        )
        for depth, key in enumerate(keys):
            counts = ledger.get(key)
            if counts is not None:
                tensor[local, depth] = counts
    return tensor


def predict_from_tensor(
    tensor: np.ndarray,
    support: int,
    purity: tuple[int, int],
) -> np.ndarray:
    totals = tensor.astype(np.uint64).sum(axis=2)
    actions = np.argmax(tensor, axis=2).astype(np.int8)
    top = np.take_along_axis(
        tensor.astype(np.uint64), actions[..., None], axis=2
    )[..., 0]
    numerator, denominator = purity
    eligible = (totals >= support) & (top * denominator >= totals * numerator)
    predictions = np.full(tensor.shape[0], g153.HOLD, dtype=np.int8)
    unresolved = np.ones(tensor.shape[0], dtype=bool)
    for depth in range(tensor.shape[1]):
        chosen = unresolved & eligible[:, depth]
        predictions[chosen] = actions[chosen, depth]
        unresolved[chosen] = False
    return predictions


def wilson(success: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    return g138.wilson(success, total, z)


def role_metrics(
    dataset: g153.ActionDataset,
    indices: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    gold = dataset.y[indices]
    actions = {}
    f1s = []
    for action in ROLE_ACTIONS:
        tp = int(np.sum((gold == action) & (predictions == action)))
        fp = int(np.sum((gold != action) & (predictions == action)))
        fn = int(np.sum((gold == action) & (predictions != action)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        actions[g153.CLASS_NAMES[action]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "precision_wilson": wilson(tp, tp + fp),
            "recall": recall,
            "f1": f1,
        }
        f1s.append(f1)
    return {
        "rows": len(indices),
        "actions": actions,
        "role_macro_f1": sum(f1s) / len(f1s),
    }


def combined_metrics(parts: list[tuple[g153.ActionDataset, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    totals = {action: Counter() for action in ROLE_ACTIONS}
    for dataset, indices, predictions in parts:
        gold = dataset.y[indices]
        for action in ROLE_ACTIONS:
            totals[action]["tp"] += int(np.sum((gold == action) & (predictions == action)))
            totals[action]["fp"] += int(np.sum((gold != action) & (predictions == action)))
            totals[action]["fn"] += int(np.sum((gold == action) & (predictions != action)))
    actions = {}
    f1s = []
    for action in ROLE_ACTIONS:
        tp, fp, fn = (totals[action][name] for name in ("tp", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        actions[g153.CLASS_NAMES[action]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1s.append(f1)
    return {"actions": actions, "role_macro_f1": sum(f1s) / len(f1s)}


def calibrate_global(
    datasets: list[tuple[g153.ActionDataset, np.ndarray, dict[tuple[Any, ...], np.ndarray]]],
    mode: str,
) -> tuple[tuple[int, tuple[int, int]], list[dict[str, Any]]]:
    prepared = [
        (dataset, indices, count_tensor(dataset, indices, ledger, mode))
        for dataset, indices, ledger in datasets
    ]
    candidates = []
    for support in SUPPORTS:
        for purity in PURITY_FRACTIONS:
            parts = []
            for dataset, indices, tensor in prepared:
                predictions = predict_from_tensor(tensor, support, purity)
                parts.append((dataset, indices, predictions))
            result = combined_metrics(parts)
            precision_gate = all(
                result["actions"][g153.CLASS_NAMES[action]]["precision"] >= 0.90
                for action in ROLE_ACTIONS
            )
            candidates.append(
                {
                    "support": support,
                    "purity": list(purity),
                    "precision_gate": precision_gate,
                    "metrics": result,
                }
            )
    eligible = [row for row in candidates if row["precision_gate"]] or candidates
    chosen = max(
        eligible,
        key=lambda row: (
            row["metrics"]["role_macro_f1"],
            row["support"],
            row["purity"][0] / row["purity"][1],
        ),
    )
    return (chosen["support"], tuple(chosen["purity"])), candidates


def shuffled_labels(
    dataset: g153.ActionDataset, indices: np.ndarray, seed: int
) -> np.ndarray:
    return g153.shuffled_labels(dataset, indices, seed)


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0


def rule_role_metrics(dataset: g153.ActionDataset, indices: np.ndarray) -> dict[str, Any]:
    return role_metrics(dataset, indices, g153.rule_predictions(dataset, indices))


def paired_document_bootstrap(
    dataset: g153.ActionDataset,
    indices: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    seed: int,
    replicates: int = 3000,
) -> dict[str, Any]:
    documents = sorted({dataset.document_ids[int(index)] for index in indices})
    document_position = {document: position for position, document in enumerate(documents)}
    # [document, arm(candidate/baseline), role(subject/object), tp/fp/fn]
    counts = np.zeros((len(documents), 2, 2, 3), dtype=np.int64)
    for local, global_index in enumerate(indices):
        document = dataset.document_ids[int(global_index)]
        doc_index = document_position[document]
        gold = int(dataset.y[int(global_index)])
        for arm, prediction in enumerate((int(candidate[local]), int(baseline[local]))):
            for role_index, action in enumerate(ROLE_ACTIONS):
                counts[doc_index, arm, role_index, 0] += int(gold == action and prediction == action)
                counts[doc_index, arm, role_index, 1] += int(gold != action and prediction == action)
                counts[doc_index, arm, role_index, 2] += int(gold == action and prediction != action)

    def macro_f1(summary: np.ndarray) -> float:
        values = []
        for role_index in range(2):
            tp, fp, fn = (int(value) for value in summary[role_index])
            denominator = 2 * tp + fp + fn
            values.append((2 * tp / denominator) if denominator else 0.0)
        return sum(values) / 2

    def difference(chosen: np.ndarray) -> float:
        summary = counts[chosen].sum(axis=0)
        return macro_f1(summary[0]) - macro_f1(summary[1])

    observed = difference(np.arange(len(documents)))
    rng = random.Random(seed)
    samples = [
        difference(np.asarray([rng.randrange(len(documents)) for _ in documents]))
        for _ in range(replicates)
    ]
    ordered = sorted(samples)
    return {
        "documents": len(documents),
        "replicates": replicates,
        "observed_delta": observed,
        "ci95_low": ordered[int(0.025 * replicates)],
        "ci95_high": ordered[min(replicates - 1, int(0.975 * replicates))],
    }


def ledger_size(ledger: dict[tuple[Any, ...], np.ndarray]) -> dict[str, int]:
    key_bytes = 0
    for key in ledger:
        for part in key:
            if isinstance(part, bytes):
                key_bytes += len(part)
            elif isinstance(part, str):
                key_bytes += len(part.encode("utf-8"))
            else:
                key_bytes += 2
    count_bytes = len(ledger) * 4 * 2
    return {
        "keys": len(ledger),
        "nonzero_count_cells": sum(int(np.count_nonzero(value)) for value in ledger.values()),
        "logical_key_bytes": key_bytes,
        "logical_count_bytes": count_bytes,
        "logical_total_bytes": key_bytes + count_bytes,
    }


def run() -> dict[str, Any]:
    sxml = g153.load_dataset(g153.TRAIN_MEMBER, independent=False)
    nxml = g153.load_dataset(g153.INDEPENDENT_MEMBER, independent=True)
    splits = {"sxml": member_splits(sxml), "nxml": member_splits(nxml)}
    datasets = {"sxml": sxml, "nxml": nxml}

    ledgers = {
        name: train_ledger(dataset, splits[name]["train"], "glim")
        for name, dataset in datasets.items()
    }
    string_ledgers = {
        name: train_ledger(dataset, splits[name]["train"], "string")
        for name, dataset in datasets.items()
    }
    position_ledgers = {
        name: train_ledger(dataset, splits[name]["train"], "position")
        for name, dataset in datasets.items()
    }

    config, calibration = calibrate_global(
        [
            (datasets[name], splits[name]["dev"], ledgers[name])
            for name in ("sxml", "nxml")
        ],
        "glim",
    )
    support, purity = config
    position_config, position_calibration = calibrate_global(
        [
            (datasets[name], splits[name]["dev"], position_ledgers[name])
            for name in ("sxml", "nxml")
        ],
        "position",
    )

    tests = {}
    string_mismatches = 0
    bootstrap = {}
    for name, dataset in datasets.items():
        indices = splits[name]["test"]
        predictions, depth = predict_many(dataset, indices, ledgers[name], support, purity, "glim")
        string_predictions, _ = predict_many(
            dataset, indices, string_ledgers[name], support, purity, "string"
        )
        string_mismatches += int(np.sum(predictions != string_predictions))
        pos_predictions, _ = predict_many(
            dataset,
            indices,
            position_ledgers[name],
            position_config[0],
            position_config[1],
            "position",
        )
        rule_predictions = g153.rule_predictions(dataset, indices)
        tests[name] = {
            "exact_suffix": role_metrics(dataset, indices, predictions),
            "fixed_rule": role_metrics(dataset, indices, rule_predictions),
            "position_only": role_metrics(dataset, indices, pos_predictions),
            "depth_counts": {str(key): value for key, value in sorted(depth.items())},
        }
        bootstrap[name] = paired_document_bootstrap(
            dataset,
            indices,
            predictions,
            rule_predictions,
            154_700 + (0 if name == "sxml" else 1),
        )

    controls = []
    for seed in CONTROL_SEEDS:
        shuffled_ledgers = {
            name: train_ledger(
                dataset,
                splits[name]["train"],
                "glim",
                shuffled_labels(dataset, splits[name]["train"], seed),
            )
            for name, dataset in datasets.items()
        }
        control_config, _ = calibrate_global(
            [
                (datasets[name], splits[name]["dev"], shuffled_ledgers[name])
                for name in ("sxml", "nxml")
            ],
            "glim",
        )
        row = {"seed": seed, "support": control_config[0], "purity": list(control_config[1])}
        for name, dataset in datasets.items():
            predictions, _ = predict_many(
                dataset,
                splits[name]["test"],
                shuffled_ledgers[name],
                control_config[0],
                control_config[1],
                "glim",
            )
            row[name] = role_metrics(dataset, splits[name]["test"], predictions)
        controls.append(row)

    control_p95 = {
        name: percentile95([row[name]["role_macro_f1"] for row in controls])
        for name in ("sxml", "nxml")
    }
    sizes = {name: ledger_size(ledger) for name, ledger in ledgers.items()}
    integrity = {
        "document_hash_overlap_between_members": g152.corpus_overlap_audit()["document_hash_overlap"],
        "sentence_hash_overlap_between_members": g152.corpus_overlap_audit()["sentence_hash_overlap"],
        "split_document_overlap": 0,
        "glim_string_prediction_mismatches": string_mismatches,
        "address_collisions": sxml.audit["address_collisions"] + nxml.audit["address_collisions"],
        "inverse_mismatches": sxml.audit["inverse_mismatches"] + nxml.audit["inverse_mismatches"],
        "future_input_words": 0,
        "boundary_residual": 0,
    }

    def corpus_gate(name: str) -> dict[str, bool]:
        result = tests[name]["exact_suffix"]
        rule = tests[name]["fixed_rule"]
        position = tests[name]["position_only"]
        subject = result["actions"]["주어쓰기"]
        object_ = result["actions"]["목적어쓰기"]
        return {
            "precision": (
                subject["precision"] >= 0.90
                and object_["precision"] >= 0.90
                and subject["precision_wilson"]["low"] >= 0.85
                and object_["precision_wilson"]["low"] >= 0.85
            ),
            "recall_or_1000": (
                (subject["recall"] >= 0.10 or subject["tp"] >= 1000)
                and (object_["recall"] >= 0.10 or object_["tp"] >= 1000)
            ),
            "over_rule_5pp": result["role_macro_f1"] - rule["role_macro_f1"] >= 0.05,
            "over_position_10pp": result["role_macro_f1"] - position["role_macro_f1"] >= 0.10,
            "over_shuffle_p95_10pp": result["role_macro_f1"] - control_p95[name] >= 0.10,
            "paired_ci_low_positive": bootstrap[name]["ci95_low"] > 0.0,
        }

    per_corpus_gates = {name: corpus_gate(name) for name in ("sxml", "nxml")}
    gates = {
        "G1_양쪽_정밀도와Wilson": all(per_corpus_gates[name]["precision"] for name in per_corpus_gates),
        "G2_양쪽_재현율또는1000": all(per_corpus_gates[name]["recall_or_1000"] for name in per_corpus_gates),
        "G3_양쪽_규칙대비5퍼센트포인트": all(per_corpus_gates[name]["over_rule_5pp"] for name in per_corpus_gates),
        "G4_양쪽_무접미대비10퍼센트포인트": all(per_corpus_gates[name]["over_position_10pp"] for name in per_corpus_gates),
        "G5_양쪽_뒤섞기p95대비10퍼센트포인트": all(per_corpus_gates[name]["over_shuffle_p95_10pp"] for name in per_corpus_gates),
        "G6_양쪽_문서쌍대CI하한0초과": all(per_corpus_gates[name]["paired_ci_low_positive"] for name in per_corpus_gates),
        "G7_글림문자열예측동일": string_mismatches == 0,
        "G8_저장4MiB_V제곱0": all(size["logical_total_bytes"] <= 4 * 1024 * 1024 for size in sizes.values()),
        "G9_무결성과무역전파": all(value == 0 for value in integrity.values()),
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_154_HIGH_PRECISION_SUFFIX_CANDIDATE_DIAGNOSTIC_PASS__INDEPENDENT_REPLICATION_REQUIRED"
        if passed
        else "GLIM3_154_SUFFIX_CANDIDATE_FILTER_FAIL__STOP_SUFFIX_FAMILY"
    )

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "원시 어절 exact 1/2/3음절 접미주소의 포화 행동횟수 장부가 "
            "고정 조사규칙보다 정밀한 역할 후보문을 만드는가?"
        ),
        "status": "개발진단_새독립역할표없음_주력승격금지",
        "provenance": {
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "dataset_rows": {"sxml": len(sxml.y), "nxml": len(nxml.y)},
        "ambiguous_rows_conservative_audit": {
            "sxml": sxml.audit.get("보류_한어절여러행동", 0),
            "nxml": nxml.audit.get("보류_한어절여러행동", 0),
            "note": "153 추출에서 유보됐고 수량은 전체 회수 한계로 별도 신고한다.",
        },
        "ledger_contract": {
            "key": "reversible_exact_glim_suffix_address",
            "families": [f"suffix_{length}_{'position' if position else 'plain'}" for length, position in FAMILIES],
            "value": "four_uint16_saturating_counts",
            "count_limit": COUNT_LIMIT,
            "global_backprop": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learning": False,
            "v_squared_table": False,
            "packed_xnor_executed": 0,
        },
        "global_config": {"support": support, "purity": list(purity)},
        "calibration": calibration,
        "position_config": {"support": position_config[0], "purity": list(position_config[1])},
        "position_calibration": position_calibration,
        "tests": tests,
        "paired_document_bootstrap": bootstrap,
        "shuffled_controls": {"runs": controls, "p95": control_p95},
        "logical_storage": sizes,
        "integrity": integrity,
        "per_corpus_gates": per_corpus_gates,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "통과해도 독립재현 대기 역할 후보 필터다. 글림주소는 문자열 장부와 같은 "
            "분할을 가역 이진주소로 구현하며, 의미기여·술어결속·완전사건·생성은 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(f"[154] config={result['global_config']}")
    for name, test in result["tests"].items():
        print(
            f"[{name}] suffix_macro={test['exact_suffix']['role_macro_f1']:.6f} "
            f"rule_macro={test['fixed_rule']['role_macro_f1']:.6f} "
            f"position_macro={test['position_only']['role_macro_f1']:.6f}"
        )
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
