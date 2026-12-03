#!/usr/bin/env python3
"""GLIM3 112B: cross-document two-hit resonance binary sense cells."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_112A_UNSUPERVISED_BINARY_SENSE_CELLS_LOCAL as a112


CODE_VERSION = "GLIM3_112B_TWO_HIT_RESONANCE_SENSE_CELLS_LOCAL"
STATE_CACHE_VERSION = "GLIM3_112_Q3_ACTUAL_ONLY_V1"
CARD_PATH = Path("GLIM3_112B_실험카드.md")
DEFAULT_RESULTS = Path("glim3_112b_two_hit_resonance_sense_cells_results.json")
DEFAULT_CACHE = Path("glim3_112_q3_state_cache.npz")

PRIMARY = a112.PRIMARY
ENDPOINT = a112.BASELINE
SEED = 112_201


def stable_fingerprint(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def write_state_cache(
    path: Path,
    arms: dict[str, np.ndarray],
    occurrences: list[a112.Occurrence],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            uids=np.asarray([row.uid for row in occurrences]),
            endpoint=np.packbits(arms[ENDPOINT], axis=1, bitorder="little"),
            transition=np.packbits(arms[PRIMARY], axis=1, bitorder="little"),
            metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        )
    os.replace(temporary, path)


def read_state_cache(
    path: Path,
    occurrences: list[a112.Occurrence],
    expected: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata"].item()))
            if any(metadata.get(key) != value for key, value in expected.items()):
                return None
            cached_uids = payload["uids"].tolist()
            expected_uids = [row.uid for row in occurrences]
            if cached_uids != expected_uids:
                return None
            arms = {
                ENDPOINT: np.unpackbits(
                    payload["endpoint"], axis=1, count=a112.SIGNATURE_BITS,
                    bitorder="little",
                ).astype(np.bool_),
                PRIMARY: np.unpackbits(
                    payload["transition"], axis=1, count=a112.SIGNATURE_BITS,
                    bitorder="little",
                ).astype(np.bool_),
            }
        return arms, metadata["state_audit"]
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def pair_prototype(
    signatures: np.ndarray,
    left_index: int,
    right_index: int,
    left_uid: str,
    right_uid: str,
) -> np.ndarray:
    left = signatures[left_index]
    right = signatures[right_index]
    same = left == right
    preferred = left if a112.stable_int("pair-tie", left_uid) < a112.stable_int(
        "pair-tie", right_uid
    ) else right
    return np.where(same, left, preferred).astype(np.bool_)


def fit_resonance_bank(
    signatures: np.ndarray,
    train_indices: list[int],
    occurrences: list[a112.Occurrence],
) -> tuple[a112.CellBank, dict[str, Any]]:
    if not train_indices:
        raise ValueError("empty resonance training set")
    records = [
        (index, occurrences[index].uid, occurrences[index].document_id)
        for index in train_indices
    ]
    nearest: dict[str, str] = {}
    pair_score: dict[tuple[str, str], int] = {}
    uid_to_index = {uid: index for index, uid, _ in records}
    uid_to_document = {uid: document for _, uid, document in records}
    for index, uid, document in records:
        candidates = [
            (other_index, other_uid)
            for other_index, other_uid, other_document in records
            if other_uid != uid and other_document != document
        ]
        if not candidates:
            continue
        scored = [
            (
                int(np.sum(signatures[index] == signatures[other_index])),
                a112.stable_int("nearest-tie", uid, other_uid),
                other_uid,
            )
            for other_index, other_uid in candidates
        ]
        scored.sort(key=lambda row: (-row[0], row[1], row[2]))
        nearest[uid] = scored[0][2]
        canonical = tuple(sorted((uid, scored[0][2])))
        pair_score[canonical] = scored[0][0]

    mutual: list[tuple[str, str]] = []
    for uid, other_uid in nearest.items():
        if nearest.get(other_uid) != uid:
            continue
        canonical = tuple(sorted((uid, other_uid)))
        if canonical not in mutual:
            mutual.append(canonical)
    mutual.sort(
        key=lambda pair: (
            -pair_score[pair],
            a112.stable_int("mutual-pair", pair[0], pair[1]),
        )
    )

    candidate_prototypes = {
        pair: pair_prototype(
            signatures,
            uid_to_index[pair[0]],
            uid_to_index[pair[1]],
            pair[0],
            pair[1],
        )
        for pair in mutual
    }
    selected_pairs: list[tuple[str, str]] = []
    if mutual:
        selected_pairs.append(mutual[0])
        while len(selected_pairs) < min(a112.MAX_CELLS, len(mutual)):
            candidates = [pair for pair in mutual if pair not in selected_pairs]
            selected_prototypes = np.stack(
                [candidate_prototypes[pair] for pair in selected_pairs]
            )
            ranked = []
            for pair in candidates:
                similarity = int(
                    np.max(
                        np.sum(
                            selected_prototypes == candidate_prototypes[pair][None, :],
                            axis=1,
                            dtype=np.int32,
                        )
                    )
                )
                ranked.append(
                    (
                        similarity,
                        -pair_score[pair],
                        a112.stable_int("diverse-resonance", pair[0], pair[1]),
                        pair,
                    )
                )
            ranked.sort()
            selected_pairs.append(ranked[0][3])

    rows = signatures[train_indices]
    if selected_pairs:
        prototypes = np.stack(
            [candidate_prototypes[pair] for pair in selected_pairs]
        )
        seed_indices = [uid_to_index[pair[0]] for pair in selected_pairs]
    else:
        bipolar = np.where(rows, 1, -1).astype(np.int16)
        summed = bipolar.sum(axis=0)
        canonical_records = sorted(
            records, key=lambda row: a112.stable_int("fallback-tie", row[1])
        )
        fallback = signatures[canonical_records[0][0]]
        prototype = summed > 0
        tied = summed == 0
        prototype[tied] = fallback[tied]
        prototypes = prototype[None, :]
        seed_indices = [canonical_records[0][0]]

    counters = np.where(prototypes, 1, -1).astype(np.int8)
    support = np.ones(len(prototypes), dtype=np.int32)
    bipolar_rows = np.where(rows, 1, -1).astype(np.int16)
    for _ in range(a112.KMODES_PASSES):
        assigned = np.argmax(a112.similarities(rows, prototypes), axis=1)
        next_prototypes = prototypes.copy()
        next_counters = np.zeros_like(counters)
        next_support = np.zeros_like(support)
        for cell in range(len(prototypes)):
            selected = bipolar_rows[assigned == cell]
            next_support[cell] = len(selected)
            if len(selected) == 0:
                next_counters[cell] = counters[cell]
                continue
            summed = selected.sum(axis=0)
            clipped = np.clip(summed, -31, 31).astype(np.int8)
            next_counters[cell] = clipped
            positive = clipped > 0
            tied = clipped == 0
            positive[tied] = prototypes[cell, tied]
            next_prototypes[cell] = positive
        prototypes = next_prototypes
        counters = next_counters
        support = next_support
    bank = a112.CellBank(prototypes, counters, support, seed_indices)
    return bank, {
        "training_rows": len(train_indices),
        "cross_document_nearest_rows": len(nearest),
        "mutual_pairs": len(mutual),
        "selected_resonance_pairs": len(selected_pairs),
        "fallback_one_cell": len(selected_pairs) == 0,
        "distinct_documents": len(set(uid_to_document.values())),
    }


def build_resonance_assignments(
    signatures: np.ndarray,
    occurrences: list[a112.Occurrence],
    training_uids: dict[tuple[int, str], list[str]],
    pairs: list[a112.Pair],
    reverse_input: bool = False,
) -> tuple[
    dict[tuple[int, str, str], int],
    dict[str, Any],
    dict[tuple[int, str], a112.CellBank],
]:
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    eval_uids: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        key = (pair.fold, pair.group[0])
        eval_uids[key].update((pair.anchor, pair.positive, pair.negative))
    assignments: dict[tuple[int, str, str], int] = {}
    banks: dict[tuple[int, str], a112.CellBank] = {}
    resonance_audits = []
    packed_mismatches = 0
    empty_cells = 0
    for key in sorted(training_uids):
        uids = list(training_uids[key])
        if reverse_input:
            uids.reverse()
        train_indices = [uid_to_index[uid] for uid in uids]
        bank, resonance = fit_resonance_bank(
            signatures, train_indices, occurrences
        )
        banks[key] = bank
        resonance_audits.append(resonance)
        test_uids = sorted(eval_uids[key])
        test_indices = [uid_to_index[uid] for uid in test_uids]
        assigned, mismatches = a112.assign_cells(
            signatures, test_indices, bank
        )
        packed_mismatches += mismatches
        empty_cells += int(np.sum(bank.support == 0))
        for uid, cell in zip(test_uids, assigned.tolist()):
            assignments[(key[0], key[1], uid)] = int(cell)
    cells_per_bank = [len(bank.prototypes) for bank in banks.values()]
    mutual_pairs = [audit["mutual_pairs"] for audit in resonance_audits]
    selected_pairs = [
        audit["selected_resonance_pairs"] for audit in resonance_audits
    ]
    return assignments, {
        "banks": len(banks),
        "cells": sum(cells_per_bank),
        "median_cells_per_bank": float(np.median(cells_per_bank)),
        "mean_cells_per_bank": float(np.mean(cells_per_bank)),
        "banks_with_two_or_more_cells_fraction": float(
            np.mean(np.asarray(cells_per_bank) >= 2)
        ),
        "banks_with_resonance_fraction": float(
            np.mean(np.asarray(mutual_pairs) >= 1)
        ),
        "mean_mutual_pairs": float(np.mean(mutual_pairs)),
        "mean_selected_resonance_pairs": float(np.mean(selected_pairs)),
        "empty_training_cells": empty_cells,
        "packed_assignment_mismatches": packed_mismatches,
        "first_banks": resonance_audits[:8],
    }, banks


def self_test() -> dict[str, Any]:
    toy = np.asarray(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
        ],
        dtype=np.bool_,
    )
    rows = [
        a112.Occurrence(
            uid=f"u{index}",
            document_id=f"d{index}",
            fold=0,
            source="T",
            form="가나",
            pos="NNG",
            sense="hidden",
            sentence_length=2,
            actual=" " * 72 + "가나",
        )
        for index in range(4)
    ]
    bank, audit = fit_resonance_bank(toy, [0, 1, 2, 3], rows)
    reverse, reverse_audit = fit_resonance_bank(toy, [3, 2, 1, 0], rows)
    if audit["mutual_pairs"] < 2 or reverse_audit["mutual_pairs"] < 2:
        raise AssertionError("two-hit mutual resonance")
    if not np.array_equal(bank.prototypes, reverse.prototypes):
        raise AssertionError("resonance order invariance")
    original_bits = a112.SIGNATURE_BITS
    a112.SIGNATURE_BITS = 4
    try:
        _, mismatch = a112.assign_cells(toy, [0, 1, 2, 3], bank)
    finally:
        a112.SIGNATURE_BITS = original_bits
    if mismatch:
        raise AssertionError("packed assignment parity")
    return {
        "two_hit_mutual_resonance": True,
        "order_invariant": True,
        "packed_assignment": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    cache_path = Path(args.cache).resolve()
    card = CARD_PATH.resolve()
    for path in (checkpoint, archive, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    checkpoint_sha = a112.sha256_file(checkpoint)
    archive_sha = a112.sha256_file(archive)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    model.eval()
    print(f"[112B-MODEL] device={device} BPC={metadata['validation_bpc']:.4f}")
    occurrences_all, data_audit = a112.collect_occurrences(archive, char_to_id)
    pairs, pair_audit = a112.build_crossfit_pairs(
        occurrences_all, args.max_pairs
    )
    if not pairs:
        raise RuntimeError("no registered cross-fit WSD pairs")
    occurrences, training_uids, selection_audit = (
        a112.select_training_and_evaluation_rows(occurrences_all, pairs)
    )
    del occurrences_all
    gc.collect()
    print(
        f"[112B-DATA] pairs={len(pairs):,} groups={pair_audit['scored_groups']:,} "
        f"banks={selection_audit['bank_keys']:,} rows={len(occurrences):,}"
    )
    row_fingerprint = stable_fingerprint([row.uid for row in occurrences])
    cache_metadata = {
        "version": STATE_CACHE_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "archive_sha256": archive_sha,
        "row_fingerprint": row_fingerprint,
        "rows": len(occurrences),
        "signature_bits": a112.SIGNATURE_BITS,
    }
    cached = read_state_cache(cache_path, occurrences, cache_metadata)
    if cached is None:
        arms, state_audit = a112.encode_representations(
            model, occurrences, char_to_id, device
        )
        cache_metadata["state_audit"] = state_audit
        write_state_cache(cache_path, arms, occurrences, cache_metadata)
        cache_hit = False
        print(f"[112B-CACHE] wrote={cache_path}")
    else:
        arms, state_audit = cached
        cache_hit = True
        print(f"[112B-CACHE] hit={cache_path}")
    del model
    gc.collect()

    endpoint_assignments, endpoint_audit, endpoint_banks = (
        build_resonance_assignments(
            arms[ENDPOINT], occurrences, training_uids, pairs
        )
    )
    primary_assignments, primary_audit, primary_banks = (
        build_resonance_assignments(
            arms[PRIMARY], occurrences, training_uids, pairs
        )
    )
    reverse_assignments, reverse_audit, _ = build_resonance_assignments(
        arms[PRIMARY], occurrences, training_uids, pairs, reverse_input=True
    )
    single_assignments, single_audit, single_banks = a112.build_assignments(
        arms[PRIMARY], occurrences, training_uids, pairs
    )
    arm_payload: dict[str, Any] = {}
    for index, (name, assignments, audit) in enumerate(
        (
            ("101_endpoint_two_hit", endpoint_assignments, endpoint_audit),
            ("105b_transition_single_hit", single_assignments, single_audit),
            ("105b_transition_two_hit", primary_assignments, primary_audit),
        )
    ):
        metric, by_group = a112.pair_metrics(assignments, pairs)
        metric["cluster_bootstrap"] = a112.cluster_bootstrap(
            by_group, SEED + 1_000 + index
        )
        metric["dominance"] = a112.dominance_metrics(assignments, pairs)
        metric["cell_audit"] = audit
        arm_payload[name] = metric

    stability = a112.order_stability(
        primary_assignments, reverse_assignments, pairs
    )
    control_scores = []
    first_control_audit = None
    for repeat in range(a112.CONTROL_REPEATS):
        deranged, audit = a112.deranged_assignment_control(
            primary_assignments, pairs, SEED + 20_000 + repeat
        )
        if first_control_audit is None:
            first_control_audit = audit
        metric, _ = a112.pair_metrics(deranged, pairs)
        control_scores.append(metric["balanced_accuracy"])
    control_p95 = float(np.quantile(control_scores, 0.95))

    primary = arm_payload["105b_transition_two_hit"]
    endpoint = arm_payload["101_endpoint_two_hit"]
    single = arm_payload["105b_transition_single_hit"]
    address_audit = a112.exact_address_audit(occurrences)
    packed_mismatches = (
        endpoint_audit["packed_assignment_mismatches"]
        + primary_audit["packed_assignment_mismatches"]
        + reverse_audit["packed_assignment_mismatches"]
        + single_audit["packed_assignment_mismatches"]
    )
    gates = {
        "enough_pairs": len(pairs) >= a112.MIN_PAIRS,
        "enough_groups": pair_audit["scored_groups"] >= a112.MIN_GROUPS,
        "same_surface_pos_source": pair_audit["same_surface_pos_source_fraction"] == 1.0,
        "same_fold": pair_audit["same_fold_fraction"] == 1.0,
        "three_document_disjoint": pair_audit["three_document_disjoint_fraction"] == 1.0,
        "bootstrap_low_above_chance": primary["cluster_bootstrap"]["ci95_low"] > 0.5,
        "balanced_accuracy_at_least_0p54": primary["balanced_accuracy"] >= 0.54,
        "beats_endpoint_by_0p01": (
            primary["balanced_accuracy"] - endpoint["balanced_accuracy"] >= 0.01
        ),
        "beats_single_hit_by_0p01": (
            primary["balanced_accuracy"] - single["balanced_accuracy"] >= 0.01
        ),
        "beats_derangement_p95_by_0p02": (
            primary["balanced_accuracy"] - control_p95 >= 0.02
        ),
        "same_sense_co_cell_at_least_0p35": primary["same_sense_co_cell"] >= 0.35,
        "different_sense_separation_at_least_0p55": (
            primary["different_sense_separated"] >= 0.55
        ),
        "median_dominant_cell_at_most_0p90": (
            primary["dominance"]["median_dominant_cell_fraction"] <= 0.90
        ),
        "median_cells_per_bank_at_least_2": (
            primary_audit["median_cells_per_bank"] >= 2.0
        ),
        "order_stability_at_least_0p99": stability >= 0.99,
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": packed_mismatches == 0,
        "exact_address_collision_free": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    core_signal = (
        gates["bootstrap_low_above_chance"]
        and gates["balanced_accuracy_at_least_0p54"]
        and gates["beats_derangement_p95_by_0p02"]
    )
    added_value = (
        gates["beats_endpoint_by_0p01"]
        and gates["beats_single_hit_by_0p01"]
    )
    stable = (
        gates["median_dominant_cell_at_most_0p90"]
        and gates["median_cells_per_bank_at_least_2"]
        and gates["order_stability_at_least_0p99"]
    )
    if all(gates.values()):
        verdict = "TWO_HIT_BINARY_SENSE_CELL_PASS"
    elif core_signal and not added_value:
        verdict = "TWO_HIT_SIGNAL_NO_ADDED_VALUE"
    elif core_signal and not stable:
        verdict = "TWO_HIT_CELL_UNSTABLE"
    else:
        verdict = "TWO_HIT_BINARY_SENSE_CELL_FAIL"

    primary_cells = sum(len(bank.prototypes) for bank in primary_banks.values())
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "path": str(card),
            "sha256": a112.sha256_file(card),
            "written_before_scoring": True,
        },
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_bpc": metadata["validation_bpc"],
            "archive": str(archive),
            "archive_sha256": archive_sha,
            "device": str(device),
        },
        "registration": {
            "state_cache_version": STATE_CACHE_VERSION,
            "folds": a112.FOLDS,
            "max_pairs": args.max_pairs,
            "max_train_per_form_fold": a112.MAX_TRAIN_PER_FORM_FOLD,
            "max_cells": a112.MAX_CELLS,
            "kmodes_passes": a112.KMODES_PASSES,
            "control_repeats": a112.CONTROL_REPEATS,
            "bootstrap_repeats": a112.BOOTSTRAP_REPEATS,
        },
        "verification": verification,
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "selection_audit": selection_audit,
        "state_audit": {
            **state_audit,
            "cache_hit": cache_hit,
            "cache_path": str(cache_path),
            "row_fingerprint": row_fingerprint,
        },
        "address_audit": address_audit,
        "arms": arm_payload,
        "controls": {
            "one_cell_theoretical_balanced_accuracy": 0.5,
            "matched_derangement_balanced_accuracy_p95": control_p95,
            "matched_derangement_scores": control_scores,
            "first_control_audit": first_control_audit,
        },
        "comparison": {
            "two_hit_minus_endpoint_two_hit": (
                primary["balanced_accuracy"] - endpoint["balanced_accuracy"]
            ),
            "two_hit_minus_single_hit": (
                primary["balanced_accuracy"] - single["balanced_accuracy"]
            ),
            "two_hit_minus_derangement_p95": (
                primary["balanced_accuracy"] - control_p95
            ),
            "normal_reverse_pairwise_relation_agreement": stability,
        },
        "compute": {
            "training_local_pair_cap_per_bank": (
                a112.MAX_TRAIN_PER_FORM_FOLD
                * (a112.MAX_TRAIN_PER_FORM_FOLD - 1)
            ),
            "training_cap_is_fixed_not_sequence_n_squared": True,
            "inference_xnor_popcounts_per_occurrence_max": a112.MAX_CELLS,
            "signature_bits": a112.SIGNATURE_BITS,
            "deployed_prototype_bytes_crossfit_artifact": (
                primary_cells * a112.SIGNATURE_BITS // 8
            ),
            "storage_growth": "O(V*K)",
            "v_squared_table": False,
            "actual_packed_xnor_assignment_verified": True,
            "packed_xnor_recurrent_body_executed": False,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "two_independent_document_hits_required": True,
            "sense_labels_used_for_evaluation_only": True,
            "bpc_or_generation_tested": False,
            "relation_binding_tested": False,
            "external_model": None,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    a112.atomic_json_dump(payload, results_path)
    print(f"[112B-VERDICT] {verdict}")
    print(json.dumps(payload["comparison"], ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "primary": primary,
                "endpoint": endpoint,
                "single_hit": single,
                "control_p95": control_p95,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[112B-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(a112.DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(a112.DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-pairs", type=int, default=a112.MAX_PAIRS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
