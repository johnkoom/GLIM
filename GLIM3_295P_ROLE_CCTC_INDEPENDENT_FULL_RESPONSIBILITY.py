#!/usr/bin/env python3
"""GLIM3 295P: 직접 역할간선을 지운 CCTC가 독립 SXML 주어선택을 맡는다."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155
import GLIM3_237A_NXML_SUBJECT_TRACE_FIVEFOLD as g237
import GLIM3_294P_ROLE_CCTC_SUBJECT_TIE_BINDING as g294


RESULTS = Path("glim3_295p_role_cctc_independent_full_responsibility_results.json")
CONTROL_SEEDS = (295_501, 295_502, 295_503)


def fold_for(document_id: str) -> int:
    raw = ("295P\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def masked_role_scores(graph, query, row_mapping=None):
    """후보의 시험술어 직접간선을 지운 exact 역할 CCTC."""
    target = g294.predicate_address(query)
    output = []
    for candidate in query.candidates:
        original = candidate.address
        source = row_mapping.get(original, original) if row_mapping is not None else original
        donor_similarity = collections.Counter()
        for bridge, source_value in graph["profiles"].get(source, {}).items():
            if bridge == target:  # 직접 역할간선은 읽지 않는다.
                continue
            column = graph["inverse"].get(bridge, ())
            if len(column) > 3_000:
                continue
            for donor in column:
                if donor != source:
                    donor_similarity[donor] += source_value * graph["profiles"][donor][bridge]
        value = 0
        for donor in graph["inverse"].get(target, ()):
            similarity = donor_similarity.get(donor, 0)
            if similarity > 0:
                value += similarity * graph["profiles"][donor][target]
        output.append(value)
    return output


def predict(query, ledger, graph, row_mapping=None):
    baseline = g155.predict_query(query, ledger, g237.MAIN_SUPPORT, False)
    if not query.candidates:
        return baseline, False
    scores = masked_role_scores(graph, query, row_mapping)
    chosen = g294.unique_positive(scores, list(range(len(scores))))
    return (chosen if chosen >= 0 else baseline), chosen >= 0


def weighted_score(parts):
    total = sum(row["queries"] for row in parts)
    present = sum(row["candidate_present"] for row in parts)
    correct = sum(row["correct"] for row in parts)
    return {
        "queries": total,
        "candidate_present": present,
        "candidate_coverage": present / total if total else 0.0,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "conditional_accuracy": correct / present if present else 0.0,
    }


def subset_score(queries, predictions, direct_seen):
    selected_queries = []
    selected_predictions = []
    for query, prediction, seen in zip(queries, predictions, direct_seen):
        if not seen:
            selected_queries.append(query)
            selected_predictions.append(prediction)
    return g155.score(selected_queries, selected_predictions)


def run():
    queries, audit = g155.build_queries(g155.MEMBERS["sxml"])
    queries = [query for query in queries if query.role == g155.ROLE_SUBJECT]
    folds = []
    all_queries = []
    all_base = []
    all_main = []
    all_controls = {str(seed): [] for seed in CONTROL_SEEDS}
    all_direct_seen = []
    inverse_mismatches = 0

    for fold in range(5):
        train = [query for query in queries if fold_for(query.document_id) != fold]
        test = [query for query in queries if fold_for(query.document_id) == fold]
        ledger = g155.train_ledger(train, False)
        graph = g294.build_role_graph(train)
        mappings = {
            str(seed): g294.row_derangement(graph, seed + fold * 100)[0]
            for seed in CONTROL_SEEDS
        }
        base_predictions = []
        main_predictions = []
        control_predictions = {seed: [] for seed in mappings}
        direct_seen = []
        fires = 0
        for query in test:
            baseline = g155.predict_query(query, ledger, g237.MAIN_SUPPORT, False)
            main, fire = predict(query, ledger, graph)
            base_predictions.append(baseline)
            main_predictions.append(main)
            fires += int(fire)
            target = g294.predicate_address(query)
            direct_seen.append(any((candidate.address, target) in graph["seen_pairs"] for candidate in query.candidates))
            inverse_mismatches += int(g294.g137.restore_word(target) != query.predicate)
            for seed, mapping in mappings.items():
                control, _ = predict(query, ledger, graph, mapping)
                control_predictions[seed].append(control)

        base_score = g155.score(test, base_predictions)
        main_score = g155.score(test, main_predictions)
        control_scores = {seed: g155.score(test, values) for seed, values in control_predictions.items()}
        folds.append({
            "fold": fold,
            "train_queries": len(train),
            "test_queries": len(test),
            "baseline": base_score,
            "main": main_score,
            "delta_conditional": main_score["conditional_accuracy"] - base_score["conditional_accuracy"],
            "fires": fires,
            "fire_rate": fires / len(test) if test else 0.0,
            "controls": control_scores,
            "strict_direct_unseen_base": subset_score(test, base_predictions, direct_seen),
            "strict_direct_unseen_main": subset_score(test, main_predictions, direct_seen),
        })
        all_queries.extend(test)
        all_base.extend(base_predictions)
        all_main.extend(main_predictions)
        all_direct_seen.extend(direct_seen)
        for seed, values in control_predictions.items():
            all_controls[seed].extend(values)

    aggregate_base = weighted_score([row["baseline"] for row in folds])
    aggregate_main = weighted_score([row["main"] for row in folds])
    aggregate_controls = {seed: g155.score(all_queries, values) for seed, values in all_controls.items()}
    strongest = max(aggregate_controls, key=lambda seed: aggregate_controls[seed]["conditional_accuracy"])
    gain = aggregate_main["conditional_accuracy"] - aggregate_base["conditional_accuracy"]
    control_gain = aggregate_main["conditional_accuracy"] - aggregate_controls[strongest]["conditional_accuracy"]
    boot_base = g155.paired_bootstrap(all_queries, all_main, all_base, 295_700, 5_000)
    boot_control = g155.paired_bootstrap(all_queries, all_main, all_controls[strongest], 295_701, 5_000)
    fires = sum(row["fires"] for row in folds)
    fire_rate = fires / len(all_queries)
    strict_base = subset_score(all_queries, all_base, all_direct_seen)
    strict_main = subset_score(all_queries, all_main, all_direct_seen)
    gates = {
        "G1_integrity": (
            audit["address_collisions"] == 0 and audit["inverse_mismatches"] == 0
            and audit["future_leaks"] == 0 and inverse_mismatches == 0
        ),
        "G2_fire_rate_ge_10pct": fire_rate >= 0.10,
        "G3_all_folds_nonnegative": all(row["delta_conditional"] >= 0 for row in folds),
        "G4_gain_over_base_ge_2pp": gain >= 0.02 and boot_base["ci95_low"] > 0,
        "G5_gain_over_control_ge_1pp": control_gain >= 0.01 and boot_control["ci95_low"] > 0,
        "G6_strict_unseen_nonnegative": strict_main["conditional_accuracy"] >= strict_base["conditional_accuracy"],
    }
    result = {
        "code_version": "GLIM3_295P_ROLE_CCTC_INDEPENDENT_FULL_RESPONSIBILITY_V1",
        "member": "SXML2502512312.json",
        "direct_edge_masked": True,
        "folds": folds,
        "aggregate": {
            "baseline": aggregate_base,
            "main": aggregate_main,
            "controls": aggregate_controls,
            "strongest_control": strongest,
            "fires": fires,
            "fire_rate": fire_rate,
            "gain_over_base": gain,
            "gain_over_control": control_gain,
            "bootstrap_vs_base": boot_base,
            "bootstrap_vs_control": boot_control,
            "strict_direct_unseen_base": strict_base,
            "strict_direct_unseen_main": strict_main,
        },
        "integrity": {"dataset": audit, "predicate_inverse_mismatches": inverse_mismatches},
        "gates": gates,
        "verdict": "GLIM3_295P_ROLE_CCTC_INDEPENDENT_FULL_RESPONSIBILITY_PASS" if all(gates.values()) else "GLIM3_295P_ROLE_CCTC_INDEPENDENT_FULL_RESPONSIBILITY_FAIL",
        "claim_boundary": "SXML 자연문, 금표준 술어도착 아래 명시주어 결속만 판정",
    }
    g155.atomic_json(result, RESULTS)
    return result


if __name__ == "__main__":
    value = run()
    print(json.dumps({"verdict": value["verdict"], "aggregate": value["aggregate"], "gates": value["gates"]}, ensure_ascii=False))
