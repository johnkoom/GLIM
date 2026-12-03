#!/usr/bin/env python3
"""GLIM3 294P: AGT 역할연결 CCTC로 237A 구조동점만 결속한다."""

from __future__ import annotations

import collections
import functools
import json
from pathlib import Path
import random

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155
import GLIM3_237A_NXML_SUBJECT_TRACE_FIVEFOLD as g237
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_294p_role_cctc_subject_tie_binding_results.json")
CONTROL_SEEDS = (294_501, 294_502, 294_503)
SUPPORT = g237.MAIN_SUPPORT


def predicate_address(query):
    return g137.word_address(query.predicate)


def build_role_graph(queries):
    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = 0
    for query in queries:
        if query.target_index < 0:
            continue
        source = query.target_address
        target = predicate_address(query)
        counts[source][target] += 1
        row_sum[source] += 1
        incoming[target] += 1
        total += 1
    profiles = {}
    for source, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[source] = profile
    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    @functools.lru_cache(maxsize=None)
    def shared_dots(source):
        values = collections.Counter()
        for bridge, source_value in profiles.get(source, {}).items():
            column = inverse[bridge]
            if len(column) > 3_000:
                continue
            for donor in column:
                if donor != source:
                    values[donor] += source_value * profiles[donor][bridge]
        return values

    return {
        "profiles": profiles,
        "inverse": inverse,
        "shared_dots": shared_dots,
        "seen_pairs": {(s, t) for s, targets in counts.items() for t in targets},
        "row_sum": row_sum,
        "events": total,
    }


def role_scores(graph, query, candidate_indices, row_mapping=None):
    target = predicate_address(query)
    scores = []
    for index in candidate_indices:
        source = query.candidates[index].address
        donor_source = row_mapping.get(source, source) if row_mapping is not None else source
        dots = graph["shared_dots"](donor_source)
        value = 0
        for donor in graph["inverse"].get(target, ()):
            similarity = dots.get(donor, 0)
            if similarity > 0:
                value += similarity * graph["profiles"][donor][target]
        scores.append(value)
    return scores


def structural_top(query, ledger):
    values = [
        g155.candidate_score(query, candidate, ledger, SUPPORT, False)
        for candidate in query.candidates
    ]
    top = []
    best_num = best_den = None
    for index, (num, den) in enumerate(values):
        if best_num is None or num * best_den > best_num * den:
            best_num, best_den = num, den
            top = [index]
        elif num * best_den == best_num * den:
            top.append(index)
    return top


def unique_positive(scores, indices):
    maximum = max(scores)
    leaders = [position for position, value in enumerate(scores) if value == maximum]
    return indices[leaders[0]] if maximum > 0 and len(leaders) == 1 else -1


def predict(query, ledger, graph, row_mapping=None):
    baseline = g155.predict_query(query, ledger, SUPPORT, False)
    top = structural_top(query, ledger)
    target = predicate_address(query)
    all_unseen = all(
        (query.candidates[index].address, target) not in graph["seen_pairs"]
        for index in range(len(query.candidates))
    )
    if len(top) < 2 or not all_unseen:
        return baseline, False, all_unseen
    scores = role_scores(graph, query, top, row_mapping)
    chosen = unique_positive(scores, top)
    return (chosen if chosen >= 0 else baseline), chosen >= 0, all_unseen


def row_derangement(graph, seed):
    bins = collections.defaultdict(list)
    for source in graph["profiles"]:
        bins[graph["row_sum"][source].bit_length()].append(source)
    rng = random.Random(seed)
    mapping = {}
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) < 2:
            fixed += len(members)
            for source in members:
                mapping[source] = source
            continue
        for position, source in enumerate(members):
            mapping[source] = members[(position + 1) % len(members)]
    return mapping, fixed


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


def run():
    queries, audit = g155.build_queries(g155.MEMBERS["nxml"])
    queries = [query for query in queries if query.role == g155.ROLE_SUBJECT]
    fold_rows = []
    all_queries = []
    all_base = []
    all_main = []
    all_controls = {str(seed): [] for seed in CONTROL_SEEDS}
    storage_entries = []
    address_collisions = 0
    inverse_mismatches = 0

    for fold in range(5):
        train = [query for query in queries if g237.fold_for(query.document_id) != fold]
        test = [query for query in queries if g237.fold_for(query.document_id) == fold]
        ledger = g155.train_ledger(train, False)
        graph = build_role_graph(train)
        mappings = {}
        fixed = {}
        for seed in CONTROL_SEEDS:
            mappings[str(seed)], fixed[str(seed)] = row_derangement(graph, seed + fold * 100)

        baseline = []
        main = []
        controls = {seed: [] for seed in mappings}
        fires = 0
        unseen_queries = 0
        for query in test:
            base = g155.predict_query(query, ledger, SUPPORT, False)
            chosen, fire, unseen = predict(query, ledger, graph)
            baseline.append(base)
            main.append(chosen)
            fires += int(fire)
            unseen_queries += int(unseen)
            for seed, mapping in mappings.items():
                control, _fire, _unseen = predict(query, ledger, graph, mapping)
                controls[seed].append(control)

            pred_addr = predicate_address(query)
            inverse_mismatches += int(g137.restore_word(pred_addr) != query.predicate)

        base_score = g155.score(test, baseline)
        main_score = g155.score(test, main)
        control_scores = {seed: g155.score(test, values) for seed, values in controls.items()}
        fold_rows.append({
            "fold": fold,
            "train_queries": len(train),
            "test_queries": len(test),
            "role_events": graph["events"],
            "role_profiles": len(graph["profiles"]),
            "baseline": base_score,
            "main": main_score,
            "delta_conditional": main_score["conditional_accuracy"] - base_score["conditional_accuracy"],
            "fires": fires,
            "fire_rate": fires / len(test),
            "all_candidate_unseen_queries": unseen_queries,
            "controls": control_scores,
            "control_fixed": fixed,
        })
        storage_entries.append(sum(len(profile) for profile in graph["profiles"].values()))
        all_queries.extend(test)
        all_base.extend(baseline)
        all_main.extend(main)
        for seed in controls:
            all_controls[seed].extend(controls[seed])

    aggregate_base = weighted_score([row["baseline"] for row in fold_rows])
    aggregate_main = weighted_score([row["main"] for row in fold_rows])
    aggregate_controls = {
        seed: g155.score(all_queries, values) for seed, values in all_controls.items()
    }
    strongest = max(
        aggregate_controls,
        key=lambda seed: aggregate_controls[seed]["conditional_accuracy"],
    )
    main_gain = aggregate_main["conditional_accuracy"] - aggregate_base["conditional_accuracy"]
    control_gain = (
        aggregate_main["conditional_accuracy"]
        - aggregate_controls[strongest]["conditional_accuracy"]
    )
    boot_base = g155.paired_bootstrap(all_queries, all_main, all_base, 294_700, 5000)
    boot_control = g155.paired_bootstrap(
        all_queries, all_main, all_controls[strongest], 294_701, 5000
    )
    fires = sum(row["fires"] for row in fold_rows)
    fire_rate = fires / len(all_queries)
    baseline_reference = json.loads(g237.RESULTS.read_text(encoding="utf-8"))["aggregate"]["learned"]
    gates = {
        "G1_integrity": (
            audit["address_collisions"] == 0 and audit["inverse_mismatches"] == 0
            and audit["future_leaks"] == 0 and address_collisions == 0
            and inverse_mismatches == 0
        ),
        "G2_baseline_exact": (
            aggregate_base["queries"] == baseline_reference["queries"]
            and aggregate_base["candidate_present"] == baseline_reference["candidate_present"]
            and abs(aggregate_base["conditional_accuracy"] - baseline_reference["conditional_accuracy"]) < 1e-12
        ),
        "G3_fire_rate_ge_5pct": fire_rate >= 0.05,
        "G4_all_folds_nonnegative": all(row["delta_conditional"] >= 0 for row in fold_rows),
        "G5_gain_over_base": main_gain >= 0.01 and boot_base["ci95_low"] > 0,
        "G6_gain_over_control": control_gain >= 0.005 and boot_control["ci95_low"] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_294P_ROLE_CCTC_SUBJECT_TIE_BINDING_V1",
        "verdict": (
            "GLIM3_294P_ROLE_CCTC_SUBJECT_TIE_BINDING_PASS"
            if passed else "GLIM3_294P_ROLE_CCTC_SUBJECT_TIE_BINDING_FAIL"
        ),
        "dataset_audit": audit,
        "folds": fold_rows,
        "aggregate": {
            "baseline": aggregate_base,
            "main": aggregate_main,
            "controls": aggregate_controls,
            "strongest_control": strongest,
            "fires": fires,
            "fire_rate": fire_rate,
            "delta_conditional": main_gain,
            "delta_control": control_gain,
            "bootstrap_vs_base": boot_base,
            "bootstrap_vs_control": boot_control,
        },
        "role_connection_entries_by_fold": storage_entries,
        "gates": gates,
        "claim_boundary": [
            "NXML 금표준 술어도착 아래 명시주어 구조동점 결속",
            "다섯 문서겹 교차학습",
            "자연 술어탐지·생략주어·자유생성·101 환류 주장이 아님",
        ],
    }
    g155.atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "aggregate": result["aggregate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
