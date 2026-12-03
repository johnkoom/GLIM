#!/usr/bin/env python3
"""GLIM3 348P: 주어분포로 술어를 잇고 목적어 역할로 전이하는 A^T A B 직접판."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Iterable

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


CODE_VERSION = "GLIM3_348P_CROSS_ROLE_PREDICATE_PREFERENCE_DIRECT_V1"
LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
CARD = Path("GLIM3_348P_교차역할_술어선호학습_직접판카드.md")
SMOKE_RESULTS = Path("_glim3_348p_local/glim3_348p_cross_role_smoke.json")
RESULTS = Path("_glim3_348p_local/glim3_348p_cross_role_results.json")
CONTROL_SEEDS = (348_201, 348_202, 348_203)
BOOTSTRAP_SEED = 348_701
BOOTSTRAPS = 5_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def split_bucket(sentence_sha256: str) -> int:
    digest = hashlib.sha256(sentence_sha256.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") % 100


def load_events(path: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rows: list[dict[str, str]] = []
    address_to_word: dict[str, str] = {}
    collisions = 0
    inverse_mismatches = 0
    source_mismatches = 0
    seen_sentences: set[str] = set()
    duplicate_sentences = 0

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            source = json.loads(line)
            sentence_sha = source["sentence_sha256"]
            if sentence_sha in seen_sentences:
                duplicate_sentences += 1
                continue
            seen_sentences.add(sentence_sha)
            row: dict[str, str] = {"sentence_sha256": sentence_sha}
            for role in ("subject", "predicate", "object"):
                word = source[role]
                address = a104.exact_word_address(word).hex()
                if role in ("subject", "object"):
                    source_mismatches += int(
                        address != source.get(f"{role}_address_hex", address)
                    )
                prior = address_to_word.setdefault(address, word)
                collisions += int(prior != word)
                inverse_mismatches += int(
                    d114.decode_exact_word_address(bytes.fromhex(address)) != word
                )
                row[role] = address
            rows.append(row)

    return rows, {
        "rows": len(rows),
        "unique_sentences": len(seen_sentences),
        "duplicate_sentences": duplicate_sentences,
        "unique_addresses": len(address_to_word),
        "address_collisions": collisions,
        "inverse_mismatches": inverse_mismatches,
        "source_address_mismatches": source_mismatches,
        "address_to_word": address_to_word,
    }


def partition(events: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    parts = {"A_train": [], "B_development": [], "C_independent": []}
    for event in events:
        bucket = split_bucket(event["sentence_sha256"])
        key = "A_train" if bucket < 70 else "B_development" if bucket < 85 else "C_independent"
        parts[key].append(event)
    return parts


def build_positive_ppmi(
    events: Iterable[dict[str, str]], left: str, right: str
) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    row_sum: Counter[str] = Counter()
    col_sum: Counter[str] = Counter()
    total = 0
    for event in events:
        source = event[left]
        target = event[right]
        counts[source][target] += 1
        row_sum[source] += 1
        col_sum[target] += 1
        total += 1

    rows: dict[str, dict[str, int]] = {}
    inverse: dict[str, dict[str, int]] = defaultdict(dict)
    for source, targets in counts.items():
        profile: dict[str, int] = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * col_sum[target]
            value = q8_log2_ratio(numerator, denominator)
            if value > 0:
                profile[target] = value
                inverse[target][source] = value
        if profile:
            rows[source] = profile
    return {
        "rows": rows,
        "inverse": dict(inverse),
        "raw_counts": dict(counts),
        "row_sum": row_sum,
        "col_sum": col_sum,
        "total": total,
        "positive_edges": sum(len(row) for row in rows.values()),
    }


def cross_role_similarity(a_graph: dict[str, Any], predicate: str) -> Counter[str]:
    similarities: Counter[str] = Counter()
    for subject, query_value in a_graph["inverse"].get(predicate, {}).items():
        for donor, donor_value in a_graph["rows"].get(subject, {}).items():
            if donor != predicate:
                similarities[donor] += query_value * donor_value
    return similarities


def same_role_similarity(b_graph: dict[str, Any], predicate: str) -> Counter[str]:
    similarities: Counter[str] = Counter()
    for object_, query_value in b_graph["rows"].get(predicate, {}).items():
        for donor, donor_value in b_graph["inverse"].get(object_, {}).items():
            if donor != predicate:
                similarities[donor] += query_value * donor_value
    return similarities


def spread_to_objects(
    similarities: Counter[str],
    b_graph: dict[str, Any],
    row_mapping: dict[str, str] | None = None,
) -> Counter[str]:
    scores: Counter[str] = Counter()
    for donor, similarity in similarities.items():
        mapped = donor if row_mapping is None else row_mapping.get(donor, donor)
        for object_, value in b_graph["rows"].get(mapped, {}).items():
            scores[object_] += similarity * value
    return scores


def fast_main(
    a_graph: dict[str, Any],
    b_graph: dict[str, Any],
    predicate: str,
    row_mapping: dict[str, str] | None = None,
) -> tuple[Counter[str], Counter[str]]:
    similarities = cross_role_similarity(a_graph, predicate)
    return spread_to_objects(similarities, b_graph, row_mapping), similarities


def fast_baseline(b_graph: dict[str, Any], predicate: str) -> Counter[str]:
    return spread_to_objects(same_role_similarity(b_graph, predicate), b_graph)


def slow_main(
    a_graph: dict[str, Any],
    b_graph: dict[str, Any],
    predicate: str,
    row_mapping: dict[str, str] | None = None,
) -> Counter[str]:
    scores: Counter[str] = Counter()
    for subject, row in a_graph["rows"].items():
        query_value = row.get(predicate, 0)
        if query_value <= 0:
            continue
        for donor, donor_value in row.items():
            if donor == predicate:
                continue
            mapped = donor if row_mapping is None else row_mapping.get(donor, donor)
            for object_, value in b_graph["rows"].get(mapped, {}).items():
                scores[object_] += query_value * donor_value * value
    return scores


def slow_baseline(b_graph: dict[str, Any], predicate: str) -> Counter[str]:
    scores: Counter[str] = Counter()
    query_row = b_graph["rows"].get(predicate, {})
    for shared_object, query_value in query_row.items():
        for donor, donor_row in b_graph["rows"].items():
            if donor == predicate:
                continue
            donor_value = donor_row.get(shared_object, 0)
            if donor_value <= 0:
                continue
            for object_, value in donor_row.items():
                scores[object_] += query_value * donor_value * value
    return scores


def log2_two_bit_bin(value: int) -> int:
    return ((value + 1).bit_length() - 1) // 2


def sattolo(values: list[str], seed: int) -> list[str]:
    if len(values) < 2:
        return list(values)
    out = list(values)
    rng = random.Random(seed)
    for index in range(len(out) - 1, 0, -1):
        other = rng.randrange(index)
        out[index], out[other] = out[other], out[index]
    if any(a == b for a, b in zip(values, out)):
        raise AssertionError("Sattolo mapping has a fixed point")
    return out


def make_row_mapping(
    a_graph: dict[str, Any], b_graph: dict[str, Any], seed: int
) -> tuple[dict[str, str], dict[str, Any]]:
    bins: dict[tuple[int, int], list[str]] = defaultdict(list)
    for predicate, row in b_graph["rows"].items():
        key = (
            log2_two_bit_bin(len(a_graph["inverse"].get(predicate, {}))),
            log2_two_bit_bin(len(row)),
        )
        bins[key].append(predicate)
    mapping: dict[str, str] = {}
    singleton = 0
    for bin_index, (key, members) in enumerate(sorted(bins.items())):
        ordered = sorted(members)
        shuffled = sattolo(ordered, seed + bin_index * 1_000_003)
        mapping.update(zip(ordered, shuffled))
        singleton += int(len(ordered) == 1)
    fixed = sum(source == target for source, target in mapping.items())
    return mapping, {
        "bins": len(bins),
        "rows": len(mapping),
        "singleton_bins": singleton,
        "fixed_rows": fixed,
        "fixed_row_rate": fixed / len(mapping) if mapping else 0.0,
    }


def build_queries(
    development: Iterable[dict[str, str]],
    a_graph: dict[str, Any],
    b_graph: dict[str, Any],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    object_vocabulary = set(b_graph["col_sum"])
    predicate_vocabulary = set(a_graph["inverse"]) & set(b_graph["rows"])
    direct = {
        (predicate, object_)
        for predicate, row in b_graph["raw_counts"].items()
        for object_ in row
    }
    eligible: list[dict[str, str]] = []
    for event in sorted(development, key=lambda row: row["sentence_sha256"]):
        if event["predicate"] not in predicate_vocabulary:
            continue
        if event["object"] not in object_vocabulary:
            continue
        if (event["predicate"], event["object"]) in direct:
            continue
        eligible.append(event)
    unique: dict[tuple[str, str], dict[str, str]] = {}
    for event in eligible:
        unique.setdefault((event["predicate"], event["object"]), event)
    queries = list(unique.values())
    return queries, {
        "eligible_rows_before_pair_dedup": len(eligible),
        "queries": len(queries),
        "duplicate_exact_pairs_removed": len(eligible) - len(queries),
        "unique_predicates": len({query["predicate"] for query in queries}),
        "unique_targets": len({query["object"] for query in queries}),
        "fixed_object_vocabulary": len(object_vocabulary),
    }


def candidate_universe(
    predicate: str, b_graph: dict[str, Any], object_vocabulary: list[str]
) -> list[str]:
    directly_seen = set(b_graph["raw_counts"].get(predicate, {}))
    return [
        object_
        for object_ in object_vocabulary
        if object_ not in directly_seen and object_ != predicate
    ]


def auc_and_top100(
    scores: dict[str, int], target: str, universe: list[str]
) -> tuple[float, float, int]:
    if target not in universe:
        raise AssertionError("target escaped the fixed candidate universe")
    target_score = int(scores.get(target, 0))
    lower = 0
    equal = 0
    greater = 0
    for candidate in universe:
        if candidate == target:
            continue
        value = int(scores.get(candidate, 0))
        if value < target_score:
            lower += 1
        elif value == target_score:
            equal += 1
        else:
            greater += 1
    denominator = max(1, len(universe) - 1)
    auc = (lower + 0.5 * equal) / denominator
    tied_including_target = equal + 1
    top100 = min(1.0, max(0.0, (100 - greater) / tied_including_target))
    return auc, top100, target_score


def object_control_scores(
    object_vocabulary: list[str],
    address_to_word: dict[str, str],
    object_frequency: Counter[str],
) -> dict[str, dict[str, int]]:
    lexical_order = {word: index for index, word in enumerate(sorted(object_vocabulary))}
    n = len(object_vocabulary)
    return {
        "object_frequency": {word: int(object_frequency[word]) for word in object_vocabulary},
        "shorter_word": {word: -len(address_to_word[word]) for word in object_vocabulary},
        "longer_word": {word: len(address_to_word[word]) for word in object_vocabulary},
        "address_order": {word: n - lexical_order[word] for word in object_vocabulary},
        "reverse_address_order": {word: lexical_order[word] for word in object_vocabulary},
    }


def vector_diff(left: dict[str, int], right: dict[str, int], universe: list[str]) -> bool:
    return any(int(left.get(word, 0)) != int(right.get(word, 0)) for word in universe)


def paired_predicate_bootstrap(
    predicates: list[str], differences: list[float]
) -> dict[str, float | int]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for predicate, difference in zip(predicates, differences):
        grouped[predicate].append(float(difference))
    keys = sorted(grouped)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for index in range(BOOTSTRAPS):
        sampled = rng.integers(0, len(keys), len(keys))
        values: list[float] = []
        for item in sampled:
            values.extend(grouped[keys[int(item)]])
        draws[index] = float(np.mean(values))
    return {
        "predicate_groups": len(keys),
        "samples": BOOTSTRAPS,
        "mean_query_weighted": float(np.mean(differences)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def q8_selftest() -> dict[str, int]:
    independent = q8_log2_ratio(100, 100)
    doubled = q8_log2_ratio(200, 100)
    quadrupled = q8_log2_ratio(400, 100)
    if independent != 0 or doubled != 256 or quadrupled != 512:
        raise AssertionError("Q8 log2 ratio self-test failed")
    return {"independent": independent, "doubled": doubled, "quadrupled": quadrupled}


def run(smoke: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    events, address_audit = load_events(LEDGER)
    parts = partition(events)
    train = parts["A_train"]
    development = parts["B_development"]
    if smoke:
        train = train[: min(2_000, len(train))]
        development = development[: min(300, len(development))]

    sentence_sets = {
        key: {event["sentence_sha256"] for event in value}
        for key, value in parts.items()
    }
    split_overlap = sum(
        len(sentence_sets[left] & sentence_sets[right])
        for left, right in (("A_train", "B_development"), ("A_train", "C_independent"), ("B_development", "C_independent"))
    )

    a_graph = build_positive_ppmi(train, "subject", "predicate")
    b_graph = build_positive_ppmi(train, "predicate", "object")
    queries, query_audit = build_queries(development, a_graph, b_graph)
    if smoke:
        queries = queries[: min(32, len(queries))]
        query_audit = {**query_audit, "smoke_queries_used": len(queries)}

    mappings = []
    mapping_audits = []
    for seed in CONTROL_SEEDS:
        mapping, audit = make_row_mapping(a_graph, b_graph, seed)
        mappings.append(mapping)
        mapping_audits.append({"seed": seed, **audit})

    object_vocabulary = sorted(b_graph["col_sum"])
    caches_main: dict[str, Counter[str]] = {}
    caches_similarity: dict[str, Counter[str]] = {}
    caches_baseline: dict[str, Counter[str]] = {}
    caches_controls: list[dict[str, Counter[str]]] = [dict() for _ in mappings]
    vector_differences = {"baseline": 0, **{f"deranged_{i+1}": 0 for i in range(len(mappings))}}
    main_positive = 0
    fixed_weight_fractions: list[list[float]] = [[] for _ in mappings]
    fixed_weight_numerators = [0 for _ in mappings]
    fixed_weight_denominators = [0 for _ in mappings]
    slow_mismatches = 0

    for query_index, query in enumerate(queries):
        predicate = query["predicate"]
        universe = candidate_universe(predicate, b_graph, object_vocabulary)
        if predicate not in caches_main:
            main, similarities = fast_main(a_graph, b_graph, predicate)
            caches_main[predicate] = main
            caches_similarity[predicate] = similarities
            caches_baseline[predicate] = fast_baseline(b_graph, predicate)
            for control_index, mapping in enumerate(mappings):
                caches_controls[control_index][predicate] = spread_to_objects(
                    similarities, b_graph, mapping
                )
        main = caches_main[predicate]
        baseline = caches_baseline[predicate]
        controls = [cache[predicate] for cache in caches_controls]
        similarities = caches_similarity[predicate]
        for control_index, mapping in enumerate(mappings):
            total_weight = sum(similarities.values())
            fixed_weight = sum(
                value
                for donor, value in similarities.items()
                if mapping.get(donor, donor) == donor
            )
            fixed_weight_numerators[control_index] += fixed_weight
            fixed_weight_denominators[control_index] += total_weight
            fixed_weight_fractions[control_index].append(
                fixed_weight / total_weight if total_weight else 0.0
            )
        main_positive += int(any(main.get(word, 0) > 0 for word in universe))
        vector_differences["baseline"] += int(vector_diff(main, baseline, universe))
        for control_index, control in enumerate(controls):
            vector_differences[f"deranged_{control_index+1}"] += int(
                vector_diff(main, control, universe)
            )
        if query_index < 4:
            slow_mismatches += int(dict(main) != dict(slow_main(a_graph, b_graph, predicate)))
            slow_mismatches += int(dict(baseline) != dict(slow_baseline(b_graph, predicate)))
            for mapping, control in zip(mappings, controls):
                slow_mismatches += int(
                    dict(control) != dict(slow_main(a_graph, b_graph, predicate, mapping))
                )

    query_count = len(queries)
    max_fixed_weight = max(
        (max(values, default=0.0) for values in fixed_weight_fractions), default=0.0
    )
    aggregate_fixed_weight_fractions = [
        numerator / denominator if denominator else 0.0
        for numerator, denominator in zip(
            fixed_weight_numerators, fixed_weight_denominators
        )
    ]
    max_aggregate_fixed_weight = max(aggregate_fixed_weight_fractions, default=0.0)
    direct_metrics = {
        "main_positive_vector_rate": main_positive / query_count if query_count else 0.0,
        "vector_difference_rates": {
            key: value / query_count if query_count else 0.0
            for key, value in vector_differences.items()
        },
        "aggregate_active_donor_fixed_weight_fractions": aggregate_fixed_weight_fractions,
        "maximum_aggregate_active_donor_fixed_weight_fraction": max_aggregate_fixed_weight,
        "maximum_single_query_active_donor_fixed_weight_fraction_diagnostic": max_fixed_weight,
        "slow_reference_mismatches": slow_mismatches,
    }

    direct_gates = {
        "split_overlap_zero": split_overlap == 0,
        "address_integrity": (
            address_audit["address_collisions"] == 0
            and address_audit["inverse_mismatches"] == 0
            and address_audit["source_address_mismatches"] == 0
        ),
        "queries_ge_256": smoke or query_audit["queries"] >= 256,
        "unique_predicates_ge_64": smoke or query_audit["unique_predicates"] >= 64,
        "unique_targets_ge_128": smoke or query_audit["unique_targets"] >= 128,
        "main_positive_rate_ge_080": direct_metrics["main_positive_vector_rate"] >= 0.80,
        "all_vector_difference_rates_ge_080": all(
            value >= 0.80 for value in direct_metrics["vector_difference_rates"].values()
        ),
        "control_aggregate_fixed_weight_le_010": max_aggregate_fixed_weight <= 0.10,
        "slow_reference_exact": slow_mismatches == 0,
    }
    direct_passed = all(direct_gates.values())

    performance: dict[str, Any] | None = None
    performance_gates: dict[str, bool] | None = None
    verdict = "GLIM3_348P_CROSS_ROLE_DIRECT_ACTIVATION_PASS"
    if smoke:
        verdict = "GLIM3_348P_ACTUAL_TYPE_SMOKE_PASS" if direct_passed else "GLIM3_348P_ACTUAL_TYPE_SMOKE_FAIL"
    elif not direct_passed:
        verdict = "GLIM3_348P_CROSS_ROLE_NO_SCORE"
    else:
        address_to_word = address_audit.pop("address_to_word")
        object_frequency = Counter(event["object"] for event in train)
        candidate_controls = object_control_scores(
            object_vocabulary, address_to_word, object_frequency
        )
        arm_names = ["main", "same_role"] + [
            f"deranged_{index+1}" for index in range(len(mappings))
        ] + list(candidate_controls)
        aucs: dict[str, list[float]] = {name: [] for name in arm_names}
        top100s: dict[str, list[float]] = {name: [] for name in arm_names}
        target_positive = 0
        predicates: list[str] = []

        for query in queries:
            predicate = query["predicate"]
            target = query["object"]
            universe = candidate_universe(predicate, b_graph, object_vocabulary)
            scores_by_arm: dict[str, dict[str, int]] = {
                "main": caches_main[predicate],
                "same_role": caches_baseline[predicate],
            }
            scores_by_arm.update(
                {
                    f"deranged_{index+1}": caches_controls[index][predicate]
                    for index in range(len(mappings))
                }
            )
            scores_by_arm.update(candidate_controls)
            predicates.append(predicate)
            for name, scores in scores_by_arm.items():
                auc, top100, target_score = auc_and_top100(scores, target, universe)
                aucs[name].append(auc)
                top100s[name].append(top100)
                if name == "main":
                    target_positive += int(target_score > 0)

        means_auc = {name: float(np.mean(values)) for name, values in aucs.items()}
        means_top100 = {name: float(np.mean(values)) for name, values in top100s.items()}
        strongest_deranged = max(
            (f"deranged_{index+1}" for index in range(len(mappings))),
            key=lambda name: means_auc[name],
        )
        strongest_candidate = max(candidate_controls, key=lambda name: means_auc[name])
        differences = [
            left - right
            for left, right in zip(aucs["main"], aucs[strongest_deranged])
        ]
        bootstrap = paired_predicate_bootstrap(predicates, differences)
        performance = {
            "queries": query_count,
            "auc": means_auc,
            "top100_expected_recall": means_top100,
            "target_positive_rate": target_positive / query_count,
            "strongest_deranged": strongest_deranged,
            "strongest_candidate_only": strongest_candidate,
            "main_minus_same_role_auc": means_auc["main"] - means_auc["same_role"],
            "main_minus_strongest_deranged_auc": means_auc["main"] - means_auc[strongest_deranged],
            "main_minus_strongest_candidate_auc": means_auc["main"] - means_auc[strongest_candidate],
            "main_minus_same_role_top100": means_top100["main"] - means_top100["same_role"],
            "predicate_bootstrap_vs_strongest_deranged": bootstrap,
        }
        performance_gates = {
            "main_auc_ge_070": means_auc["main"] >= 0.70,
            "main_minus_same_role_auc_ge_002": performance["main_minus_same_role_auc"] >= 0.02,
            "main_minus_strongest_deranged_auc_ge_005": performance["main_minus_strongest_deranged_auc"] >= 0.05,
            "deranged_bootstrap_low_gt_zero": bootstrap["ci95_low"] > 0,
            "main_top100_ge_015": means_top100["main"] >= 0.15,
            "main_minus_same_role_top100_ge_003": performance["main_minus_same_role_top100"] >= 0.03,
            "main_minus_candidate_auc_ge_005": performance["main_minus_strongest_candidate_auc"] >= 0.05,
        }
        passed = all(performance_gates.values())
        verdict = (
            "GLIM3_348P_CROSS_ROLE_PREDICATE_PREFERENCE_PASS"
            if passed
            else "GLIM3_348P_CROSS_ROLE_PREDICATE_PREFERENCE_FAIL"
        )

    address_to_word = address_audit.pop("address_to_word", None)
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "smoke": smoke,
        "source": {
            "ledger": str(LEDGER.resolve()),
            "ledger_sha256": sha256_file(LEDGER),
            "card": str(CARD.resolve()),
            "card_sha256": sha256_file(CARD),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "q8_selftest": q8_selftest(),
        "address_audit": address_audit,
        "partition_rows": {key: len(value) for key, value in parts.items()},
        "split_sentence_overlap": split_overlap,
        "training_rows_used": len(train),
        "development_rows_available": len(development),
        "graphs": {
            "subject_predicate_positive_edges": a_graph["positive_edges"],
            "predicate_object_positive_edges": b_graph["positive_edges"],
            "subject_rows": len(a_graph["rows"]),
            "predicate_rows": len(b_graph["rows"]),
            "object_vocabulary": len(object_vocabulary),
        },
        "query_audit": query_audit,
        "mapping_audits": mapping_audits,
        "direct_metrics": direct_metrics,
        "direct_gates": direct_gates,
        "performance": performance,
        "performance_gates": performance_gates,
        "independent_C_labels_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
        "stop_reason": "completed",
        "claim_boundary": (
            "127 T1 자연사건 안의 직접미본 술어-목적어 역할순위만 판정한다. "
            "코퍼스 전체, 자유생성, BPC, packed-XNOR 실행은 미검증이다."
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(smoke=args.smoke)
    output = args.output or (SMOKE_RESULTS if args.smoke else RESULTS)
    atomic_json(result, output)
    print(
        f"[VERDICT] {result['verdict']} "
        f"queries={result['query_audit']['queries']} "
        f"activation={result['direct_metrics']['main_positive_vector_rate']:.6f} "
        f"elapsed={result['elapsed_seconds']:.3f}s"
    )
    if result["performance"] is not None:
        performance = result["performance"]
        print(
            f"[PERFORMANCE] main_auc={performance['auc']['main']:.6f} "
            f"same_role={performance['auc']['same_role']:.6f} "
            f"deranged={performance['auc'][performance['strongest_deranged']]:.6f} "
            f"top100={performance['top100_expected_recall']['main']:.6f}"
        )
    print(f"[RESULTS] {output.resolve()}")


if __name__ == "__main__":
    main()
