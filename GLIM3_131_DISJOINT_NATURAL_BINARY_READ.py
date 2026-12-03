#!/usr/bin/env python3
"""GLIM3 131: 관계쌍을 재사용하지 않는 자연 packed-XNOR 확증."""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_130_NATURAL_REPEAT_BINARY_READ as g130


CODE_VERSION = "GLIM3_131_DISJOINT_NATURAL_BINARY_READ_V2"
SEED = 131_000
WIDTH = 8
TARGET_EPISODES = 144
MIN_EPISODES = 128
CONTROL_REPEATS = 32
BOOTSTRAPS = 4000

CARD = Path("GLIM3_131_비중복자연관계_이진읽기_실험카드.md")
LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
SOURCE_114C = Path("glim3_114c_raw4_gleom_relation_scale_results.json")
RESULTS = Path("glim3_131_disjoint_natural_binary_read_results.json")
MANIFEST = Path("glim3_131_disjoint_natural_episode_manifest.json")


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def stable_key(*parts: object) -> str:
    return hashlib.sha256(
        "\x1f".join(str(part) for part in (SEED, *parts)).encode("utf-8")
    ).hexdigest()


def clean_with(selected: list[dict[str, Any]], candidate: dict[str, Any]) -> bool:
    queries = {row["query"] for row in selected}
    targets = {row["target"] for row in selected}
    query, target = candidate["query"], candidate["target"]
    if query == target or query in queries or target in targets:
        return False
    if query in targets or target in queries or not a114.root_disjoint(query, target):
        return False
    return all(
        left != right and a114.root_disjoint(left, right)
        for row in selected
        for left, right in ((query, row["target"]), (row["query"], target))
    )


def build_disjoint_episodes(
    ledger: list[dict[str, Any]], vocabulary: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    counts = Counter(
        (row["predicate"], row["subject"], row["object"])
        for row in ledger
    )
    repeated_pairs = {
        (subject, object_)
        for (_, subject, object_), count in counts.items() if count >= 2
    }
    candidates = [
        {"predicate": predicate, "query": subject, "target": object_, "support": 1}
        for (predicate, subject, object_), count in counts.items()
        if count == 1
        and subject in vocabulary and object_ in vocabulary
        and subject != object_
        and a114.root_disjoint(subject, object_)
        and (subject, object_) not in repeated_pairs
    ]
    candidates.sort(
        key=lambda row: stable_key(row["predicate"], row["query"], row["target"])
    )

    remaining = list(candidates)
    episodes: list[dict[str, Any]] = []
    used_relation_rows: set[tuple[str, str, str]] = set()
    while len(remaining) >= WIDTH and len(episodes) < TARGET_EPISODES:
        selected = [remaining.pop(0)]
        chosen_indices: list[int] = []
        for index, candidate in enumerate(remaining):
            if clean_with(selected, candidate):
                selected.append(candidate)
                chosen_indices.append(index)
            if len(selected) == WIDTH:
                break
        if len(selected) != WIDTH:
            break
        for index in reversed(chosen_indices):
            remaining.pop(index)
        for row in selected:
            key = (row["predicate"], row["query"], row["target"])
            if key in used_relation_rows:
                raise AssertionError("relation row reused")
            used_relation_rows.add(key)
        controls = d114.build_derangements(
            WIDTH, CONTROL_REPEATS, SEED + len(episodes)
        )
        episodes.append({
            "episode_id": len(episodes),
            "rows": selected,
            "controls": [list(mapping) for mapping in controls],
        })

    all_rows = [row for episode in episodes for row in episode["rows"]]
    relation_keys = [
        (row["predicate"], row["query"], row["target"]) for row in all_rows
    ]
    control_fixed = sum(
        i == j
        for episode in episodes
        for mapping in episode["controls"]
        for i, j in enumerate(mapping)
    )
    cross_identity = sum(
        len(
            {row["query"] for row in episode["rows"]}
            & {row["target"] for row in episode["rows"]}
        )
        for episode in episodes
    )
    audit = {
        "singleton_in_vocab_candidates": len(candidates),
        "excluded_repeated_pairs": len(repeated_pairs),
        "episodes": len(episodes),
        "queries": len(all_rows),
        "relation_row_reuse": len(relation_keys) - len(set(relation_keys)),
        "cross_identity_leaks": cross_identity,
        "control_fixed_points": control_fixed,
        "unused_candidates": len(remaining),
    }
    return episodes, audit


def bracket_bootstrap(
    aligned: list[int], control: list[int], predicates: list[str]
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, predicate in enumerate(predicates):
        groups[predicate].append(index)
    keys = sorted(groups)
    values = np.asarray([
        np.mean([aligned[i] - control[i] for i in groups[key]]) for key in keys
    ], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for draw in range(BOOTSTRAPS):
        draws[draw] = float(np.mean(values[rng.integers(0, len(values), len(values))]))
    return {
        "predicate_brackets": len(keys),
        "mean_equal_bracket": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "samples": BOOTSTRAPS,
    }


def run() -> dict[str, Any]:
    source = d114.load_114c_result(SOURCE_114C)
    corpus = Path(source["source"]["corpus"])
    relation = Path(source["source"]["relation_labels"])
    inventory = Path(source["source"]["sense_inventory"])
    source_integrity = d114.source_integrity(
        source, SOURCE_114C, relation, inventory
    )
    if not source_integrity["passed"]:
        raise RuntimeError("114C source integrity failed")

    frozen = c114.freeze_200m_selection(corpus, relation, inventory)
    vocabulary = set(frozen["selected_words"])
    ledger = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()]
    episodes, preflight = build_disjoint_episodes(ledger, vocabulary)
    manifest_payload = {
        "code_version": CODE_VERSION,
        "card_sha256": a114.sha256_file(CARD),
        "ledger_sha256": a114.sha256_file(LEDGER),
        "vocabulary_sha256": frozen["vocabulary_sha256"],
        "score_blind": True,
        "preflight": preflight,
        "episodes": episodes,
    }
    atomic_json(manifest_payload, MANIFEST)
    manifest_sha = a114.sha256_file(MANIFEST)
    print(
        f"[131-PREFLIGHT] candidates={preflight['singleton_in_vocab_candidates']} "
        f"episodes={preflight['episodes']} manifest={manifest_sha[:16]}"
    )

    print(f"[131-DATA] reading {c114.COLLISION_CHARS:,} chars")
    with corpus.open("r", encoding="utf-8") as handle:
        text = handle.read(c114.COLLISION_CHARS)
    interner, snapshot, graph_audit = c114.build_frozen_snapshot(
        text,
        frozen["sealed_endpoints"], frozen["frequencies"],
        frozen["prefix_words"], frozen["prefix_boundaries"], frozen,
    )
    del text, frozen
    gc.collect()
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    raw = a114.build_compiled_context(snapshot, out_codes, in_codes, tie_codes, "raw")
    del out_codes, in_codes, tie_codes
    gc.collect()

    aligned: list[int] = []
    controls: list[list[int]] = [[] for _ in range(CONTROL_REPEATS)]
    predicates: list[str] = []
    valid_rows = abstentions = xnor_mismatches = exact_identity_hits = 0
    for episode in episodes:
        rows = episode["rows"]
        ids = [
            (interner.word_to_id[row["query"]], interner.word_to_id[row["target"]])
            for row in rows
        ]
        episode_valid = all(raw.valid[q] and raw.valid[t] for q, t in ids)
        target_packed = [raw.packed[t] for _, t in ids]
        for row_index, (row, (query_id, _)) in enumerate(zip(rows, ids)):
            predicates.append(row["predicate"])
            if episode_valid:
                valid_rows += 1
                prediction, scores = d114.select_unique_top1(
                    raw.packed[query_id], target_packed
                )
                numpy_scores = [
                    int(np.count_nonzero(raw.signatures[query_id] == raw.signatures[t]))
                    for _, t in ids
                ]
                xnor_mismatches += int(scores != numpy_scores)
            else:
                prediction = None
            abstentions += int(prediction is None)
            aligned.append(int(prediction == row_index))
            query_address = a104.exact_word_address(row["query"])
            exact_identity_hits += sum(
                query_address == a104.exact_word_address(candidate["target"])
                for candidate in rows
            )
            for control_index, mapping in enumerate(episode["controls"]):
                controls[control_index].append(int(prediction == mapping[row_index]))

    total = len(aligned)
    aligned_accuracy = sum(aligned) / total if total else 0.0
    control_accuracies = [sum(row) / total if total else 0.0 for row in controls]
    control_p95 = g130.percentile_higher(control_accuracies, 0.95)
    strongest_index = int(np.argmax(control_accuracies)) if controls else 0
    gap = aligned_accuracy - control_p95
    bootstrap = bracket_bootstrap(aligned, controls[strongest_index], predicates)
    valid_rate = valid_rows / total if total else 0.0
    integrity_zero = (
        preflight["relation_row_reuse"] == 0
        and preflight["cross_identity_leaks"] == 0
        and preflight["control_fixed_points"] == 0
        and xnor_mismatches == 0
        and exact_identity_hits == 0
    )
    gates = {
        "G1_episodes_ge_128": len(episodes) >= MIN_EPISODES,
        "G2_raw_valid_rate_ge_080": valid_rate >= 0.80,
        "G3_aligned_accuracy_ge_020": aligned_accuracy >= 0.20,
        "G4_gap_vs_control_p95_ge_005": gap >= 0.05,
        "G5_bracket_bootstrap_ci_low_gt_0": bootstrap["ci95_low"] > 0.0,
        "G6_integrity_zero": integrity_zero,
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": "131_DISJOINT_NATURAL_BINARY_READ_PASS" if passed else "131_DISJOINT_NATURAL_BINARY_READ_FAIL",
        "passed": passed,
        "provenance": {
            "code_sha256": a114.sha256_file(Path(__file__)),
            "card_sha256": a114.sha256_file(CARD),
            "ledger_sha256": a114.sha256_file(LEDGER),
            "manifest_sha256": manifest_sha,
            "source_114c_sha256": a114.sha256_file(SOURCE_114C),
        },
        "preflight": preflight,
        "graph": graph_audit,
        "evaluation": {
            "queries": total,
            "raw_valid_rows": valid_rows,
            "raw_valid_rate": valid_rate,
            "aligned_correct": sum(aligned),
            "aligned_accuracy": aligned_accuracy,
            "abstentions": abstentions,
            "control_accuracies": control_accuracies,
            "control_p95_accuracy": control_p95,
            "control_max_accuracy": max(control_accuracies, default=0.0),
            "strongest_control_index": strongest_index,
            "aligned_minus_control_p95": gap,
            "predicate_bracket_bootstrap": bootstrap,
        },
        "integrity": {
            "relation_row_reuse": preflight["relation_row_reuse"],
            "packed_xnor_mismatches": xnor_mismatches,
            "exact_identity_hits": exact_identity_hits,
            "control_fixed_points": preflight["control_fixed_points"],
            "signature_bits": 256,
            "logical_64bit_popcounts_per_query": WIDTH * 4,
        },
        "gates": gates,
        "claim_boundary": [
            "support=1 T1 자연관계의 비중복 확증",
            "130 반복관계와 관계쌍 분리",
            "101 BPC/환류/자유생성은 미평가",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    score = result["evaluation"]
    print(f"[131] {result['verdict']}")
    print(
        f"  episodes={result['preflight']['episodes']} queries={score['queries']} "
        f"valid={score['raw_valid_rate']:.2%} abstain={score['abstentions']}"
    )
    print(
        f"  aligned={score['aligned_accuracy']:.3%} "
        f"control_p95={score['control_p95_accuracy']:.3%} "
        f"gap={score['aligned_minus_control_p95']:+.3%}"
    )
    ci = score["predicate_bracket_bootstrap"]
    print(f"  bracket bootstrap 95% [{ci['ci95_low']:+.3%}, {ci['ci95_high']:+.3%}]")
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
