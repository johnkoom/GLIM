#!/usr/bin/env python3
"""GLIM3 130: heldout 자연 반복관계를 114D packed-XNOR 눈으로 읽는다."""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


CODE_VERSION = "GLIM3_130_NATURAL_REPEAT_BINARY_READ_V2"
SEED = 130_000
WIDTH = 8
CONTROL_REPEATS = 32
MIN_EPISODES = 16
MIN_VALID_RATE = 0.80
MIN_ACCURACY = 0.20
MIN_GAP = 0.05
BOOTSTRAPS = 4000

CARD = Path("GLIM3_130_자연반복관계_이진읽기_실험카드.md")
LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
SOURCE_114C = Path("glim3_114c_raw4_gleom_relation_scale_results.json")
RESULTS = Path("glim3_130_natural_repeat_binary_read_results.json")
MANIFEST = Path("glim3_130_natural_repeat_episode_manifest.json")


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
    if query in targets or target in queries:
        return False
    for other in selected:
        for left, right in (
            (query, other["target"]),
            (other["query"], target),
        ):
            if left == right or not a114.root_disjoint(left, right):
                return False
    return a114.root_disjoint(query, target)


def build_episodes(
    ledger: list[dict[str, Any]], vocabulary: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    counts = Counter(
        (row["predicate"], row["subject"], row["object"])
        for row in ledger
    )
    candidates = [
        {
            "predicate": predicate,
            "query": subject,
            "target": object_,
            "support": count,
        }
        for (predicate, subject, object_), count in counts.items()
        if count >= 2 and subject in vocabulary and object_ in vocabulary
    ]
    candidates.sort(
        key=lambda row: stable_key(
            row["predicate"], row["query"], row["target"], row["support"]
        )
    )
    episodes: list[dict[str, Any]] = []
    used_keys: set[tuple[tuple[str, str], ...]] = set()
    for anchor_index, anchor in enumerate(candidates):
        selected = [anchor]
        for offset in range(1, len(candidates)):
            candidate = candidates[(anchor_index + offset) % len(candidates)]
            if clean_with(selected, candidate):
                selected.append(candidate)
            if len(selected) == WIDTH:
                break
        if len(selected) != WIDTH:
            continue
        key = tuple(sorted((row["query"], row["target"]) for row in selected))
        if key in used_keys:
            continue
        used_keys.add(key)
        controls = d114.build_derangements(
            WIDTH, CONTROL_REPEATS, SEED + len(episodes)
        )
        episodes.append({
            "episode_id": len(episodes),
            "rows": selected,
            "controls": [list(mapping) for mapping in controls],
        })

    query_dupes = 0
    target_dupes = 0
    cross_identity = 0
    control_fixed = 0
    for episode in episodes:
        queries = [row["query"] for row in episode["rows"]]
        targets = [row["target"] for row in episode["rows"]]
        query_dupes += len(queries) - len(set(queries))
        target_dupes += len(targets) - len(set(targets))
        cross_identity += len(set(queries) & set(targets))
        for mapping in episode["controls"]:
            control_fixed += sum(i == j for i, j in enumerate(mapping))
    audit = {
        "repeated_edges_total": sum(count >= 2 for count in counts.values()),
        "in_vocab_candidates": len(candidates),
        "episodes": len(episodes),
        "queries": len(episodes) * WIDTH,
        "query_duplicates": query_dupes,
        "target_duplicates": target_dupes,
        "cross_identity_leaks": cross_identity,
        "control_fixed_points": control_fixed,
    }
    return episodes, audit


def percentile_higher(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values), q, method="higher"))


def clustered_bootstrap(
    aligned: list[int], control: list[int], predicates: list[str]
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, predicate in enumerate(predicates):
        groups[predicate].append(index)
    keys = sorted(groups)
    per_group = [
        float(np.mean([aligned[i] - control[i] for i in groups[key]]))
        for key in keys
    ]
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for draw in range(BOOTSTRAPS):
        chosen = rng.integers(0, len(per_group), size=len(per_group))
        draws[draw] = float(np.mean([per_group[i] for i in chosen]))
    return {
        "predicate_brackets": len(keys),
        "samples": BOOTSTRAPS,
        "mean_equal_bracket": float(np.mean(per_group)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def run() -> dict[str, Any]:
    source = d114.load_114c_result(SOURCE_114C)
    corpus = Path(source["source"]["corpus"])
    relation = Path(source["source"]["relation_labels"])
    inventory = Path(source["source"]["sense_inventory"])
    integrity = d114.source_integrity(source, SOURCE_114C, relation, inventory)
    if not integrity["passed"]:
        raise RuntimeError(f"114C integrity failed: {integrity}")

    frozen = c114.freeze_200m_selection(corpus, relation, inventory)
    vocabulary = set(frozen["selected_words"])
    ledger = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()]
    episodes, preflight = build_episodes(ledger, vocabulary)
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
        f"[130-PREFLIGHT] candidates={preflight['in_vocab_candidates']} "
        f"episodes={preflight['episodes']} manifest={manifest_sha[:16]}"
    )

    print(f"[130-DATA] reading {c114.COLLISION_CHARS:,} chars")
    with corpus.open("r", encoding="utf-8") as handle:
        text = handle.read(c114.COLLISION_CHARS)
    interner, snapshot, graph_audit = c114.build_frozen_snapshot(
        text,
        frozen["sealed_endpoints"],
        frozen["frequencies"],
        frozen["prefix_words"],
        frozen["prefix_boundaries"],
        frozen,
    )
    del text, frozen
    gc.collect()
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    raw = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    del out_codes, in_codes, tie_codes
    gc.collect()

    aligned: list[int] = []
    controls: list[list[int]] = [[] for _ in range(CONTROL_REPEATS)]
    predicates: list[str] = []
    valid_rows = 0
    abstentions = 0
    xnor_mismatches = 0
    exact_identity_hits = 0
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
            if not episode_valid:
                prediction = None
            else:
                valid_rows += 1
                prediction, scores = d114.select_unique_top1(
                    raw.packed[query_id], target_packed
                )
                numpy_scores = [
                    int(np.count_nonzero(raw.signatures[query_id] == raw.signatures[t]))
                    for _, t in ids
                ]
                xnor_mismatches += int(scores != numpy_scores)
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
    control_p95 = percentile_higher(control_accuracies, 0.95)
    strongest_index = int(np.argmax(control_accuracies)) if controls else 0
    gap = aligned_accuracy - control_p95
    bootstrap = clustered_bootstrap(aligned, controls[strongest_index], predicates)

    controls_clean = (
        preflight["query_duplicates"] == 0
        and preflight["target_duplicates"] == 0
        and preflight["cross_identity_leaks"] == 0
        and preflight["control_fixed_points"] == 0
        and exact_identity_hits == 0
    )
    valid_rate = valid_rows / total if total else 0.0
    gates = {
        "G1_episodes_ge_16": len(episodes) >= MIN_EPISODES,
        "G2_raw_valid_rate_ge_080": valid_rate >= MIN_VALID_RATE,
        "G3_aligned_accuracy_ge_020": aligned_accuracy >= MIN_ACCURACY,
        "G4_gap_vs_control_p95_ge_005": gap >= MIN_GAP,
        "G5_bracket_bootstrap_ci_low_gt_0": bootstrap["ci95_low"] > 0.0,
        "G6_integrity_zero": controls_clean and xnor_mismatches == 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": "130_NATURAL_REPEAT_BINARY_READ_PASS" if passed else "130_NATURAL_REPEAT_BINARY_READ_FAIL",
        "passed": passed,
        "provenance": {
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
            "packed_xnor_mismatches": xnor_mismatches,
            "exact_identity_hits": exact_identity_hits,
            "controls_clean": controls_clean,
            "signature_bits": 256,
            "logical_64bit_popcounts_per_query": WIDTH * 4,
        },
        "gates": gates,
        "claim_boundary": [
            "heldout 자연 반복관계에 대한 참여자 이진읽기만 평가",
            "정확주소 동일성 누수 0, 술어는 비교에서 제외",
            "101 BPC/자유생성/미본어휘 일반화는 미평가",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    score = result["evaluation"]
    print(f"[130] {result['verdict']}")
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
