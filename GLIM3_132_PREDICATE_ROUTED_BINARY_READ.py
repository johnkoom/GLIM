#!/usr/bin/env python3
"""GLIM3 132: 정확 술어괄호로 배차한 뒤 참여자 XNOR로 읽는다."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_131_DISJOINT_NATURAL_BINARY_READ as engine


CODE_VERSION = "GLIM3_132_PREDICATE_ROUTED_BINARY_READ_V1"
SEED = 132_000
TARGET_EPISODES = 144
MIN_EPISODES = 64
CARD = Path("GLIM3_132_술어괄호배차_참여자이진읽기_실험카드.md")
RESULTS = Path("glim3_132_predicate_routed_binary_read_results.json")
MANIFEST = Path("glim3_132_predicate_routed_episode_manifest.json")
SOURCE_131_MANIFEST = Path("glim3_131_disjoint_natural_episode_manifest.json")


def stable_key(*parts: object) -> str:
    return engine.hashlib.sha256(
        "\x1f".join(str(part) for part in (SEED, *parts)).encode("utf-8")
    ).hexdigest()


def build_predicate_routed(
    ledger: list[dict[str, Any]], vocabulary: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prior = json.loads(SOURCE_131_MANIFEST.read_text(encoding="utf-8"))
    excluded = {
        (row["predicate"], row["query"], row["target"])
        for episode in prior["episodes"] for row in episode["rows"]
    }
    counts = Counter(
        (row["predicate"], row["subject"], row["object"]) for row in ledger
    )
    by_predicate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (predicate, subject, object_), support in counts.items():
        key = (predicate, subject, object_)
        if (
            key in excluded or subject not in vocabulary or object_ not in vocabulary
            or subject == object_ or not a114.root_disjoint(subject, object_)
        ):
            continue
        by_predicate[predicate].append({
            "predicate": predicate, "query": subject,
            "target": object_, "support": support,
        })
    for predicate in by_predicate:
        by_predicate[predicate].sort(
            key=lambda row: stable_key(predicate, row["query"], row["target"])
        )

    episodes: list[dict[str, Any]] = []
    used: set[tuple[str, str, str]] = set()
    predicates = sorted(by_predicate, key=lambda value: stable_key("p", value))
    progress = True
    while progress and len(episodes) < TARGET_EPISODES:
        progress = False
        for predicate in predicates:
            pool = by_predicate[predicate]
            selected: list[dict[str, Any]] = []
            chosen: list[int] = []
            for index, candidate in enumerate(pool):
                if engine.clean_with(selected, candidate):
                    selected.append(candidate)
                    chosen.append(index)
                if len(selected) == engine.WIDTH:
                    break
            if len(selected) != engine.WIDTH:
                continue
            progress = True
            for index in reversed(chosen):
                pool.pop(index)
            for row in selected:
                key = (row["predicate"], row["query"], row["target"])
                if key in used:
                    raise AssertionError("relation row reused")
                used.add(key)
            controls = d114.build_derangements(
                engine.WIDTH, engine.CONTROL_REPEATS, SEED + len(episodes)
            )
            episodes.append({
                "episode_id": len(episodes),
                "rows": selected,
                "controls": [list(mapping) for mapping in controls],
            })
            if len(episodes) >= TARGET_EPISODES:
                break

    rows = [row for episode in episodes for row in episode["rows"]]
    relation_keys = [(r["predicate"], r["query"], r["target"]) for r in rows]
    bracket_mismatches = sum(
        len({row["predicate"] for row in episode["rows"]}) != 1
        for episode in episodes
    )
    cross_identity = sum(
        len({r["query"] for r in e["rows"]} & {r["target"] for r in e["rows"]})
        for e in episodes
    )
    control_fixed = sum(
        i == j for e in episodes for m in e["controls"] for i, j in enumerate(m)
    )
    candidate_total = sum(len(v) for v in by_predicate.values()) + len(rows)
    return episodes, {
        "singleton_in_vocab_candidates": candidate_total,
        "excluded_repeated_pairs": 0,
        "remaining_in_vocab_candidates": candidate_total,
        "excluded_131_rows": len(excluded),
        "episodes": len(episodes),
        "queries": len(rows),
        "predicate_brackets": len({e["rows"][0]["predicate"] for e in episodes}),
        "relation_row_reuse": len(relation_keys) - len(set(relation_keys)),
        "cross_identity_leaks": cross_identity,
        "predicate_bracket_mismatches": bracket_mismatches,
        "control_fixed_points": control_fixed,
    }


def run() -> dict[str, Any]:
    engine.CODE_VERSION = CODE_VERSION
    engine.SEED = SEED
    engine.TARGET_EPISODES = TARGET_EPISODES
    engine.MIN_EPISODES = MIN_EPISODES
    engine.CARD = CARD
    engine.RESULTS = RESULTS
    engine.MANIFEST = MANIFEST
    engine.build_disjoint_episodes = build_predicate_routed
    original = engine.run()
    original["provenance"]["driver_code_sha256"] = a114.sha256_file(Path(__file__))
    original["provenance"]["source_131_manifest_sha256"] = a114.sha256_file(SOURCE_131_MANIFEST)
    original["routing"] = {
        "predicate": "exact-address equality only",
        "predicate_similarity_comparisons": 0,
        "participant_read": "256-bit packed XNOR/popcount",
    }
    original["gates"]["G6_integrity_zero"] = (
        original["gates"]["G6_integrity_zero"]
        and original["preflight"]["predicate_bracket_mismatches"] == 0
    )
    original["passed"] = all(original["gates"].values())
    # 엔진의 일반 이름을 132 명세로 바꾼다. 관문 계산은 동일하다.
    original["verdict"] = (
        "132_PREDICATE_ROUTED_BINARY_READ_PASS"
        if original["passed"] else "132_PREDICATE_ROUTED_BINARY_READ_FAIL"
    )
    engine.atomic_json(original, RESULTS)
    return original


if __name__ == "__main__":
    result = run()
    score = result["evaluation"]
    print(f"[132] {result['verdict']}")
    print(
        f"  episodes={result['preflight']['episodes']} "
        f"brackets={result['preflight']['predicate_brackets']} "
        f"queries={score['queries']}"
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
