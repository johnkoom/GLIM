#!/usr/bin/env python3
"""GLIM3 280A: 전 후보 직접미본 후보판에서 CCTC를 외부9로 독립 등록한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as ext9
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_클로드_06_UNIFIED as c06


RESULTS = Path("glim3_280a_all_candidate_strict_unseen_external9_results.json")
QUERY_SEED = 280_001
SHUFFLE_SEEDS = (280_501, 280_502, 280_503)
QUERY_LIMIT = 3_000


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext9.read_external9(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    seen_pairs = graph["seen_pairs"]

    profile_words = list(profiles)
    permutations = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(
            profile_words, frequency, seed
        )
        permutations[seed] = {
            word: profile_words[int(indices[index])]
            for index, word in enumerate(profile_words)
        }
        fixed_points[str(seed)] = fixed

    def top_neighbors(source):
        return tuple(
            word for word, _value
            in graph["shared_dots"](source).most_common(c06.이웃수)
        )

    def top_scores(source, candidates, weighted):
        dots = graph["shared_dots"](source)
        scores = collections.Counter()
        for donor in top_neighbors(source):
            for candidate in candidates:
                value = profiles[donor].get(candidate, 0)
                scores[candidate] += (dots[donor] if weighted else 1) * value
        return {candidate: scores[candidate] for candidate in candidates}

    def all_scores(source, candidates, weighted=True, permutation=None):
        dots = graph["shared_dots"](source)
        if permutation is not None:
            dots = {permutation[word]: value for word, value in dots.items()}
        scores = {}
        for candidate in candidates:
            value = 0
            for donor in inverse.get(candidate, ()):
                similarity = dots.get(donor, 0)
                if similarity > 0:
                    value += (similarity if weighted else 1) * profiles[donor][candidate]
            scores[candidate] = value
        return scores

    rng = random.Random(QUERY_SEED)
    queries = []
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if (
                source in profiles
                and target in word_id
                and (source, target) not in seen_pairs
            ):
                queries.append((sentence_hash, source, target))
    rng.shuffle(queries)
    queries = queries[:QUERY_LIMIT]

    arms = [
        "상위32무가중", "무손실겹다리", "상위32가중", "모든다리무가중",
        *(f"가운데가중뒤섞기_{seed}" for seed in SHUFFLE_SEEDS), "빈도",
    ]
    outcomes = {arm: [] for arm in arms}
    groups = []
    skipped = candidate_leaks = endpoint_echoes = order_changes = 0

    for sentence_hash, source, target in queries:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in seen_pairs
        ]
        if len(pool) < c06.후보수 - 1:
            skipped += 1
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        candidate_leaks += sum((source, word) in seen_pairs for word in candidates)
        endpoint_echoes += sum(
            profiles.get(source, {}).get(word, 0) > 0 for word in candidates
        )

        baseline = top_scores(source, candidates, weighted=False)
        main = all_scores(source, candidates, weighted=True)
        scores = {
            "상위32무가중": baseline,
            "무손실겹다리": main,
            "상위32가중": top_scores(source, candidates, weighted=True),
            "모든다리무가중": all_scores(source, candidates, weighted=False),
            "빈도": {word: frequency[word] for word in candidates},
        }
        for seed in SHUFFLE_SEEDS:
            scores[f"가운데가중뒤섞기_{seed}"] = all_scores(
                source, candidates, weighted=True,
                permutation=permutations[seed],
            )
        order_changes += int(
            tuple(sorted(candidates, key=lambda word: (-main[word], word)))
            != tuple(sorted(candidates, key=lambda word: (-baseline[word], word)))
        )
        for arm in arms:
            outcomes[arm].append(
                int(g271.unique_positive(scores[arm], candidates) == target)
            )
        groups.append(sentence_hash)

    if candidate_leaks or endpoint_echoes:
        raise AssertionError((candidate_leaks, endpoint_echoes))
    accuracies = {arm: accuracy(values) for arm, values in outcomes.items()}
    shuffle_arms = [f"가운데가중뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    strongest_shuffle = max(shuffle_arms, key=accuracies.get)
    controls = (
        "상위32무가중", "상위32가중", "모든다리무가중", strongest_shuffle
    )
    bootstrap = {
        control: g244.sentence_bootstrap(
            outcomes, groups, "무손실겹다리", control, 280_700 + index
        )
        for index, control in enumerate(controls)
    }
    deltas = {
        "vs_top32_unweighted": accuracies["무손실겹다리"] - accuracies["상위32무가중"],
        "vs_top32_weighted": accuracies["무손실겹다리"] - accuracies["상위32가중"],
        "vs_all_unweighted": accuracies["무손실겹다리"] - accuracies["모든다리무가중"],
        "vs_strongest_shuffle": accuracies["무손실겹다리"] - accuracies[strongest_shuffle],
    }
    gates = {
        "G1_split_and_candidate_leak_zero": (
            split_audit["exact_train_test_overlap"] == 0
            and split_audit["exact_prior_overlap"] == 0
            and candidate_leaks == 0 and endpoint_echoes == 0
        ),
        "G2_registered_queries_ge_1200": len(groups) >= 1_200,
        "G3_vs_top32_unweighted_ge_3pp": deltas["vs_top32_unweighted"] >= 3.0,
        "G4_exact_controls": (
            deltas["vs_top32_weighted"] >= 2.0
            and deltas["vs_all_unweighted"] >= 3.0
        ),
        "G5_vs_shuffle_ge_10pp": deltas["vs_strongest_shuffle"] >= 10.0,
        "G6_all_bootstrap_lows_gt_zero": all(
            item["ci95"][0] > 0 for item in bootstrap.values()
        ),
        "G7_order_change_rate_ge_20pct": order_changes / len(groups) >= 0.20,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_280A_ALL_CANDIDATE_STRICT_UNSEEN_EXTERNAL9_V1",
        "verdict": (
            "GLIM3_280A_ALL_CANDIDATE_STRICT_UNSEEN_INDEPENDENT_PASS"
            if passed else "GLIM3_280A_ALL_CANDIDATE_STRICT_UNSEEN_INDEPENDENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries_considered": len(queries),
        "queries": len(groups),
        "candidate_pool_skipped": skipped,
        "candidate_pair_leaks": candidate_leaks,
        "endpoint_echoes": endpoint_echoes,
        "accuracy_percent": accuracies,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": deltas,
        "bootstrap": bootstrap,
        "order_change_rate": order_changes / len(groups),
        "shuffle_fixed_points": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "전 후보 직접미본 외부9 후보판의 연결선택",
            "후보판 변경 전 276A 절대점수와 직접 비교 금지",
            "자유생성·101·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "queries": result["queries"],
        "accuracy_percent": result["accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "order_change_rate": result["order_change_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
