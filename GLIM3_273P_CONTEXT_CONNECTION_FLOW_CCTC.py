#!/usr/bin/env python3
"""GLIM3 273P: 문맥 Q8 연결행을 우측이동 상태로 합쳐 무손실 읽기한다."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_클로드_06_UNIFIED as c06


RESULTS = Path("glim3_273p_context_connection_flow_cctc_results.json")
CONTROL_SEEDS = (273_501, 273_502, 273_503)


def flow_state(words, profiles):
    state = {}
    prior_contributed = False
    for index, word in enumerate(words):
        state = {key: value >> 1 for key, value in state.items() if value >> 1}
        profile = profiles.get(word)
        if profile:
            if index < len(words) - 1:
                prior_contributed = True
            for key, value in profile.items():
                state[key] = state.get(key, 0) + value
    return state, prior_contributed


def score_state(state, source, candidates, graph):
    # 후보가 8개뿐이므로 전체 대여자장을 먼저 훑지 않는다. 후보로 실제 이어지는
    # 대여자만 거꾸로 찾아 같은 희소내적을 계산한다. 식은 같고 실행량만 줄어든다.
    scores = {}
    for candidate in candidates:
        value = 0
        for donor in graph["inverse"].get(candidate, ()):
            if donor == source:
                continue
            similarity = 0
            for bridge, donor_value in graph["profiles"][donor].items():
                query_value = state.get(bridge, 0)
                if query_value and len(graph["inverse"].get(bridge, ())) <= 3_000:
                    similarity += query_value * donor_value
            if similarity > 0:
                value += similarity * graph["profiles"][donor][candidate]
        scores[candidate] = value
    return scores


def test_queries_with_history(rows, graph, nearby, word_id, seed):
    rng = random.Random(seed)
    queries = []
    for sentence_hash, sentence in rows:
        for position, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in graph["profiles"]
            if registered and (source, target) in graph["seen_pairs"]:
                continue
            history = tuple(sentence[:position])
            queries.append((sentence_hash, source, target, registered, history))
    rng.shuffle(queries)
    queries = queries[:3_000]
    output = []
    for sentence_hash, source, target, registered, history in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        if registered:
            output.append({
                "sentence_hash": sentence_hash,
                "source": source,
                "target": target,
                "history": history,
                "candidates": candidates,
            })
    return output


def history_derangements(rows, seed):
    bins = collections.defaultdict(list)
    for index, row in enumerate(rows):
        bins[len(row["history"])].append(index)
    rng = random.Random(seed)
    mapping = list(range(len(rows)))
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) == 1:
            fixed += 1
            continue
        for position, index in enumerate(members):
            mapping[index] = members[(position + 1) % len(members)]
    return mapping, fixed


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def self_test():
    profiles = {"가": {"길": 8}, "나": {"길": 4, "물": 6}}
    state, active = flow_state(("가", "나"), profiles)
    if not active or state != {"길": 8, "물": 6}:
        raise AssertionError((state, active))
    state2, active2 = flow_state(("없는", "나"), profiles)
    if active2 or state2 != profiles["나"]:
        raise AssertionError((state2, active2))
    return {"state": state, "prior_active": active}


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    rows = test_queries_with_history(test_rows, graph, nearby, word_id, 266_001)
    mappings = {}
    fixed = {}
    for seed in CONTROL_SEEDS:
        mappings[seed], fixed[seed] = history_derangements(rows, seed)

    outcomes = {"기준": [], "문맥연결흐름": []}
    controls = {str(seed): [] for seed in CONTROL_SEEDS}
    active = []
    groups = []
    for index, row in enumerate(rows):
        current_state, _ = flow_state((row["source"],), graph["profiles"])
        base = score_state(
            current_state, row["source"], row["candidates"], graph
        )
        context_state, prior_active = flow_state(
            (*row["history"], row["source"]), graph["profiles"]
        )
        main = score_state(
            context_state, row["source"], row["candidates"], graph
        )
        outcomes["기준"].append(
            int(g271.unique_positive(base, row["candidates"]) == row["target"])
        )
        outcomes["문맥연결흐름"].append(
            int(g271.unique_positive(main, row["candidates"]) == row["target"])
        )
        active.append(prior_active)
        for seed in CONTROL_SEEDS:
            wrong_history = rows[mappings[seed][index]]["history"]
            control_state, _ = flow_state(
                (*wrong_history, row["source"]), graph["profiles"]
            )
            control = score_state(
                control_state, row["source"], row["candidates"], graph
            )
            controls[str(seed)].append(
                int(g271.unique_positive(control, row["candidates"]) == row["target"])
            )
        groups.append(row["sentence_hash"])

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    active_indices = [index for index, value in enumerate(active) if value]
    active_accuracy = {
        name: 100.0 * sum(values[index] for index in active_indices) / len(active_indices)
        for name, values in outcomes.items()
    }
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "문맥연결흐름", "기준", 273_700
    )
    control_name = f"문맥뒤섞기_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"문맥연결흐름": outcomes["문맥연결흐름"], control_name: controls[strongest_control]},
        groups, "문맥연결흐름", control_name, 273_701,
    )
    gain_base = accuracies["문맥연결흐름"] - accuracies["기준"]
    gain_active = active_accuracy["문맥연결흐름"] - active_accuracy["기준"]
    gain_control = accuracies["문맥연결흐름"] - control_accuracy[strongest_control]
    active_rate = len(active_indices) / len(rows)
    gates = {
        "G1_base_exact_reproduction": abs(accuracies["기준"] - 49.64401294498382) < 1e-12,
        "G2_context_activation_ge_50pct": active_rate >= 0.50,
        "G3_overall_gain_ge_1pp": gain_base >= 1.0,
        "G4_active_gain_ge_15pp": gain_active >= 1.5,
        "G5_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G6_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G7_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_273P_CONTEXT_CONNECTION_FLOW_CCTC_V1",
        "verdict": "GLIM3_273P_CONTEXT_CONNECTION_FLOW_DEVELOPMENT_PASS" if passed else "GLIM3_273P_CONTEXT_CONNECTION_FLOW_DEVELOPMENT_FAIL",
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(rows),
        "accuracy_percent": accuracies,
        "active": {
            "queries": len(active_indices), "rate": active_rate,
            "accuracy_percent": active_accuracy,
        },
        "control_fixed_points": fixed,
        "control_accuracy_percent": control_accuracy,
        "strongest_control_seed": strongest_control,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "active_main_vs_base": gain_active,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "gates": gates,
        "claim_boundary": [
            "외부8 개발판의 Q8 문맥연결흐름 상태",
            "외부9 독립 재현 전 승격 아님",
            "학습파라미터·자유생성·101·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False))
        raise SystemExit(0)
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "active": result["active"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
