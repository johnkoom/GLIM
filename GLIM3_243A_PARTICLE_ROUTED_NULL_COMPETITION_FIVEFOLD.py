#!/usr/bin/env python3
"""GLIM3 243A: 조사 표지로 배차한 비중첩 주어·공란 경쟁 전문가."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import GLIM3_242A_NULL_COMPETITION_TRANSITION_FIVEFOLD as g242


CODE_VERSION = "GLIM3_243A_PARTICLE_ROUTED_NULL_COMPETITION_V1"
SMOKE = Path("glim3_243a_particle_routed_null_competition_smoke.json")
RESULTS = Path("glim3_243a_particle_routed_null_competition_fivefold_results.json")
RANDOM_ROUTE_SEEDS = tuple(243_300 + i for i in range(8))


def particle_lane(row) -> int:
    particles = set()
    for option_features in row[5][1:]:
        full_trace_key = option_features[1][1]
        particles.add(full_trace_key[2])
    has_topic = bool(particles & {"은", "는"})
    has_subject = bool(particles & {"이", "가"})
    if has_topic and not has_subject:
        return 0
    if has_subject and not has_topic:
        return 1
    return 2


def random_lane(row, seed: int) -> int:
    raw = (str(seed) + "\x1f" + "\x1f".join(map(str, row[8]))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 3


def train_routed(examples, route, override=None):
    weights = [{}, {}, {}]
    mistakes = saturation = 0
    for row in examples:
        lane = route(row)
        option_features = row[4]
        gold = row[7] if override is None else override.get(row[8], row[7])
        predicted = g242.choose(option_features, weights[lane])
        if predicted == gold:
            continue
        mistakes += 1
        saturation += g242.change(weights[lane], option_features[gold], +1)
        saturation += g242.change(weights[lane], option_features[predicted], -1)
    return weights, mistakes, saturation


def predict_routed(cases, examples, weights, route):
    output = [set() for _ in cases]
    for row in examples:
        selected = g242.choose(row[4], weights[route(row)])
        if selected:
            output[row[1]].add((row[2], row[3][selected]))
    return output


def run(smoke: bool):
    p_ledgers, s_ledgers, p_audit, s_audit = g242.train_base_ledgers(smoke)
    cases_by_fold, examples_by_fold, case_audit = g242.build_examples(smoke, p_ledgers)
    folds = []
    all_cases = []
    all_main = []
    all_global = []
    all_serial = []
    all_rotated = []
    for fold in range(5):
        train_examples = sorted((row for source in range(5) if source != fold for row in examples_by_fold[source]), key=lambda row: row[0])
        test_examples = examples_by_fold[fold]
        cases = cases_by_fold[fold]

        weights, mistakes, saturation = train_routed(train_examples, particle_lane)
        main = predict_routed(cases, test_examples, weights, particle_lane)
        global_weights, _global_mistakes, global_saturation = g242.train(train_examples, 4)
        global_pred = g242.predict(cases, test_examples, global_weights, 4)
        serial = g242.predict_serial(cases, test_examples, s_ledgers[fold])
        rotated = g242.rotated_predictions(cases, main)

        random_scores = []
        for seed in RANDOM_ROUTE_SEEDS:
            route = lambda row, seed=seed + fold * 100: random_lane(row, seed)
            random_weights, _m, _s = train_routed(train_examples, route)
            random_scores.append(g242.score_cases(cases, predict_routed(cases, test_examples, random_weights, route))["f1"])
        random_scores.sort()
        random_p95 = random_scores[int(0.95 * (len(random_scores) - 1))]

        shuffle_scores = []
        for seed in g242.SHUFFLE_SEEDS:
            override = g242.shuffled_override(train_examples, seed + fold * 100)
            shuffled_weights, _m, _s = train_routed(train_examples, particle_lane, override)
            shuffle_scores.append(g242.score_cases(cases, predict_routed(cases, test_examples, shuffled_weights, particle_lane))["f1"])
        shuffle_scores.sort()
        shuffle_p95 = shuffle_scores[int(0.95 * (len(shuffle_scores) - 1))]

        main_score = g242.score_cases(cases, main)
        global_score = g242.score_cases(cases, global_pred)
        serial_score = g242.score_cases(cases, serial)
        size = g242.packed_size(p_ledgers[fold], 4) + sum(g242.packed_size(lane_weights, 2) for lane_weights in weights)
        counts = Counter(particle_lane(row) for row in test_examples)
        folds.append({
            "fold": fold,
            "main": main_score,
            "global_242": global_score,
            "serial_239": serial_score,
            "rotated": g242.score_cases(cases, rotated),
            "random_route_p95_f1": random_p95,
            "shuffle_p95_f1": shuffle_p95,
            "delta_global_f1": main_score["f1"] - global_score["f1"],
            "delta_serial_f1": main_score["f1"] - serial_score["f1"],
            "delta_random_f1": main_score["f1"] - random_p95,
            "delta_shuffle_f1": main_score["f1"] - shuffle_p95,
            "lane_examples": {"은는": counts[0], "이가": counts[1], "혼합": counts[2]},
            "mistakes": mistakes,
            "saturation": saturation + global_saturation,
            "combined_logical_bytes": size,
        })
        all_cases.extend(cases)
        all_main.extend(main)
        all_global.extend(global_pred)
        all_serial.extend(serial)
        all_rotated.extend(rotated)

    aggregate = {
        "main": g242.score_cases(all_cases, all_main),
        "global_242": g242.score_cases(all_cases, all_global),
        "serial_239": g242.score_cases(all_cases, all_serial),
        "rotated": g242.score_cases(all_cases, all_rotated),
    }
    aggregate["delta_global_f1"] = aggregate["main"]["f1"] - aggregate["global_242"]["f1"]
    aggregate["delta_serial_f1"] = aggregate["main"]["f1"] - aggregate["serial_239"]["f1"]
    aggregate["delta_rotated_f1"] = aggregate["main"]["f1"] - aggregate["rotated"]["f1"]
    aggregate["bootstrap_global"] = g242.paired_bootstrap(all_cases, all_main, all_global, seed=243_777)
    gates = {
        "G1_integrity": p_audit.get("address_collisions", 0) == 0 and p_audit.get("inverse_errors", 0) == 0 and s_audit.get("address_collisions", 0) == 0 and s_audit.get("inverse_mismatches", 0) == 0 and s_audit.get("future_leaks", 0) == 0,
        "G2_sample": all(row["main"]["gold_events"] >= (1 if smoke else 1000) and row["main"]["predicted_events"] >= (1 if smoke else 500) for row in folds),
        "G3_absolute": all(row["main"]["precision"] >= 0.45 and row["main"]["recall"] >= 0.30 and row["main"]["f1"] >= 0.38 for row in folds),
        "G4_all_global": all(row["delta_global_f1"] > 0 for row in folds),
        "G5_deltas": aggregate["delta_global_f1"] >= 0.05 and aggregate["delta_serial_f1"] >= 0.07,
        "G6_bootstrap": aggregate["bootstrap_global"]["ci95_low"] >= 0.03,
        "G7_random_route": all(row["delta_random_f1"] >= 0.03 for row in folds),
        "G8_shuffle": all(row["delta_shuffle_f1"] >= 0.10 for row in folds),
        "G9_rotation": aggregate["delta_rotated_f1"] >= 0.30,
        "G10_storage": all(row["combined_logical_bytes"] <= 8 * 1024 * 1024 and row["saturation"] == 0 for row in folds),
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(row["main"]["gold_events"] > 0 for row in folds)}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_particle_routed_competition",
        "case_audit": case_audit,
        "folds": folds,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_243A_PARTICLE_ROUTED_COMPETITION_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 자연 술어별 조사표지 무학습 배차와 국소 정수 후보·공란 경쟁",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    g242.atomic_json(payload, path)
    print(json.dumps({"verdict": payload["verdict"], "aggregate": payload["aggregate"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
