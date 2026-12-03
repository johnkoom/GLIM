#!/usr/bin/env python3
"""GLIM3 270P: 실제 int8 저차원 잡음제거를 267A와 같은 외부판에서 비교한다."""

from __future__ import annotations

import argparse
import collections
import gc
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_268P_CCTC_FROZEN101_CONSENSUS_EXTERNAL8 as g268
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_270p_int8_lowrank_cctc_fair_external8_results.json")
DIMENSION = 128
SHUFFLE_SEEDS = (270_501, 270_502, 270_503)
METHODS = (
    "순위합",
    "연결상위2_저차원",
    "저차원상위2_연결",
    "연결1_저차원상위2지지",
    "저차원1_연결상위2지지",
)


def unique_max(scores, candidates, positive=False):
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    if len(leaders) != 1 or (positive and maximum <= 0):
        return None
    return leaders[0]


def ranks(scores, candidates):
    return {
        word: sum(scores[other] > scores[word] for other in candidates)
        for word in candidates
    }


def choose(method, connection, lowrank, candidates):
    rc = ranks(connection, candidates)
    rl = ranks(lowrank, candidates)
    tc = unique_max(connection, candidates, positive=True)
    tl = unique_max(lowrank, candidates)
    if method == "순위합":
        return unique_max({word: -(rc[word] + rl[word]) for word in candidates}, candidates)
    if method == "연결상위2_저차원":
        return unique_max(lowrank, [word for word in candidates if rc[word] < 2])
    if method == "저차원상위2_연결":
        selected = unique_max(connection, [word for word in candidates if rl[word] < 2], positive=True)
        return selected if selected is not None else tl
    if method == "연결1_저차원상위2지지":
        return tc if tc is not None and rl[tc] < 2 else tl
    if method == "저차원1_연결상위2지지":
        return tl if tl is not None and rc[tl] < 2 else tc
    raise KeyError(method)


def build_q8_matrix(train_rows):
    frequency = collections.Counter()
    for _digest, sentence in train_rows:
        frequency.update(sentence)
    vocabulary = [
        word for word, _ in frequency.most_common(c06.어휘상한)
        if c06.글몸펴기(word) is not None
    ]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    pair_counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = 0
    for _digest, sentence in train_rows:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                pair_counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total += 1
    rr, cc, vv = [], [], []
    for source, targets in pair_counts.items():
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                rr.append(word_id[source])
                cc.append(word_id[target])
                vv.append(q8_log2_ratio(numerator, denominator))
    matrix = csr_matrix(
        (np.asarray(vv, dtype=np.float32), (rr, cc)),
        shape=(len(vocabulary), len(vocabulary)),
        dtype=np.float32,
    )
    return matrix, vocabulary, word_id, frequency


def int8_lowrank(matrix, dimension=DIMENSION):
    u, singular, vt = svds(
        matrix, k=dimension, which="LM", random_state=270_001
    )
    order = np.argsort(-singular)
    singular = singular[order]
    u = u[:, order]
    vt = vt[order]
    root = np.sqrt(singular, dtype=np.float64)
    left = u.astype(np.float64) * root[None, :]
    right = vt.T.astype(np.float64) * root[None, :]
    left_scale = max(float(np.abs(left).max()), np.finfo(np.float64).eps)
    right_scale = max(float(np.abs(right).max()), np.finfo(np.float64).eps)
    left8 = np.clip(np.rint(left / left_scale * 127), -127, 127).astype(np.int8)
    right8 = np.clip(np.rint(right / right_scale * 127), -127, 127).astype(np.int8)
    del u, singular, vt, left, right
    gc.collect()
    return left8, right8, left_scale, right_scale


def self_test():
    candidates = ["가", "나", "다", "라"]
    connection = {"가": 9, "나": 7, "다": 2, "라": 1}
    lowrank = {"가": 3, "나": 8, "다": 2, "라": 1}
    for method in METHODS:
        chosen = choose(method, connection, lowrank, candidates)
        if chosen is not None and chosen not in candidates:
            raise AssertionError(f"합의법 미완주: {method} -> {chosen}")
    rng = np.random.default_rng(270_001)
    small = csr_matrix(rng.integers(0, 8, size=(64, 64)).astype(np.float32))
    left8, right8, _ls, _rs = int8_lowrank(small, dimension=8)
    if left8.dtype != np.int8 or right8.dtype != np.int8:
        raise AssertionError("작은 SVD가 실제 int8로 닫히지 않았다")
    if left8.shape != (64, 8) or right8.shape != (64, 8):
        raise AssertionError("작은 SVD 형상 불일치")
    return {"methods": len(METHODS), "int8_shapes": [left8.shape, right8.shape]}


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    connection_rows, connection_audit = g268.의미판만들기(
        ext8.read_external8, 266_001, (266_501, 266_502, 266_503), 3_000
    )
    train_rows, _test_rows, split_audit = ext8.read_external8(400_000)
    matrix, vocabulary, word_id, frequency = build_q8_matrix(train_rows)
    nnz = int(matrix.nnz)
    left8, right8, left_scale, right_scale = int8_lowrank(matrix)
    del matrix, train_rows, _test_rows
    gc.collect()

    permutations = {}
    fixed = {}
    for seed in SHUFFLE_SEEDS:
        permutations[seed], fixed[seed] = b253.frequency_matched_permutation(
            vocabulary, frequency, seed
        )

    names = ("연결단독", "저차원단독", *METHODS)
    outcomes = {name: [] for name in names}
    shuffled = {
        str(seed): {method: [] for method in METHODS} for seed in SHUFFLE_SEEDS
    }
    groups = []
    for row in connection_rows:
        candidates = row["candidates"]
        source_id = word_id[row["source"]]
        candidate_ids = np.asarray([word_id[word] for word in candidates], dtype=np.int64)
        low_values = (
            left8[source_id].astype(np.int32)
            @ right8[candidate_ids].T.astype(np.int32)
        )
        low = {word: int(low_values[index]) for index, word in enumerate(candidates)}
        connection = row["semantic"]
        predictions = {
            "연결단독": unique_max(connection, candidates, positive=True),
            "저차원단독": unique_max(low, candidates),
        }
        for method in METHODS:
            predictions[method] = choose(method, connection, low, candidates)
        for name in names:
            outcomes[name].append(int(predictions[name] == row["target"]))

        for seed in SHUFFLE_SEEDS:
            shuffled_values = (
                left8[int(permutations[seed][source_id])].astype(np.int32)
                @ right8[candidate_ids].T.astype(np.int32)
            )
            shuffled_low = {
                word: int(shuffled_values[index]) for index, word in enumerate(candidates)
            }
            for method in METHODS:
                pred = choose(method, connection, shuffled_low, candidates)
                shuffled[str(seed)][method].append(int(pred == row["target"]))
        groups.append(row["sentence_hash"])

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    selected = max(METHODS, key=lambda name: (accuracies[name], -METHODS.index(name)))
    shuffle_accuracies = {
        str(seed): accuracy(shuffled[str(seed)][selected]) for seed in SHUFFLE_SEEDS
    }
    strongest_shuffle = max(shuffle_accuracies, key=shuffle_accuracies.get)
    main_bootstrap = g244.sentence_bootstrap(
        {selected: outcomes[selected], "연결단독": outcomes["연결단독"]},
        groups, selected, "연결단독", 270_700,
    )
    shuffle_name = f"뒤섞기_{strongest_shuffle}"
    shuffle_bootstrap = g244.sentence_bootstrap(
        {selected: outcomes[selected], shuffle_name: shuffled[strongest_shuffle][selected]},
        groups, selected, shuffle_name, 270_701,
    )
    gain_main = accuracies[selected] - accuracies["연결단독"]
    gain_shuffle = accuracies[selected] - shuffle_accuracies[strongest_shuffle]
    expected_bytes = 2 * len(vocabulary) * DIMENSION
    gates = {
        "G1_cctc_exact_reproduction": abs(accuracies["연결단독"] - 49.64401294498382) < 1e-12,
        "G2_actual_int8_storage": (
            left8.dtype == np.int8 and right8.dtype == np.int8
            and left8.nbytes + right8.nbytes == expected_bytes
        ),
        "G3_gain_over_cctc_ge_1pp": gain_main >= 1.0,
        "G4_main_bootstrap_low_gt_zero": main_bootstrap["ci95"][0] > 0,
        "G5_gain_over_shuffle_ge_05pp": gain_shuffle >= 0.5,
        "G6_shuffle_bootstrap_low_gt_zero": shuffle_bootstrap["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_270P_INT8_LOWRANK_CCTC_FAIR_EXTERNAL8_V1",
        "verdict": "GLIM3_270P_INT8_LOWRANK_CCTC_DEVELOPMENT_PASS" if passed else "GLIM3_270P_INT8_LOWRANK_CCTC_DEVELOPMENT_FAIL",
        "split_audit": split_audit,
        "connection_audit": connection_audit,
        "vocabulary": len(vocabulary),
        "q8_nonzero": nnz,
        "queries": len(groups),
        "dimension": DIMENSION,
        "storage": {
            "left_dtype": str(left8.dtype),
            "right_dtype": str(right8.dtype),
            "actual_bytes": left8.nbytes + right8.nbytes,
            "expected_bytes": expected_bytes,
            "left_scale": left_scale,
            "right_scale": right_scale,
        },
        "accuracy_percent": accuracies,
        "selected_method": selected,
        "shuffle_fixed_points": fixed,
        "shuffle_accuracy_percent": shuffle_accuracies,
        "strongest_shuffle_seed": strongest_shuffle,
        "delta_percent_points": {
            "selected_vs_cctc": gain_main,
            "selected_vs_strongest_shuffle": gain_shuffle,
        },
        "bootstrap_vs_cctc": main_bootstrap,
        "bootstrap_vs_shuffle": shuffle_bootstrap,
        "gates": gates,
        "claim_boundary": [
            "float SVD 외부상한 개발판이며 GLIM 학습성과가 아님",
            "외부 9번 독립 재현 전 승격 아님",
            "BPC·자유생성·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, default=list))
        raise SystemExit(0)
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "selected_method": result["selected_method"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
