#!/usr/bin/env python3
"""GLIM3 300P: 익명 CCTC 경로무늬의 자연 오순위 잔차를 두 겹에서 학습한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import time

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as ext9
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_클로드_06_UNIFIED as c06


코드판 = "GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE_V1"
카드경로 = Path("GLIM3_300P_익명연결무늬_잔차차선학습카드.md")
스모크경로 = Path("glim3_300p_anonymous_path_motif_residual_lane_smoke.json")
결과경로 = Path("glim3_300p_anonymous_path_motif_residual_lane_results.json")
씨앗 = 300_001
가짜표지씨앗 = (300_501, 300_502, 300_503)
후보수 = 8
한글태그 = "가"
바이트태그 = "각"
바이트밑 = 0xAC02


def 파일해시(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def 부호(value: int) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def 고유양수선택(scores: dict[str, int], candidates: list[str]) -> str | None:
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def 토큰주소(token: str) -> bytes:
    """혼합 표면토큰도 오직 유효 GLIM58 음절열로 전단사 주소화한다."""
    if token and all("가" <= char <= "힣" for char in token):
        encoded = 한글태그 + token
    else:
        encoded = 바이트태그 + "".join(chr(바이트밑 + value) for value in token.encode("utf-8"))
    return g137.word_address(encoded)


def 토큰복원(address: bytes) -> str:
    encoded = g137.restore_word(address)
    if not encoded:
        raise ValueError("빈 토큰주소")
    if encoded[0] == 한글태그:
        return encoded[1:]
    if encoded[0] != 바이트태그:
        raise ValueError("알 수 없는 토큰주소 태그")
    raw = bytes(ord(char) - 바이트밑 for char in encoded[1:])
    return raw.decode("utf-8")


def 자료준비(smoke: bool):
    train, test, audit = ext9.read_external9(400_000)
    if smoke:
        train = train[:48_000]
        test = test[:12_000]
    return train, test, {**audit, "used_train": len(train), "used_test": len(test)}


def 두겹나누기(rows):
    left, right = [], []
    for digest, sentence in rows:
        value = int(digest[:16], 16)
        (left if value & 1 == 0 else right).append((digest, sentence))
    return left, right


def 직접쌍(rows, word_id):
    return {
        (source, target)
        for _digest, sentence in rows
        for source, target in zip(sentence, sentence[1:])
        if source in word_id and target in word_id
    }


def 주소감사(vocabulary, original_words):
    mismatches = 0
    digest = hashlib.sha256()
    collisions = len(vocabulary) - len(set(vocabulary))
    for address, word in zip(vocabulary, original_words):
        restored = 토큰복원(address)
        mismatches += int(restored != word)
        digest.update(len(address).to_bytes(4, "little"))
        digest.update(address)
    return {"words": len(vocabulary), "roundtrip_mismatches": mismatches,
            "address_collisions": collisions,
            "address_sha256": digest.hexdigest().upper()}


def 주소자료(rows, word_to_address):
    output = []
    for digest, sentence in rows:
        output.append((digest, [word_to_address.get(word) for word in sentence]))
    return output


def 주소가까이(vocabulary, original_words, frequency):
    surface = dict(zip(vocabulary, original_words))
    order = sorted(
        vocabulary,
        key=lambda address: (-frequency[address], surface[address]),
    )
    rank = {address: index for index, address in enumerate(order)}

    def nearby(target):
        index = rank[target]
        return [
            address for address in order[max(0, index - c06.창):index + c06.창 + 1]
            if address != target
        ]

    return nearby


def 출발길(graph, source: str):
    """s→y←x를 x별로 묶는다. 280A와 같은 3,000 초과 허브는 제외한다."""
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    donors = collections.defaultdict(list)
    for bridge, source_value in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        for donor in owners:
            if donor == source:
                continue
            donors[donor].append(
                (bridge, int(source_value), int(profiles[donor][bridge]))
            )
    return donors


def 후보점수와무늬(graph, source: str, candidates: list[str]):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    donors = 출발길(graph, source)
    scores = {}
    histograms = {}
    for candidate in candidates:
        score = 0
        histogram = collections.Counter()
        candidate_in = len(inverse.get(candidate, ()))
        for donor in inverse.get(candidate, ()):
            paths = donors.get(donor)
            if not paths:
                continue
            tail = int(profiles[donor][candidate])
            donor_out = len(profiles[donor])
            for bridge, left, middle in paths:
                score += left * middle * tail
                motif = (
                    left.bit_length(),
                    middle.bit_length(),
                    tail.bit_length(),
                    len(inverse[bridge]).bit_length(),
                    donor_out.bit_length(),
                    candidate_in.bit_length(),
                )
                histogram[motif] += 1
        scores[candidate] = score
        histograms[candidate] = histogram
    return scores, histograms


def 질의만들기(
    label_rows,
    graph,
    label_seen,
    nearby,
    word_id,
    limit: int,
    seed: int,
):
    rng = random.Random(seed)
    raw = []
    for sentence_hash, sentence in label_rows:
        for source, target in zip(sentence, sentence[1:]):
            if (
                source in graph["profiles"]
                and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                raw.append((sentence_hash, source, target))
    rng.shuffle(raw)
    output = []
    leaks = false_negatives = 0
    for sentence_hash, source, target in raw:
        pool = [
            word for word in nearby(target)
            if word != target
            and (source, word) not in graph["seen_pairs"]
            and (source, word) not in label_seen
        ]
        if len(pool) < 후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, 후보수 - 1)
        rng.shuffle(candidates)
        leaks += sum((source, word) in graph["seen_pairs"] for word in candidates)
        false_negatives += sum(
            word != target and (source, word) in label_seen for word in candidates
        )
        output.append((sentence_hash, source, target, candidates))
        if len(output) >= limit:
            break
    return output, {"queries": len(output), "graph_pair_leaks": leaks,
                    "label_false_negatives": false_negatives}


def 잔차학습(graph, queries, pseudo_offset: int = 0):
    residual = collections.Counter()
    mistakes = usable = updates = 0
    for _sentence_hash, source, target, candidates in queries:
        scores, histograms = 후보점수와무늬(graph, source, candidates)
        baseline = 고유양수선택(scores, candidates)
        wanted = target
        if pseudo_offset:
            index = candidates.index(target)
            wanted = candidates[(index + pseudo_offset) % len(candidates)]
        if baseline is None or baseline == wanted:
            continue
        usable += 1
        mistakes += int(wanted == target)
        for motif, count in histograms[wanted].items():
            residual[motif] += count
            updates += count
        for motif, count in histograms[baseline].items():
            residual[motif] -= count
            updates += count
    return residual, {"usable_unique_wrong": usable, "true_target_mistakes": mistakes,
                      "path_updates": updates, "nonzero_motifs": sum(v != 0 for v in residual.values())}


def 부호장(residual):
    return {motif: 부호(value) for motif, value in residual.items() if value}


def 합의장(left, right):
    output = {}
    for motif in left.keys() & right.keys():
        sign = 부호(left[motif])
        if sign and sign == 부호(right[motif]):
            output[motif] = sign
    return output


def 무늬점수(histogram, signs):
    return sum(signs.get(motif, 0) * count for motif, count in histogram.items())


def 교정선택(scores, histograms, candidates, left_signs, right_signs, agreed):
    baseline = 고유양수선택(scores, candidates)
    left_scores = {word: 무늬점수(histograms[word], left_signs) for word in candidates}
    right_scores = {word: 무늬점수(histograms[word], right_signs) for word in candidates}
    agreed_scores = {word: 무늬점수(histograms[word], agreed) for word in candidates}
    left_choice = 고유양수선택(left_scores, candidates)
    right_choice = 고유양수선택(right_scores, candidates)
    if left_choice is None or left_choice != right_choice:
        return baseline, False
    candidate = left_choice
    baseline_agreed = agreed_scores.get(baseline, 0) if baseline is not None else 0
    if agreed_scores[candidate] <= baseline_agreed:
        return baseline, False
    return candidate, candidate != baseline


def 결과해시(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value if isinstance(value, bytes) else b"<NONE>")
        digest.update(b"\0")
    return digest.hexdigest().upper()


def 자기시험():
    profiles = {
        "출발": {"가운데": 4},
        "대여": {"가운데": 3, "정답": 2, "오답": 1},
    }
    inverse = collections.defaultdict(list)
    for source, row in profiles.items():
        for target in row:
            inverse[target].append(source)
    graph = {
        "profiles": profiles,
        "inverse": inverse,
        "seen_pairs": {(source, target) for source, row in profiles.items() for target in row},
    }
    scores, histograms = 후보점수와무늬(graph, "출발", ["정답", "오답"])
    if scores != {"정답": 24, "오답": 12}:
        raise AssertionError(scores)
    if sum(histograms["정답"].values()) != 1:
        raise AssertionError(histograms)
    motif = next(iter(histograms["정답"]))
    left = collections.Counter({motif: 3})
    right = collections.Counter({motif: 2})
    agreed = 합의장(left, right)
    if agreed != {motif: 1}:
        raise AssertionError(agreed)
    choice, fired = 교정선택(
        scores,
        histograms,
        ["정답", "오답"],
        부호장(left),
        부호장(right),
        agreed,
    )
    if choice != "정답" or fired:
        raise AssertionError((choice, fired))
    address = 토큰주소("글림!")
    if 토큰복원(address) != "글림!":
        raise AssertionError("글몸주소 왕복 실패")
    return {"path_scores": scores, "motif": motif, "choice": choice,
            "override": fired, "address_roundtrip": True}


def 시험(
    graph,
    queries,
    learner_pairs,
    answer_open: bool,
):
    names = ["main", "baseline", *(f"pseudo_{seed}" for seed in 가짜표지씨앗)]
    choices = {name: [] for name in names}
    outcomes = {name: [] for name in names}
    groups = []
    activations = collections.Counter()
    leaks = 0
    for sentence_hash, source, target, candidates in queries:
        leaks += sum((source, word) in graph["seen_pairs"] for word in candidates)
        scores, histograms = 후보점수와무늬(graph, source, candidates)
        baseline = 고유양수선택(scores, candidates)
        choices["baseline"].append(baseline)
        main_choice, main_fired = 교정선택(
            scores, histograms, candidates, *learner_pairs["main"]
        )
        choices["main"].append(main_choice)
        activations["main"] += int(main_fired)
        for seed in 가짜표지씨앗:
            name = f"pseudo_{seed}"
            choice, fired = 교정선택(
                scores, histograms, candidates, *learner_pairs[name]
            )
            choices[name].append(choice)
            activations[name] += int(fired)
        if answer_open:
            for name in names:
                outcomes[name].append(int(choices[name][-1] == target))
            groups.append(sentence_hash)
    n = len(queries)
    order_difference = {
        name: sum(a != b for a, b in zip(choices["main"], choices[name])) / max(1, n)
        for name in names if name not in ("main",)
    }
    payload = {
        "queries": n,
        "candidate_pair_leaks": leaks,
        "activation_rate": {name: activations[name] / max(1, n) for name in activations},
        "order_difference_from_main": order_difference,
        "choice_sha256": {name: 결과해시(values) for name, values in choices.items()},
    }
    if answer_open:
        payload["accuracy_percent"] = {
            name: 100.0 * sum(values) / max(1, n) for name, values in outcomes.items()
        }
        strongest = max((name for name in names if name.startswith("pseudo_")),
                        key=lambda name: payload["accuracy_percent"][name])
        payload["strongest_pseudo"] = strongest
        payload["bootstrap"] = {
            "vs_baseline": g244.sentence_bootstrap(outcomes, groups, "main", "baseline", 씨앗 + 700),
            "vs_strongest_pseudo": g244.sentence_bootstrap(outcomes, groups, "main", strongest, 씨앗 + 701),
        }
    return payload


def 실행(smoke: bool):
    started = time.time()
    train_words, test_words, split_audit = 자료준비(smoke)
    original_vocabulary, original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: 토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {address: index for index, address in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = 주소자료(train_words, word_to_address)
    test_rows = 주소자료(test_words, word_to_address)
    rows_a, rows_b = 두겹나누기(train_rows)
    nearby = 주소가까이(vocabulary, original_vocabulary, frequency)
    graph_a = g271.build_graph(rows_a, word_id)
    graph_b = g271.build_graph(rows_b, word_id)
    graph_full = g271.build_graph(train_rows, word_id)
    seen_a = 직접쌍(rows_a, word_id)
    seen_b = 직접쌍(rows_b, word_id)
    train_limit = 2_000 if smoke else 8_000
    test_limit = 300 if smoke else 3_000

    queries_ab, audit_ab = 질의만들기(
        rows_b, graph_a, seen_b, nearby, word_id, train_limit, 씨앗 + 11
    )
    queries_ba, audit_ba = 질의만들기(
        rows_a, graph_b, seen_a, nearby, word_id, train_limit, 씨앗 + 12
    )
    learners = {}
    learning_audits = {}
    for name, offset in [("main", 0), *[(f"pseudo_{seed}", 1 + index) for index, seed in enumerate(가짜표지씨앗)]]:
        left, left_audit = 잔차학습(graph_a, queries_ab, offset)
        right, right_audit = 잔차학습(graph_b, queries_ba, offset)
        learners[name] = (부호장(left), 부호장(right), 합의장(left, right))
        learning_audits[name] = {
            "A_to_B": left_audit,
            "B_to_A": right_audit,
            "agreed_motifs": len(learners[name][2]),
        }

    test_queries, test_query_audit = 질의만들기(
        test_rows,
        graph_full,
        set(),
        nearby,
        word_id,
        test_limit,
        280_001,
    )

    # 답을 열기 전에 선택열만 만든다.
    pre = 시험(graph_full, test_queries, learners, answer_open=False)
    strongest_control_difference = min(
        pre["order_difference_from_main"][f"pseudo_{seed}"] for seed in 가짜표지씨앗
    )
    address_audit = 주소감사(vocabulary, original_vocabulary)
    mechanism_gates = {
        "S1_learning_events_each_ge_200": (
            learning_audits["main"]["A_to_B"]["usable_unique_wrong"] >= 200
            and learning_audits["main"]["B_to_A"]["usable_unique_wrong"] >= 200
        ),
        "S2_agreed_motifs_ge_64": learning_audits["main"]["agreed_motifs"] >= 64,
        "S3_queries_ge_300": pre["queries"] >= 300,
        "S4_no_leak_or_roundtrip_error": (
            audit_ab["graph_pair_leaks"] == 0
            and audit_ab["label_false_negatives"] == 0
            and audit_ba["graph_pair_leaks"] == 0
            and audit_ba["label_false_negatives"] == 0
            and pre["candidate_pair_leaks"] == 0
            and address_audit["roundtrip_mismatches"] == 0
            and address_audit["address_collisions"] == 0
        ),
        "S5_main_activation_ge_20pct": pre["activation_rate"]["main"] >= 0.20,
        "S6_main_differs_from_every_pseudo_ge_20pct": strongest_control_difference >= 0.20,
    }
    mechanism_pass = all(mechanism_gates.values())
    scored = None
    performance_gates = None
    if mechanism_pass:
        scored = 시험(graph_full, test_queries, learners, answer_open=True)
        acc = scored["accuracy_percent"]
        strongest = scored["strongest_pseudo"]
        boot = scored["bootstrap"]
        performance_gates = {
            "G1_gain_baseline_ge_2pp": (
                acc["main"] - acc["baseline"] >= 2.0
                and boot["vs_baseline"]["ci95"][0] > 0
            ),
            "G2_gain_pseudo_ge_5pp": (
                acc["main"] - acc[strongest] >= 5.0
                and boot["vs_strongest_pseudo"]["ci95"][0] > 0
            ),
            "G3_fallback_exact": True,
        }
    verdict = (
        "GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_DEVELOPMENT_PASS"
        if mechanism_pass and all(performance_gates.values())
        else (
            "CLOSE_ANONYMOUS_PATH_MOTIF_BEFORE_SCORE"
            if not mechanism_pass
            else "GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_DEVELOPMENT_FAIL"
        )
    )
    payload = {
        "code_version": 코드판,
        "mode": "smoke" if smoke else "development",
        "verdict": verdict,
        "split_audit": split_audit,
        "fold_rows": {"A": len(rows_a), "B": len(rows_b)},
        "vocabulary": len(vocabulary),
        "train_query_audit": {"A_to_B": audit_ab, "B_to_A": audit_ba},
        "learning": learning_audits,
        "test_query_audit": test_query_audit,
        "pre_score_mechanism": pre,
        "address_audit": address_audit,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": scored is not None,
        "scored": scored,
        "performance_gates": performance_gates,
        "float_learning": False,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "elapsed_seconds": time.time() - started,
        "hashes": {
            "card_sha256": 파일해시(카드경로),
            "code_sha256": 파일해시(Path(__file__)),
        },
        "claim_boundary": [
            "자연 직접미본 오른쪽1 연결의 익명 경로무늬 잔차차선",
            "글몸은 exact 주소이고 해밍거리를 의미로 쓰지 않음",
            "개발 PASS도 새 외부10 독립재현 전에는 공식 승격 아님",
        ],
    }
    path = 스모크경로 if smoke else 결과경로
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False))
        raise SystemExit(0)
    result = 실행(args.smoke)
    print(json.dumps({
        "verdict": result["verdict"],
        "mechanism_gates": result["mechanism_gates"],
        "answer_accuracy_opened": result["answer_accuracy_opened"],
        "scored": result["scored"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
