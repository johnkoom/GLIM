#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 321Q: 검증된 무손실 겹다리의 자료 규모 법칙을 잰다."""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
카드 = Path("GLIM3_321Q_무손실겹다리_자료규모법칙카드.md")
연기결과 = Path("glim3_321q_actual_type_smoke_results.json")
직접결과 = Path("glim3_321q_cctc_data_scale_direct_results.json")

씨앗 = 321_001
어휘상한 = 30_000
후보수 = 8
빈도이웃폭 = 60
다리열상한 = 3_000
뒤섞기씨앗 = (321_101, 321_102, 321_103)


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 자연문읽기(limit: int):
    """원시 파일에서 실제 시험과 같은 문자열·목록 자료형을 만든다."""
    rows = []
    seen = set()
    duplicates = 0
    raw_lines = 0
    bytes_read = 0
    with 말뭉치.open("rb") as handle:
        while len(rows) < limit:
            raw = handle.readline()
            if not raw:
                break
            bytes_read += len(raw)
            raw_lines += 1
            line = raw.decode("utf-8", "ignore").strip()
            if len(line) < 10:
                continue
            words = [
                "".join(char for char in token if "가" <= char <= "힣")
                for token in line.split()
            ]
            words = [word for word in words if word]
            if len(words) < 2:
                continue
            normalized = " ".join(words)
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            rows.append((digest, words))
    split = int(len(rows) * 0.8)
    return rows[:split], rows[split:], {
        "raw_lines": raw_lines,
        "unique_rows": len(rows),
        "duplicates_removed": duplicates,
        "bytes_read": bytes_read,
        "file_bytes": 말뭉치.stat().st_size,
        "raw_fraction": bytes_read / 말뭉치.stat().st_size,
        "train": split,
        "test": len(rows) - split,
        "exact_train_test_overlap": 0,
    }


def 고정어휘(train):
    frequency = collections.Counter(
        word for _digest, sentence in train for word in sentence
    )
    words = [word for word, _count in frequency.most_common(어휘상한)]
    ids = {word: index for index, word in enumerate(words)}
    addresses = [g137.word_address(word) for word in words]
    if not all(
        g137.restore_word(address) == word
        for word, address in zip(words, addresses)
    ):
        raise AssertionError("GLIM 낱말주소 왕복 실패")
    return words, ids, addresses, frequency


def 그래프만들기(train, words, ids):
    """압축하지 않은 Q8 양의 PPMI 연결장과 CCTC 계산기를 만든다."""
    pair_counts = collections.Counter()
    row_sum = np.zeros(len(words), dtype=np.int64)
    incoming = np.zeros(len(words), dtype=np.int64)
    scale_frequency = collections.Counter()
    total_pairs = 0
    for _digest, sentence in train:
        scale_frequency.update(word for word in sentence if word in ids)
        for source, target in zip(sentence, sentence[1:]):
            sid = ids.get(source)
            tid = ids.get(target)
            if sid is None or tid is None:
                continue
            pair_counts[(sid, tid)] += 1
            row_sum[sid] += 1
            incoming[tid] += 1
            total_pairs += 1

    profiles = [dict() for _ in words]
    inverse = [list() for _ in words]
    for (source, target), count in pair_counts.items():
        numerator = int(count) * total_pairs
        denominator = int(row_sum[source]) * int(incoming[target])
        if numerator <= denominator:
            continue
        value = q8_log2_ratio(numerator, denominator)
        if value > 0:
            profiles[source][target] = value
            inverse[target].append(source)

    eligible = np.asarray(
        [0 < len(column) <= 다리열상한 for column in inverse], dtype=np.bool_
    )

    @functools.lru_cache(maxsize=None)
    def shared_dots(source: int):
        dots = collections.Counter()
        for bridge, source_value in profiles[source].items():
            if not eligible[bridge]:
                continue
            for donor in inverse[bridge]:
                if donor != source:
                    dots[donor] += source_value * profiles[donor][bridge]
        return dots

    return {
        "profiles": profiles,
        "inverse": inverse,
        "seen": set(pair_counts),
        "shared_dots": shared_dots,
        "frequency": scale_frequency,
        "positive_edges": sum(len(row) for row in profiles),
        "eligible_bridges": int(eligible.sum()),
        "total_pairs": total_pairs,
    }


def 고유양의선택(values):
    maximum = max(values)
    leaders = [index for index, value in enumerate(values) if value == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else -1


def 주력점수(graph, source: int, candidates, donor_mapping=None):
    dots = graph["shared_dots"](source)
    if donor_mapping is not None:
        dots = collections.Counter(
            {int(donor_mapping[donor]): value for donor, value in dots.items()}
        )
    scores = []
    for target in candidates:
        value = 0
        for donor in graph["inverse"][target]:
            similarity = dots.get(donor, 0)
            if similarity:
                value += similarity * graph["profiles"][donor][target]
        scores.append(int(value))
    return scores


def 상위32점수(graph, source: int, candidates):
    donors = graph["shared_dots"](source).most_common(32)
    scores = []
    for target in candidates:
        scores.append(
            sum(graph["profiles"][donor].get(target, 0) for donor, _ in donors)
        )
    return scores


def 빈도맞춤뒤섞기(words, full_frequency, active_profiles, seed):
    """낱말 빈도 크기는 보존하고 가운데 대여자 정체성만 깨뜨린다."""
    bins = collections.defaultdict(list)
    for index, row in enumerate(active_profiles):
        if row:
            bins[int(full_frequency[words[index]]).bit_length()].append(index)
    mapping = np.arange(len(words), dtype=np.int32)
    rng = random.Random(seed)
    fixed = 0
    for members in bins.values():
        if len(members) < 2:
            fixed += len(members)
            continue
        shuffled = members[:]
        rng.shuffle(shuffled)
        for position, source in enumerate(members):
            mapping[source] = shuffled[(position + 1) % len(shuffled)]
    return mapping, fixed


def 고정문항(test, words, ids, frequency, full_graph, limit):
    """가장 큰 학습판에서도 직접쌍이 없는 동일 문항을 한 번만 만든다."""
    frequency_order = sorted(words, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}
    eligible = []
    for digest, sentence in test:
        for source, target in zip(sentence, sentence[1:]):
            sid = ids.get(source)
            tid = ids.get(target)
            if sid is None or tid is None:
                continue
            if not full_graph["profiles"][sid] or (sid, tid) in full_graph["seen"]:
                continue
            center = rank[target]
            pool = [
                word
                for word in frequency_order[
                    max(0, center - 빈도이웃폭): center + 빈도이웃폭 + 1
                ]
                if word != target and (sid, ids[word]) not in full_graph["seen"]
            ]
            if len(pool) >= 후보수 - 1:
                eligible.append((digest, source, target, pool))

    rng = random.Random(씨앗 + 10)
    rng.shuffle(eligible)
    queries = []
    for digest, source, target, pool in eligible[:limit]:
        candidates = [target] + rng.sample(pool, 후보수 - 1)
        rng.shuffle(candidates)
        candidate_ids = [ids[word] for word in candidates]
        sid = ids[source]
        if any((sid, candidate) in full_graph["seen"] for candidate in candidate_ids):
            raise AssertionError("고정 문항 직접쌍 누출")
        queries.append({
            "group": digest,
            "source": sid,
            "candidates": candidate_ids,
            "answer": candidates.index(target),
        })
    return queries, len(eligible)


def 규모평가(graph, queries, mappings):
    names = ["주력", "상위32"] + [f"뒤섞기{i + 1}" for i in range(3)]
    hits = {name: [] for name in names}
    choices = {name: [] for name in names}
    for query in queries:
        source = query["source"]
        candidates = query["candidates"]
        scores = {
            "주력": 주력점수(graph, source, candidates),
            "상위32": 상위32점수(graph, source, candidates),
        }
        for index, mapping in enumerate(mappings):
            scores[f"뒤섞기{index + 1}"] = 주력점수(
                graph, source, candidates, mapping
            )
        for name, values in scores.items():
            choice = 고유양의선택(values)
            choices[name].append(choice)
            hits[name].append(int(choice == query["answer"]))

    count = len(queries)
    accuracy = {
        name: 100.0 * sum(values) / max(1, count) for name, values in hits.items()
    }
    activation = {
        name: 100.0 * sum(choice >= 0 for choice in values) / max(1, count)
        for name, values in choices.items()
    }
    conditional = {
        name: (
            100.0 * sum(hits[name]) / max(1, sum(choice >= 0 for choice in choices[name]))
        )
        for name in names
    }
    return {
        "accuracy_percent": accuracy,
        "activation_percent": activation,
        "conditional_accuracy_percent": conditional,
        "choice_difference_vs_top32": sum(
            a != b for a, b in zip(choices["주력"], choices["상위32"])
        ) / max(1, count),
        "hits": hits,
        "choices": choices,
    }


def 실행(sentence_count: int, smoke: bool):
    started = time.perf_counter()
    train, test, input_audit = 자연문읽기(sentence_count)
    words, ids, addresses, full_frequency = 고정어휘(train)
    sizes = [max(1, len(train) // 4), max(1, len(train) // 2), len(train)]
    full_graph = 그래프만들기(train, words, ids)
    query_limit = 96 if smoke else 600
    queries, eligible_queries = 고정문항(
        test, words, ids, full_frequency, full_graph, query_limit
    )

    scales = []
    for scale_index, size in enumerate(sizes):
        graph = full_graph if size == len(train) else 그래프만들기(train[:size], words, ids)
        mappings = []
        fixed_points = []
        for seed in 뒤섞기씨앗:
            mapping, fixed = 빈도맞춤뒤섞기(
                words, full_frequency, graph["profiles"], seed
            )
            mappings.append(mapping)
            fixed_points.append(fixed)
        evaluation = 규모평가(graph, queries, mappings)
        scales.append({
            "fraction": (0.25, 0.50, 1.00)[scale_index],
            "train_rows": size,
            "positive_edges": graph["positive_edges"],
            "eligible_bridges": graph["eligible_bridges"],
            "total_pairs": graph["total_pairs"],
            "control_fixed_points": fixed_points,
            **evaluation,
        })

    elapsed = time.perf_counter() - started
    small, middle, large = scales
    strongest_control = max(
        (f"뒤섞기{i + 1}" for i in range(3)),
        key=lambda name: large["accuracy_percent"][name],
    )
    groups = [query["group"] for query in queries]
    bootstrap_scale = g244.sentence_bootstrap(
        {
            "큰판": large["hits"]["주력"],
            "작은판": small["hits"]["주력"],
        },
        groups,
        "큰판",
        "작은판",
        씨앗 + 20,
        reps=2_000 if smoke else 5_000,
    )
    bootstrap_control = g244.sentence_bootstrap(
        {
            "주력": large["hits"]["주력"],
            strongest_control: large["hits"][strongest_control],
        },
        groups,
        "주력",
        strongest_control,
        씨앗 + 21,
        reps=2_000 if smoke else 5_000,
    )

    accuracy_curve = [scale["accuracy_percent"]["주력"] for scale in scales]
    adjacent_deltas = [
        accuracy_curve[index + 1] - accuracy_curve[index]
        for index in range(len(accuracy_curve) - 1)
    ]
    gates = {
        "G1_actual_types_and_queries": (
            isinstance(train, list)
            and isinstance(train[0][1], list)
            and isinstance(full_frequency, collections.Counter)
            and isinstance(full_graph["profiles"][0], dict)
            and isinstance(addresses[0], bytes)
            and len(queries) >= (32 if smoke else 300)
        ),
        "G2_integrity": (
            input_audit["exact_train_test_overlap"] == 0
            and all(
                (query["source"], candidate) not in full_graph["seen"]
                for query in queries for candidate in query["candidates"]
            )
            and all(
                g137.restore_word(address) == word
                for address, word in zip(addresses, words)
            )
        ),
        "G3_budget": elapsed <= 600 and input_audit["raw_fraction"] <= 0.01,
        "G4_large_activation": (
            large["activation_percent"]["주력"] >= 60.0
            and large["choice_difference_vs_top32"] >= 0.20
        ),
        "G5_scale_gain": (
            large["accuracy_percent"]["주력"]
            - small["accuracy_percent"]["주력"] >= 5.0
        ),
        "G6_no_scale_retreat": all(delta >= -2.0 for delta in adjacent_deltas),
        "G7_large_beats_top32": (
            large["accuracy_percent"]["주력"]
            - large["accuracy_percent"]["상위32"] >= 3.0
        ),
        "G8_large_beats_deranged": (
            large["accuracy_percent"]["주력"]
            - large["accuracy_percent"][strongest_control] >= 10.0
        ),
        "G9_scale_confidence": bootstrap_scale["ci95"][0] > 0,
        "G10_control_confidence": bootstrap_control["ci95"][0] > 0,
    }

    if smoke:
        smoke_gates = {key: gates[key] for key in ("G1_actual_types_and_queries", "G2_integrity", "G3_budget")}
        verdict = (
            "GLIM3_321Q_ACTUAL_TYPE_SMOKE_READY"
            if all(smoke_gates.values()) else "GLIM3_321Q_ACTUAL_TYPE_SMOKE_NOT_READY"
        )
    else:
        verdict = (
            "GLIM3_321Q_CCTC_DATA_SCALE_PASS"
            if all(gates.values()) else "GLIM3_321Q_CCTC_DATA_SCALE_FAIL"
        )

    # 큰 배열은 결과 파일에 넣지 않고 판정에 필요한 집계만 남긴다.
    public_scales = []
    for scale in scales:
        public_scales.append({
            key: value for key, value in scale.items()
            if key not in {"hits", "choices"}
        })
    payload = {
        "verdict": verdict,
        "smoke": smoke,
        "configuration": {
            "sentences_requested": sentence_count,
            "scale_train_rows": sizes,
            "vocabulary": len(words),
            "query_limit": query_limit,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "input_audit": input_audit,
        "eligible_queries": eligible_queries,
        "queries": len(queries),
        "scales": public_scales,
        "accuracy_curve": accuracy_curve,
        "adjacent_accuracy_deltas": adjacent_deltas,
        "strongest_control": strongest_control,
        "bootstrap_large_vs_small": bootstrap_scale,
        "bootstrap_large_vs_control": bootstrap_control,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "provenance": {
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__)),
            "corpus": str(말뭉치),
            "corpus_sha256_not_recomputed": True,
        },
        "claim_boundary": [
            "통과해도 자유생성·동결101 출력학습·packed XNOR 실행을 증명하지 않는다.",
            "GLIM58은 가역 낱말주소이고 학습값은 코퍼스 낱말 연결에서만 온다.",
        ],
    }
    output = 연기결과 if smoke else 직접결과
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "verdict": verdict,
        "queries": len(queries),
        "accuracy_curve": accuracy_curve,
        "activation_curve": [
            scale["activation_percent"]["주력"] for scale in scales
        ],
        "large_accuracy": large["accuracy_percent"],
        "adjacent_accuracy_deltas": adjacent_deltas,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "results": str(output),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-type-smoke", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    if args.actual_type_smoke == args.direct:
        raise SystemExit("--actual-type-smoke 또는 --direct 중 하나만 골라야 한다")
    실행(6_000 if args.actual_type_smoke else 45_000, args.actual_type_smoke)


if __name__ == "__main__":
    main()
