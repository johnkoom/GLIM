#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 320Q: 비후퇴 CCTC 경로량에 우연대비 초과를 한 번 더 학습한다."""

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
import GLIM3_297P_INTEGER_ALTERNATING_COMMON_AXES as g297
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


카드 = Path("GLIM3_320Q_겹공기초과_경로증거학습카드.md")
스모크결과 = Path("glim3_320q_actual_type_smoke_results.json")
직접결과 = Path("glim3_320q_path_excess_direct_results.json")
씨앗 = 320_001
어휘상한 = 30_000
후보수 = 8
빈도창 = 60
허브상한 = 3_000
대조씨앗 = (320_101, 320_102, 320_103)


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 자료읽기(count: int):
    raw = g297.코퍼스읽기(count)
    seen = set()
    rows = []
    for words in raw:
        text = " ".join(words)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append((digest, words))
    split = int(len(rows) * 0.8)
    return rows[:split], rows[split:], len(raw) - len(rows)


def 어휘(train):
    frequency = collections.Counter(word for _digest, words in train for word in words)
    words = [word for word, _count in frequency.most_common(어휘상한)]
    ids = {word: index for index, word in enumerate(words)}
    addresses = [g137.word_address(word) for word in words]
    for word, address in zip(words, addresses):
        if g137.restore_word(address) != word:
            raise AssertionError(f"GLIM 낱말주소 왕복 실패: {word}")
    return words, ids, addresses, frequency


def 그래프(train, words, ids):
    pair_counts = collections.Counter()
    raw_row = np.zeros(len(words), dtype=np.int64)
    raw_in = np.zeros(len(words), dtype=np.int64)
    total = 0
    for _digest, sentence in train:
        for source, target in zip(sentence, sentence[1:]):
            if source in ids and target in ids:
                sid, tid = ids[source], ids[target]
                pair_counts[(sid, tid)] += 1
                raw_row[sid] += 1
                raw_in[tid] += 1
                total += 1

    profiles = [dict() for _ in words]
    inverse = [list() for _ in words]
    for (source, target), count in pair_counts.items():
        numerator = int(count) * int(total)
        denominator = int(raw_row[source]) * int(raw_in[target])
        if numerator > denominator:
            value = q8_log2_ratio(numerator, denominator)
            if value > 0:
                profiles[source][target] = value
                inverse[target].append(source)

    eligible = np.asarray([0 < len(column) <= 허브상한 for column in inverse], dtype=np.bool_)
    row_q8 = np.asarray([sum(row.values()) for row in profiles], dtype=object)
    col_q8 = np.zeros(len(words), dtype=object)
    square_col = np.zeros(len(words), dtype=object)
    cube_col = np.zeros(len(words), dtype=object)
    for source, row in enumerate(profiles):
        for target, value in row.items():
            col_q8[target] += value
            square_col[target] += value * value
            cube_col[target] += value * value * value

    bridge_col = np.asarray(
        [int(col_q8[index]) if eligible[index] else 0 for index in range(len(words))],
        dtype=object,
    )
    donor_capacity = np.zeros(len(words), dtype=object)
    self_similarity = np.zeros(len(words), dtype=object)
    for source, row in enumerate(profiles):
        cap = 0
        self_dot = 0
        for target, value in row.items():
            if eligible[target]:
                cap += value * int(bridge_col[target])
                self_dot += value * value
        donor_capacity[source] = cap
        self_similarity[source] = self_dot

    # M=C_b C_b^T C에서 x=s 되감기를 제거한 열 주변량.
    col_m = np.zeros(len(words), dtype=object)
    donor_mass = np.asarray(
        [int(donor_capacity[index]) - int(self_similarity[index]) for index in range(len(words))],
        dtype=object,
    )
    for source, row in enumerate(profiles):
        mass = int(donor_mass[source])
        if mass == 0:
            continue
        for target, value in row.items():
            col_m[target] += mass * value

    # y=t 되감기까지 정확히 제거한다.
    y_return_col = np.zeros(len(words), dtype=object)
    for target in range(len(words)):
        if eligible[target]:
            y_return_col[target] = (
                int(col_q8[target]) * int(square_col[target]) - int(cube_col[target])
            )
            col_m[target] -= y_return_col[target]
            if col_m[target] < 0:
                raise AssertionError("열 주변량이 음수")

    total_m = sum(int(value) for value in col_m)
    if total_m <= 0:
        raise AssertionError("전체 경로량 0")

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

    @functools.lru_cache(maxsize=None)
    def row_m(source: int):
        dots = shared_dots(source)
        value = sum(int(similarity) * int(row_q8[donor]) for donor, similarity in dots.items())
        # y=t 합을 행에서도 제거한다.
        for target, source_value in profiles[source].items():
            if eligible[target]:
                value -= source_value * (
                    int(square_col[target]) - source_value * source_value
                )
        if value < 0:
            raise AssertionError("행 주변량이 음수")
        return value

    return {
        "profiles": profiles,
        "inverse": inverse,
        "eligible": eligible,
        "seen": set(pair_counts),
        "raw_in": raw_in,
        "row_q8": row_q8,
        "col_m": col_m,
        "total_m": total_m,
        "shared_dots": shared_dots,
        "row_m": row_m,
        "positive_edges": sum(len(row) for row in profiles),
        "eligible_bridges": int(eligible.sum()),
    }


def 후보점수(graph, source: int, candidates):
    dots = graph["shared_dots"](source)
    base = []
    for target in candidates:
        value = 0
        for donor in graph["inverse"][target]:
            similarity = dots.get(donor, 0)
            if similarity:
                value += similarity * graph["profiles"][donor][target]
        # 직접쌍 0 문항이라 y=t 제거량은 0이어야 한다.
        if target in graph["profiles"][source]:
            raise AssertionError("후보 직접쌍 누출")
        base.append(int(value))
    return base


def 빈도전단사(raw_in, seed):
    bins = collections.defaultdict(list)
    for index, value in enumerate(raw_in):
        bins[int(value).bit_length()].append(index)
    mapping = np.arange(len(raw_in), dtype=np.int32)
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


def 유일선택(values):
    maximum = max(values)
    leaders = [index for index, value in enumerate(values) if value == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else -1


def 겹공기점수(base, row_mass, col_mass, total_mass):
    excess = []
    main = []
    for value, column in zip(base, col_mass):
        if value <= 0 or row_mass <= 0 or int(column) <= 0:
            q8 = 0
        else:
            q8 = q8_log2_ratio(value * total_mass, row_mass * int(column))
        excess.append(q8)
        main.append(value * q8)
    return main, excess


def 실행(sentence_count: int, smoke: bool):
    started = time.perf_counter()
    train, test, duplicates = 자료읽기(sentence_count)
    words, ids, addresses, frequency = 어휘(train)
    graph = 그래프(train, words, ids)
    mappings = []
    control_fixed = []
    for seed in 대조씨앗:
        mapping, fixed = 빈도전단사(graph["raw_in"], seed)
        mappings.append(mapping)
        control_fixed.append(fixed)

    frequency_order = sorted(words, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}
    rows = []
    for digest, sentence in test:
        for source, target in zip(sentence, sentence[1:]):
            if source not in ids or target not in ids:
                continue
            sid, tid = ids[source], ids[target]
            if (sid, tid) in graph["seen"] or not graph["profiles"][sid]:
                continue
            center = rank[target]
            pool = [
                word
                for word in frequency_order[max(0, center - 빈도창): center + 빈도창 + 1]
                if word != target and (sid, ids[word]) not in graph["seen"]
            ]
            if len(pool) >= 후보수 - 1:
                rows.append((digest, source, target, pool))

    rng = random.Random(씨앗 + 10)
    rng.shuffle(rows)
    limit = 96 if smoke else 300
    names = ["주력", "비후퇴", "초과단독"] + [f"열뒤섞기{i+1}" for i in range(3)]
    hits = {name: [] for name in names}
    choices = {name: [] for name in names}
    groups = []
    positive_rows = 0
    for digest, source, target, pool in rows[:limit]:
        selected = [target] + rng.sample(pool, 후보수 - 1)
        rng.shuffle(selected)
        candidate_ids = [ids[word] for word in selected]
        source_id = ids[source]
        answer = selected.index(target)
        base = 후보점수(graph, source_id, candidate_ids)
        row_mass = int(graph["row_m"](source_id))
        columns = [int(graph["col_m"][target_id]) for target_id in candidate_ids]
        main, excess = 겹공기점수(base, row_mass, columns, int(graph["total_m"]))
        score_rows = {"주력": main, "비후퇴": base, "초과단독": excess}
        for index, mapping in enumerate(mappings):
            shuffled_columns = [int(graph["col_m"][int(mapping[target_id])]) for target_id in candidate_ids]
            control, _ = 겹공기점수(
                base, row_mass, shuffled_columns, int(graph["total_m"])
            )
            score_rows[f"열뒤섞기{index+1}"] = control
        if any(value > 0 for value in main):
            positive_rows += 1
        for name, values in score_rows.items():
            choice = 유일선택(values)
            choices[name].append(choice)
            hits[name].append(int(choice == answer))
        groups.append(digest)

    accuracy = {
        name: 100.0 * sum(values) / max(1, len(values)) for name, values in hits.items()
    }
    strongest_control = max(
        (f"열뒤섞기{i+1}" for i in range(3)), key=lambda name: accuracy[name]
    )
    diff_base = sum(
        a != b for a, b in zip(choices["주력"], choices["비후퇴"])
    ) / max(1, len(groups))
    diff_control = sum(
        a != b for a, b in zip(choices["주력"], choices[strongest_control])
    ) / max(1, len(groups))
    bootstrap_base = g244.sentence_bootstrap(
        {"주력": hits["주력"], "비후퇴": hits["비후퇴"]},
        groups, "주력", "비후퇴", 씨앗 + 20, reps=5_000,
    )
    bootstrap_control = g244.sentence_bootstrap(
        {"주력": hits["주력"], strongest_control: hits[strongest_control]},
        groups, "주력", strongest_control, 씨앗 + 21, reps=5_000,
    )
    elapsed = time.perf_counter() - started
    required = 64 if smoke else 200
    gates = {
        "G1_queries": len(groups) >= required,
        "G2_runtime_within_10min": elapsed <= 600,
        "G3_address_roundtrip": all(
            g137.restore_word(address) == word for address, word in zip(addresses, words)
        ),
        "G4_positive_rows_ge_60pct": positive_rows / max(1, len(groups)) >= 0.60,
        "G5_choice_diff_base_ge_10pct": diff_base >= 0.10,
        "G6_choice_diff_control_ge_20pct": diff_control >= 0.20,
        "G7_gain_base_ge_2pp": accuracy["주력"] - accuracy["비후퇴"] >= 2.0,
        "G8_gain_control_ge_5pp": accuracy["주력"] - accuracy[strongest_control] >= 5.0,
        "G9_base_bootstrap_low_gt_zero": bootstrap_base["ci95"][0] > 0,
        "G10_control_bootstrap_low_gt_zero": bootstrap_control["ci95"][0] > 0,
        "G11_repeat_mass_beats_excess_only": accuracy["주력"] >= accuracy["초과단독"],
    }
    if smoke:
        verdict = (
            "GLIM3_320Q_ACTUAL_TYPE_SMOKE_READY"
            if gates["G1_queries"] and gates["G2_runtime_within_10min"] and gates["G3_address_roundtrip"]
            else "GLIM3_320Q_ACTUAL_TYPE_SMOKE_NOT_READY"
        )
    else:
        verdict = "GLIM3_320Q_PATH_EXCESS_PASS" if all(gates.values()) else "GLIM3_320Q_PATH_EXCESS_FAIL"
    payload = {
        "verdict": verdict,
        "smoke": smoke,
        "configuration": {
            "sentences_requested": sentence_count,
            "train": len(train),
            "test": len(test),
            "duplicates_removed": duplicates,
            "vocabulary": len(words),
            "hub_cap": 허브상한,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "graph": {
            "positive_q8_edges": graph["positive_edges"],
            "eligible_bridges": graph["eligible_bridges"],
            "total_path_mass": str(graph["total_m"]),
        },
        "queries": len(groups),
        "positive_row_rate": positive_rows / max(1, len(groups)),
        "accuracy_percent": accuracy,
        "strongest_control": strongest_control,
        "choice_difference": {"vs_base": diff_base, "vs_control": diff_control},
        "bootstrap_vs_base": bootstrap_base,
        "bootstrap_vs_control": bootstrap_control,
        "control_fixed_points": control_fixed,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "provenance": {
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__)),
            "corpus": str(g297.본문경로),
        },
        "claim_boundary": [
            "직접발동 개발판이며 자유생성·BPC·packed 실행 성과가 아니다.",
            "GLIM58은 가역 주소이고 의미값은 자연 연결과 경로기대에서만 생긴다.",
        ],
    }
    output = 스모크결과 if smoke else 직접결과
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"[RESULTS] {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-type-smoke", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    if args.actual_type_smoke == args.direct:
        raise SystemExit("--actual-type-smoke 또는 --direct 중 하나만 골라")
    실행(6_000 if args.actual_type_smoke else 60_000, args.actual_type_smoke)


if __name__ == "__main__":
    main()
