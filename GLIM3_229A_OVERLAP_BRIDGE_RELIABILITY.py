#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 229A 겹다리신뢰잇셈 자연 직접발동 정찰기.

정답을 제거한 221B 자연 support-0 문항만 사용한다. D에서 exact GLIM58
두 글자 방향간선을 만들고, E의 실제/깨진 간선이 D의 가운데 다리사각형을
얼마나 재현하는지로 다리별 정수 신뢰를 배운다. 성능과 정답은 열지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226


실험명 = "GLIM3_229A_OVERLAP_BRIDGE_RELIABILITY"
카드이름 = "GLIM3_229A_겹다리신뢰잇셈_자연직접발동_개발카드.md"
스모크영수증 = "GLIM3_229A_BRIDGE_RELIABILITY_SMOKE.json"
정찰영수증 = "GLIM3_229A_BRIDGE_RELIABILITY_DIRECT_RECON.json"

스모크나눗수 = 100
E고유간선상한 = 65_536
음성순열시도 = 256
직접최소E짝 = 1_024
직접최소인자 = 32
직접최소낱말 = 128
직접최소실마리 = 128
분할표지 = b"GLIM3_229A_RW_SPLIT"
증거표지 = b"GLIM3_229A_DE_SPLIT"

주소 = v226.주소


class 개발오류(RuntimeError):
    pass


@dataclass(frozen=True)
class 간선표본:
    left: int
    right: int
    source: str
    document: str
    key_hex: str


class 주소표:
    """exact GLIM58 주소와 임시 밀집번호의 전단사표."""

    def __init__(self, dictionary: v226.글몸사전) -> None:
        self.dictionary = dictionary
        self.address_to_id: dict[주소, int] = {}
        self.id_to_address: list[주소] = []

    def intern_address(self, address: 주소) -> int:
        found = self.address_to_id.get(address)
        if found is not None:
            return found
        if len(address) != 2:
            raise 개발오류(f"두글자 주소계약 위반 length={len(address)}")
        new_id = len(self.id_to_address)
        self.address_to_id[address] = new_id
        self.id_to_address.append(address)
        return new_id

    def intern_word(self, word: str) -> int:
        address = self.dictionary.encode(word)
        if address is None or len(address) != 2:
            raise 개발오류(f"두글자 GLIM58 부호화 실패 word={word!r}")
        if self.dictionary.decode(address) != word:
            raise 개발오류(f"GLIM58 왕복 실패 word={word!r}")
        return self.intern_address(address)

    def audit(self) -> Mapping[str, Any]:
        roundtrip_errors = sum(
            self.dictionary.encode(self.dictionary.decode(address)) != address
            for address in self.id_to_address
        )
        if roundtrip_errors or len(self.address_to_id) != len(self.id_to_address):
            raise 개발오류(
                f"임시번호 전단사 위반 roundtrip={roundtrip_errors} "
                f"map={len(self.address_to_id)} list={len(self.id_to_address)}"
            )
        digest = hashlib.sha256()
        for index, address in enumerate(self.id_to_address):
            digest.update(index.to_bytes(4, "little"))
            digest.update(len(address).to_bytes(1, "little"))
            for frame in address:
                digest.update(int(frame).to_bytes(8, "little"))
        return {
            "temporary_ids": len(self.id_to_address),
            "roundtrip_errors": roundtrip_errors,
            "collisions": len(self.id_to_address) - len(self.address_to_id),
            "address_table_sha256": digest.hexdigest().upper(),
            "semantic_identity": "exact GLIM58 tuple; dense id is transient storage only",
        }


def pair_key(left: int, right: int) -> int:
    if not (0 <= left < (1 << 32) and 0 <= right < (1 << 32)):
        raise 개발오류("임시번호 uint32 범위 위반")
    return (int(left) << 32) | int(right)


def pair_unpack(value: int) -> tuple[int, int]:
    return int(value >> 32), int(value & 0xFFFFFFFF)


def edge_hash(record: v221.계보, sentence_hash: str, position: int) -> str:
    payload = (
        f"GLIM3_229A_EDGE|{record.source}|{record.text_hash}|"
        f"{sentence_hash}|{position}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def fixed_rows(rows: Sequence[v221.계보], smoke: bool) -> tuple[list[v221.계보], Mapping[str, Any]]:
    train = [row for row in rows if row.split == "train"]
    if not smoke:
        return train, {
            "full_train_rows": len(train),
            "selected_rows": len(train),
            "divisor": 1,
            "selector": "all fixed 221B train rows",
        }
    wanted = max(4, len(train) // 스모크나눗수)
    chosen = sorted(
        train,
        key=lambda row: v226.해시열쇠(
            b"GLIM3_229A_SMOKE", row.source, row.record_id, row.text_hash
        ),
    )[:wanted]
    return chosen, {
        "full_train_rows": len(train),
        "selected_rows": len(chosen),
        "divisor": 스모크나눗수,
        "selector": "minimum SHA256 fixed rows",
    }


def query_ids(
    questions: Sequence[Mapping[str, Any]], registry: 주소표
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for question in questions:
        converted.append(
            {
                **dict(question),
                "cue": registry.intern_address(question["cue"]),
                "candidates": [
                    registry.intern_address(candidate)
                    for candidate in question["candidates"]
                ],
                "recent": [
                    registry.intern_address(recent)
                    for recent in question["recent"]
                    if len(recent) == 2
                ],
            }
        )
    return converted


def collect_direction(
    rows: Sequence[v221.계보],
    d_ordinals: set[int],
    e_ordinals: set[int],
    registry: 주소표,
    valid_chars: set[str],
    guard: v226.자원지킴이,
    label: str,
) -> tuple[
    Counter[int],
    list[간선표본],
    set[int],
    Counter[int],
    Mapping[str, Any],
]:
    d_edges: Counter[int] = collections.Counter()
    e_representatives: dict[int, 간선표본] = {}
    records = collections.Counter()
    raw_edge_occurrences = collections.Counter()
    invalid_breaks = 0
    selected_rows = [
        row for row in rows if row.ordinal in d_ordinals or row.ordinal in e_ordinals
    ]
    for record_index, (record, text) in enumerate(
        v221.선택본문(selected_rows, "train"), 1
    ):
        group = "D" if record.ordinal in d_ordinals else "E"
        records[group] += 1
        for _sentence, sentence_hash, tokens in v221.문장들(text):
            for position in range(len(tokens) - 1):
                left_word, right_word = tokens[position], tokens[position + 1]
                if not (
                    v221.적격(left_word, valid_chars)
                    and v221.적격(right_word, valid_chars)
                ):
                    invalid_breaks += 1
                    continue
                left = registry.intern_word(left_word)
                right = registry.intern_word(right_word)
                key = pair_key(left, right)
                raw_edge_occurrences[group] += 1
                if group == "D":
                    d_edges[key] += 1
                else:
                    rank = edge_hash(record, sentence_hash, position)
                    candidate = 간선표본(
                        left, right, record.source, record.text_hash, rank
                    )
                    prior = e_representatives.get(key)
                    if prior is None or candidate.key_hex < prior.key_hex:
                        e_representatives[key] = candidate
        if record_index % 128 == 0:
            guard.check(f"{label}_READ_NATURAL_EDGES")
    e_all_edges = set(e_representatives)
    e_target_indegree: Counter[int] = collections.Counter(
        item.right for item in e_representatives.values()
    )
    selected_e = sorted(
        e_representatives.values(), key=lambda item: item.key_hex
    )[:E고유간선상한]
    guard.check(f"{label}_EDGE_COLLECTION_COMPLETE")
    return d_edges, selected_e, e_all_edges, e_target_indegree, {
        "records": dict(records),
        "raw_edge_occurrences": dict(raw_edge_occurrences),
        "D_edge_types": len(d_edges),
        "E_edge_types_full": len(e_representatives),
        "E_edge_types_selected": len(selected_e),
        "E_selection": f"minimum SHA256 cap={E고유간선상한}",
        "noneligible_adjacent_pairs": invalid_breaks,
    }


def adjacency(
    edge_counts: Mapping[int, int]
) -> tuple[dict[int, dict[int, int]], dict[int, set[int]], Counter[int], Counter[int]]:
    outgoing: dict[int, dict[int, int]] = collections.defaultdict(dict)
    incoming: dict[int, set[int]] = collections.defaultdict(set)
    frequency: Counter[int] = collections.Counter()
    indegree: Counter[int] = collections.Counter()
    for packed, count in edge_counts.items():
        left, right = pair_unpack(packed)
        outgoing[left][right] = int(count)
        incoming[right].add(left)
        frequency[left] += int(count)
        frequency[right] += int(count)
        indegree[right] += 1
    return dict(outgoing), dict(incoming), frequency, indegree


def sattolo_indices(size: int, seed: int) -> list[int]:
    values = list(range(size))
    rng = random.Random(seed)
    for right in range(size - 1, 0, -1):
        left = rng.randrange(right)
        values[right], values[left] = values[left], values[right]
    return values


def matched_negative_edges(
    positives: Sequence[간선표본],
    e_all_edges: set[int],
    target_indegree: Mapping[int, int],
) -> tuple[list[간선표본], list[간선표본], Mapping[str, Any]]:
    strata: dict[tuple[int, str], list[간선표본]] = collections.defaultdict(list)
    for item in positives:
        strata[(max(0, target_indegree[item.right].bit_length() - 1), item.source)].append(item)
    kept: list[간선표본] = []
    negatives: list[간선표본] = []
    dropped_strata = 0
    dropped_edges = 0
    fixed_targets = 0
    same_documents = 0
    observed_edges = 0
    permutation_fixed_points = 0
    attempts_used: list[int] = []
    repair_swaps = 0
    before: Counter[int] = collections.Counter()
    after: Counter[int] = collections.Counter()
    for stratum_key, members in sorted(strata.items(), key=lambda pair: repr(pair[0])):
        ordered = sorted(members, key=lambda item: item.key_hex)
        if len(ordered) < 2:
            dropped_strata += 1
            dropped_edges += len(ordered)
            continue
        chosen: list[int] | None = None
        chosen_attempt = 0
        for attempt in range(음성순열시도):
            seed = int.from_bytes(
                hashlib.sha256(
                    f"GLIM3_229A_NEG|{stratum_key}|{attempt}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            permutation = sattolo_indices(len(ordered), seed)

            def assignment_valid(receiver_index: int, donor_index: int) -> bool:
                if receiver_index == donor_index:
                    return False
                receiver = ordered[receiver_index]
                donor = ordered[donor_index]
                if donor.right == receiver.right:
                    return False
                if donor.document == receiver.document:
                    return False
                if pair_key(receiver.left, donor.right) in e_all_edges:
                    return False
                return True

            swaps_this_attempt = 0
            failed_repair = False
            for receiver_index in range(len(ordered)):
                if assignment_valid(receiver_index, permutation[receiver_index]):
                    continue
                route_seed = int.from_bytes(
                    hashlib.sha256(
                        f"GLIM3_229A_REPAIR|{stratum_key}|{attempt}|{receiver_index}".encode(
                            "utf-8"
                        )
                    ).digest()[:8],
                    "little",
                )
                size = len(ordered)
                start = route_seed % size
                step = ((route_seed >> 17) % size) | 1
                while math.gcd(step, size) != 1:
                    step = (step + 2) % size
                    if step == 0:
                        step = 1
                repaired = False
                for offset in range(size):
                    other = (start + offset * step) % size
                    if other == receiver_index:
                        continue
                    if not assignment_valid(receiver_index, permutation[other]):
                        continue
                    if not assignment_valid(other, permutation[receiver_index]):
                        continue
                    permutation[receiver_index], permutation[other] = (
                        permutation[other],
                        permutation[receiver_index],
                    )
                    swaps_this_attempt += 1
                    repaired = True
                    break
                if not repaired:
                    failed_repair = True
                    break
            if not failed_repair and all(
                assignment_valid(receiver_index, donor_index)
                for receiver_index, donor_index in enumerate(permutation)
            ):
                chosen = permutation
                chosen_attempt = attempt + 1
                repair_swaps += swaps_this_attempt
                break
        if chosen is None:
            dropped_strata += 1
            dropped_edges += len(ordered)
            continue
        attempts_used.append(chosen_attempt)
        for receiver_index, (receiver, donor_index) in enumerate(zip(ordered, chosen)):
            donor = ordered[donor_index]
            permutation_fixed_points += int(receiver_index == donor_index)
            fixed_targets += int(receiver.right == donor.right)
            same_documents += int(receiver.document == donor.document)
            observed_edges += int(pair_key(receiver.left, donor.right) in e_all_edges)
            kept.append(receiver)
            negatives.append(
                간선표본(
                    receiver.left,
                    donor.right,
                    receiver.source,
                    receiver.document,
                    receiver.key_hex,
                )
            )
            before[receiver.right] += 1
            after[donor.right] += 1
    if (
        fixed_targets
        or same_documents
        or observed_edges
        or permutation_fixed_points
        or before != after
    ):
        raise 개발오류(
            "음성간선 무결성 위반 "
            f"target={fixed_targets} doc={same_documents} observed={observed_edges} "
            f"perm_fixed={permutation_fixed_points} multiset={before != after}"
        )
    return kept, negatives, {
        "input_positive_edges": len(positives),
        "paired_edges": len(kept),
        "strata_total": len(strata),
        "strata_dropped_whole": dropped_strata,
        "edges_dropped_with_strata": dropped_edges,
        "permutation_attempt_limit": 음성순열시도,
        "permutation_attempt_max_used": max(attempts_used, default=0),
        "deterministic_two_cycle_repairs": repair_swaps,
        "permutation_fixed_points": permutation_fixed_points,
        "fixed_targets": fixed_targets,
        "same_document_targets": same_documents,
        "observed_E_edges": observed_edges,
        "target_multiset_exact": before == after,
    }


def bridge_set(
    left: int,
    right: int,
    outgoing: Mapping[int, Mapping[int, int]],
    incoming: Mapping[int, set[int]],
) -> set[int]:
    left_out = outgoing.get(left, {})
    right_in = incoming.get(right, set())
    if len(left_out) <= len(right_in):
        return {bridge for bridge in left_out if bridge in right_in}
    return {bridge for bridge in right_in if bridge in left_out}


def learn_reliability(
    positives: Sequence[간선표본],
    negatives: Sequence[간선표본],
    outgoing: Mapping[int, Mapping[int, int]],
    incoming: Mapping[int, set[int]],
    guard: v226.자원지킴이,
    label: str,
) -> tuple[dict[int, int], Mapping[str, Any]]:
    positive_hits: Counter[int] = collections.Counter()
    negative_hits: Counter[int] = collections.Counter()
    positive_paths = 0
    negative_paths = 0
    for index, (positive, negative) in enumerate(zip(positives, negatives), 1):
        p_bridges = bridge_set(positive.left, positive.right, outgoing, incoming)
        n_bridges = bridge_set(negative.left, negative.right, outgoing, incoming)
        positive_hits.update(p_bridges)
        negative_hits.update(n_bridges)
        positive_paths += len(p_bridges)
        negative_paths += len(n_bridges)
        if index % 1024 == 0:
            guard.check(f"{label}_LEARN_BRIDGE_RELIABILITY")
    raw_gain = {
        bridge: int(count - negative_hits.get(bridge, 0))
        for bridge, count in positive_hits.items()
        if count > negative_hits.get(bridge, 0)
    }
    # 뒤섞기에서 고정점을 만들 수 없는 차수칸은 주력에서도 제거한다.
    strata: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for bridge in raw_gain:
        in_bin = max(0, len(incoming.get(bridge, set())).bit_length() - 1)
        out_bin = max(0, len(outgoing.get(bridge, {})).bit_length() - 1)
        strata[(in_bin, out_bin)].append(bridge)
    eligible = {
        bridge
        for bridges in strata.values()
        if len(bridges) >= 2
        for bridge in bridges
    }
    gain = {bridge: raw_gain[bridge] for bridge in eligible}
    source_words = {
        source for bridge in gain for source in incoming.get(bridge, set())
    }
    target_words = {
        target for bridge in gain for target in outgoing.get(bridge, {})
    }
    return gain, {
        "positive_twohop_paths": positive_paths,
        "negative_twohop_paths": negative_paths,
        "bridges_positive_hit": len(positive_hits),
        "bridges_negative_hit": len(negative_hits),
        "positive_raw_gain_bridges": len(raw_gain),
        "eligible_gain_bridges": len(gain),
        "singleton_degree_strata_bridges_removed": len(raw_gain) - len(gain),
        "covered_D_predecessor_words": len(source_words),
        "covered_D_successor_words": len(target_words),
        "gain_min": min(gain.values(), default=0),
        "gain_max": max(gain.values(), default=0),
        "gain_sum": sum(gain.values()),
    }


def shuffled_reliability(
    gain: Mapping[int, int],
    outgoing: Mapping[int, Mapping[int, int]],
    incoming: Mapping[int, set[int]],
    label: str,
) -> tuple[dict[int, int], Mapping[str, Any]]:
    strata: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for bridge in gain:
        key = (
            max(0, len(incoming.get(bridge, set())).bit_length() - 1),
            max(0, len(outgoing.get(bridge, {})).bit_length() - 1),
        )
        strata[key].append(bridge)
    shuffled: dict[int, int] = {}
    fixed_points = 0
    before: Counter[int] = collections.Counter()
    after: Counter[int] = collections.Counter()
    for key, bridges in sorted(strata.items()):
        ordered = sorted(bridges)
        if len(ordered) < 2:
            raise 개발오류(f"{label} 신뢰뒤섞기 singleton degree stratum={key}")
        seed = int.from_bytes(
            hashlib.sha256(f"GLIM3_229A_GSHUF|{label}|{key}".encode("ascii")).digest()[:8],
            "little",
        )
        permutation = sattolo_indices(len(ordered), seed)
        for receiver_index, donor_index in enumerate(permutation):
            receiver = ordered[receiver_index]
            donor = ordered[donor_index]
            fixed_points += int(receiver == donor)
            shuffled[receiver] = int(gain[donor])
            before[int(gain[receiver])] += 1
            after[int(gain[donor])] += 1
    if fixed_points or before != after:
        raise 개발오류(
            f"{label} 신뢰뒤섞기 위반 fixed={fixed_points} multiset={before != after}"
        )
    return shuffled, {
        "degree_strata": len(strata),
        "factor_fixed_points": fixed_points,
        "gain_multiset_exact": before == after,
    }


def score_questions(
    questions: Sequence[Mapping[str, Any]],
    outgoing: Mapping[int, Mapping[int, int]],
    incoming: Mapping[int, set[int]],
    gain: Mapping[int, int],
) -> dict[str, np.ndarray]:
    count_scores = np.zeros((len(questions), 8), dtype=np.int64)
    c2_scores = np.zeros_like(count_scores)
    main_scores = np.zeros_like(count_scores)
    max_degree = max((len(values) for values in outgoing.values()), default=1)
    resource_scores = np.zeros_like(count_scores)
    frequency: Counter[int] = collections.Counter()
    indegree: Counter[int] = collections.Counter()
    for left, targets in outgoing.items():
        for right, count in targets.items():
            frequency[left] += int(count)
            frequency[right] += int(count)
            indegree[right] += 1
    for qi, question in enumerate(questions):
        cue = int(question["cue"])
        for ci, candidate in enumerate(question["candidates"]):
            bridges = bridge_set(cue, int(candidate), outgoing, incoming)
            count_scores[qi, ci] = len(bridges)
            main_scores[qi, ci] = sum(int(gain.get(bridge, 0)) for bridge in bridges)
            c2_scores[qi, ci] = sum(
                int(outgoing[cue][bridge]) * int(outgoing[bridge][int(candidate)])
                for bridge in bridges
            )
            resource_scores[qi, ci] = sum(
                max_degree // max(1, len(outgoing.get(bridge, {})))
                for bridge in bridges
            )
    simple = v226.단순대조점수(questions, frequency, indegree)
    return {
        "main": main_scores,
        "raw_C2": c2_scores,
        "unweighted_bridge": count_scores,
        "resource_allocation": resource_scores,
        **simple,
    }


def direct_support(
    questions: Sequence[Mapping[str, Any]],
    edge_counts: Mapping[int, int],
) -> int:
    return sum(
        int(edge_counts.get(pair_key(int(question["cue"]), int(candidate)), 0))
        for question in questions
        for candidate in question["candidates"]
    )


def direct_activation(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = v226.행서명(main)
    differences: dict[str, float] = {}
    cue_counts: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != v226.행서명(control), axis=1)
        differences[name] = float(np.mean(changed))
        cue_counts[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "row_difference_fraction": differences,
        "changed_unique_cues": cue_counts,
        "performance_opened": False,
    }


def run_direction(
    label: str,
    rows: Sequence[v221.계보],
    d_rows: Sequence[v221.계보],
    e_rows: Sequence[v221.계보],
    registry: 주소표,
    valid_chars: set[str],
    questions: Sequence[Mapping[str, Any]],
    guard: v226.자원지킴이,
    smoke: bool,
) -> tuple[Mapping[str, Any], dict[str, np.ndarray]]:
    d_edges, e_selected, e_all, e_target_indegree, edge_audit = collect_direction(
        rows,
        {row.ordinal for row in d_rows},
        {row.ordinal for row in e_rows},
        registry,
        valid_chars,
        guard,
        label,
    )
    positives, negatives, negative_audit = matched_negative_edges(
        e_selected, e_all, e_target_indegree
    )
    minimum_pairs = 8 if smoke else 직접최소E짝
    if len(positives) < minimum_pairs:
        raise 개발오류(
            f"NOT_TESTED_BASE_RATE {label} E_pairs={len(positives)}<{minimum_pairs}"
        )
    outgoing, incoming, _frequency, _indegree = adjacency(d_edges)
    gain, learning_audit = learn_reliability(
        positives, negatives, outgoing, incoming, guard, label
    )
    shuffled_gain, shuffle_audit = shuffled_reliability(
        gain, outgoing, incoming, label
    ) if gain else ({}, {"degree_strata": 0, "factor_fixed_points": 0, "gain_multiset_exact": True})
    scores = score_questions(questions, outgoing, incoming, gain)
    shuffled_scores = score_questions(
        questions, outgoing, incoming, shuffled_gain
    )["main"]
    scores["reliability_shuffle"] = shuffled_scores
    activation = direct_activation(
        scores["main"],
        {
            key: value
            for key, value in scores.items()
            if key != "main"
        },
        questions,
    )
    d_support = direct_support(questions, d_edges)
    e_support = sum(
        int(pair_key(int(question["cue"]), int(candidate)) in e_all)
        for question in questions
        for candidate in question["candidates"]
    )
    if d_support or e_support:
        raise 개발오류(
            f"{label} support-0 위반 D={d_support} E={e_support}"
        )
    body = {
        "documents": {"D": len(d_rows), "E": len(e_rows)},
        "edges": edge_audit,
        "matched_negative": negative_audit,
        "learning": learning_audit,
        "reliability_shuffle": shuffle_audit,
        "activation": activation,
        "score_audits": {
            key: v226.점수감사(value) for key, value in scores.items()
        },
        "direct_support": {"D": d_support, "E": e_support},
        "answer_fields_used": 0,
    }
    guard.check(f"{label}_ENDPOINT_COMPLETE")
    return body, scores


def agreement(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def verdict(
    bodies: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
) -> tuple[str, Mapping[str, Any]]:
    agreement_main = agreement(scores["R"]["main"], scores["W"]["main"])
    agreement_shuffle = agreement(
        scores["R"]["reliability_shuffle"],
        scores["W"]["reliability_shuffle"],
    )
    agreement_gain = agreement_main - agreement_shuffle
    agreement_audit = {
        "main": agreement_main,
        "reliability_shuffle": agreement_shuffle,
        "gain_over_structure_breaking_control": agreement_gain,
    }
    if smoke:
        return "GLIM3_229A_SMOKE_PASS", {
            "performance_opened": False,
            "agreement": agreement_audit,
        }
    base_rate = False
    all_pass = True
    directions: dict[str, Any] = {}
    for label, body in bodies.items():
        learning = body["learning"]
        negative = body["matched_negative"]
        activation = body["activation"]
        diff = activation["row_difference_fraction"]
        cues = activation["changed_unique_cues"]
        base_rate |= int(negative["paired_edges"]) < 직접최소E짝
        checks = {
            "E_pairs_ge_1024": int(negative["paired_edges"]) >= 직접최소E짝,
            "positive_gain_bridges_ge_32": int(learning["eligible_gain_bridges"]) >= 직접최소인자,
            "covered_predecessors_ge_128": int(learning["covered_D_predecessor_words"]) >= 직접최소낱말,
            "covered_successors_ge_128": int(learning["covered_D_successor_words"]) >= 직접최소낱말,
            "shuffle_row_diff_ge_30pct": float(diff["reliability_shuffle"]) >= 0.30,
            "shuffle_changed_cues_ge_128": int(cues["reliability_shuffle"]) >= 직접최소실마리,
            "C2_row_diff_ge_30pct": float(diff["raw_C2"]) >= 0.30,
            "C2_changed_cues_ge_128": int(cues["raw_C2"]) >= 직접최소실마리,
            "unweighted_row_diff_ge_10pct": float(diff["unweighted_bridge"]) >= 0.10,
            "unweighted_changed_cues_ge_128": int(cues["unweighted_bridge"]) >= 직접최소실마리,
            "agreement_gain_ge_5pct": agreement_gain >= 0.05,
            "support0_exact": int(body["direct_support"]["D"]) == 0
            and int(body["direct_support"]["E"]) == 0,
        }
        passed = all(checks.values())
        all_pass &= passed
        directions[label] = {"checks": checks, "pass": passed}
    if base_rate:
        name = "GLIM3_229A_NOT_TESTED_BASE_RATE"
    elif all_pass:
        name = "GLIM3_229A_BRIDGE_FACTOR_DIRECT_ACTIVATION_PASS"
    else:
        name = "GLIM3_229A_CLOSE_BRIDGE_RELIABILITY_FACTOR"
    return name, {
        "directions": directions,
        "agreement": agreement_audit,
        "performance_opened": False,
        "answer_fields_used": 0,
        "retuning_allowed": False,
    }


def self_test() -> Mapping[str, Any]:
    permutation = sattolo_indices(17, 22901)
    if sorted(permutation) != list(range(17)):
        raise 개발오류("SELFTEST Sattolo 전단사")
    if any(index == donor for index, donor in enumerate(permutation)):
        raise 개발오류("SELFTEST Sattolo 고정점")
    edges = {
        pair_key(1, 2): 3,
        pair_key(2, 4): 5,
        pair_key(1, 3): 7,
        pair_key(3, 4): 11,
    }
    outgoing, incoming, _frequency, _indegree = adjacency(edges)
    if bridge_set(1, 4, outgoing, incoming) != {2, 3}:
        raise 개발오류("SELFTEST 겹다리")
    questions = [{"cue": 1, "candidates": [4] * 8, "recent": [], "cue_text": "q"}]
    scores = score_questions(questions, outgoing, incoming, {2: 2, 3: 1})
    if int(scores["main"][0, 0]) != 3 or int(scores["raw_C2"][0, 0]) != 92:
        raise 개발오류("SELFTEST 점수")
    return {
        "status": "SELF_TEST_PASS",
        "sattolo_fixed_points": 0,
        "toy_bridges": 2,
        "toy_main_score": int(scores["main"][0, 0]),
        "toy_C2_score": int(scores["raw_C2"][0, 0]),
    }


def run(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = v226.자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음: {card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    question_text, question_audit = v226.가린문항들(source_questions, smoke)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)
    addressed_questions, address_audit = v226.문항주소(question_text, dictionary)
    registry = 주소표(dictionary)
    questions = query_ids(addressed_questions, registry)
    codec, _frozen_audit = v221.frozen.load_codec(root, guard)
    valid_chars = set(codec.chars[1:])
    lineage_guard = v221.자원지킴이()
    all_rows, provenance = v221.계보읽기(lineage_guard)
    selected, sample_audit = fixed_rows(all_rows, smoke)
    left, right, rw_audit = v226.절반나누기(selected, 분할표지)
    left_d, left_e, left_de = v226.절반나누기(left, 증거표지 + b"_R")
    right_d, right_e, right_de = v226.절반나누기(right, 증거표지 + b"_W")
    bodies: dict[str, Mapping[str, Any]] = {}
    score_sets: dict[str, Mapping[str, np.ndarray]] = {}
    for label, direction_rows, d_rows, e_rows in (
        ("R", left, left_d, left_e),
        ("W", right, right_d, right_e),
    ):
        body, score_set = run_direction(
            label,
            direction_rows,
            d_rows,
            e_rows,
            registry,
            valid_chars,
            questions,
            guard,
            smoke,
        )
        bodies[label] = body
        score_sets[label] = score_set
        gc.collect()
        guard.check(f"{label}_DIRECTION_RELEASE")
    name, gate = verdict(bodies, score_sets, smoke)
    receipt = {
        "experiment": 실험명,
        "mode": "smoke_1_over_100" if smoke else "full_train_direct_recon",
        "verdict": name,
        "performance_opened": False,
        "answer_fields_used": 0,
        "files": {
            "source": Path(__file__).name,
            "source_sha256": v226.파일SHA(Path(__file__).resolve()),
            "card": card.name,
            "card_sha256": v226.파일SHA(card),
        },
        "manifest": manifest_audit,
        "questions": {**question_audit, **address_audit},
        "corpus": {
            "provenance": provenance,
            "sample": sample_audit,
            "rw_split": rw_audit,
            "R_de_split": left_de,
            "W_de_split": right_de,
        },
        "codec": {**dict(codec_audit), **dict(registry.audit())},
        "algorithm": {
            "factor": "exact D Pred(bridge) x Succ(bridge)",
            "gain": "max(0, E_positive_path_types - E_deranged_path_types)",
            "fixed_K": False,
            "hash_compression": False,
            "backprop": False,
            "optimizer": False,
            "float_learning": False,
            "hamming_semantics": False,
        },
        "bodies": bodies,
        "gate": gate,
        "resources": guard.snapshot(),
    }
    output = root / (스모크영수증 if smoke else 정찰영수증)
    v226.원자JSON(output, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, sort_keys=True))
        return 0
    result = run(args.root.resolve(), smoke=bool(args.smoke))
    print(
        json.dumps(
            {
                "experiment": result["experiment"],
                "mode": result["mode"],
                "verdict": result["verdict"],
                "performance_opened": result["performance_opened"],
                "resources": result["resources"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
