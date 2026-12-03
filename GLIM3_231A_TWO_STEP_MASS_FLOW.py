#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 231A: 두걸음 재분배 잇셈 자연 무채점 직접발동."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226
import GLIM3_229A_OVERLAP_BRIDGE_RELIABILITY as v229


실험명 = "GLIM3_231A_TWO_STEP_MASS_FLOW"
카드이름 = "GLIM3_231A_두걸음재분배잇셈_자연직접발동_개발카드.md"
스모크영수증 = "GLIM3_231A_TWO_STEP_MASS_SMOKE.json"
정찰영수증 = "GLIM3_231A_TWO_STEP_MASS_RECON.json"

Q = 1 << 32
스모크나눗수 = 100
최대시간초 = 1_200.0
최대RSS바이트 = 3_000_000_000
최소실마리 = 128


class 개발오류(RuntimeError):
    pass


class 자원지킴이:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.peak_rss = 0
        self.checks = 0
        self.last_stage = "START"

    def check(self, stage: str) -> None:
        self.checks += 1
        self.last_stage = stage
        rss = int(v221.frozen.process_rss_bytes())
        self.peak_rss = max(self.peak_rss, rss)
        elapsed = time.monotonic() - self.started
        if elapsed > 최대시간초:
            raise 개발오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 최대RSS바이트:
            raise 개발오류(f"NOT_TESTED_RESOURCE RSS초과 stage={stage} rss={rss}")

    def snapshot(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return {
            "elapsed_seconds": time.monotonic() - self.started,
            "peak_rss_bytes": self.peak_rss,
            "time_limit_seconds": 최대시간초,
            "memory_limit_bytes": 최대RSS바이트,
            "checks": self.checks,
            "last_stage": self.last_stage,
        }


def 간선수집(
    rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    guard: 자원지킴이,
    label: str,
) -> tuple[Counter[int], Mapping[str, Any]]:
    edges: Counter[int] = collections.Counter()
    records = 0
    sentences = 0
    invalid = 0
    for record_index, (_record, text) in enumerate(v221.선택본문(rows, "train"), 1):
        records += 1
        for _sentence, _sentence_hash, tokens in v221.문장들(text):
            sentences += 1
            for position in range(len(tokens) - 1):
                left_word, right_word = tokens[position], tokens[position + 1]
                if not (
                    v221.적격(left_word, valid_chars)
                    and v221.적격(right_word, valid_chars)
                ):
                    invalid += 1
                    continue
                left = registry.intern_word(left_word)
                right = registry.intern_word(right_word)
                edges[v229.pair_key(left, right)] += 1
        if record_index % 128 == 0:
            guard.check(f"{label}_READ_EDGES")
    guard.check(f"{label}_EDGES_READY")
    return edges, {
        "records": records,
        "sentences": sentences,
        "edge_occurrences": int(sum(edges.values())),
        "edge_types": len(edges),
        "noneligible_adjacent_pairs": invalid,
    }


def 인접표(
    edges: Mapping[int, int],
) -> tuple[
    dict[int, dict[int, int]],
    dict[int, set[int]],
    Counter[int],
    Counter[int],
    Counter[int],
]:
    outgoing: dict[int, dict[int, int]] = collections.defaultdict(dict)
    incoming: dict[int, set[int]] = collections.defaultdict(set)
    out_total: Counter[int] = collections.Counter()
    frequency: Counter[int] = collections.Counter()
    indegree: Counter[int] = collections.Counter()
    for packed, count_value in edges.items():
        left, right = v229.pair_unpack(packed)
        count = int(count_value)
        outgoing[left][right] = count
        incoming[right].add(left)
        out_total[left] += count
        frequency[left] += count
        frequency[right] += count
        indegree[right] += 1
    return dict(outgoing), dict(incoming), out_total, frequency, indegree


def 층(bridge: int, outgoing: Mapping[int, Mapping[int, int]], out_total: Mapping[int, int]) -> tuple[int, int]:
    degree = max(1, len(outgoing.get(bridge, {})))
    total = max(1, int(out_total.get(bridge, 0)))
    return (degree.bit_length() - 1, total.bit_length() - 1)


def 분모뒤섞기(
    q32: Mapping[int, int],
    outgoing: Mapping[int, Mapping[int, int]],
    out_total: Mapping[int, int],
    label: str,
) -> tuple[dict[int, int], Mapping[str, Any]]:
    strata: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for bridge in q32:
        strata[층(bridge, outgoing, out_total)].append(bridge)
    result = dict(q32)
    donors = 0
    fixed_donors = 0
    before = collections.Counter(q32.values())
    for key in sorted(strata):
        bridges = sorted(strata[key])
        if len(bridges) < 2:
            continue
        seed_payload = f"GLIM3_231A_Q32_SHUFFLE|{label}|{key}".encode("utf-8")
        rng = random.Random(int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big"))
        order = list(range(len(bridges)))
        for right in range(len(order) - 1, 0, -1):
            left = rng.randrange(right)
            order[right], order[left] = order[left], order[right]
        for index, donor in enumerate(order):
            donors += 1
            fixed_donors += int(index == donor)
            result[bridges[index]] = q32[bridges[donor]]
    after = collections.Counter(result.values())
    if fixed_donors or before != after:
        raise 개발오류(
            f"{label} 분모뒤섞기 위반 fixed={fixed_donors} multiset={before != after}"
        )
    return result, {
        "strata": len(strata),
        "shuffled_bridges": donors,
        "donor_fixed_points": fixed_donors,
        "q32_multiset_exact": before == after,
    }


def 문항점수(
    questions: Sequence[Mapping[str, Any]],
    edges: Mapping[int, int],
    label: str,
) -> tuple[dict[str, np.ndarray], Mapping[str, Any], Mapping[int, int], Mapping[int, int]]:
    outgoing, incoming, out_total, frequency, indegree = 인접표(edges)
    q32 = {bridge: Q // total for bridge, total in out_total.items() if total > 0}
    broken_q32, shuffle_audit = 분모뒤섞기(q32, outgoing, out_total, label)
    max_degree = max((len(row) for row in outgoing.values()), default=1)
    shape = (len(questions), 8)
    scores = {
        name: np.zeros(shape, dtype=np.int64)
        for name in (
            "main",
            "raw_C2",
            "unweighted_bridge",
            "resource_allocation",
            "denominator_shuffle",
        )
    }
    maximum_python_score = 0
    for qi, question in enumerate(questions):
        cue = int(question["cue"])
        left = outgoing.get(cue, {})
        for ci, candidate_value in enumerate(question["candidates"]):
            candidate = int(candidate_value)
            bridges = left.keys() & incoming.get(candidate, set())
            values = {name: 0 for name in scores}
            for bridge in bridges:
                product = int(left[bridge]) * int(outgoing[bridge][candidate])
                values["raw_C2"] += product
                values["unweighted_bridge"] += 1
                values["resource_allocation"] += max_degree // max(
                    1, len(outgoing.get(bridge, {}))
                )
                values["main"] += product * int(q32[bridge])
                values["denominator_shuffle"] += product * int(broken_q32[bridge])
            for name, value in values.items():
                if value > np.iinfo(np.int64).max:
                    raise 개발오류(f"{label} int64 넘침 name={name} value={value}")
                scores[name][qi, ci] = value
                maximum_python_score = max(maximum_python_score, value)
    simple = v226.단순대조점수(questions, frequency, indegree)
    scores.update(simple)
    return scores, {
        **shuffle_audit,
        "Q": Q,
        "q32_min": min(q32.values(), default=0),
        "q32_max": max(q32.values(), default=0),
        "out_total_max": max(out_total.values(), default=0),
        "maximum_python_score": maximum_python_score,
        "int64_max": int(np.iinfo(np.int64).max),
        "overflow": False,
    }, frequency, indegree


def 직접지지(questions: Sequence[Mapping[str, Any]], edges: Mapping[int, int]) -> int:
    return sum(
        int(edges.get(v229.pair_key(int(question["cue"]), int(candidate)), 0))
        for question in questions
        for candidate in question["candidates"]
    )


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    signature = v226.행서명(main)
    differences: dict[str, float] = {}
    cues: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(signature != v226.행서명(control), axis=1)
        differences[name] = float(np.mean(changed))
        cues[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "row_difference_fraction": differences,
        "changed_unique_cues": cues,
        "main_nonzero_candidate_cells": int(np.count_nonzero(main)),
        "performance_opened": False,
    }


def 한방향(
    label: str,
    rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    questions: Sequence[Mapping[str, Any]],
    guard: 자원지킴이,
) -> tuple[Mapping[str, Any], dict[str, np.ndarray]]:
    edges, collection = 간선수집(rows, registry, valid_chars, guard, label)
    scores, flow_audit, _frequency, _indegree = 문항점수(questions, edges, label)
    activation = 직접발동(
        scores["main"],
        {name: value for name, value in scores.items() if name != "main"},
        questions,
    )
    support = 직접지지(questions, edges)
    if support:
        raise 개발오류(f"{label} support-0 위반={support}")
    body = {
        "documents": len(rows),
        "collection": collection,
        "flow": flow_audit,
        "activation": activation,
        "score_audits": {name: v226.점수감사(value) for name, value in scores.items()},
        "direct_support": support,
        "answer_fields_used": 0,
    }
    del edges
    gc.collect()
    guard.check(f"{label}_COMPLETE")
    return body, scores


def 합의(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def 판정(
    bodies: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
    peak_rss: int,
) -> tuple[str, Mapping[str, Any]]:
    main_agreement = 합의(scores["R"]["main"], scores["W"]["main"])
    broken_agreement = 합의(
        scores["R"]["denominator_shuffle"],
        scores["W"]["denominator_shuffle"],
    )
    agreement = {
        "main": main_agreement,
        "denominator_shuffle": broken_agreement,
        "gain_over_structure_breaking_control": main_agreement - broken_agreement,
    }
    if smoke:
        checks = {
            label: {
                "edge_occurrences_ge_1024": int(body["collection"]["edge_occurrences"]) >= 1_024,
                "shuffled_bridges_ge_32": int(body["flow"]["shuffled_bridges"]) >= 32,
                "support0_exact": int(body["direct_support"]) == 0,
                "q32_multiset_exact": bool(body["flow"]["q32_multiset_exact"]),
                "int64_clean": not bool(body["flow"]["overflow"]),
            }
            for label, body in bodies.items()
        }
        resource_ok = peak_rss <= 750 * (1 << 20)
        passed = all(all(row.values()) for row in checks.values()) and resource_ok
        return (
            "GLIM3_231A_SMOKE_PASS" if passed else "GLIM3_231A_NOT_TESTED_SMOKE",
            {
                "directions": checks,
                "smoke_peak_rss_le_750MiB": resource_ok,
                "agreement": agreement,
                "full_recon_allowed": passed,
                "performance_opened": False,
            },
        )

    gain = agreement["gain_over_structure_breaking_control"]
    directions: dict[str, Any] = {}
    all_pass = True
    for label, body in bodies.items():
        diff = body["activation"]["row_difference_fraction"]
        cues = body["activation"]["changed_unique_cues"]
        checks = {
            "C2_row_diff_ge_30pct": float(diff["raw_C2"]) >= 0.30,
            "C2_changed_cues_ge_128": int(cues["raw_C2"]) >= 최소실마리,
            "shuffle_row_diff_ge_30pct": float(diff["denominator_shuffle"]) >= 0.30,
            "shuffle_changed_cues_ge_128": int(cues["denominator_shuffle"]) >= 최소실마리,
            "resource_row_diff_ge_10pct": float(diff["resource_allocation"]) >= 0.10,
            "resource_changed_cues_ge_128": int(cues["resource_allocation"]) >= 최소실마리,
            "agreement_gain_ge_5pct": gain >= 0.05,
            "support0_exact": int(body["direct_support"]) == 0,
            "q32_multiset_exact": bool(body["flow"]["q32_multiset_exact"]),
            "denominator_donor_fixed_points_zero": int(body["flow"]["donor_fixed_points"]) == 0,
            "int64_clean": not bool(body["flow"]["overflow"]),
        }
        passed = all(checks.values())
        all_pass &= passed
        directions[label] = {"checks": checks, "pass": passed}
    return (
        (
            "GLIM3_231A_TWO_STEP_MASS_DIRECT_ACTIVATION_PASS"
            if all_pass
            else "GLIM3_231A_CLOSE_TWO_STEP_MASS_CONSERVATION"
        ),
        {
            "directions": directions,
            "agreement": agreement,
            "performance_opened": False,
            "answer_fields_used": 0,
            "retuning_allowed": False,
        },
    )


def 자기시험() -> Mapping[str, Any]:
    edges = {
        v229.pair_key(1, 2): 4,
        v229.pair_key(2, 4): 3,
        v229.pair_key(2, 5): 1,
        v229.pair_key(1, 3): 2,
        v229.pair_key(3, 4): 1,
        v229.pair_key(3, 5): 1,
    }
    outgoing, _incoming, out_total, _frequency, _indegree = 인접표(edges)
    if out_total[2] != 4 or out_total[3] != 2:
        raise 개발오류("SELFTEST OUT")
    q2 = Q // out_total[2]
    q3 = Q // out_total[3]
    score4 = 4 * 3 * q2 + 2 * 1 * q3
    score5 = 4 * 1 * q2 + 2 * 1 * q3
    if not score4 > score5:
        raise 개발오류("SELFTEST 흐름순위")
    shuffled, audit = 분모뒤섞기(
        {2: q2, 3: q3, 6: Q // 8, 7: Q // 12},
        {2: outgoing[2], 3: outgoing[3], 6: {8: 1, 9: 1}, 7: {8: 1, 9: 1}},
        {2: 4, 3: 2, 6: 8, 7: 12},
        "TOY",
    )
    if not audit["q32_multiset_exact"] or audit["donor_fixed_points"]:
        raise 개발오류("SELFTEST 분모뒤섞기")
    return {
        "status": "SELF_TEST_PASS",
        "flow_prefers_stronger_conditional_path": True,
        "q32_multiset_preserved": True,
        "shuffled_values": sorted(shuffled.values()),
    }


def 실행(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = 자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음: {card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    question_text, question_audit = v226.가린문항들(source_questions, False)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)  # type: ignore[arg-type]
    addressed_questions, address_audit = v226.문항주소(question_text, dictionary)
    registry = v229.주소표(dictionary)
    questions = v229.query_ids(addressed_questions, registry)
    codec, _ = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    all_rows, provenance = v221.계보읽기(guard)  # type: ignore[arg-type]
    selected, sample_audit = v229.fixed_rows(all_rows, smoke)
    left, right, split_audit = v226.절반나누기(selected, v229.분할표지)

    bodies: dict[str, Mapping[str, Any]] = {}
    score_sets: dict[str, Mapping[str, np.ndarray]] = {}
    for label, rows in (("R", left), ("W", right)):
        body, score_set = 한방향(
            label, rows, registry, valid_chars, questions, guard
        )
        bodies[label] = body
        score_sets[label] = score_set
    verdict, gate = 판정(bodies, score_sets, smoke, guard.peak_rss)
    return {
        "experiment": 실험명,
        "mode": "smoke_1_over_100" if smoke else "full_train_direct_recon",
        "verdict": verdict,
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
            "rw_split": split_audit,
        },
        "codec": {**dict(codec_audit), **dict(registry.audit())},
        "algorithm": {
            "formula": "sum C(u,b)*C(b,v)*floor(2^32/OUT(b))",
            "path_horizon": 2,
            "fixed_Q": Q,
            "backprop": False,
            "float_learning": False,
            "hamming_semantics": False,
        },
        "bodies": bodies,
        "gate": gate,
        "resources": guard.snapshot(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False, sort_keys=True))
        return 0
    root = args.root.resolve()
    output = root / (스모크영수증 if args.smoke else 정찰영수증)
    try:
        result = 실행(root, args.smoke)
        v226.원자JSON(output, result)
        print(json.dumps({"verdict": result["verdict"], "receipt": str(output)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        failure = {
            "experiment": 실험명,
            "verdict": "NOT_TESTED_EXECUTION_ERROR",
            "performance_opened": False,
            "answer_fields_used": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "source_sha256": v226.파일SHA(Path(__file__).resolve()),
        }
        v226.원자JSON(output, failure)
        print(json.dumps(failure, ensure_ascii=False, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
