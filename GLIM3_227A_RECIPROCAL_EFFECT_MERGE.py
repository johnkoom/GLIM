#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 227A reciprocal exact effect-merge natural activation probe.

Different GLIM58 word addresses are merged only when their pooled exact next-word
model shortens predictive integer code in both document halves.  This file never
reads answer fields or opens accuracy.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226


실험명 = "GLIM3_227A_RECIPROCAL_EFFECT_MERGE"
카드이름 = "GLIM3_227A_동효과합류_글몸몫_자연직접발동_개발카드.md"
스모크영수증 = "GLIM3_227A_EFFECT_MERGE_SMOKE.json"
정찰영수증 = "GLIM3_227A_EFFECT_MERGE_DIRECT_RECON.json"
최소지지 = 32

주소 = v226.주소
몫 = tuple[주소, ...]


class 개발오류(RuntimeError):
    pass


def 다음횟수(
    streams: Sequence[Sequence[주소]],
) -> tuple[dict[주소, Counter[주소]], Counter[주소], Counter[주소]]:
    outgoing: dict[주소, Counter[주소]] = collections.defaultdict(collections.Counter)
    support: Counter[주소] = collections.Counter()
    global_next: Counter[주소] = collections.Counter()
    for sentence in streams:
        for source, target in zip(sentence, sentence[1:]):
            outgoing[source][target] += 1
            support[source] += 1
            global_next[target] += 1
    return dict(outgoing), support, global_next


def 합계표(
    members: Sequence[주소], rows: Mapping[주소, Mapping[주소, int]]
) -> Counter[주소]:
    result: Counter[주소] = collections.Counter()
    for member in members:
        result.update({target: int(count) for target, count in rows.get(member, {}).items()})
    return result


def 부호비용(model: Mapping[주소, int], observations: Mapping[주소, int]) -> int:
    total = int(sum(model.values()))
    alphabet = len(model) + 1
    numerator = total + alphabet
    return sum(
        int(count)
        * v226.ceil_log2_ratio(numerator, int(model.get(target, 0)) + 1)
        for target, count in observations.items()
    )


def 몫열쇠(members: Sequence[주소]) -> tuple[주소, ...]:
    return tuple(sorted(members))


def 몫합류(
    rows_d: Mapping[주소, Mapping[주소, int]],
    rows_e: Mapping[주소, Mapping[주소, int]],
    support_d: Mapping[주소, int],
    support_e: Mapping[주소, int],
    reciprocal: bool,
) -> tuple[list[몫], Mapping[str, Any]]:
    eligible = sorted(
        word
        for word in set(support_d) & set(support_e)
        if int(support_d.get(word, 0)) >= 최소지지
        and int(support_e.get(word, 0)) >= 최소지지
    )
    clusters: list[몫] = [(word,) for word in eligible]
    merges: list[Mapping[str, Any]] = []
    pair_evaluations = 0
    while True:
        best: tuple[int, tuple[주소, ...], int, int, int, int] | None = None
        for left in range(len(clusters)):
            a = clusters[left]
            da = 합계표(a, rows_d)
            ea = 합계표(a, rows_e)
            for right in range(left + 1, len(clusters)):
                pair_evaluations += 1
                b = clusters[right]
                db = 합계표(b, rows_d)
                eb = 합계표(b, rows_e)
                pooled_d = da + db
                pooled_e = ea + eb
                separate_forward = 부호비용(da, ea) + 부호비용(db, eb)
                pooled_forward = 부호비용(pooled_d, pooled_e)
                save_forward = separate_forward - pooled_forward
                separate_reverse = 부호비용(ea, da) + 부호비용(eb, db)
                pooled_reverse = 부호비용(pooled_e, pooled_d)
                save_reverse = separate_reverse - pooled_reverse
                allowed = save_forward > 0 and (save_reverse > 0 if reciprocal else True)
                if not allowed:
                    continue
                merged_key = 몫열쇠(a + b)
                total_saving = save_forward + (save_reverse if reciprocal else 0)
                candidate = (
                    int(total_saving),
                    merged_key,
                    left,
                    right,
                    int(save_forward),
                    int(save_reverse),
                )
                if best is None or candidate[0] > best[0] or (
                    candidate[0] == best[0] and candidate[1] < best[1]
                ):
                    best = candidate
        if best is None:
            break
        _total, merged_key, left, right, saving_forward, saving_reverse = best
        left_members = clusters[left]
        right_members = clusters[right]
        merges.append(
            {
                "step": len(merges) + 1,
                "left_size": len(left_members),
                "right_size": len(right_members),
                "merged_size": len(merged_key),
                "forward_integer_bits_saved": saving_forward,
                "reverse_integer_bits_saved": saving_reverse,
            }
        )
        clusters = [
            cluster
            for index, cluster in enumerate(clusters)
            if index not in {left, right}
        ]
        clusters.append(merged_key)
        clusters.sort()
    return clusters, {
        "reciprocal": reciprocal,
        "eligible_addresses": len(eligible),
        "final_clusters": len(clusters),
        "merge_steps": len(merges),
        "nontrivial_clusters": sum(len(cluster) >= 2 for cluster in clusters),
        "merged_addresses": sum(len(cluster) for cluster in clusters if len(cluster) >= 2),
        "largest_cluster_addresses": max((len(cluster) for cluster in clusters), default=0),
        "pair_evaluations": pair_evaluations,
        "merge_receipts": merges,
        "strict_rule": "forward saving > 0 and reverse saving > 0"
        if reciprocal
        else "forward saving > 0",
    }


@dataclass
class 합류모형:
    mapping: Mapping[주소, 몫]
    rows: Mapping[몫, Counter[주소]]
    occupancy: Mapping[몫, int]
    global_next: Counter[주소]
    raw_rows: Mapping[주소, Mapping[주소, int]]
    nontrivial: frozenset[몫]


def 모형만들기(
    clusters: Sequence[몫], full_streams: Sequence[Sequence[주소]]
) -> 합류모형:
    raw_rows, _support, global_next = 다음횟수(full_streams)
    mapping: dict[주소, 몫] = {}
    rows: dict[몫, Counter[주소]] = {}
    occupancy: dict[몫, int] = {}
    for cluster in clusters:
        key = 몫열쇠(cluster)
        rows[key] = 합계표(key, raw_rows)
        occupancy[key] = int(sum(rows[key].values()))
        for word in key:
            mapping[word] = key
    nontrivial = frozenset(key for key in rows if len(key) >= 2)
    return 합류모형(
        mapping,
        rows,
        occupancy,
        global_next,
        raw_rows,
        nontrivial,
    )


def 몫찾기(model: 합류모형, word: 주소) -> 몫:
    return model.mapping.get(word, (word,))


def 몫행(model: 합류모형, cluster: 몫) -> Mapping[주소, int]:
    if cluster in model.rows:
        return model.rows[cluster]
    if len(cluster) == 1:
        return model.raw_rows.get(cluster[0], {})
    raise 개발오류("합류몫 행 누락")


def 몫점유(model: 합류모형, cluster: 몫) -> int:
    if cluster in model.occupancy:
        return int(model.occupancy[cluster])
    return int(sum(몫행(model, cluster).values()))


def 합류결속뒤섞기(model: 합류모형) -> 합류모형:
    words = sorted(model.mapping)
    if len(words) < 2:
        return model
    ordered = sorted(
        words,
        key=lambda word: hashlib.sha256(
            b"GLIM3_227A_BINDING_SHUFFLE" + repr(word).encode("ascii")
        ).digest(),
    )
    rotated = ordered[1:] + ordered[:1]
    mapping = {word: model.mapping[donor] for word, donor in zip(ordered, rotated)}
    fixed_points = sum(mapping[word] == model.mapping[word] for word in words)
    if fixed_points:
        # 같은 몫 안의 주소가 서로 자리를 바꾼 경우도 결속고정점이다. 한 칸씩 더
        # 돌려 완전 탐색하되, 몫이 하나뿐이면 파괴 불가능하여 원본과 동률로 둔다.
        for shift in range(2, len(words)):
            candidate = {
                word: model.mapping[ordered[(index + shift) % len(words)]]
                for index, word in enumerate(ordered)
            }
            if all(candidate[word] != model.mapping[word] for word in words):
                mapping = candidate
                fixed_points = 0
                break
    if fixed_points and len(set(model.mapping.values())) > 1:
        raise 개발오류(f"합류결속 뒤섞기 고정점={fixed_points}")
    return 합류모형(
        mapping,
        model.rows,
        model.occupancy,
        model.global_next,
        model.raw_rows,
        model.nontrivial,
    )


def singleton모형(full_streams: Sequence[Sequence[주소]]) -> 합류모형:
    raw_rows, _support, global_next = 다음횟수(full_streams)
    words = sorted(raw_rows)
    clusters = [(word,) for word in words]
    return 모형만들기(clusters, full_streams)


def 점수행(
    model: 합류모형,
    first_edges: Mapping[주소, Mapping[주소, int]],
    questions: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, Mapping[str, Any]]:
    scores = np.zeros((len(questions), 8), dtype=np.int64)
    vocabulary = len(model.global_next) + 1
    global_total = int(sum(model.global_next.values()))
    candidate_words = {
        candidate for question in questions for candidate in question["candidates"]
    }
    global_cost = {
        candidate: v226.ceil_log2_ratio(
            global_total + vocabulary,
            int(model.global_next.get(candidate, 0)) + 1,
        )
        for candidate in candidate_words
    }
    gain_cache: dict[tuple[몫, 주소], int] = {}
    touched_questions = 0
    touched_cues: set[str] = set()
    nontrivial_paths = 0

    def gain(cluster: 몫, candidate: 주소) -> int:
        key = (cluster, candidate)
        cached = gain_cache.get(key)
        if cached is not None:
            return cached
        row = 몫행(model, cluster)
        cost = v226.ceil_log2_ratio(
            몫점유(model, cluster) + vocabulary,
            int(row.get(candidate, 0)) + 1,
        )
        value = int(global_cost[candidate]) - cost
        gain_cache[key] = value
        return value

    for qi, question in enumerate(questions):
        touched = False
        for bridge, first_count in first_edges.get(question["cue"], {}).items():
            cluster = 몫찾기(model, bridge)
            if cluster in model.nontrivial:
                touched = True
                nontrivial_paths += 1
            for ci, candidate in enumerate(question["candidates"]):
                scores[qi, ci] += int(first_count) * gain(cluster, candidate)
        if touched:
            touched_questions += 1
            touched_cues.add(str(question["cue_text"]))
    return scores, {
        "touched_questions": touched_questions,
        "touched_fraction": touched_questions / max(1, len(questions)),
        "touched_unique_cues": len(touched_cues),
        "nontrivial_bridge_paths": nontrivial_paths,
        "cached_cluster_candidate_gains": len(gain_cache),
    }


def 모형건강(model: 합류모형) -> Mapping[str, Any]:
    merged = [cluster for cluster in model.nontrivial]
    merged_addresses = sum(len(cluster) for cluster in merged)
    largest = max((len(cluster) for cluster in merged), default=0)
    return {
        "nontrivial_clusters": len(merged),
        "merged_addresses": merged_addresses,
        "largest_cluster_addresses": largest,
        "largest_cluster_fraction_of_merged": largest / max(1, merged_addresses),
        "mapping_addresses": len(model.mapping),
        "next_types_median": float(
            np.median([len(model.rows[cluster]) for cluster in merged])
        ) if merged else 0.0,
    }


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = v226.행서명(main)
    fractions: dict[str, float] = {}
    cue_counts: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != v226.행서명(control), axis=1)
        fractions[name] = float(np.mean(changed))
        cue_counts[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "row_difference_fraction": fractions,
        "changed_unique_cues": cue_counts,
        "performance_opened": False,
    }


def 한방향(
    name: str,
    state_d: Sequence[Sequence[주소]],
    state_e: Sequence[Sequence[주소]],
    state_full: Sequence[Sequence[주소]],
    first_full: Sequence[Sequence[주소]],
    questions: Sequence[Mapping[str, Any]],
    guard: v226.자원지킴이,
) -> tuple[Mapping[str, Any], Mapping[str, np.ndarray]]:
    rows_d, support_d, _global_d = 다음횟수(state_d)
    rows_e, support_e, _global_e = 다음횟수(state_e)
    reciprocal_clusters, reciprocal_audit = 몫합류(
        rows_d, rows_e, support_d, support_e, reciprocal=True
    )
    one_way_clusters, one_way_audit = 몫합류(
        rows_d, rows_e, support_d, support_e, reciprocal=False
    )
    guard.check(f"{name}_MERGE_COMPLETE")
    main_model = 모형만들기(reciprocal_clusters, state_full)
    one_way_model = 모형만들기(one_way_clusters, state_full)
    unmerged_model = singleton모형(state_full)
    shuffled_model = 합류결속뒤섞기(main_model)
    first_edges = v226.첫다리세기(first_full)
    second_edges = v226.첫다리세기(state_full)
    frequency: Counter[주소] = collections.Counter()
    indegree: Counter[주소] = collections.Counter()
    for sentence in state_full:
        frequency.update(sentence)
        for _source, target in zip(sentence, sentence[1:]):
            indegree[target] += 1
    guard.check(f"{name}_EXACT_MODELS")
    main_scores, main_path = 점수행(main_model, first_edges, questions)
    unmerged_scores, unmerged_path = 점수행(unmerged_model, first_edges, questions)
    shuffled_scores, shuffled_path = 점수행(shuffled_model, first_edges, questions)
    one_way_scores, one_way_path = 점수행(one_way_model, first_edges, questions)
    c2_scores = v226.raw_c2점수(first_edges, second_edges, questions)
    simple = v226.단순대조점수(questions, frequency, indegree)
    scores = {
        "main_reciprocal_merge": main_scores,
        "unmerged": unmerged_scores,
        "binding_shuffle": shuffled_scores,
        "one_way_merge": one_way_scores,
        "raw_C2": c2_scores,
        **simple,
    }
    guard.check(f"{name}_SCORE_COMPLETE")
    activation = 직접발동(
        main_scores,
        {key: value for key, value in scores.items() if key != "main_reciprocal_merge"},
        questions,
    )
    direct_support = sum(
        int(first_edges.get(question["cue"], {}).get(candidate, 0))
        for question in questions
        for candidate in question["candidates"]
    )
    if direct_support:
        raise 개발오류(f"{name} support-0 위반={direct_support}")
    result = {
        "merge": {
            "reciprocal": reciprocal_audit,
            "one_way": one_way_audit,
        },
        "health": 모형건강(main_model),
        "paths": {
            "main": main_path,
            "unmerged": unmerged_path,
            "binding_shuffle": shuffled_path,
            "one_way": one_way_path,
        },
        "activation": activation,
        "score_audits": {key: v226.점수감사(value) for key, value in scores.items()},
        "direct_query_candidate_support": direct_support,
        "answer_fields_used": 0,
    }
    return result, scores


def 방향합의(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def 판정(
    directions: Mapping[str, Mapping[str, Any]],
    score_sets: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
) -> tuple[str, Mapping[str, Any]]:
    main_agreement = 방향합의(
        score_sets["R_state_W_first"]["main_reciprocal_merge"],
        score_sets["W_state_R_first"]["main_reciprocal_merge"],
    )
    unmerged_agreement = 방향합의(
        score_sets["R_state_W_first"]["unmerged"],
        score_sets["W_state_R_first"]["unmerged"],
    )
    agreement_gain = main_agreement - unmerged_agreement
    agreement = {
        "main_pair_sign_agreement": main_agreement,
        "unmerged_pair_sign_agreement": unmerged_agreement,
        "gain": agreement_gain,
    }
    if smoke:
        return "GLIM3_227A_SMOKE_PASS", {
            "performance_opened": False,
            "agreement": agreement,
        }
    base_rate = any(
        int(result["merge"]["reciprocal"]["eligible_addresses"]) < 32
        for result in directions.values()
    )
    rows: dict[str, Any] = {}
    all_pass = True
    for name, result in directions.items():
        health = result["health"]
        activation = result["activation"]
        diff = activation["row_difference_fraction"]
        cues = activation["changed_unique_cues"]
        checks = {
            "nontrivial_clusters_ge_2": int(health["nontrivial_clusters"]) >= 2,
            "merged_addresses_ge_32": int(health["merged_addresses"]) >= 32,
            "largest_cluster_le_50pct": float(
                health["largest_cluster_fraction_of_merged"]
            ) <= 0.50,
            "touched_unique_cues_ge_128": int(
                result["paths"]["main"]["touched_unique_cues"]
            ) >= 128,
            "unmerged_row_diff_ge_10pct": float(diff["unmerged"]) >= 0.10,
            "unmerged_changed_cues_ge_128": int(cues["unmerged"]) >= 128,
            "binding_shuffle_row_diff_ge_30pct": float(diff["binding_shuffle"]) >= 0.30,
            "binding_shuffle_changed_cues_ge_128": int(cues["binding_shuffle"]) >= 128,
            "direction_agreement_gain_ge_5pct": agreement_gain >= 0.05,
            "support0_exact": int(result["direct_query_candidate_support"]) == 0,
        }
        rows[name] = {"checks": checks, "pass": all(checks.values())}
        all_pass &= all(checks.values())
    if base_rate:
        verdict = "GLIM3_227A_NOT_TESTED_BASE_RATE"
    elif all_pass:
        verdict = "GLIM3_227A_DIRECT_ACTIVATION_PASS"
    else:
        verdict = "GLIM3_227A_CLOSE_RECIPROCAL_EFFECT_MERGE"
    return verdict, {
        "directions": rows,
        "agreement": agreement,
        "performance_opened": False,
        "answer_fields_used": 0,
        "retuning_allowed": False,
    }


def self_test() -> Mapping[str, Any]:
    a, b, c, d = ((index,) for index in range(1, 5))
    rows_d = {
        a: collections.Counter({c: 39, d: 1}),
        b: collections.Counter({c: 1, d: 39}),
    }
    rows_e = {
        a: collections.Counter({c: 1, d: 39}),
        b: collections.Counter({c: 39, d: 1}),
    }
    support_d = collections.Counter({a: 40, b: 40})
    support_e = collections.Counter({a: 40, b: 40})
    clusters, audit = 몫합류(rows_d, rows_e, support_d, support_e, True)
    if len(clusters) != 1 or len(clusters[0]) != 2:
        raise 개발오류(f"SELFTEST reciprocal merge failed clusters={clusters}")
    if 부호비용(rows_d[a], rows_e[a]) <= 0:
        raise 개발오류("SELFTEST code cost")
    return {
        "status": "SELF_TEST_PASS",
        "clusters": len(clusters),
        "audit": audit,
    }


def run(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = v226.자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음: {card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    questions_text, question_audit = v226.가린문항들(source_questions, smoke)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)
    questions, address_audit = v226.문항주소(questions_text, dictionary)
    lineage_guard = v221.자원지킴이()
    rows, provenance = v221.계보읽기(lineage_guard)
    chosen, sample_audit = v226.행고르기(
        rows, v226.스모크나눗수 if smoke else v226.정찰나눗수
    )
    left, right, rw_audit = v226.절반나누기(chosen, v226.분할표지)
    left_d, left_e, left_de = v226.절반나누기(left, v226.증거분할표지 + b"_R")
    right_d, right_e, right_de = v226.절반나누기(right, v226.증거분할표지 + b"_W")
    groups = {
        "R": {row.ordinal for row in left},
        "W": {row.ordinal for row in right},
        "R_D": {row.ordinal for row in left_d},
        "R_E": {row.ordinal for row in left_e},
        "W_D": {row.ordinal for row in right_d},
        "W_E": {row.ordinal for row in right_e},
    }
    streams, stream_audit = v226.자연글몸흐름읽기(
        chosen, groups, dictionary, guard
    )
    direction_results: dict[str, Mapping[str, Any]] = {}
    score_sets: dict[str, Mapping[str, np.ndarray]] = {}
    result, scores = 한방향(
        "R_STATE_W_FIRST",
        streams["R_D"], streams["R_E"], streams["R"], streams["W"],
        questions, guard,
    )
    direction_results["R_state_W_first"] = result
    score_sets["R_state_W_first"] = scores
    result, scores = 한방향(
        "W_STATE_R_FIRST",
        streams["W_D"], streams["W_E"], streams["W"], streams["R"],
        questions, guard,
    )
    direction_results["W_state_R_first"] = result
    score_sets["W_state_R_first"] = scores
    verdict, gate = 판정(direction_results, score_sets, smoke)
    source = Path(__file__).resolve()
    receipt = {
        "experiment": 실험명,
        "mode": "smoke_1_over_1000" if smoke else "recon_1_percent",
        "verdict": verdict,
        "performance_opened": False,
        "answer_fields_used": 0,
        "files": {
            "source": source.name,
            "source_sha256": v226.파일SHA(source),
            "card": card.name,
            "card_sha256": v226.파일SHA(card),
            "dependency_226A_sha256": v226.파일SHA(root / "GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE.py"),
        },
        "manifest": manifest_audit,
        "questions": {**question_audit, **address_audit},
        "corpus": {
            "provenance": provenance,
            "sample": sample_audit,
            "rw_split": rw_audit,
            "R_de_split": left_de,
            "W_de_split": right_de,
            "stream": stream_audit,
        },
        "codec": codec_audit,
        "algorithm": {
            "minimum_support_D_E": 최소지지,
            "reciprocal_strict_integer_code_merge": True,
            "all_cluster_pairs_enumerated": True,
            "fixed_K": None,
            "top_k_or_eviction": False,
            "hamming_semantics": False,
            "float_learning": False,
            "backprop": False,
        },
        "directions": direction_results,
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
    print(json.dumps({
        "experiment": result["experiment"],
        "mode": result["mode"],
        "verdict": result["verdict"],
        "performance_opened": result["performance_opened"],
        "resources": result["resources"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
