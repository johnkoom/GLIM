#!/usr/bin/env python3
"""GLIM3 306P: 동결 101 문맥상태로 낱말 연결 원형을 국소 정수학습한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_303Q_LOCAL_SUBGRAPH_TEACHER_CEILING as g303


코드판 = "GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES_V1"
카드 = Path("GLIM3_306P_동결101문맥상태_단어연결원형학습카드.md")
결과 = Path("glim3_306p_frozen101_context_state_word_prototypes_results.json")
씨앗 = 306_001
대조씨앗 = (306_501, 306_502, 306_503)
시험질의수 = 300
후보수 = 8


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def json기본(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"JSON으로 바꿀 수 없는 자료형: {type(value)!r}")


def 원자저장(payload: dict, path: Path) -> None:

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json기본) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def 문장본문과사건(words, word_to_address, word_id):
    text = " ".join(words)
    positions = []
    targets = []
    pair_indices = []
    cursor = 0
    for index, word in enumerate(words):
        if index:
            # 이 공백까지 읽은 상태가 바로 다음 낱말을 맞히는 문맥상태다.
            cursor += 1
            address = word_to_address.get(word)
            if address in word_id:
                positions.append(cursor - 1)
                targets.append(word_id[address])
                pair_indices.append(index - 1)
        cursor += len(word)
    if cursor != len(text):
        raise AssertionError("문장 위치 계산이 본문 길이와 다르다")
    return text, positions, targets, pair_indices


def 상태추출(
    rows,
    word_to_address,
    word_id,
    model,
    char2idx,
    device,
    batch_size: int,
    wanted=None,
):
    """실제 101 자료형으로 문맥상태 부호를 뽑는다. wanted=None이면 모든 사건."""
    prepared = []
    oov_chars = 0
    total_chars = 0
    for digest, words in rows:
        text, positions, targets, _pair_indices = 문장본문과사건(
            words, word_to_address, word_id
        )
        ids = [char2idx.get(char, 0) for char in text]
        oov_chars += sum(value == 0 for value in ids)
        total_chars += len(ids)
        if wanted is not None:
            selected = wanted.get(digest, ())
            if not selected:
                continue
            position_to_target = dict(zip(positions, targets))
            positions = [position for position in selected if position in position_to_target]
            targets = [position_to_target[position] for position in positions]
        if ids and positions:
            prepared.append((len(ids), digest, ids, positions, targets))

    prepared.sort(key=lambda row: row[0])
    event_states = []
    event_targets = []
    event_keys = []
    for start in range(0, len(prepared), batch_size):
        local = prepared[start : start + batch_size]
        maximum = max(row[0] for row in local)
        batch = torch.zeros((len(local), maximum), dtype=torch.long, device=device)
        for row_index, (_length, _digest, ids, _positions, _targets) in enumerate(local):
            batch[row_index, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        with torch.inference_mode(), k104.autocast_ctx():
            _logits, states = model(batch, return_states=True)
        batch_indices = []
        time_indices = []
        local_targets = []
        local_keys = []
        for row_index, (_length, digest, _ids, positions, targets) in enumerate(local):
            batch_indices.extend([row_index] * len(positions))
            time_indices.extend(positions)
            local_targets.extend(targets)
            local_keys.extend((digest, position) for position in positions)
        selected = states[
            torch.tensor(batch_indices, device=device),
            torch.tensor(time_indices, device=device),
        ]
        signs = torch.where(selected >= 0, 1, -1).to(torch.int8).cpu().numpy()
        event_states.append(signs)
        event_targets.extend(local_targets)
        event_keys.extend(local_keys)
        del batch, states, selected, signs
    width = int(k104.g101.BINARY_DIM)
    return (
        np.concatenate(event_states, axis=0) if event_states else np.empty((0, width), np.int8),
        np.asarray(event_targets, dtype=np.int32),
        event_keys,
        {
            "rows_executed": len(prepared),
            "events": len(event_targets),
            "characters": total_chars,
            "oov_characters": oov_chars,
            "oov_rate": oov_chars / max(1, total_chars),
        },
    )


def 합계장(states: np.ndarray, targets: np.ndarray, vocabulary_size: int):
    sums = np.zeros((vocabulary_size, states.shape[1]), dtype=np.int32)
    counts = np.zeros(vocabulary_size, dtype=np.int32)
    np.add.at(sums, targets, states.astype(np.int32, copy=False))
    np.add.at(counts, targets, 1)
    return sums, counts


def 빈도층들(vocabulary, frequency):
    labels = np.asarray([int(frequency[word]).bit_length() for word in vocabulary], dtype=np.int16)
    groups = {
        int(label): np.flatnonzero(labels == label).astype(np.int32)
        for label in np.unique(labels)
    }
    return labels, groups


def 빈도층뒤섞기(groups, size: int, seed: int):
    rng = np.random.default_rng(seed)
    mapping = np.arange(size, dtype=np.int32)
    fixed = 0
    for rows in groups.values():
        rows = rows.copy()
        rng.shuffle(rows)
        if len(rows) > 1:
            mapping[rows] = np.roll(rows, 1)
        else:
            fixed += 1
    return mapping, fixed


def 문맥초과원형(sums, counts, groups):
    """같은 빈도층 공통공기를 뺀 뒤 부호만 보존한다. 실수 나눗셈은 없다."""
    prototypes = np.zeros_like(sums, dtype=np.int8)
    for rows in groups.values():
        bucket_sum = sums[rows].sum(axis=0, dtype=np.int64)
        bucket_count = int(counts[rows].sum(dtype=np.int64))
        if bucket_count == 0:
            continue
        difference = (
            sums[rows].astype(np.int64) * bucket_count
            - counts[rows, None].astype(np.int64) * bucket_sum[None, :]
        )
        prototypes[rows] = np.sign(difference).astype(np.int8)
    return prototypes


def 뒤섞은원형(sums, counts, groups, seed):
    mapping, singleton_fixed = 빈도층뒤섞기(groups, len(counts), seed)
    shuffled_sums = np.zeros_like(sums)
    shuffled_counts = np.zeros_like(counts)
    shuffled_sums[mapping] = sums
    shuffled_counts[mapping] = counts
    return 문맥초과원형(shuffled_sums, shuffled_counts, groups), mapping, singleton_fixed


def 시험질의만들기(test_rows, graph, test_seen, nearby, word_id, limit, seed):
    rng = random.Random(seed)
    raw = []
    for sentence_hash, sentence in test_rows:
        for position, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if (
                source in graph["profiles"]
                and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                raw.append((sentence_hash, position, source, target))
    rng.shuffle(raw)
    output = []
    leaks = false_negatives = 0
    for sentence_hash, position, source, target in raw:
        pool = [
            word for word in nearby(target)
            if word != target
            and (source, word) not in graph["seen_pairs"]
            and (source, word) not in test_seen
        ]
        if len(pool) < 후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, 후보수 - 1)
        rng.shuffle(candidates)
        leaks += sum((source, word) in graph["seen_pairs"] for word in candidates)
        false_negatives += sum(
            word != target and (source, word) in test_seen for word in candidates
        )
        output.append((sentence_hash, position, source, target, candidates))
        if len(output) >= limit:
            break
    return output, {
        "queries": len(output),
        "graph_pair_leaks": leaks,
        "label_false_negatives": false_negatives,
    }


def 고유선택(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if len(leaders) == 1 else None


def 원형선택(prototypes, counts, state, candidates, word_id):
    indices = [word_id[word] for word in candidates]
    if any(counts[index] <= 0 or not np.any(prototypes[index]) for index in indices):
        return None, False
    scores = prototypes[indices].astype(np.int16) @ state.astype(np.int16)
    return 고유선택(scores.tolist(), candidates), True


def 원형감사(prototypes, counts):
    live = np.flatnonzero((counts > 0) & np.any(prototypes != 0, axis=1))
    digests = set()
    active = []
    for index in live:
        row = prototypes[index]
        digests.add(np.packbits(row > 0).tobytes() + np.packbits(row < 0).tobytes())
        active.append(int(np.count_nonzero(row)))
    return {
        "live_words": int(len(live)),
        "distinct_prototypes": int(len(digests)),
        "mean_active_bits": float(np.mean(active)) if active else 0.0,
        "min_active_bits": int(min(active)) if active else 0,
    }


def 자기시험():
    states = np.asarray([[1, 1, -1, -1], [1, -1, 1, -1], [-1, 1, -1, 1]], np.int8)
    targets = np.asarray([0, 0, 1], np.int32)
    sums, counts = 합계장(states, targets, 3)
    groups = {1: np.asarray([0, 1, 2], np.int32)}
    prototypes = 문맥초과원형(sums, counts, groups)
    if prototypes.dtype != np.int8 or not np.any(prototypes[0]):
        raise AssertionError("정수 문맥초과 원형 자기시험 실패")
    shuffled, mapping, _fixed = 뒤섞은원형(sums, counts, groups, 1)
    if sorted(mapping.tolist()) != [0, 1, 2] or np.any(mapping == np.arange(3)):
        raise AssertionError("빈도층 완전뒤섞기 자기시험 실패")
    if np.array_equal(shuffled, prototypes):
        raise AssertionError("뒤섞기 대조군이 주력 원형과 같다")


def 실행(args):
    started = time.perf_counter()
    자기시험()
    train_words, test_words, split = g303.일퍼센트자료()
    if args.train_row_limit:
        train_words = train_words[: args.train_row_limit]
    if args.test_row_limit:
        test_words = test_words[: args.test_row_limit]

    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter(
        {word_to_address[word]: original_frequency[word] for word in original_vocabulary}
    )
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, word_id)
    test_seen = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    # 정답 원형 미관측 질의를 점수 뒤가 아니라 입력계약에서 제외할 수 있도록
    # 필요한 수보다 넉넉히 모은다. 정답 여부나 점수는 아직 보지 않는다.
    queries, query_audit = 시험질의만들기(
        test_rows,
        graph,
        test_seen,
        nearby,
        word_id,
        max(args.query_limit * 2, args.query_limit + 64),
        씨앗 + 1,
    )

    device = k104.configure_device(args.cpu)
    k104.seed_all(씨앗)
    model, probe, char2idx, _idx2char, _frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, _idx2char, _frame_table
    digest_before = a121.model_digest(model)

    train_states, train_targets, _train_keys, train_audit = 상태추출(
        train_words, word_to_address, word_id, model, char2idx, device, args.batch_size
    )
    sums, counts = 합계장(train_states, train_targets, len(vocabulary))
    _labels, groups = 빈도층들(vocabulary, frequency)
    prototypes = 문맥초과원형(sums, counts, groups)
    controls = {}
    mappings = {}
    singleton_fixed = {}
    for seed in 대조씨앗:
        controls[str(seed)], mappings[str(seed)], singleton_fixed[str(seed)] = 뒤섞은원형(
            sums, counts, groups, seed
        )

    raw_query_count = len(queries)
    supported_queries = [
        query for query in queries
        if counts[word_id[query[3]]] > 0 and np.any(prototypes[word_id[query[3]]])
    ]
    unsupported_targets = raw_query_count - len(supported_queries)
    queries = supported_queries[: args.query_limit]
    query_audit = {
        **query_audit,
        "raw_queries_before_target_support_contract": raw_query_count,
        "queries": len(queries),
        "target_support_contract_dropped": unsupported_targets,
        "eligible_unused_after_limit": max(0, len(supported_queries) - len(queries)),
    }

    wanted = collections.defaultdict(list)
    test_word_by_digest = dict(test_words)
    for digest, position, _source, _target, _candidates in queries:
        # position은 낱말쌍의 왼쪽 인덱스다. 유효어휘 탈락으로 인덱스가 압축되지 않게
        # 실제 쌍 인덱스와 글자위치를 명시적으로 맞댄다.
        words = test_word_by_digest[digest]
        _text, all_positions, _targets, pair_indices = 문장본문과사건(
            words, word_to_address, word_id
        )
        pair_to_char = dict(zip(pair_indices, all_positions))
        if position in pair_to_char:
            wanted[digest].append(pair_to_char[position])
    query_states, _query_targets, query_keys, query_state_audit = 상태추출(
        test_words, word_to_address, word_id, model, char2idx, device, args.batch_size, wanted
    )
    state_by_key = {key: state for key, state in zip(query_keys, query_states)}

    choices = {"주력": [], "CCTC": []}
    for seed in 대조씨앗:
        choices[f"뒤섞기_{seed}"] = []
    targets = []
    sentence_groups = []
    active = collections.Counter()
    candidate_support = 0
    target_reuse = 0
    fixed_candidate_occurrences = collections.Counter()
    executed_queries = 0
    for digest, position, source, target, candidates in queries:
        words = test_word_by_digest[digest]
        _text, all_positions, _targets, pair_indices = 문장본문과사건(
            words, word_to_address, word_id
        )
        pair_to_char = dict(zip(pair_indices, all_positions))
        if position not in pair_to_char:
            continue
        state = state_by_key.get((digest, pair_to_char[position]))
        if state is None:
            continue
        indices = [word_id[word] for word in candidates]
        candidate_support += sum(counts[index] > 0 and np.any(prototypes[index]) for index in indices)
        target_reuse += int(counts[word_id[target]] > 0 and (source, target) not in graph["seen_pairs"])
        main_choice, fired = 원형선택(prototypes, counts, state, candidates, word_id)
        choices["주력"].append(main_choice)
        active["주력"] += int(fired and main_choice is not None)
        maps = g271.contribution_maps(graph, source, candidates)
        baseline = g271.scores_from_maps(maps, candidates)
        choices["CCTC"].append(g271.unique_positive(baseline, candidates))
        for seed in 대조씨앗:
            mapping = mappings[str(seed)]
            fixed_candidate_occurrences[str(seed)] += sum(mapping[index] == index for index in indices)
        targets.append(target)
        sentence_groups.append(digest)
        executed_queries += 1

    # 위의 control counts 인덱싱은 후보순서가 아니라 행 전체여야 한다. 이를 명시적으로 재계산한다.
    for seed in 대조씨앗:
        mapping = mappings[str(seed)]
        shuffled_counts = np.zeros_like(counts)
        shuffled_counts[mapping] = counts
        name = f"뒤섞기_{seed}"
        corrected = []
        active[name] = 0
        for (digest, position, _source, _target, candidates) in queries:
            words = test_word_by_digest[digest]
            _text, all_positions, _targets, pair_indices = 문장본문과사건(
                words, word_to_address, word_id
            )
            pair_to_char = dict(zip(pair_indices, all_positions))
            if position not in pair_to_char:
                continue
            state = state_by_key.get((digest, pair_to_char[position]))
            if state is None:
                continue
            choice, fired = 원형선택(
                controls[str(seed)], shuffled_counts, state, candidates, word_id
            )
            corrected.append(choice)
            active[name] += int(fired and choice is not None)
        choices[name] = corrected

    digest_after = a121.model_digest(model)
    prototype_audit = 원형감사(prototypes, counts)
    query_count = executed_queries
    choice_difference = {
        name: sum(a != b for a, b in zip(choices["주력"], choices[name])) / max(1, query_count)
        for name in ["CCTC", *(f"뒤섞기_{seed}" for seed in 대조씨앗)]
    }
    fixed_rates = {
        seed: fixed_candidate_occurrences[seed] / max(1, query_count * 후보수)
        for seed in fixed_candidate_occurrences
    }
    address_audit = g300.주소감사(vocabulary, original_vocabulary)
    mechanism_gates = {
        "S1_integrity": (
            query_count >= (250 if args.query_limit >= 시험질의수 else max(1, int(args.query_limit * 0.5)))
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_audit["roundtrip_mismatches"] == 0
            and address_audit["address_collisions"] == 0
        ),
        "S2_candidate_prototype_coverage_ge_95pct": (
            candidate_support / max(1, query_count * 후보수) >= 0.95
        ),
        "S3_target_direct_unseen_reuse_all": target_reuse == query_count,
        "S4_main_activation_ge_30pct": active["주력"] / max(1, query_count) >= 0.30,
        "S5_main_differs_from_cctc_ge_20pct": choice_difference["CCTC"] >= 0.20,
        "S6_main_differs_from_each_shuffle_ge_20pct": all(
            choice_difference[f"뒤섞기_{seed}"] >= 0.20 for seed in 대조씨앗
        ),
        "S7_prototype_diversity": (
            prototype_audit["distinct_prototypes"] >= 64
            and prototype_audit["mean_active_bits"] >= 128
        ),
        "S8_shuffle_fixedpoints_lt_5pct": max(fixed_rates.values(), default=1.0) < 0.05,
        "S9_checkpoint_frozen": digest_before == digest_after,
    }
    development_smoke = bool(args.train_row_limit or args.test_row_limit or args.query_limit < 시험질의수)
    answer_open = all(mechanism_gates.values()) or args.force_score_smoke
    accuracy = bootstrap = performance_gates = strongest_control = None
    outcomes = None
    if answer_open:
        outcomes = {
            name: [int(choice == target) for choice, target in zip(values, targets)]
            for name, values in choices.items()
        }
        accuracy = {
            name: 100.0 * sum(values) / max(1, len(values))
            for name, values in outcomes.items()
        }
        control_names = ["CCTC", *(f"뒤섞기_{seed}" for seed in 대조씨앗)]
        strongest_control = max(control_names, key=lambda name: (accuracy[name], name))
        bootstrap = g244.sentence_bootstrap(
            outcomes, sentence_groups, "주력", strongest_control, 씨앗 + 900, reps=5_000
        )
        gain = accuracy["주력"] - accuracy[strongest_control]
        performance_gates = {
            "P1_gain_over_strongest_control_ge_5pp": gain >= 5.0,
            "P2_sentence_bootstrap_ci_low_gt_zero": bootstrap["ci95"][0] > 0,
            "P3_checkpoint_frozen": digest_before == digest_after,
        }

    passed = (
        not development_smoke
        and all(mechanism_gates.values())
        and performance_gates is not None
        and all(performance_gates.values())
    )
    payload = {
        "code_version": 코드판,
        "status": "DEVELOPMENT_SMOKE" if development_smoke else "ONE_PERCENT_PREFLIGHT",
        "verdict": (
            "GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES_PREFLIGHT_PASS"
            if passed else
            "GLIM3_306P_DEVELOPMENT_SMOKE_COMPLETE"
            if development_smoke else
            "GLIM3_306P_MECHANISM_FAIL_NO_SCORE"
            if not all(mechanism_gates.values()) else
            "GLIM3_306P_PERFORMANCE_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "query_limit": args.query_limit,
            "batch_size": args.batch_size,
            "device": str(device),
            "state_bits": int(k104.g101.BINARY_DIM),
            "learned_value_type": "int32 sums -> ternary int8 excess prototypes",
            "backward_calls": 0,
            "optimizer_steps": 0,
            "checkpoint": str(Path(k104.DEFAULT_CHECKPOINT).resolve()),
        },
        "provenance": {
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__)),
            "checkpoint_sha256": 파일해시(Path(k104.DEFAULT_CHECKPOINT)),
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "executed_queries": query_count,
            "train_state_extraction": train_audit,
            "query_state_extraction": query_state_audit,
            "train_events": int(len(train_targets)),
            "observed_word_prototypes": int(np.count_nonzero(counts)),
            "candidate_prototype_coverage": candidate_support / max(1, query_count * 후보수),
            "direct_unseen_target_reuse": target_reuse / max(1, query_count),
            "address": address_audit,
            "prototype": prototype_audit,
            "shuffle_singleton_fixed_words": singleton_fixed,
            "shuffle_fixed_candidate_rates": fixed_rates,
            "checkpoint_digest_before": digest_before,
            "checkpoint_digest_after": digest_after,
            "checkpoint_anchor": anchor,
        },
        "mechanism": {
            "activation_rates": {
                name: value / max(1, query_count) for name, value in active.items()
            },
            "choice_difference_rates": choice_difference,
            "gates": mechanism_gates,
            "answer_open": bool(answer_open),
        },
        "accuracy_percent": accuracy,
        "strongest_control": strongest_control,
        "bootstrap_vs_strongest_control": bootstrap,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": [
            "동결 101 상태의 자연 직접미본 낱말연결 재사용 정찰만 검증한다.",
            "자유생성, 본체 의미학습 완료, 실제 packed-XNOR 실행을 주장하지 않는다.",
            "독립 외부판 통과 전에는 공식 성능승격으로 세지 않는다.",
        ],
    }
    원자저장(payload, Path(args.results))
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-row-limit", type=int, default=0)
    p.add_argument("--test-row-limit", type=int, default=0)
    p.add_argument("--query-limit", type=int, default=시험질의수)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force-score-smoke", action="store_true")
    p.add_argument("--results", default=str(결과))
    return p


if __name__ == "__main__":
    result = 실행(parser().parse_args())
    print(json.dumps({
        "verdict": result["verdict"],
        "queries": result["audit"]["executed_queries"],
        "mechanism_gates": result["mechanism"]["gates"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=json기본))
