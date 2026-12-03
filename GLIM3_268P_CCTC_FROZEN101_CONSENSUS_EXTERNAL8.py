#!/usr/bin/env python3
"""GLIM3 268P: 무손실 겹다리와 동결 101의 후보 합의를 외부 8번에서 정찰한다."""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Callable

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


코드판 = "GLIM3_268P_CCTC_FROZEN101_CONSENSUS_EXTERNAL8_V1"
카드 = Path("GLIM3_268P_무손실겹다리_동결101후보합의_정찰카드.md")
결과 = Path("glim3_268p_cctc_frozen101_consensus_external8_results.json")
질의씨앗 = 266_001
뒤섞기씨앗 = (266_501, 266_502, 266_503)
문맥글자수 = 96
기본질의수 = 3_000


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def 원자저장(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def 유일최대(scores: dict[str, float | int], candidates: list[str], 양수필수=False):
    maximum = max(scores[candidate] for candidate in candidates)
    leaders = [candidate for candidate in candidates if scores[candidate] == maximum]
    if len(leaders) != 1 or (양수필수 and maximum <= 0):
        return None
    return leaders[0]


def 내림순위(scores: dict[str, float | int], candidates: list[str]) -> dict[str, int]:
    """동점은 같은 순위를 받는다. 후보 배열순서가 판정을 몰래 깨지 못하게 한다."""
    return {
        candidate: sum(scores[other] > scores[candidate] for other in candidates)
        for candidate in candidates
    }


def 합의선택(
    name: str,
    semantic: dict[str, int],
    lm_sum: dict[str, float],
    lm_mean: dict[str, float],
    candidates: list[str],
):
    sem_rank = 내림순위(semantic, candidates)
    sum_rank = 내림순위(lm_sum, candidates)
    mean_rank = 내림순위(lm_mean, candidates)
    sem_top = 유일최대(semantic, candidates, 양수필수=True)
    sum_top = 유일최대(lm_sum, candidates)

    if name == "순위합_전체합":
        score = {word: -(sem_rank[word] + sum_rank[word]) for word in candidates}
        return 유일최대(score, candidates)
    if name == "순위합_글자평균":
        score = {word: -(sem_rank[word] + mean_rank[word]) for word in candidates}
        return 유일최대(score, candidates)

    if name.startswith("연결상위"):
        k = int(name.split("_")[0].replace("연결상위", ""))
        shortlist = [word for word in candidates if sem_rank[word] < k]
        if not shortlist or max(semantic.values()) <= 0:
            shortlist = candidates
        return 유일최대(lm_sum, shortlist)

    if name.startswith("101상위"):
        k = int(name.split("_")[0].replace("101상위", ""))
        shortlist = [word for word in candidates if sum_rank[word] < k]
        chosen = 유일최대(semantic, shortlist, 양수필수=True)
        return chosen if chosen is not None else sum_top

    if name.startswith("연결1_101상위"):
        k = int(name.replace("연결1_101상위", "").replace("지지", ""))
        return sem_top if sem_top is not None and sum_rank[sem_top] < k else sum_top

    if name.startswith("101일위_연결상위"):
        k = int(name.replace("101일위_연결상위", "").replace("지지", ""))
        if sum_top is not None and sem_rank[sum_top] < k and max(semantic.values()) > 0:
            return sum_top
        return sem_top

    raise KeyError(name)


합의법 = (
    "순위합_전체합",
    "순위합_글자평균",
    "연결상위2_101",
    "연결상위4_101",
    "101상위2_연결",
    "101상위4_연결",
    "연결1_101상위2지지",
    "연결1_101상위4지지",
    "101일위_연결상위2지지",
    "101일위_연결상위4지지",
)


def 의미판만들기(
    read_rows: Callable,
    query_seed: int,
    shuffle_seeds: tuple[int, ...],
    query_limit: int,
):
    rng = random.Random(query_seed)
    train_rows, test_rows, split_audit = read_rows(400_000)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [
        word for word, _ in frequency.most_common(c06.어휘상한)
        if c06.글몸펴기(word) is not None
    ]
    word_id = {word: index for index, word in enumerate(vocabulary)}

    pair_counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total_pairs = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                pair_counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total_pairs += 1

    profiles: dict[str, dict[str, int]] = {}
    for source, targets in pair_counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total_pairs
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[source] = profile

    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    profile_words = list(profiles)
    permutations = {}
    fixed_points = {}
    for seed in shuffle_seeds:
        indices, fixed = b253.frequency_matched_permutation(profile_words, frequency, seed)
        permutations[seed] = {
            word: profile_words[int(indices[index])]
            for index, word in enumerate(profile_words)
        }
        fixed_points[seed] = fixed

    @functools.lru_cache(maxsize=None)
    def shared_dots(source: str):
        scores = collections.Counter()
        for target, query_value in profiles.get(source, {}).items():
            column = inverse[target]
            if len(column) > 3_000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += query_value * profiles[neighbor][target]
        return scores

    def all_path_scores(source: str, candidates: list[str], permutation=None):
        dots = shared_dots(source)
        if permutation is not None:
            dots = {permutation[word]: value for word, value in dots.items()}
        scores = {}
        for candidate in candidates:
            value = 0
            for donor in inverse.get(candidate, ()):
                similarity = dots.get(donor, 0)
                if similarity > 0:
                    value += similarity * profiles[donor][candidate]
            scores[candidate] = value
        return scores

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target: str):
        index = rank[target]
        return [
            word for word in frequency_order[
                max(0, index - c06.창):index + c06.창 + 1
            ]
            if word != target
        ]

    seen_pairs = {
        (source, target)
        for source, targets in pair_counts.items()
        for target in targets
    }
    queries = []
    for sentence_hash, sentence in test_rows:
        for position, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            prefix = " ".join(sentence[: position + 1])
            queries.append((sentence_hash, source, target, registered, prefix))
    rng.shuffle(queries)
    queries = queries[:query_limit]

    rows = []
    for sentence_hash, source, target, registered, prefix in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        if not registered:
            continue
        semantic = all_path_scores(source, candidates)
        shuffles = {
            str(seed): all_path_scores(source, candidates, permutations[seed])
            for seed in shuffle_seeds
        }
        prompt = prefix[-문맥글자수:] + " "
        rows.append({
            "sentence_hash": sentence_hash,
            "source": source,
            "target": target,
            "prompt": prompt,
            "candidates": candidates,
            "semantic": semantic,
            "shuffles": shuffles,
        })
    return rows, {
        "split": split_audit,
        "vocabulary": len(vocabulary),
        "all_queries_before_registered_filter": len(queries),
        "registered_rows": len(rows),
        "shuffle_fixed_points": fixed_points,
    }


def 점수101(rows, model, char2idx, device, batch_size: int):
    eligible = []
    flat = []
    space_id = char2idx.get(" ", 0)
    if space_id == 0:
        raise RuntimeError("101 어휘에 공백이 없다")
    for row_index, row in enumerate(rows):
        texts = [row["prompt"] + candidate for candidate in row["candidates"]]
        if any(any(char2idx.get(char, 0) == 0 for char in text) for text in texts):
            continue
        eligible.append(row_index)
        prompt_len = len(row["prompt"])
        for candidate_index, candidate in enumerate(row["candidates"]):
            text = row["prompt"] + candidate
            ids = [char2idx[char] for char in text]
            targets = [char2idx[char] for char in candidate] + [space_id]
            flat.append({
                "row": row_index,
                "candidate": candidate_index,
                "ids": ids,
                "start": prompt_len - 1,
                "targets": targets,
            })

    by_length = collections.defaultdict(list)
    for item in flat:
        by_length[len(item["ids"])].append(item)
    sums = np.full((len(rows), c06.후보수), np.nan, dtype=np.float64)
    means = np.full_like(sums, np.nan)
    with torch.inference_mode():
        for _length, items in sorted(by_length.items()):
            for start in range(0, len(items), batch_size):
                local = items[start:start + batch_size]
                batch = torch.tensor(
                    [item["ids"] for item in local], dtype=torch.long, device=device
                )
                with k104.autocast_ctx():
                    logits = model(batch)
                logp = torch.log_softmax(logits.float(), dim=-1)
                for local_index, item in enumerate(local):
                    n = len(item["targets"])
                    positions = torch.arange(
                        item["start"], item["start"] + n, device=device
                    )
                    targets = torch.tensor(item["targets"], dtype=torch.long, device=device)
                    value = logp[local_index, positions, targets]
                    sums[item["row"], item["candidate"]] = float(value.sum().cpu())
                    means[item["row"], item["candidate"]] = float(value.mean().cpu())
                del logits, logp, batch
    return eligible, sums, means


def 정확도(outcomes: list[int]) -> float:
    return 100.0 * sum(outcomes) / max(1, len(outcomes))


def run(args):
    started = time.perf_counter()
    rows, audit = 의미판만들기(
        ext8.read_external8, 질의씨앗, 뒤섞기씨앗, args.query_limit
    )
    device = k104.configure_device(args.cpu)
    k104.seed_all(268_001)
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, idx2char, frame_table
    digest_before = a121.model_digest(model)
    eligible, lm_sums, lm_means = 점수101(
        rows, model, char2idx, device, args.batch_size
    )

    names = ["연결단독", "101전체합", "101글자평균", *합의법]
    outcomes = {name: [] for name in names}
    shuffle_outcomes = {
        str(seed): {name: [] for name in 합의법} for seed in 뒤섞기씨앗
    }
    groups = []
    kept_rows = []
    for row_index in eligible:
        row = rows[row_index]
        candidates = row["candidates"]
        target = row["target"]
        lm_sum = {
            word: float(lm_sums[row_index, index])
            for index, word in enumerate(candidates)
        }
        lm_mean = {
            word: float(lm_means[row_index, index])
            for index, word in enumerate(candidates)
        }
        semantic = row["semantic"]
        predictions = {
            "연결단독": 유일최대(semantic, candidates, 양수필수=True),
            "101전체합": 유일최대(lm_sum, candidates),
            "101글자평균": 유일최대(lm_mean, candidates),
        }
        for name in 합의법:
            predictions[name] = 합의선택(
                name, semantic, lm_sum, lm_mean, candidates
            )
        for name in names:
            outcomes[name].append(int(predictions[name] == target))
        for seed in 뒤섞기씨앗:
            shuffled = row["shuffles"][str(seed)]
            for name in 합의법:
                prediction = 합의선택(
                    name, shuffled, lm_sum, lm_mean, candidates
                )
                shuffle_outcomes[str(seed)][name].append(int(prediction == target))
        groups.append(row["sentence_hash"])
        kept_rows.append(row_index)

    accuracies = {name: 정확도(values) for name, values in outcomes.items()}
    selected = max(합의법, key=lambda name: (accuracies[name], -합의법.index(name)))
    components = ("연결단독", "101전체합", "101글자평균")
    strongest_component = max(
        components, key=lambda name: (accuracies[name], -components.index(name))
    )
    shuffle_accuracy = {
        str(seed): 정확도(arms[selected])
        for seed, arms in ((seed, shuffle_outcomes[str(seed)]) for seed in 뒤섞기씨앗)
    }
    strongest_shuffle = max(shuffle_accuracy, key=shuffle_accuracy.get)
    bootstrap_input = {
        selected: outcomes[selected],
        strongest_component: outcomes[strongest_component],
    }
    bootstrap = g244.sentence_bootstrap(
        bootstrap_input, groups, selected, strongest_component, 268_700
    )
    digest_after = a121.model_digest(model)

    full_run = args.query_limit >= 기본질의수
    required_sample = 1_200 if full_run else math.ceil(args.query_limit * 0.35)
    sample_gate = len(eligible) >= required_sample
    coverage = len(eligible) / max(1, len(rows))
    gain_component = accuracies[selected] - accuracies[strongest_component]
    gain_shuffle = accuracies[selected] - shuffle_accuracy[strongest_shuffle]
    gates = {
        "G1_registered_and_vocab_coverage": sample_gate and coverage >= 0.95,
        "G2_gain_over_strongest_component_ge_1pp": gain_component >= 1.0,
        "G3_gain_over_strongest_shuffle_ge_10pp": gain_shuffle >= 10.0,
        "G4_bootstrap_ci_low_gt_zero": bootstrap["ci95"][0] > 0,
        "G5_checkpoint_frozen": digest_before == digest_after,
    }
    passed = full_run and all(gates.values())
    payload = {
        "code_version": 코드판,
        "status": "FULL_DEVELOPMENT" if full_run else "SMOKE",
        "verdict": (
            "GLIM3_268P_CCTC_FROZEN101_CONSENSUS_DEVELOPMENT_PASS"
            if passed else
            "SMOKE_COMPLETE" if not full_run else
            "GLIM3_268P_CCTC_FROZEN101_CONSENSUS_DEVELOPMENT_FAIL"
        ),
        "configuration": {
            "query_limit": args.query_limit,
            "context_characters": 문맥글자수,
            "batch_size": args.batch_size,
            "device": str(device),
            "checkpoint": str(Path(k104.DEFAULT_CHECKPOINT).resolve()),
            "learned_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "provenance": {
            "card_sha256": 파일해시(카드),
            "checkpoint_sha256": 파일해시(Path(k104.DEFAULT_CHECKPOINT)),
        },
        "audit": {
            **audit,
            "101_vocab_eligible": len(eligible),
            "101_vocab_coverage": coverage,
            "checkpoint_digest_before": digest_before,
            "checkpoint_digest_after": digest_after,
        },
        "accuracy_percent": accuracies,
        "selected_consensus": selected,
        "strongest_component": strongest_component,
        "shuffle_accuracy_percent": shuffle_accuracy,
        "strongest_shuffle_seed": strongest_shuffle,
        "delta_percent_points": {
            "selected_vs_strongest_component": gain_component,
            "selected_vs_strongest_shuffle": gain_shuffle,
        },
        "bootstrap_vs_strongest_component": bootstrap,
        "gates": gates,
        "checkpoint_anchor": anchor,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": [
            "목표 포함 자연 엄격미본 8지선다 개발판의 후보합의만 검증",
            "외부 9번 독립 재현 전 승격 아님",
            "자유생성·일반 BPC·packed-XNOR 개선 주장이 아님",
        ],
    }
    원자저장(payload, Path(args.results))
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query-limit", type=int, default=기본질의수)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--results", default=str(결과))
    return p


if __name__ == "__main__":
    result = run(parser().parse_args())
    print(json.dumps({
        "verdict": result["verdict"],
        "eligible": result["audit"]["101_vocab_eligible"],
        "selected": result["selected_consensus"],
        "accuracy_percent": result["accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
