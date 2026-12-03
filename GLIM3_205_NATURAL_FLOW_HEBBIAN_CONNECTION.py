#!/usr/bin/env python3
"""GLIM3 205: 자연 코퍼스 산란 흐름 헤비안 연결선택."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

import numpy as np

import glim_encoder as glim


CODE_VERSION = "GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION_V1"
CARD_PATH = Path("GLIM3_205_자연코퍼스_산란흐름헤비안_연결선택_실험카드.md")
DEFAULT_CORPUS_PATH = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
DEFAULT_RESULTS_PATH = Path("glim3_205_natural_flow_hebbian_results.json")
EXPECTED_CORPUS_SHA256 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"

FRAME_BITS = 58
FIELD_DIM = 2048
LANES = 8
LANE_WIDTH = FIELD_DIM // LANES
CARRIER_ONES = LANES
CONTEXT_WORDS = 4
DISTANCE_ROTATIONS = (17, 283, 719, 1423)
COUNTER_MAX = 31
TRAIN_OFFSET = 64 * 1024 * 1024
EVAL_OFFSET = 128 * 1024 * 1024
WINDOW_BYTES = 16 * 1024 * 1024
TRAIN_WORDS = 50_000
EVAL_WORDS = 20_000
MAX_QUERIES = 5_000
MIN_QUERIES = 2_000
CHOICES = 8
FIFO_WORDS = 8
TRAIN_BLOCK = 512
CONTROL_SEEDS = (205_401, 205_402, 205_403, 205_404)
EVAL_SEED = 205_9001
BOOTSTRAP_SEED = 205_9901
BOOTSTRAP_SAMPLES = 4_000
BOOTSTRAP_BLOCK = 256
WORD_PATTERN = re.compile(r"[가-힣]{1,8}")

GATES = {
    "minimum_train_words": TRAIN_WORDS,
    "minimum_eval_queries": MIN_QUERIES,
    "maximum_saturated_fraction": 0.01,
    "minimum_aligned_accuracy": 0.20,
    "minimum_control_gap": 0.05,
    "minimum_bootstrap_lower": 0.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_words(path: Path, offset: int, size: int, limit: int) -> tuple[list[str], dict[str, int]]:
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(size)
    text = payload.decode("utf-8", errors="ignore")
    first = text.find("\n")
    last = text.rfind("\n")
    if first >= 0 and last > first:
        text = text[first + 1 : last + 1]
    matches = WORD_PATTERN.findall(text)
    words = matches[:limit]
    return words, {
        "offset": offset,
        "requested_bytes": size,
        "read_bytes": len(payload),
        "decoded_characters": len(text),
        "matched_words": len(matches),
        "used_words": len(words),
    }


def word_glim_payload(word: str) -> bytes:
    payload = bytearray(len(word).to_bytes(2, "big"))
    for character in word:
        bits = glim.encode_syllable(character)
        if bits is None or len(bits) != FRAME_BITS:
            raise ValueError(f"가역 글몸이 아닌 어절: {word!r}")
        payload.extend(int(bits, 2).to_bytes(8, "big"))
    return bytes(payload)


def scatter_carrier(word: str, seed: int = 205_101) -> tuple[int, ...]:
    payload = word_glim_payload(word)
    positions = []
    for lane in range(LANES):
        digest = hashlib.blake2b(
            payload
            + int(seed).to_bytes(8, "little")
            + lane.to_bytes(2, "little"),
            digest_size=8,
            person=b"GLIM205SCATTER",
        ).digest()
        positions.append(
            lane * LANE_WIDTH + int.from_bytes(digest, "little") % LANE_WIDTH
        )
    return tuple(positions)


def make_random_hash_carriers(words: Iterable[str], seed: int = 205_202) -> dict[str, tuple[int, ...]]:
    result = {}
    for index, word in enumerate(sorted(set(words))):
        rng = random.Random(seed * 1_000_003 + index * 65_537)
        result[word] = tuple(
            lane * LANE_WIDTH + rng.randrange(LANE_WIDTH) for lane in range(LANES)
        )
    return result


def make_scatter_cache(words: Iterable[str]) -> dict[str, tuple[int, ...]]:
    return {word: scatter_carrier(word) for word in sorted(set(words))}


def flow_state(words: Iterable[str], carriers: dict[str, tuple[int, ...]]) -> tuple[int, ...]:
    recent = list(words)[-CONTEXT_WORDS:]
    active: set[int] = set()
    for distance, word in enumerate(reversed(recent)):
        rotation = DISTANCE_ROTATIONS[distance]
        active.update(
            (position + rotation) % FIELD_DIM for position in carriers[word]
        )
    return tuple(sorted(active))


def update_field_block(
    field: np.ndarray,
    states: list[tuple[int, ...]],
    targets: list[tuple[int, ...]],
) -> None:
    flat_chunks = []
    for state, target in zip(states, targets):
        rows = np.fromiter(state, dtype=np.int64)
        cols = np.fromiter(target, dtype=np.int64)
        flat_chunks.append((rows[:, None] * FIELD_DIM + cols[None, :]).ravel())
    if not flat_chunks:
        return
    flat = np.concatenate(flat_chunks)
    unique, counts = np.unique(flat, return_counts=True)
    field_flat = field.reshape(-1)
    updated = field_flat[unique].astype(np.int16) + counts.astype(np.int16)
    field_flat[unique] = np.minimum(updated, COUNTER_MAX).astype(np.int8)


def relation_score(
    field: np.ndarray,
    state: tuple[int, ...],
    candidate: tuple[int, ...],
) -> int:
    rows = np.fromiter(state, dtype=np.int64)
    cols = np.fromiter(candidate, dtype=np.int64)
    return int(field[np.ix_(rows, cols)].sum(dtype=np.int64))


def unique_top_index(scores: list[int]) -> int | None:
    maximum = max(scores)
    winners = [index for index, score in enumerate(scores) if score == maximum]
    return winners[0] if len(winners) == 1 else None


def derange_multiset(values: list[str], seed: int) -> list[str]:
    if len(values) < 2:
        raise ValueError("뒤섞기 블록이 너무 작음")
    rng = random.Random(seed)
    indices = list(range(len(values)))
    for _ in range(128):
        rng.shuffle(indices)
        candidate = [values[index] for index in indices]
        if all(left != right for left, right in zip(values, candidate)):
            return candidate
    for shift in range(1, len(values)):
        candidate = values[shift:] + values[:shift]
        if all(left != right for left, right in zip(values, candidate)):
            return candidate
    raise RuntimeError("목표 다중집합의 단어 고정점 없는 뒤섞기를 만들 수 없음")


def train_fields(
    train_words: list[str],
    scatter: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, dict[str, Any]]:
    aligned = np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.int8)
    deranged_fields = [np.zeros_like(aligned) for _ in CONTROL_SEEDS]
    random_field = np.zeros_like(aligned)
    fixed_points = [0 for _ in CONTROL_SEEDS]
    density_min = CONTEXT_WORDS * CARRIER_ONES
    density_max = 0
    blocks = 0

    starts = list(range(CONTEXT_WORDS, len(train_words)))
    for block_start in range(0, len(starts), TRAIN_BLOCK):
        positions = starts[block_start : block_start + TRAIN_BLOCK]
        contexts = [train_words[position - CONTEXT_WORDS : position] for position in positions]
        target_words = [train_words[position] for position in positions]

        scatter_states = [flow_state(context, scatter) for context in contexts]
        scatter_targets = [scatter[word] for word in target_words]
        random_states = [flow_state(context, random_codes) for context in contexts]
        random_targets = [random_codes[word] for word in target_words]
        density_min = min(density_min, *(len(state) for state in scatter_states))
        density_max = max(density_max, *(len(state) for state in scatter_states))

        update_field_block(aligned, scatter_states, scatter_targets)
        update_field_block(random_field, random_states, random_targets)
        for control_index, control_seed in enumerate(CONTROL_SEEDS):
            deranged_words = derange_multiset(
                target_words,
                control_seed + blocks * 1_000_003,
            )
            fixed_points[control_index] += sum(
                left == right for left, right in zip(target_words, deranged_words)
            )
            update_field_block(
                deranged_fields[control_index],
                scatter_states,
                [scatter[word] for word in deranged_words],
            )
        blocks += 1

    health = {
        "blocks": blocks,
        "derangement_word_fixed_points": fixed_points,
        "context_density_min": density_min,
        "context_density_max": density_max,
        "fields": {
            "aligned": field_health(aligned),
            "random_hash": field_health(random_field),
            "deranged": [field_health(field) for field in deranged_fields],
        },
    }
    return aligned, deranged_fields, random_field, health


def field_health(field: np.ndarray) -> dict[str, Any]:
    return {
        "maximum": int(field.max()),
        "nonzero_fraction": float(np.mean(field != 0)),
        "saturated_fraction": float(np.mean(field == COUNTER_MAX)),
        "sum": int(field.sum(dtype=np.int64)),
    }


def build_frequency_buckets(frequency: Counter[str]) -> dict[tuple[int, int], list[str]]:
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for word, count in frequency.items():
        buckets[(len(word), int(math.log2(count)))].append(word)
    for values in buckets.values():
        values.sort()
    return buckets


def choose_distractors(
    target: str,
    frequency: Counter[str],
    buckets: dict[tuple[int, int], list[str]],
    rng: random.Random,
) -> list[str] | None:
    key = (len(target), int(math.log2(frequency[target])))
    pool = [word for word in buckets.get(key, []) if word != target]
    if len(pool) < CHOICES - 1:
        pool = [
            word
            for (length, _), words in buckets.items()
            if length == len(target)
            for word in words
            if word != target
        ]
    if len(pool) < CHOICES - 1:
        return None
    return rng.sample(pool, CHOICES - 1)


def roundtrip_mismatches(words: Iterable[str]) -> int:
    mismatches = 0
    for word in words:
        restored = []
        for character in word:
            bits = glim.encode_syllable(character)
            if bits is None:
                mismatches += 1
                continue
            restored.append(glim.decode_syllable(bits))
        mismatches += int("".join(restored) != word)
    return mismatches


def carrier_audit(
    words: Iterable[str], carriers: dict[str, tuple[int, ...]], recompute: bool
) -> dict[str, int]:
    active_errors = 0
    lane_errors = 0
    nondeterminism = 0
    for word in words:
        code = carriers[word]
        active_errors += int(len(code) != CARRIER_ONES)
        lane_errors += int(
            any(position // LANE_WIDTH != lane for lane, position in enumerate(code))
        )
        if recompute:
            nondeterminism += int(code != scatter_carrier(word))
    return {
        "active_count_errors": active_errors,
        "lane_errors": lane_errors,
        "nondeterminism": nondeterminism,
    }


def evaluate(
    train_words: list[str],
    eval_words: list[str],
    scatter: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
    aligned: np.ndarray,
    deranged_fields: list[np.ndarray],
    random_field: np.ndarray,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    frequency = Counter(train_words)
    pair_frequency = Counter(zip(train_words[:-1], train_words[1:]))
    buckets = build_frequency_buckets(frequency)
    names = ["aligned"] + [f"deranged_{index}" for index in range(len(deranged_fields))] + [
        "fifo",
        "frequency",
        "random_hash",
        "zero",
    ]
    correct = {name: [] for name in names}
    answered = Counter()
    support_correct = {
        "support_0": {name: [] for name in names},
        "support_1plus": {name: [] for name in names},
    }
    eligible_positions = 0
    skipped_oov = 0
    skipped_pool = 0
    query_rows = []

    candidate_positions = list(range(CONTEXT_WORDS, len(eval_words)))
    random.Random(EVAL_SEED).shuffle(candidate_positions)
    for position in candidate_positions:
        if len(query_rows) >= MAX_QUERIES:
            break
        target = eval_words[position]
        if target not in frequency:
            skipped_oov += 1
            continue
        rng = random.Random(EVAL_SEED * 1_000_003 + position)
        distractors = choose_distractors(target, frequency, buckets, rng)
        if distractors is None:
            skipped_pool += 1
            continue
        candidates = distractors + [target]
        rng.shuffle(candidates)
        gold = candidates.index(target)
        context = eval_words[position - CONTEXT_WORDS : position]
        state = flow_state(context, scatter)
        random_state = flow_state(context, random_codes)

        score_sets: dict[str, list[int]] = {
            "aligned": [relation_score(aligned, state, scatter[word]) for word in candidates],
            "random_hash": [
                relation_score(random_field, random_state, random_codes[word])
                for word in candidates
            ],
            "frequency": [frequency[word] for word in candidates],
            "zero": [0 for _ in candidates],
        }
        for control_index, field in enumerate(deranged_fields):
            score_sets[f"deranged_{control_index}"] = [
                relation_score(field, state, scatter[word]) for word in candidates
            ]
        fifo_context = eval_words[max(0, position - FIFO_WORDS) : position]
        last_seen = {word: index for index, word in enumerate(fifo_context)}
        score_sets["fifo"] = [last_seen.get(word, -1) for word in candidates]

        support_group = (
            "support_1plus"
            if pair_frequency[(context[-1], target)] > 0
            else "support_0"
        )
        row_correct = {}
        for name in names:
            prediction = unique_top_index(score_sets[name])
            answered[name] += int(prediction is not None)
            value = int(prediction == gold)
            correct[name].append(value)
            support_correct[support_group][name].append(value)
            row_correct[name] = value
        query_rows.append(
            {
                "support": int(pair_frequency[(context[-1], target)]),
                "correct": row_correct,
            }
        )
        eligible_positions += 1

    accuracy = {
        name: float(np.mean(values)) if values else 0.0 for name, values in correct.items()
    }
    support_accuracy = {
        group: {
            name: float(np.mean(values)) if values else None
            for name, values in arms.items()
        }
        for group, arms in support_correct.items()
    }
    support_counts = {
        group: len(next(iter(arms.values()))) for group, arms in support_correct.items()
    }
    return {
        "queries": eligible_positions,
        "skipped_oov": skipped_oov,
        "skipped_candidate_pool": skipped_pool,
        "accuracy": accuracy,
        "answered_rate": {
            name: answered[name] / eligible_positions if eligible_positions else 0.0
            for name in names
        },
        "support_counts": support_counts,
        "support_accuracy": support_accuracy,
        "candidate_frequency_ratio_mean": float(
            np.mean(
                [
                    max(frequency[word] for word in [target])
                    for target in []
                ]
            )
        ) if False else None,
    }, correct


def block_bootstrap_difference(
    aligned: list[int], control: list[int]
) -> dict[str, float]:
    aligned_array = np.asarray(aligned, dtype=np.float64)
    control_array = np.asarray(control, dtype=np.float64)
    block_starts = np.arange(0, len(aligned_array), BOOTSTRAP_BLOCK)
    block_differences = np.asarray(
        [
            np.mean(
                aligned_array[start : min(start + BOOTSTRAP_BLOCK, len(aligned_array))]
                - control_array[start : min(start + BOOTSTRAP_BLOCK, len(control_array))]
            )
            for start in block_starts
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_SAMPLES):
        draw = rng.integers(0, len(block_differences), size=len(block_differences))
        samples[index] = float(block_differences[draw].mean())
    return {
        "mean": float(block_differences.mean()),
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "blocks": int(len(block_differences)),
    }


def run(corpus_path: Path, results_path: Path) -> dict[str, Any]:
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(f"코퍼스 SHA 불일치: {corpus_sha}")
    train_words, train_window = read_words(
        corpus_path, TRAIN_OFFSET, WINDOW_BYTES, TRAIN_WORDS
    )
    eval_words, eval_window = read_words(
        corpus_path, EVAL_OFFSET, WINDOW_BYTES, EVAL_WORDS
    )
    if len(train_words) < TRAIN_WORDS or len(eval_words) < EVAL_WORDS:
        raise RuntimeError("봉인 어절 수 부족")

    all_words = sorted(set(train_words) | set(eval_words))
    scatter = make_scatter_cache(all_words)
    random_codes = make_random_hash_carriers(all_words)
    aligned, deranged_fields, random_field, training_health = train_fields(
        train_words, scatter, random_codes
    )
    evaluation, correct = evaluate(
        train_words,
        eval_words,
        scatter,
        random_codes,
        aligned,
        deranged_fields,
        random_field,
    )
    control_names = [
        name
        for name in evaluation["accuracy"]
        if name.startswith("deranged_") or name in ("fifo", "frequency")
    ]
    strongest_control = max(control_names, key=lambda name: evaluation["accuracy"][name])
    control_gap = (
        evaluation["accuracy"]["aligned"]
        - evaluation["accuracy"][strongest_control]
    )
    bootstrap = block_bootstrap_difference(
        correct["aligned"], correct[strongest_control]
    )
    scatter_audit = carrier_audit(all_words, scatter, recompute=True)
    random_audit = carrier_audit(all_words, random_codes, recompute=False)
    integrity = {
        "roundtrip_mismatches": roundtrip_mismatches(all_words),
        "scatter": scatter_audit,
        "random_hash": random_audit,
        "derangement_word_fixed_points": training_health[
            "derangement_word_fixed_points"
        ],
    }
    maximum_saturation = max(
        [training_health["fields"]["aligned"]["saturated_fraction"]]
        + [row["saturated_fraction"] for row in training_health["fields"]["deranged"]]
        + [training_health["fields"]["random_hash"]["saturated_fraction"]]
    )
    deranged_accuracies = [
        evaluation["accuracy"][name]
        for name in evaluation["accuracy"]
        if name.startswith("deranged_")
    ]
    gates = {
        "sample_size": (
            len(train_words) >= GATES["minimum_train_words"]
            and evaluation["queries"] >= GATES["minimum_eval_queries"]
        ),
        "integrity": (
            integrity["roundtrip_mismatches"] == 0
            and all(value == 0 for value in scatter_audit.values())
            and scatter_audit["active_count_errors"] == 0
            and scatter_audit["lane_errors"] == 0
            and scatter_audit["nondeterminism"] == 0
            and random_audit["active_count_errors"] == 0
            and random_audit["lane_errors"] == 0
            and all(value == 0 for value in integrity["derangement_word_fixed_points"])
        ),
        "bounded_state": (
            1 <= training_health["context_density_min"]
            and training_health["context_density_max"] <= CONTEXT_WORDS * CARRIER_ONES
            and maximum_saturation < GATES["maximum_saturated_fraction"]
        ),
        "aligned_accuracy": evaluation["accuracy"]["aligned"]
        >= GATES["minimum_aligned_accuracy"],
        "control_gap": control_gap >= GATES["minimum_control_gap"],
        "bootstrap_lower": bootstrap["lower_95"]
        > GATES["minimum_bootstrap_lower"],
        "beats_fifo_and_deranged": (
            evaluation["accuracy"]["aligned"] > evaluation["accuracy"]["fifo"]
            and evaluation["accuracy"]["aligned"] > max(deranged_accuracies)
        ),
    }
    failed = [name for name, passed in gates.items() if not passed]
    verdict = (
        "GLIM3_205_NATURAL_FLOW_HEBBIAN_PASS__OPEN_206_REPLICATION"
        if not failed
        else "GLIM3_205_NATURAL_FLOW_HEBBIAN_FAIL__ALLOW_206_LAST_REPLICATION"
    )
    result = {
        "code_version": CODE_VERSION,
        "question": "자연 코퍼스 산란 흐름 헤비안 연결이 뒤섞기와 FIFO를 이기는가",
        "corpus": {
            "path": str(corpus_path),
            "sha256": corpus_sha,
            "train_window": train_window,
            "eval_window": eval_window,
        },
        "config": {
            "field_dim": FIELD_DIM,
            "lanes": LANES,
            "carrier_ones": CARRIER_ONES,
            "context_words": CONTEXT_WORDS,
            "distance_rotations": DISTANCE_ROTATIONS,
            "counter_max": COUNTER_MAX,
            "train_words": TRAIN_WORDS,
            "eval_words": EVAL_WORDS,
            "max_queries": MAX_QUERIES,
            "choices": CHOICES,
            "fifo_words": FIFO_WORDS,
            "control_seeds": CONTROL_SEEDS,
            "model_learned_word_entries": 0,
            "model_learned_pair_entries": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learned_parameters": 0,
            "deterministic_carrier_cache_is_model_state": False,
        },
        "training_health": training_health,
        "integrity": integrity,
        "evaluation": evaluation,
        "strongest_control": strongest_control,
        "control_gap": control_gap,
        "bootstrap": bootstrap,
        "maximum_saturated_fraction": maximum_saturation,
        "scatter_minus_random_hash": (
            evaluation["accuracy"]["aligned"]
            - evaluation["accuracy"]["random_hash"]
        ),
        "gates": gates,
        "failed_gates": failed,
        "verdict": verdict,
        "claim_boundary": "자연 다음어절 후보선택 판이며 사건삼항·의미합성·BPC·자유생성을 증명하지 않는다",
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
        },
    }
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("[GLIM3-205]", json.dumps(result["config"], ensure_ascii=False))
    print("[CORPUS]", json.dumps(result["corpus"], ensure_ascii=False))
    print("[FIELD]", json.dumps(result["training_health"], ensure_ascii=False))
    print("[ACCURACY]", json.dumps(result["evaluation"]["accuracy"], ensure_ascii=False))
    print(
        "[CONTROL]",
        json.dumps(
            {
                "strongest": result["strongest_control"],
                "gap": result["control_gap"],
                "bootstrap": result["bootstrap"],
                "scatter_minus_random_hash": result["scatter_minus_random_hash"],
            },
            ensure_ascii=False,
        ),
    )
    print("[SUPPORT]", json.dumps({
        "counts": result["evaluation"]["support_counts"],
        "accuracy": result["evaluation"]["support_accuracy"],
    }, ensure_ascii=False))
    print("[GATES]", json.dumps(result["gates"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"], "failed=", result["failed_gates"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args.corpus, args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
