#!/usr/bin/env python3
"""GLIM3 210: variable-cardinality partial-observation shared flow."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION as v205
import GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW as v209


CODE_VERSION = "GLIM3_210_PARTIAL_OBSERVATION_SHARED_FLOW_V1"
CARD_PATH = Path(__file__).with_name("GLIM3_210_부분관측_공유흐름_실험카드.md")
DEFAULT_RESULTS = Path("glim3_210_partial_observation_shared_flow_results.json")
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
EXPECTED_CORPUS_SHA256 = v209.EXPECTED_CORPUS_SHA256
DEPENDENCY_SHA256 = {
    "GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW.py": "f9cf98b7d829f24c676a127a59b6a7008e613bec623cdd8d4b775805089b0fde",
    "GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION.py": "3df29f7ab6912ccdecbd6e72106b638dcd25ddeb4e8de01accefc8b59dac42fb",
    "glim_encoder.py": "dd788f85586260daa309e48ef9a0df70f5dbd9689b1115f74972f73300e091c3",
}

TRAIN_OFFSET = v209.TRAIN_OFFSET
EVAL_OFFSET = 512 * 1024 * 1024
WINDOW_BYTES = v209.WINDOW_BYTES
TRAIN_WORDS = v209.TRAIN_WORDS
EVAL_WORDS = v209.EVAL_WORDS

MIN_PARTIAL_EVENTS = 50_000
MIN_K1_QUERIES = 2_048
MIN_K2_QUERIES = 512
MIN_STRATUM_GOLD = 128
MIN_DISTANCE_QUERIES = 256
MAX_MASK_FRACTION = 0.60
MIN_MASK_ONLY_GAP = 0.05
MAX_QUERIES = v209.MAX_QUERIES
EVAL_SEED = 210_9001
BOOTSTRAP_SEED = 210_9901
MASK_ONLY_CODE = tuple(
    lane * v209.LANE_WIDTH + 7 for lane in range(v209.LANES)
)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def observed_mask(context: tuple[str, ...], eligible: set[str]) -> int:
    mask = 0
    for distance, word in enumerate(reversed(context[-v209.CONTEXT_WORDS :])):
        if word in eligible:
            mask |= 1 << distance
    return mask


def partial_flow_state(
    context: tuple[str, ...],
    carriers: dict[str, tuple[int, ...]],
    eligible: set[str],
) -> tuple[int, ...]:
    active: set[int] = set()
    for distance, word in enumerate(reversed(context[-v209.CONTEXT_WORDS :])):
        if word not in eligible:
            continue
        rotation = v209.DISTANCE_ROTATIONS[distance]
        for position in carriers[word]:
            lane = position // v209.LANE_WIDTH
            offset = position % v209.LANE_WIDTH
            active.add(
                lane * v209.LANE_WIDTH + (offset + rotation) % v209.LANE_WIDTH
            )
    return tuple(sorted(active))


def partial_state_self_test() -> dict[str, int]:
    context = ("w3", "w2", "w1", "w0")
    carriers = {word: MASK_ONLY_CODE for word in context}
    mask_mismatches = 0
    state_mismatches = 0
    density_mismatches = 0
    for mask in range(16):
        eligible = {f"w{distance}" for distance in range(4) if mask & (1 << distance)}
        actual_mask = observed_mask(context, eligible)
        state = partial_flow_state(context, carriers, eligible)
        expected = set()
        for distance in range(4):
            if not (mask & (1 << distance)):
                continue
            rotation = v209.DISTANCE_ROTATIONS[distance]
            for position in MASK_ONLY_CODE:
                lane = position // v209.LANE_WIDTH
                offset = position % v209.LANE_WIDTH
                expected.add(
                    lane * v209.LANE_WIDTH
                    + (offset + rotation) % v209.LANE_WIDTH
                )
        mask_mismatches += int(actual_mask != mask)
        state_mismatches += int(set(state) != expected)
        density_mismatches += int(len(state) != 8 * mask.bit_count())
    return {
        "mask_mismatches": mask_mismatches,
        "state_mismatches": state_mismatches,
        "density_mismatches": density_mismatches,
    }


def make_partial_events(
    docs: list[list[str]], eligible: set[str]
) -> tuple[list[tuple[tuple[str, ...], str, int, int]], dict[str, Any]]:
    events = []
    count_histogram = Counter()
    mask_histogram = Counter()
    zero_observation = 0
    for doc in docs:
        for index in range(v209.CONTEXT_WORDS, len(doc)):
            context = tuple(doc[index - v209.CONTEXT_WORDS : index])
            mask = observed_mask(context, eligible)
            count = mask.bit_count()
            if count == 0:
                zero_observation += 1
                continue
            events.append((context, doc[index], mask, count))
            count_histogram[count] += 1
            mask_histogram[mask] += 1
    return events, {
        "events": len(events),
        "zero_observation": zero_observation,
        "observed_count_histogram": dict(sorted(count_histogram.items())),
        "mask_histogram": {str(key): value for key, value in sorted(mask_histogram.items())},
    }


def build_partial_target_buckets(
    events: list[tuple[tuple[str, ...], str, int, int]]
) -> tuple[
    dict[tuple[int, int, int, str], list[str]],
    dict[str, int],
    dict[str, int],
    list[tuple[tuple[str, ...], str, int, int]],
]:
    counts = Counter(target for _, target, _, _ in events)
    mass = Counter()
    for _, target, _, observed_count in events:
        mass[target] += observed_count
    buckets: dict[tuple[int, int, int, str], list[str]] = defaultdict(list)
    for word, count in counts.items():
        buckets[(len(word), count, mass[word], word[-1])].append(word)
    for words in buckets.values():
        words.sort()
    valid = {key: words for key, words in buckets.items() if len(words) >= v209.CHOICES}
    eligible_targets = {word for words in valid.values() for word in words}
    final_events = [event for event in events if event[1] in eligible_targets]
    return valid, dict(counts), dict(mass), final_events


def mask_only_carriers(words: Iterable[str]) -> dict[str, tuple[int, ...]]:
    return {word: MASK_ONLY_CODE for word in sorted(words)}


def mask_only_audit(carriers: dict[str, tuple[int, ...]]) -> dict[str, int]:
    return {
        "active_errors": sum(len(code) != v209.LANES for code in carriers.values()),
        "lane_errors": sum(
            any(position // v209.LANE_WIDTH != lane for lane, position in enumerate(code))
            for code in carriers.values()
        ),
        "unique_codes_not_one": int(bool(carriers) and len(set(carriers.values())) != 1),
    }


def update_density(stats: dict[str, dict[str, float]], name: str, values: list[int]) -> None:
    if not values:
        return
    row = stats.setdefault(name, {"count": 0.0, "sum": 0.0, "minimum": 1e9, "maximum": 0.0})
    row["count"] += len(values)
    row["sum"] += sum(values)
    row["minimum"] = min(row["minimum"], min(values))
    row["maximum"] = max(row["maximum"], max(values))


def finalize_density(stats: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "minimum": int(row["minimum"]),
            "maximum": int(row["maximum"]),
            "mean": row["sum"] / row["count"],
        }
        for name, row in stats.items()
    }


def train_partial_fields(
    events: list[tuple[tuple[str, ...], str, int, int]],
    shared: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
    mask_codes: dict[str, tuple[int, ...]],
    representation_controls: list[dict[str, tuple[int, ...]]],
    output_codes: dict[str, tuple[int, ...]],
    target_mappings: list[dict[str, str]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fields = {
        "aligned": np.zeros((v209.FIELD_DIM, v209.FIELD_DIM), dtype=np.uint32),
        "random_same_mask": np.zeros((v209.FIELD_DIM, v209.FIELD_DIM), dtype=np.uint32),
        "position_mask_only": np.zeros((v209.FIELD_DIM, v209.FIELD_DIM), dtype=np.uint32),
    }
    for index in range(len(representation_controls)):
        fields[f"representation_deranged_{index}"] = np.zeros_like(fields["aligned"])
    for index in range(len(target_mappings)):
        fields[f"target_deranged_{index}"] = np.zeros_like(fields["aligned"])

    eligible = set(shared)
    density: dict[str, dict[str, float]] = {}
    for start in range(0, len(events), v209.TRAIN_BLOCK):
        block = events[start : start + v209.TRAIN_BLOCK]
        contexts = [context for context, _, _, _ in block]
        targets = [target for _, target, _, _ in block]
        output_targets = [output_codes[target] for target in targets]
        shared_states = [partial_flow_state(context, shared, eligible) for context in contexts]
        random_states = [partial_flow_state(context, random_codes, eligible) for context in contexts]
        mask_states = [partial_flow_state(context, mask_codes, eligible) for context in contexts]
        v209.update_field_block(fields["aligned"], shared_states, output_targets)
        v209.update_field_block(fields["random_same_mask"], random_states, output_targets)
        v209.update_field_block(fields["position_mask_only"], mask_states, output_targets)
        update_density(density, "aligned", list(map(len, shared_states)))
        update_density(density, "random_same_mask", list(map(len, random_states)))
        update_density(density, "position_mask_only", list(map(len, mask_states)))

        for index, carriers in enumerate(representation_controls):
            states = [partial_flow_state(context, carriers, eligible) for context in contexts]
            name = f"representation_deranged_{index}"
            v209.update_field_block(fields[name], states, output_targets)
            update_density(density, name, list(map(len, states)))
        for index, mapping in enumerate(target_mappings):
            mapped = [output_codes[mapping[target]] for target in targets]
            v209.update_field_block(
                fields[f"target_deranged_{index}"], shared_states, mapped
            )

    original_count = Counter(target for _, target, _, _ in events)
    original_mass = Counter()
    for _, target, _, observed_count in events:
        original_mass[target] += observed_count
    count_mismatches = []
    mass_mismatches = []
    for mapping in target_mappings:
        mapped_count = Counter(mapping[target] for _, target, _, _ in events)
        mapped_mass = Counter()
        for _, target, _, observed_count in events:
            mapped_mass[mapping[target]] += observed_count
        count_mismatches.append(int(mapped_count != original_count))
        mass_mismatches.append(int(mapped_mass != original_mass))
    health = {
        "events": len(events),
        "field_max": {name: int(field.max()) for name, field in fields.items()},
        "field_nonzero_fraction": {
            name: float(np.mean(field != 0)) for name, field in fields.items()
        },
        "state_density": finalize_density(density),
        "target_counter_mismatches": count_mismatches,
        "target_observation_mass_mismatches": mass_mismatches,
    }
    return fields, health


def build_partial_manifest(
    eval_docs: list[list[str]],
    shared: dict[str, tuple[int, ...]],
    target_buckets: dict[tuple[int, int, int, str], list[str]],
    target_counts: dict[str, int],
    target_mass: dict[str, int],
    target_mappings: list[dict[str, str]],
    target_support: list[tuple[np.ndarray, np.ndarray]],
    word_to_id: dict[str, int],
    pair_support: np.ndarray,
    specific_support: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible = set(shared)
    word_bucket = {word: key for key, words in target_buckets.items() for word in words}
    rng = random.Random(EVAL_SEED)
    provisional: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skip = Counter()

    def valid_candidate(context: tuple[str, ...], word: str) -> bool:
        if word in context or word not in word_to_id:
            return False
        aligned_ok, _, _ = v209.aligned_support_free(
            context, word, word_to_id, len(word_to_id), pair_support, specific_support
        )
        control_ok, _, _ = v209.all_control_support_free(
            context, word, target_support, word_to_id, len(word_to_id)
        )
        return aligned_ok and control_ok

    for doc_index, doc in enumerate(eval_docs):
        for position in range(v209.CONTEXT_WORDS, len(doc)):
            context = tuple(doc[position - v209.CONTEXT_WORDS : position])
            target = doc[position]
            if not all(word in word_to_id for word in context):
                skip["context_oov"] += 1
                continue
            mask = observed_mask(context, eligible)
            if mask == 0:
                skip["zero_observation"] += 1
                continue
            if target not in word_bucket:
                skip["target_bucket"] += 1
                continue
            if len(provisional[target]) >= v209.MAX_GOLD_QUERIES:
                skip["gold_pool_quota"] += 1
                continue
            key = word_bucket[target]
            mandatory = [target] + [mapping[target] for mapping in target_mappings]
            if len(set(mandatory)) != len(mandatory):
                raise AssertionError("목표뒤섮기 대응후보가 겹침")
            if not all(valid_candidate(context, word) for word in mandatory):
                skip["mandatory_support"] += 1
                continue
            pool = [
                word
                for word in target_buckets[key]
                if word not in mandatory and valid_candidate(context, word)
            ]
            if len(pool) < v209.CHOICES - len(mandatory):
                skip["distractor_pool"] += 1
                continue
            provisional[target].append(
                {
                    "doc_index": doc_index,
                    "position": position,
                    "context": context,
                    "target": target,
                    "bucket": key,
                    "mandatory": mandatory,
                    "pool": pool,
                    "observed_mask": mask,
                    "observed_count": mask.bit_count(),
                }
            )

    queries: list[dict[str, Any]] = []
    gold_counts = Counter()
    bucket_counts = Counter()
    candidate_exposure = Counter()
    gold_words = sorted(provisional)
    for round_index in range(v209.MAX_GOLD_QUERIES):
        round_words = gold_words.copy()
        rng.shuffle(round_words)
        for target in round_words:
            if len(queries) >= MAX_QUERIES:
                break
            if round_index >= len(provisional[target]):
                continue
            row = provisional[target][round_index]
            key = row["bucket"]
            if bucket_counts[key] >= v209.MAX_BUCKET_QUERIES:
                skip["bucket_quota"] += 1
                continue
            pool = row["pool"].copy()
            rng.shuffle(pool)
            pool.sort(key=lambda word: candidate_exposure[word])
            candidates = row["mandatory"] + pool[: v209.CHOICES - len(row["mandatory"])]
            non_target = [word for word in candidates if word != target]
            rng.shuffle(non_target)
            answer_position = len(queries) % v209.CHOICES
            candidates = non_target.copy()
            candidates.insert(answer_position, target)
            queries.append(
                {
                    "doc_index": row["doc_index"],
                    "position": row["position"],
                    "context": row["context"],
                    "target": target,
                    "candidates": tuple(candidates),
                    "answer": answer_position,
                    "bucket": key,
                    "observed_mask": row["observed_mask"],
                    "observed_count": row["observed_count"],
                }
            )
            gold_counts[target] += 1
            bucket_counts[key] += 1
            candidate_exposure.update(candidates)
        if len(queries) >= MAX_QUERIES:
            break

    queries.sort(key=lambda query: (query["doc_index"], query["position"]))
    answer_positions = Counter(query["answer"] for query in queries)
    observed_counts = Counter(query["observed_count"] for query in queries)
    observed_masks = Counter(query["observed_mask"] for query in queries)
    strata_gold: dict[int, set[str]] = defaultdict(set)
    distance_counts = Counter()
    for query in queries:
        strata_gold[query["observed_count"]].add(query["target"])
        for distance in range(4):
            distance_counts[distance] += int(query["observed_mask"] & (1 << distance) != 0)

    candidate_mean = sum(candidate_exposure.values()) / max(1, len(candidate_exposure))
    answer_mean = len(queries) / v209.CHOICES if queries else 0.0
    answer_range = max(answer_positions.values(), default=0) - min(
        (answer_positions.get(index, 0) for index in range(v209.CHOICES)), default=0
    )
    structure = Counter()
    word_bucket_lookup = {word: key for key, words in target_buckets.items() for word in words}
    for query in queries:
        mandatory = {query["target"]} | {
            mapping[query["target"]] for mapping in target_mappings
        }
        structure["mandatory_inclusion"] += int(not mandatory.issubset(query["candidates"]))
        structure["candidate_unique"] += int(
            len(query["candidates"]) != v209.CHOICES
            or len(set(query["candidates"])) != v209.CHOICES
        )
        structure["same_bucket"] += sum(
            word_bucket_lookup[word] != query["bucket"] for word in query["candidates"]
        )
        structure["exact_target_count"] += int(
            len({target_counts[word] for word in query["candidates"]}) != 1
        )
        structure["exact_observation_mass"] += int(
            len({target_mass[word] for word in query["candidates"]}) != 1
        )
    chronological_violations = sum(
        (left["doc_index"], left["position"]) > (right["doc_index"], right["position"])
        for left, right in zip(queries, queries[1:])
    )
    structure["chronological_order"] = chronological_violations
    audit = {
        "queries": len(queries),
        "unique_gold": len(gold_counts),
        "used_buckets": len(bucket_counts),
        "used_docs": len({query["doc_index"] for query in queries}),
        "blocks_128": len(queries) // v209.BOOTSTRAP_BLOCK,
        "skip": dict(skip),
        "observed_count_queries": {str(key): value for key, value in sorted(observed_counts.items())},
        "observed_count_unique_gold": {
            str(key): len(value) for key, value in sorted(strata_gold.items())
        },
        "observed_mask_queries": {str(key): value for key, value in sorted(observed_masks.items())},
        "largest_mask_fraction": max(observed_masks.values(), default=0) / max(1, len(queries)),
        "distance_observed_queries": {
            str(key): distance_counts[key] for key in range(4)
        },
        "gold_min_queries": min(gold_counts.values(), default=0),
        "gold_max_queries": max(gold_counts.values(), default=0),
        "bucket_max_queries": max(bucket_counts.values(), default=0),
        "candidate_unique": len(candidate_exposure),
        "candidate_exposure_min": min(candidate_exposure.values(), default=0),
        "candidate_exposure_max": max(candidate_exposure.values(), default=0),
        "candidate_exposure_mean": candidate_mean,
        "candidate_exposure_max_over_mean": max(candidate_exposure.values(), default=0)
        / max(candidate_mean, 1e-12),
        "answer_position_counts": {
            str(index): answer_positions.get(index, 0) for index in range(v209.CHOICES)
        },
        "answer_position_relative_range": answer_range / max(answer_mean, 1e-12),
        "structure_violations": dict(structure),
    }
    return queries, audit


def evaluate_partial(
    queries: list[dict[str, Any]],
    fields: dict[str, np.ndarray],
    shared: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
    mask_codes: dict[str, tuple[int, ...]],
    representation_controls: list[dict[str, tuple[int, ...]]],
    output_codes: dict[str, tuple[int, ...]],
    target_counts: dict[str, int],
) -> tuple[dict[str, Any], dict[str, list[int]], dict[str, list[int | None]]]:
    eligible = set(shared)
    carrier_by_arm = {
        "aligned": shared,
        "random_same_mask": random_codes,
        "position_mask_only": mask_codes,
    }
    for index, carriers in enumerate(representation_controls):
        carrier_by_arm[f"representation_deranged_{index}"] = carriers
    for index in range(len(v209.CONTROL_SEEDS)):
        carrier_by_arm[f"target_deranged_{index}"] = shared

    correctness = {name: [] for name in fields}
    predictions: dict[str, list[int | None]] = {name: [] for name in fields}
    answered = Counter()
    strata_rows: dict[int, dict[str, list[int]]] = defaultdict(
        lambda: {name: [] for name in list(fields) + ["fifo", "frequency"]}
    )
    strata_answered: dict[int, Counter[str]] = defaultdict(Counter)
    density: dict[str, dict[str, float]] = {}
    fifo_rows: list[int] = []
    frequency_rows: list[int] = []
    fifo_predictions: list[int | None] = []
    frequency_predictions: list[int | None] = []

    for query in queries:
        k = query["observed_count"]
        for name, field in fields.items():
            state = partial_flow_state(query["context"], carrier_by_arm[name], eligible)
            update_density(density, name, [len(state)])
            scores = [
                v209.score(field, state, output_codes[candidate])
                for candidate in query["candidates"]
            ]
            chosen = v209.unique_top(scores)
            predictions[name].append(chosen)
            answered[name] += int(chosen is not None)
            strata_answered[k][name] += int(chosen is not None)
            row = int(chosen == query["answer"])
            correctness[name].append(row)
            strata_rows[k][name].append(row)

        fifo_scores = [int(candidate in query["context"]) for candidate in query["candidates"]]
        fifo = v209.unique_top(fifo_scores) if max(fifo_scores) else None
        fifo_predictions.append(fifo)
        fifo_row = int(fifo == query["answer"])
        fifo_rows.append(fifo_row)
        strata_rows[k]["fifo"].append(fifo_row)
        strata_answered[k]["fifo"] += int(fifo is not None)

        frequency_scores = [target_counts[candidate] for candidate in query["candidates"]]
        frequency = v209.unique_top(frequency_scores)
        frequency_predictions.append(frequency)
        frequency_row = int(frequency == query["answer"])
        frequency_rows.append(frequency_row)
        strata_rows[k]["frequency"].append(frequency_row)
        strata_answered[k]["frequency"] += int(frequency is not None)

    correctness["fifo"] = fifo_rows
    correctness["frequency"] = frequency_rows
    predictions["fifo"] = fifo_predictions
    predictions["frequency"] = frequency_predictions
    answered["fifo"] = sum(value is not None for value in fifo_predictions)
    answered["frequency"] = sum(value is not None for value in frequency_predictions)
    accuracy = {name: float(np.mean(rows)) for name, rows in correctness.items()}
    strata_accuracy = {
        str(k): {name: float(np.mean(rows)) for name, rows in arms.items() if rows}
        for k, arms in sorted(strata_rows.items())
    }
    return {
        "accuracy": accuracy,
        "answered_rate": {name: answered[name] / len(queries) for name in correctness},
        "strata_accuracy": strata_accuracy,
        "strata_answered_rate": {
            str(k): {
                name: strata_answered[k][name] / len(rows)
                for name, rows in arms.items()
                if rows
            }
            for k, arms in sorted(strata_rows.items())
        },
        "state_density": finalize_density(density),
    }, correctness, predictions


def same_mask_audit(
    queries: list[dict[str, Any]], carrier_arms: dict[str, dict[str, tuple[int, ...]]]
) -> dict[str, int]:
    mismatches = Counter()
    key_sets = {name: set(carriers) for name, carriers in carrier_arms.items()}
    for query in queries:
        expected = query["observed_mask"]
        for name, keys in key_sets.items():
            actual = observed_mask(query["context"], keys)
            mismatches[name] += int(actual != expected)
    return dict(mismatches)


def run(corpus_path: Path, results_path: Path) -> dict[str, Any]:
    corpus_sha = v209.sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(f"corpus SHA mismatch: {corpus_sha}")
    dependency_paths = {
        "GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW.py": Path(v209.__file__),
        "GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION.py": Path(v205.__file__),
        "glim_encoder.py": Path(v205.glim.__file__),
    }
    dependency_actual = {
        name: v209.sha256_file(path) for name, path in dependency_paths.items()
    }
    dependency_mismatches = {
        name: {"expected": DEPENDENCY_SHA256[name], "actual": actual}
        for name, actual in dependency_actual.items()
        if actual != DEPENDENCY_SHA256[name]
    }
    if dependency_mismatches:
        raise RuntimeError(f"dependency SHA mismatch: {dependency_mismatches}")
    self_test = partial_state_self_test()

    train_lines, train_window = v209.read_complete_lines(
        corpus_path, TRAIN_OFFSET, WINDOW_BYTES
    )
    train_hashes = {v209.line_sha(line) for line in train_lines}
    train_docs, train_docs_audit = v209.docs_from_lines(train_lines, TRAIN_WORDS)
    train_flat = v209.flatten(train_docs)
    frequency = Counter(train_flat)
    words = sorted(frequency)
    word_to_id = {word: index for index, word in enumerate(words)}
    vocabulary = len(words)
    train_ids = [
        np.asarray([word_to_id[word] for word in doc], dtype=np.int32)
        for doc in train_docs
    ]
    rows = v209.space_saving_candidates(train_ids, vocabulary)
    pair_support, specific_support, support_audit = v209.build_support_arrays(
        train_ids, vocabulary
    )
    shared, repeat_count, representation_buckets, profile_audit = (
        v209.compile_shared_carriers(rows, words, frequency)
    )
    random_codes = v209.make_random_carriers(shared)
    mask_codes = mask_only_carriers(shared)
    representation_controls, representation_control_audit = (
        v209.make_representation_controls(shared, representation_buckets)
    )
    partial_events, partial_event_audit = make_partial_events(train_docs, set(shared))
    target_buckets, target_counts, target_mass, events = build_partial_target_buckets(
        partial_events
    )
    target_mappings, target_mapping_audit = v209.make_target_controls(target_buckets)
    output_codes = v209.make_output_carriers(
        word for bucket in target_buckets.values() for word in bucket
    )
    support_events = [(context, target) for context, target, _, _ in events]
    target_support = v209.build_target_control_support(
        support_events, target_mappings, word_to_id, vocabulary
    )
    del rows, train_ids, train_docs, train_flat, repeat_count, partial_events

    eval_lines_raw, eval_window = v209.read_complete_lines(
        corpus_path, EVAL_OFFSET, WINDOW_BYTES
    )
    eval_seen: set[str] = set()
    eval_lines = []
    train_overlap_removed = 0
    eval_duplicate_removed = 0
    for line in eval_lines_raw:
        digest = v209.line_sha(line)
        if digest in train_hashes:
            train_overlap_removed += 1
            continue
        if digest in eval_seen:
            eval_duplicate_removed += 1
            continue
        eval_seen.add(digest)
        eval_lines.append(line)
    eval_docs, eval_docs_audit = v209.docs_from_lines(eval_lines, EVAL_WORDS)
    manifest, manifest_audit = build_partial_manifest(
        eval_docs,
        shared,
        target_buckets,
        target_counts,
        target_mass,
        target_mappings,
        target_support,
        word_to_id,
        pair_support,
        specific_support,
    )
    manifest_sha = v209.canonical_sha256(manifest)
    support_integrity = v209.audit_manifest_support(
        manifest, word_to_id, pair_support, specific_support, target_support
    )
    carrier_arms = {
        "aligned": shared,
        "random_same_mask": random_codes,
        "position_mask_only": mask_codes,
    }
    carrier_arms.update(
        {f"representation_deranged_{i}": arm for i, arm in enumerate(representation_controls)}
    )
    carrier_arms.update(
        {f"target_deranged_{i}": shared for i in range(len(target_mappings))}
    )
    mask_integrity = same_mask_audit(manifest, carrier_arms)
    roundtrip_words = {word for query in manifest for word in query["candidates"]}
    roundtrip_mismatches = v205.roundtrip_mismatches(roundtrip_words)

    structure_violations = sum(manifest_audit["structure_violations"].values())
    representation_morph_ok = all(
        value <= v209.MORPHOLOGY_EXCESS_MAX
        for key in ("prefix2_excess", "suffix2_excess")
        for value in representation_control_audit[key]
    )
    target_morph_ok = all(
        value <= v209.MORPHOLOGY_EXCESS_MAX
        for key in ("prefix2_excess", "suffix2_excess")
        for value in target_mapping_audit[key]
    )
    k_queries = manifest_audit["observed_count_queries"]
    k_gold = manifest_audit["observed_count_unique_gold"]
    preflight_gates = {
        "train_words_exact_500000": train_docs_audit["used_words"] == TRAIN_WORDS,
        "eval_words_exact_200000": eval_docs_audit["used_words"] == EVAL_WORDS,
        "partial_events_ge_50000": len(events) >= MIN_PARTIAL_EVENTS,
        "queries_ge_4096": manifest_audit["queries"] >= v209.MIN_QUERIES,
        "unique_gold_ge_512": manifest_audit["unique_gold"] >= v209.MIN_UNIQUE_GOLD,
        "buckets_ge_32": manifest_audit["used_buckets"] >= v209.MIN_BUCKETS,
        "docs_ge_128": manifest_audit["used_docs"] >= v209.MIN_DOCS,
        "blocks_128_ge_20": manifest_audit["blocks_128"] >= v209.MIN_BLOCKS,
        "k1_queries_ge_2048": k_queries.get("1", 0) >= MIN_K1_QUERIES,
        "k2_queries_ge_512": k_queries.get("2", 0) >= MIN_K2_QUERIES,
        "k1_unique_gold_ge_128": k_gold.get("1", 0) >= MIN_STRATUM_GOLD,
        "k2_unique_gold_ge_128": k_gold.get("2", 0) >= MIN_STRATUM_GOLD,
        "each_distance_queries_ge_256": min(
            manifest_audit["distance_observed_queries"].values(), default=0
        ) >= MIN_DISTANCE_QUERIES,
        "largest_mask_fraction_le_060": manifest_audit["largest_mask_fraction"] <= MAX_MASK_FRACTION,
        "candidate_exposure_max_over_mean_le_150": (
            manifest_audit["candidate_exposure_max_over_mean"]
            <= v209.CANDIDATE_EXPOSURE_MAX_OVER_MEAN
        ),
        "answer_position_relative_range_le_010": (
            manifest_audit["answer_position_relative_range"]
            <= v209.ANSWER_POSITION_RELATIVE_RANGE_MAX
        ),
    }
    prefield_integrity = {
        "train_artifacts_built_before_new_eval_read": True,
        "new_eval_offset_512mib": EVAL_OFFSET,
        "train_eval_line_hash_overlap_after_filter": len(train_hashes.intersection(eval_seen)),
        "partial_state_self_test": self_test,
        "support_violations": support_integrity,
        "structure_violations": structure_violations,
        "same_mask_mismatches": mask_integrity,
        "random_carrier": v209.carrier_audit(random_codes),
        "mask_only_carrier": mask_only_audit(mask_codes),
        "output_carrier": v209.carrier_audit(output_codes),
        "output_identity_inverse_mismatches": v209.exact_identity_inverse_mismatches(output_codes),
        "representation_control": representation_control_audit,
        "target_mapping": target_mapping_audit,
        "representation_morphology_excess_ok": representation_morph_ok,
        "target_morphology_excess_ok": target_morph_ok,
        "word_body_roundtrip_mismatches": roundtrip_mismatches,
        "uint32_event_bound": len(events) <= np.iinfo(np.uint32).max,
        "float_learned_parameters": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "eval_updates": 0,
    }
    integrity_pass = (
        all(value == 0 for value in self_test.values())
        and prefield_integrity["train_eval_line_hash_overlap_after_filter"] == 0
        and all(value == 0 for value in support_integrity.values())
        and structure_violations == 0
        and all(value == 0 for value in mask_integrity.values())
        and all(value == 0 for value in prefield_integrity["random_carrier"].values())
        and all(value == 0 for value in prefield_integrity["mask_only_carrier"].values())
        and all(value == 0 for value in prefield_integrity["output_carrier"].values())
        and prefield_integrity["output_identity_inverse_mismatches"] == 0
        and all(value == 0 for value in representation_control_audit["fixed_points"])
        and all(value == 0 for value in representation_control_audit["carrier_multiset_mismatches"])
        and all(value == 0 for value in target_mapping_audit["fixed_points"])
        and all(value == 0 for value in target_mapping_audit["cross_control_image_collisions"])
        and representation_morph_ok
        and target_morph_ok
        and roundtrip_mismatches == 0
        and prefield_integrity["uint32_event_bound"]
    )

    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "question": "미관측칸=0 거리보존 부분공유흐름이 자연 strict-support0 연결을 개선하는가",
        "config": {
            "train_offset": TRAIN_OFFSET,
            "eval_offset": EVAL_OFFSET,
            "window_bytes": WINDOW_BYTES,
            "train_words": TRAIN_WORDS,
            "eval_words": EVAL_WORDS,
            "profile_k": v209.PROFILE_K,
            "min_repeat_features": v209.MIN_REPEAT_FEATURES,
            "min_observed_slots": 1,
            "field_dim": v209.FIELD_DIM,
            "choices": v209.CHOICES,
            "max_queries": MAX_QUERIES,
        },
        "corpus": {
            "path": str(corpus_path),
            "sha256": corpus_sha,
            "train_window": train_window,
            "eval_window": eval_window,
            "train_docs": train_docs_audit,
            "eval_docs": eval_docs_audit,
            "train_overlap_removed": train_overlap_removed,
            "eval_duplicate_removed": eval_duplicate_removed,
        },
        "profile": profile_audit,
        "support": support_audit,
        "partial_events": partial_event_audit,
        "events": {
            "final_events": len(events),
            "target_buckets": len(target_buckets),
            "eligible_targets": len(output_codes),
        },
        "manifest_audit": manifest_audit,
        "manifest_sha256": manifest_sha,
        "preflight_gates": preflight_gates,
        "integrity": prefield_integrity,
        "integrity_pass": integrity_pass,
        "training_health": None,
        "provenance": {
            "source_sha256": v209.sha256_file(Path(__file__)),
            "card_sha256": v209.sha256_file(CARD_PATH),
            "dependency_sha256": dependency_actual,
            "dependency_versions": {
                "v209": getattr(v209, "CODE_VERSION", "UNKNOWN"),
                "v205": getattr(
                    v205, "EXPERIMENT", getattr(v205, "CODE_VERSION", "UNKNOWN")
                ),
            },
        },
        "continuation_contract": {
            "pass": "즉시 멈춤; 퍼센트+웹앱 시운전; 새 시간창 PASS 전 승격 금지",
            "valid_fail": "부분관측 FAIL 1/2; 수치 고정 독립 재현 1회만",
            "mixed_or_two_fail": "미승격 종료; 숫자수리 금지",
            "integrity_or_sample": "무효판; 재시험권 자동 부여 없음",
        },
    }
    if not all(preflight_gates.values()) or not integrity_pass:
        result["scores_opened"] = False
        result["verdict"] = (
            "GLIM3_210_PARTIAL_OBSERVATION_PREFLIGHT_INSUFFICIENT__NO_SCORE"
            if integrity_pass
            else "GLIM3_210_PARTIAL_OBSERVATION_INTEGRITY_FAIL__NO_SCORE"
        )
        atomic_json(result, results_path)
        return result

    fields, training_health = train_partial_fields(
        events,
        shared,
        random_codes,
        mask_codes,
        representation_controls,
        output_codes,
        target_mappings,
    )
    field_integrity = {
        "target_counter_mismatches": training_health["target_counter_mismatches"],
        "target_observation_mass_mismatches": training_health[
            "target_observation_mass_mismatches"
        ],
        "field_max_le_events": all(
            maximum <= len(events) for maximum in training_health["field_max"].values()
        ),
    }
    result["training_health"] = training_health
    result["integrity"]["field"] = field_integrity
    if (
        any(field_integrity["target_counter_mismatches"])
        or any(field_integrity["target_observation_mass_mismatches"])
        or not field_integrity["field_max_le_events"]
    ):
        result["integrity_pass"] = False
        result["scores_opened"] = False
        result["verdict"] = "GLIM3_210_INTEGRITY_FAIL_AFTER_TRAIN__NO_SCORE"
        atomic_json(result, results_path)
        return result

    evaluation, correctness, predictions = evaluate_partial(
        manifest,
        fields,
        shared,
        random_codes,
        mask_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    rerun_evaluation, rerun_correctness, rerun_predictions = evaluate_partial(
        manifest,
        fields,
        shared,
        random_codes,
        mask_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    prediction_sha = v209.predictions_sha(predictions)
    rerun_prediction_sha = v209.predictions_sha(rerun_predictions)
    rerun_exact = (
        evaluation == rerun_evaluation
        and correctness == rerun_correctness
        and prediction_sha == rerun_prediction_sha
    )
    macro_accuracy = v209.macro_accuracy_by_gold(manifest, correctness)
    controls = [name for name in macro_accuracy if name != "aligned"]
    strongest = max(controls, key=lambda name: macro_accuracy[name])
    control_gap = macro_accuracy["aligned"] - macro_accuracy[strongest]
    block_bootstrap = v209.worst_control_block_bootstrap(correctness)
    gold_bootstrap = v209.worst_control_gold_bootstrap(manifest, correctness)
    strata_gaps = {}
    for k in (1, 2, 3, 4):
        indices = [i for i, query in enumerate(manifest) if query["observed_count"] == k]
        if not indices:
            continue
        scores = {
            name: float(np.mean([rows[i] for i in indices]))
            for name, rows in correctness.items()
        }
        strongest_k = max((name for name in scores if name != "aligned"), key=scores.get)
        strata_gaps[str(k)] = {
            "aligned": scores["aligned"],
            "strongest_control": strongest_k,
            "strongest_accuracy": scores[strongest_k],
            "gap": scores["aligned"] - scores[strongest_k],
            "shared_minus_random": scores["aligned"] - scores["random_same_mask"],
        }
    performance_gates = {
        "aligned_gold_macro_accuracy_ge_020": macro_accuracy["aligned"] >= v209.MIN_ACCURACY,
        "gold_macro_gap_vs_strongest_ge_005": control_gap >= v209.MIN_CONTROL_GAP,
        "aligned_minus_mask_only_ge_005": (
            macro_accuracy["aligned"] - macro_accuracy["position_mask_only"]
        ) >= MIN_MASK_ONLY_GAP,
        "time_block_worst_control_lower_gt_zero": block_bootstrap["lower_95"] > 0,
        "gold_cluster_worst_control_lower_gt_zero": gold_bootstrap["lower_95"] > 0,
        "aligned_beats_every_control": all(
            macro_accuracy["aligned"] > macro_accuracy[name] for name in controls
        ),
        "k1_gap_gt_zero": strata_gaps.get("1", {}).get("gap", -1.0) > 0,
        "k2_gap_gt_zero": strata_gaps.get("2", {}).get("gap", -1.0) > 0,
    }
    result.update(
        {
            "scores_opened": True,
            "evaluation": evaluation,
            "gold_macro_accuracy": macro_accuracy,
            "strongest_control": strongest,
            "control_gap": control_gap,
            "strata_gaps": strata_gaps,
            "bootstrap": {
                "time_block_worst_control": block_bootstrap,
                "gold_cluster_worst_control": gold_bootstrap,
            },
            "performance_gates": performance_gates,
            "prediction_sha256": prediction_sha,
            "rerun_prediction_sha256": rerun_prediction_sha,
            "claim_boundary": (
                "본 문맥낱말의 train-only raw4 공유표현을 관측 위치에서만 "
                "합성한 strict-support0 후보선택; 미관측낱말/새낱말/사건/BPC/생성 증거 아님"
            ),
        }
    )
    if not rerun_exact:
        result["integrity_pass"] = False
        result["verdict"] = "GLIM3_210_INTEGRITY_FAIL_RERUN__INVALID_RUN"
    elif all(performance_gates.values()):
        result["verdict"] = (
            "GLIM3_210_PARTIAL_OBSERVATION_PASS_CANDIDATE__PAUSE_PERCENT_AND_WEBAPP"
        )
    else:
        result["verdict"] = "GLIM3_210_PARTIAL_OBSERVATION_VALID_FAIL_1_OF_2"
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("[GLIM3-210]", json.dumps(result["config"], ensure_ascii=False))
    print("[PROFILE]", json.dumps(result["profile"], ensure_ascii=False))
    print("[PARTIAL]", json.dumps(result["partial_events"], ensure_ascii=False))
    print("[EVENTS]", json.dumps(result["events"], ensure_ascii=False))
    print("[MANIFEST]", json.dumps(result["manifest_audit"], ensure_ascii=False))
    print("[PREFLIGHT]", json.dumps(result["preflight_gates"], ensure_ascii=False))
    print("[INTEGRITY]", result["integrity_pass"])
    if result.get("scores_opened"):
        print("[MACRO]", json.dumps(result["gold_macro_accuracy"], ensure_ascii=False))
        print("[STRATA]", json.dumps(result["strata_gaps"], ensure_ascii=False))
        print("[CONTROL]", json.dumps({
            "strongest": result["strongest_control"],
            "gap": result["control_gap"],
            "bootstrap": result["bootstrap"],
        }, ensure_ascii=False))
        print("[GATES]", json.dumps(result["performance_gates"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    result = run(args.corpus, args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
