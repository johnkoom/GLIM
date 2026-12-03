#!/usr/bin/env python3
"""GLIM3 209: train-only shared distribution carriers on strict unseen natural links."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION as v205


CODE_VERSION = "GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW_V2_AUDITED"
CARD_PATH = Path(__file__).with_name("GLIM3_209_자연엄격미본_공유분포흐름_실험카드.md")
DEFAULT_RESULTS = Path("glim3_209_natural_strict_unseen_shared_flow_results.json")
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
EXPECTED_CORPUS_SHA256 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"

TRAIN_OFFSET = 256 * 1024 * 1024
EVAL_OFFSET = 384 * 1024 * 1024
WINDOW_BYTES = 64 * 1024 * 1024
TRAIN_WORDS = 500_000
EVAL_WORDS = 200_000

WORD_PATTERN = re.compile(r"[가-힣]{1,8}")
PROFILE_K = 16
MIN_REPEAT_FEATURES = 4
LANES = 8
LANE_WIDTH = 64
FIELD_DIM = LANES * LANE_WIDTH
CONTEXT_WORDS = 4
DISTANCE_ROTATIONS = (3, 13, 29, 47)
CONTROL_SEEDS = (209_411, 209_431, 209_461, 209_491)
TRAIN_BLOCK = 256
CHOICES = 8
MAX_QUERIES = 5_000
MAX_GOLD_QUERIES = 8
MAX_BUCKET_QUERIES = 128
FEATURE_CACHE_LIMIT = 8_192
BOOTSTRAP_BLOCK = 128
MORPHOLOGY_EXCESS_MAX = 0.02
CANDIDATE_EXPOSURE_MAX_OVER_MEAN = 1.50
ANSWER_POSITION_RELATIVE_RANGE_MAX = 0.10

MIN_QUERIES = 4_096
MIN_UNIQUE_GOLD = 512
MIN_BUCKETS = 32
MIN_BLOCKS = 20
MIN_DOCS = 128
MIN_ACCURACY = 0.20
MIN_CONTROL_GAP = 0.05

EVAL_SEED = 209_9001
BOOTSTRAP_SEED = 209_9901


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(raw)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_complete_lines(path: Path, offset: int, size: int) -> tuple[list[str], dict[str, int]]:
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(size)
    text = payload.decode("utf-8", errors="ignore")
    first = text.find("\n")
    last = text.rfind("\n")
    if first < 0 or last <= first:
        raise RuntimeError("완전한 줄을 찾지 못함")
    complete = text[first + 1 : last]
    lines = [line for line in complete.splitlines() if line.strip()]
    return lines, {
        "offset": offset,
        "requested_bytes": size,
        "read_bytes": len(payload),
        "decoded_characters": len(text),
        "complete_lines": len(lines),
        "raw_window_sha256": sha256_bytes(payload),
    }


def line_sha(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def docs_from_lines(lines: Iterable[str], word_limit: int) -> tuple[list[list[str]], dict[str, int]]:
    docs: list[list[str]] = []
    used = 0
    matched = 0
    for line in lines:
        words = WORD_PATTERN.findall(line)
        matched += len(words)
        if not words:
            continue
        remaining = word_limit - used
        if remaining <= 0:
            break
        doc = words[:remaining]
        if doc:
            docs.append(doc)
            used += len(doc)
        if used >= word_limit:
            break
    return docs, {
        "used_words": used,
        "matched_words_seen": matched,
        "used_docs": len(docs),
    }


def flatten(docs: list[list[str]]) -> list[str]:
    return [word for doc in docs for word in doc]


def feature_direction(offset: int) -> int:
    if offset < 0:
        return -offset - 1
    return CONTEXT_WORDS + offset - 1


def iter_profile_observations(
    docs_ids: list[np.ndarray], vocabulary: int
) -> Iterable[tuple[int, int]]:
    for doc in docs_ids:
        length = len(doc)
        for index in range(length):
            center = int(doc[index])
            for offset in range(-CONTEXT_WORDS, CONTEXT_WORDS + 1):
                if offset == 0:
                    continue
                neighbor_index = index + offset
                if 0 <= neighbor_index < length:
                    direction = feature_direction(offset)
                    neighbor = int(doc[neighbor_index])
                    yield center, direction * vocabulary + neighbor


def space_saving_candidates(
    docs_ids: list[np.ndarray], vocabulary: int
) -> list[dict[int, int]]:
    rows: list[dict[int, int]] = [dict() for _ in range(vocabulary)]
    for center, feature in iter_profile_observations(docs_ids, vocabulary):
        row = rows[center]
        if feature in row:
            row[feature] += 1
        elif len(row) < PROFILE_K:
            row[feature] = 1
        else:
            victim, minimum = min(row.items(), key=lambda item: (item[1], item[0]))
            del row[victim]
            row[feature] = minimum + 1
    for row in rows:
        for feature in list(row):
            row[feature] = 0
    for center, feature in iter_profile_observations(docs_ids, vocabulary):
        row = rows[center]
        if feature in row:
            row[feature] += 1
    return rows


def build_support_arrays(
    docs_ids: list[np.ndarray], vocabulary: int
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    maximum = sum(
        sum(min(CONTEXT_WORDS, index) for index in range(len(doc)))
        for doc in docs_ids
    )
    pair_keys = np.empty(maximum, dtype=np.uint64)
    specific_keys = np.empty(maximum, dtype=np.uint64)
    cursor = 0
    for doc in docs_ids:
        for index in range(len(doc)):
            target = int(doc[index])
            for distance in range(1, min(CONTEXT_WORDS, index) + 1):
                context = int(doc[index - distance])
                pair = context * vocabulary + target
                pair_keys[cursor] = pair
                specific_keys[cursor] = pair * CONTEXT_WORDS + (distance - 1)
                cursor += 1
    pair_unique = np.unique(pair_keys[:cursor])
    specific_unique = np.unique(specific_keys[:cursor])
    return pair_unique, specific_unique, {
        "directed_observations": cursor,
        "unique_pairs": len(pair_unique),
        "unique_distance_pairs": len(specific_unique),
    }


def contains_sorted(values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(len(queries), dtype=np.bool_)
    positions = np.searchsorted(values, queries)
    valid = positions < len(values)
    result = np.zeros(len(queries), dtype=np.bool_)
    result[valid] = values[positions[valid]] == queries[valid]
    return result


def digest_sparse_carrier(word: str, seed: int, person: bytes) -> tuple[int, ...]:
    payload = v205.word_glim_payload(word)
    positions = []
    for lane in range(LANES):
        digest = hashlib.blake2b(
            payload
            + int(seed).to_bytes(8, "little")
            + lane.to_bytes(2, "little"),
            digest_size=8,
            person=person,
        ).digest()
        positions.append(
            lane * LANE_WIDTH + int.from_bytes(digest, "little") % LANE_WIDTH
        )
    return tuple(positions)


def bipolar_feature_code(
    feature: int,
    words: list[str],
    vocabulary: int,
    cache: OrderedDict[int, np.ndarray],
) -> np.ndarray:
    if feature in cache:
        code = cache.pop(feature)
        cache[feature] = code
        return code
    direction, neighbor = divmod(feature, vocabulary)
    digest = hashlib.blake2b(
        v205.word_glim_payload(words[neighbor]) + direction.to_bytes(1, "little"),
        digest_size=64,
        person=b"GLIM209FEATURE",
    ).digest()
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8), bitorder="little")
    code = np.where(bits != 0, 1, -1).astype(np.int8)
    if len(cache) >= FEATURE_CACHE_LIMIT:
        cache.popitem(last=False)
    cache[feature] = code
    return code


def feature_bin(count: int) -> int:
    if count < 8:
        return 0
    if count < 16:
        return 1
    return 2


def compile_shared_carriers(
    rows: list[dict[int, int]], words: list[str], frequency: Counter[str]
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, int],
    dict[tuple[int, int, int], list[str]],
    dict[str, Any],
]:
    vocabulary = len(words)
    retained: dict[int, list[tuple[int, int]]] = {}
    repeat_count: dict[str, int] = {}
    for word_id, row in enumerate(rows):
        features = sorted(
            ((feature, count) for feature, count in row.items() if count >= 2),
            key=lambda item: (-item[1], item[0]),
        )[:PROFILE_K]
        repeat_count[words[word_id]] = len(features)
        if len(features) >= MIN_REPEAT_FEATURES:
            retained[word_id] = features

    buckets: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    for word_id in retained:
        word = words[word_id]
        key = (
            len(word),
            int(frequency[word]).bit_length() - 1,
            feature_bin(len(retained[word_id])),
        )
        buckets[key].append(word)
    for values in buckets.values():
        values.sort()
    eligible = {
        word for values in buckets.values() if len(values) >= CHOICES for word in values
    }

    carriers: dict[str, tuple[int, ...]] = {}
    cache: OrderedDict[int, np.ndarray] = OrderedDict()
    for word_id, features in retained.items():
        word = words[word_id]
        if word not in eligible:
            continue
        accumulator = np.zeros(FIELD_DIM, dtype=np.int32)
        for feature, count in features:
            accumulator += min(15, count) * bipolar_feature_code(
                feature, words, vocabulary, cache
            )
        positions = []
        for lane in range(LANES):
            start = lane * LANE_WIDTH
            values = accumulator[start : start + LANE_WIDTH]
            maximum = int(values.max())
            winners = np.flatnonzero(values == maximum)
            tie_digest = hashlib.blake2b(
                v205.word_glim_payload(word) + lane.to_bytes(1, "little"),
                digest_size=8,
                person=b"GLIM209TIE",
            ).digest()
            tie = int.from_bytes(tie_digest, "little") % len(winners)
            positions.append(start + int(winners[tie]))
        carriers[word] = tuple(positions)

    eligible_buckets = {
        key: [word for word in values if word in carriers]
        for key, values in buckets.items()
        if len([word for word in values if word in carriers]) >= CHOICES
    }
    token_total = sum(frequency.values())
    audit = {
        "vocabulary": vocabulary,
        "profile_rows_with_4plus_repeat_features": len(retained),
        "eligible_shared_words": len(carriers),
        "eligible_shared_buckets": len(eligible_buckets),
        "eligible_token_coverage": sum(frequency[word] for word in carriers)
        / token_total,
        "feature_code_cache_final": len(cache),
        "feature_code_cache_limit": FEATURE_CACHE_LIMIT,
        "feature_code_dtype": "int8",
        "raw4_weight_max": 15,
    }
    return carriers, repeat_count, eligible_buckets, audit


def make_random_carriers(words: Iterable[str]) -> dict[str, tuple[int, ...]]:
    return {
        word: digest_sparse_carrier(word, 209_201, b"GLIM209RANDOM")
        for word in sorted(words)
    }


def make_output_carriers(words: Iterable[str]) -> dict[str, tuple[int, ...]]:
    return {
        word: digest_sparse_carrier(word, 209_301, b"GLIM209OUTPUT")
        for word in sorted(words)
    }


def carrier_audit(carriers: dict[str, tuple[int, ...]]) -> dict[str, int]:
    return {
        "active_errors": sum(
            len(code) != LANES or len(set(code)) != LANES for code in carriers.values()
        ),
        "lane_errors": sum(
            any(position // LANE_WIDTH != lane for lane, position in enumerate(code))
            for code in carriers.values()
        ),
        "global_duplicate_codes": len(carriers) - len(set(carriers.values())),
    }


def exact_identity_inverse_mismatches(
    carriers: dict[str, tuple[int, ...]]
) -> int:
    inverse: dict[tuple[int, ...], str] = {}
    collisions = 0
    for word, code in carriers.items():
        if code in inverse and inverse[code] != word:
            collisions += 1
        else:
            inverse[code] = word
    return collisions + sum(inverse.get(code) != word for word, code in carriers.items())


def sattolo_mapping(words: list[str], seed: int) -> dict[str, str]:
    """고정점이 없는 단일 순환 뒤섮기. 사전순 근접성은 seed 무작위로 지운다."""
    if len(words) < 2:
        raise ValueError("뒤섮기에는 두 낱말 이상이 필요")
    source = sorted(words)
    shuffled = source.copy()
    rng = random.Random(seed)
    for index in range(len(shuffled) - 1, 0, -1):
        other = rng.randrange(index)
        shuffled[index], shuffled[other] = shuffled[other], shuffled[index]
    mapping = dict(zip(source, shuffled))
    if any(mapping[word] == word for word in source):
        raise AssertionError("사톨로 뒤섮기에 고정점이 남음")
    return mapping


def morphology_audit(
    mappings: list[dict[str, str]], buckets: Iterable[list[str]]
) -> dict[str, list[float] | list[int]]:
    bucket_rows = [sorted(words) for words in buckets if len(words) >= CHOICES]
    total_pairs = sum(len(words) * (len(words) - 1) for words in bucket_rows)

    def baseline(prefix: bool) -> float:
        matches = 0
        for words in bucket_rows:
            groups = Counter(
                word[:2] if prefix else word[-2:]
                for word in words
                if len(word) >= 2
            )
            matches += sum(size * (size - 1) for size in groups.values())
        return matches / max(1, total_pairs)

    prefix_baseline = baseline(True)
    suffix_baseline = baseline(False)
    prefix_rates = []
    suffix_rates = []
    fixed = []
    for mapping in mappings:
        pairs = list(mapping.items())
        fixed.append(sum(left == right for left, right in pairs))
        prefix_rates.append(
            sum(len(a) >= 2 and len(b) >= 2 and a[:2] == b[:2] for a, b in pairs)
            / max(1, len(pairs))
        )
        suffix_rates.append(
            sum(len(a) >= 2 and len(b) >= 2 and a[-2:] == b[-2:] for a, b in pairs)
            / max(1, len(pairs))
        )
    return {
        "fixed_points": fixed,
        "prefix2_baseline": [prefix_baseline] * len(mappings),
        "suffix2_baseline": [suffix_baseline] * len(mappings),
        "prefix2_rates": prefix_rates,
        "suffix2_rates": suffix_rates,
        "prefix2_excess": [rate - prefix_baseline for rate in prefix_rates],
        "suffix2_excess": [rate - suffix_baseline for rate in suffix_rates],
    }


def make_representation_controls(
    shared: dict[str, tuple[int, ...]],
    buckets: dict[tuple[int, int, int], list[str]],
) -> tuple[list[dict[str, tuple[int, ...]]], dict[str, Any]]:
    controls = [dict() for _ in CONTROL_SEEDS]
    word_mappings = [dict() for _ in CONTROL_SEEDS]
    eligible_rows = []
    for bucket_index, (key, values) in enumerate(sorted(buckets.items())):
        words = [word for word in values if word in shared]
        if len(words) < CHOICES:
            continue
        eligible_rows.append(words)
        key_seed = int.from_bytes(
            hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        for control_index, seed in enumerate(CONTROL_SEEDS):
            mapping = sattolo_mapping(words, seed ^ key_seed ^ bucket_index)
            if any(mapping[word] == word for word in words):
                raise AssertionError("표현뒤섞기 shift가 0이 됨")
            word_mappings[control_index].update(mapping)
            for word, mapped in mapping.items():
                controls[control_index][word] = shared[mapped]
    mismatches = [
        int(sorted(control.values()) != sorted(shared.values())) for control in controls
    ]
    audit = morphology_audit(word_mappings, eligible_rows)
    audit["carrier_multiset_mismatches"] = mismatches
    return controls, audit


def flow_state(
    context: Iterable[str], carriers: dict[str, tuple[int, ...]]
) -> tuple[int, ...]:
    active: set[int] = set()
    for distance, word in enumerate(reversed(list(context)[-CONTEXT_WORDS:])):
        rotation = DISTANCE_ROTATIONS[distance]
        for position in carriers[word]:
            lane = position // LANE_WIDTH
            offset = position % LANE_WIDTH
            active.add(lane * LANE_WIDTH + (offset + rotation) % LANE_WIDTH)
    return tuple(sorted(active))


def update_field_block(
    field: np.ndarray,
    states: list[tuple[int, ...]],
    targets: list[tuple[int, ...]],
) -> None:
    chunks = []
    for state, target in zip(states, targets):
        rows = np.fromiter(state, dtype=np.int64)
        cols = np.fromiter(target, dtype=np.int64)
        chunks.append((rows[:, None] * FIELD_DIM + cols[None, :]).ravel())
    if not chunks:
        return
    flat = np.concatenate(chunks)
    unique, counts = np.unique(flat, return_counts=True)
    target = field.reshape(-1)
    updated = target[unique].astype(np.uint64) + counts.astype(np.uint64)
    if int(updated.max(initial=0)) > np.iinfo(np.uint32).max:
        raise OverflowError("uint32 joint overflow")
    target[unique] = updated.astype(np.uint32)


def make_pre_events(
    train_docs: list[list[str]], input_words: set[str]
) -> list[tuple[tuple[str, ...], str]]:
    events = []
    for doc in train_docs:
        for index in range(CONTEXT_WORDS, len(doc)):
            context = tuple(doc[index - CONTEXT_WORDS : index])
            if all(word in input_words for word in context):
                events.append((context, doc[index]))
    return events


def build_target_buckets(
    events: list[tuple[tuple[str, ...], str]]
) -> tuple[
    dict[tuple[int, int, str], list[str]],
    dict[str, int],
    list[tuple[tuple[str, ...], str]],
]:
    counts = Counter(target for _, target in events)
    buckets: dict[tuple[int, int, str], list[str]] = defaultdict(list)
    for word, count in counts.items():
        buckets[(len(word), count, word[-1])].append(word)
    for values in buckets.values():
        values.sort()
    valid_buckets = {
        key: values for key, values in buckets.items() if len(values) >= CHOICES
    }
    eligible = {word for values in valid_buckets.values() for word in values}
    final_events = [event for event in events if event[1] in eligible]
    return valid_buckets, dict(counts), final_events


def make_target_controls(
    buckets: dict[tuple[int, int, str], list[str]]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    mappings = [dict() for _ in CONTROL_SEEDS]
    rows = []
    for bucket_index, (key, words) in enumerate(sorted(buckets.items())):
        rows.append(words)
        used_images: dict[str, set[str]] = {word: set() for word in words}
        key_seed = int.from_bytes(
            hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        for control_index, seed in enumerate(CONTROL_SEEDS):
            mapping = {}
            for attempt in range(1_000):
                candidate = sattolo_mapping(
                    words,
                    seed ^ key_seed ^ bucket_index ^ 0x209209 ^ (attempt * 0x9E3779B1),
                )
                if all(candidate[word] not in used_images[word] for word in words):
                    mapping = candidate
                    break
            if not mapping:
                raise RuntimeError("목표뒤섮기 네 팔의 서로 다른 이미지 배차 실패")
            if any(mapping[word] == word for word in words):
                raise AssertionError("목표뒤섞기 shift가 0이 됨")
            mappings[control_index].update(mapping)
            for word, mapped in mapping.items():
                used_images[word].add(mapped)
    audit = morphology_audit(mappings, rows)
    audit["cross_control_image_collisions"] = [
        sum(
            len({mapping[word] for mapping in mappings}) != len(mappings)
            for word in mappings[0]
        )
    ]
    return mappings, audit


def packed_support_from_events(
    events: list[tuple[tuple[str, ...], str]],
    word_to_id: dict[str, int],
    vocabulary: int,
    mapping: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    maximum = len(events) * CONTEXT_WORDS
    pair_keys = np.empty(maximum, dtype=np.uint64)
    specific_keys = np.empty(maximum, dtype=np.uint64)
    cursor = 0
    for context, target_word in events:
        target = word_to_id[mapping[target_word] if mapping is not None else target_word]
        for distance, word in enumerate(reversed(context)):
            context_id = word_to_id[word]
            pair = context_id * vocabulary + target
            pair_keys[cursor] = pair
            specific_keys[cursor] = pair * CONTEXT_WORDS + distance
            cursor += 1
    return np.unique(pair_keys[:cursor]), np.unique(specific_keys[:cursor])


def build_target_control_support(
    events: list[tuple[tuple[str, ...], str]],
    target_mappings: list[dict[str, str]],
    word_to_id: dict[str, int],
    vocabulary: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        packed_support_from_events(events, word_to_id, vocabulary, mapping)
        for mapping in target_mappings
    ]


def train_fields(
    events: list[tuple[tuple[str, ...], str]],
    shared: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
    representation_controls: list[dict[str, tuple[int, ...]]],
    output_codes: dict[str, tuple[int, ...]],
    target_mappings: list[dict[str, str]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fields = {
        "aligned": np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.uint32),
        "random": np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.uint32),
    }
    for index in range(len(representation_controls)):
        fields[f"representation_deranged_{index}"] = np.zeros_like(fields["aligned"])
    for index in range(len(target_mappings)):
        fields[f"target_deranged_{index}"] = np.zeros_like(fields["aligned"])

    density: dict[str, list[int]] = defaultdict(list)
    for block_start in range(0, len(events), TRAIN_BLOCK):
        block = events[block_start : block_start + TRAIN_BLOCK]
        contexts = [context for context, _ in block]
        targets = [target for _, target in block]
        output_targets = [output_codes[target] for target in targets]

        shared_states = [flow_state(context, shared) for context in contexts]
        random_states = [flow_state(context, random_codes) for context in contexts]
        update_field_block(fields["aligned"], shared_states, output_targets)
        update_field_block(fields["random"], random_states, output_targets)
        density["aligned"].extend(map(len, shared_states))
        density["random"].extend(map(len, random_states))

        for index, carriers in enumerate(representation_controls):
            states = [flow_state(context, carriers) for context in contexts]
            update_field_block(
                fields[f"representation_deranged_{index}"], states, output_targets
            )
            density[f"representation_deranged_{index}"].extend(map(len, states))

        for index, mapping in enumerate(target_mappings):
            mapped_words = [mapping[target] for target in targets]
            update_field_block(
                fields[f"target_deranged_{index}"],
                shared_states,
                [output_codes[word] for word in mapped_words],
            )
    original_counter = Counter(target for _, target in events)
    target_counter_mismatches = [
        int(Counter(mapping[target] for _, target in events) != original_counter)
        for mapping in target_mappings
    ]
    health = {
        "events": len(events),
        "field_max": {name: int(field.max()) for name, field in fields.items()},
        "field_nonzero_fraction": {
            name: float(np.mean(field != 0)) for name, field in fields.items()
        },
        "state_density": {
            name: {
                "minimum": min(values),
                "maximum": max(values),
                "mean": float(np.mean(values)),
            }
            for name, values in density.items()
        },
        "target_counter_mismatches": target_counter_mismatches,
    }
    return fields, health


def score(field: np.ndarray, state: tuple[int, ...], candidate: tuple[int, ...]) -> int:
    rows = np.fromiter(state, dtype=np.intp)
    cols = np.fromiter(candidate, dtype=np.intp)
    return int(field[np.ix_(rows, cols)].sum(dtype=np.int64))


def unique_top(scores: list[int]) -> int | None:
    maximum = max(scores)
    winners = [index for index, value in enumerate(scores) if value == maximum]
    return winners[0] if len(winners) == 1 else None


def aligned_support_free(
    context: tuple[str, ...],
    candidate: str,
    word_to_id: dict[str, int],
    vocabulary: int,
    pair_support: np.ndarray,
    specific_support: np.ndarray,
) -> tuple[bool, int, int]:
    context_ids = [word_to_id[word] for word in context]
    candidate_id = word_to_id[candidate]
    pair_queries = np.asarray(
        [context_id * vocabulary + candidate_id for context_id in context_ids],
        dtype=np.uint64,
    )
    pair_hits = int(contains_sorted(pair_support, pair_queries).sum())
    specific_queries = np.asarray(
        [
            (context_ids[-1 - distance] * vocabulary + candidate_id) * CONTEXT_WORDS
            + distance
            for distance in range(CONTEXT_WORDS)
        ],
        dtype=np.uint64,
    )
    specific_hits = int(contains_sorted(specific_support, specific_queries).sum())
    return pair_hits == 0 and specific_hits == 0, pair_hits, specific_hits


def all_control_support_free(
    context: tuple[str, ...],
    candidate: str,
    controls: list[tuple[np.ndarray, np.ndarray]],
    word_to_id: dict[str, int],
    vocabulary: int,
) -> tuple[bool, int, int]:
    pair_hits = 0
    specific_hits = 0
    context_ids = [word_to_id[word] for word in context]
    candidate_id = word_to_id[candidate]
    pair_queries = np.asarray(
        [context_id * vocabulary + candidate_id for context_id in context_ids],
        dtype=np.uint64,
    )
    specific_queries = np.asarray(
        [
            (context_ids[-1 - distance] * vocabulary + candidate_id) * CONTEXT_WORDS
            + distance
            for distance in range(CONTEXT_WORDS)
        ],
        dtype=np.uint64,
    )
    for pair_support, specific_support in controls:
        pair_hits += int(contains_sorted(pair_support, pair_queries).sum())
        specific_hits += int(contains_sorted(specific_support, specific_queries).sum())
    return pair_hits == 0 and specific_hits == 0, pair_hits, specific_hits


def build_query_manifest(
    eval_docs: list[list[str]],
    shared: dict[str, tuple[int, ...]],
    target_buckets: dict[tuple[int, int, str], list[str]],
    target_counts: dict[str, int],
    target_mappings: list[dict[str, str]],
    target_support: list[tuple[np.ndarray, np.ndarray]],
    word_to_id: dict[str, int],
    pair_support: np.ndarray,
    specific_support: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    word_bucket = {
        word: key for key, words in target_buckets.items() for word in words
    }
    rng = random.Random(EVAL_SEED)
    queries: list[dict[str, Any]] = []
    gold_counts = Counter()
    bucket_counts = Counter()
    skip = Counter()

    def valid_candidate(context: tuple[str, ...], word: str) -> bool:
        if word in context or word not in word_to_id:
            return False
        aligned_ok, _, _ = aligned_support_free(
            context, word, word_to_id, len(word_to_id), pair_support, specific_support
        )
        control_ok, _, _ = all_control_support_free(
            context, word, target_support, word_to_id, len(word_to_id)
        )
        return aligned_ok and control_ok

    for doc_index, doc in enumerate(eval_docs):
        for index in range(CONTEXT_WORDS, len(doc)):
            if len(queries) >= MAX_QUERIES:
                break
            context = tuple(doc[index - CONTEXT_WORDS : index])
            target = doc[index]
            if not all(word in shared for word in context):
                skip["context_profile"] += 1
                continue
            if target not in word_bucket:
                skip["target_bucket"] += 1
                continue
            key = word_bucket[target]
            if gold_counts[target] >= MAX_GOLD_QUERIES:
                skip["gold_quota"] += 1
                continue
            if bucket_counts[key] >= MAX_BUCKET_QUERIES:
                skip["bucket_quota"] += 1
                continue

            mandatory = [target] + [mapping[target] for mapping in target_mappings]
            if len(set(mandatory)) != len(mandatory):
                raise AssertionError("목표뒤섞기 대응후보가 겹침")
            if not all(valid_candidate(context, word) for word in mandatory):
                skip["mandatory_support"] += 1
                continue
            pool = [
                word
                for word in target_buckets[key]
                if word not in mandatory and valid_candidate(context, word)
            ]
            if len(pool) < CHOICES - len(mandatory):
                skip["distractor_pool"] += 1
                continue
            candidates = mandatory + rng.sample(pool, CHOICES - len(mandatory))
            rng.shuffle(candidates)
            queries.append(
                {
                    "doc_index": doc_index,
                    "position": index,
                    "context": context,
                    "target": target,
                    "candidates": tuple(candidates),
                    "answer": candidates.index(target),
                    "bucket": key,
                }
            )
            gold_counts[target] += 1
            bucket_counts[key] += 1
        if len(queries) >= MAX_QUERIES:
            break

    candidate_exposure = Counter(
        word for query in queries for word in query["candidates"]
    )
    answer_positions = Counter(query["answer"] for query in queries)
    audit = {
        "queries": len(queries),
        "unique_gold": len(gold_counts),
        "used_buckets": len(bucket_counts),
        "blocks_256": len(queries) // 256,
        "skip": dict(skip),
        "gold_max_queries": max(gold_counts.values(), default=0),
        "bucket_max_queries": max(bucket_counts.values(), default=0),
        "candidate_unique": len(candidate_exposure),
        "candidate_exposure_min": min(candidate_exposure.values(), default=0),
        "candidate_exposure_max": max(candidate_exposure.values(), default=0),
        "answer_position_counts": dict(answer_positions),
    }
    return queries, audit


def build_query_manifest_balanced(
    eval_docs: list[list[str]],
    shared: dict[str, tuple[int, ...]],
    target_buckets: dict[tuple[int, int, str], list[str]],
    target_counts: dict[str, int],
    target_mappings: list[dict[str, str]],
    target_support: list[tuple[np.ndarray, np.ndarray]],
    word_to_id: dict[str, int],
    pair_support: np.ndarray,
    specific_support: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """정답을 라운드로빈 배차하고 추가 오답도 노출이 적은 낱말부터 채운다."""
    word_bucket = {
        word: key for key, words in target_buckets.items() for word in words
    }
    rng = random.Random(EVAL_SEED)
    provisional: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skip = Counter()

    def valid_candidate(context: tuple[str, ...], word: str) -> bool:
        if word in context or word not in word_to_id:
            return False
        aligned_ok, _, _ = aligned_support_free(
            context, word, word_to_id, len(word_to_id), pair_support, specific_support
        )
        control_ok, _, _ = all_control_support_free(
            context, word, target_support, word_to_id, len(word_to_id)
        )
        return aligned_ok and control_ok

    for doc_index, doc in enumerate(eval_docs):
        for index in range(CONTEXT_WORDS, len(doc)):
            context = tuple(doc[index - CONTEXT_WORDS : index])
            target = doc[index]
            if not all(word in shared for word in context):
                skip["context_profile"] += 1
                continue
            if target not in word_bucket:
                skip["target_bucket"] += 1
                continue
            if len(provisional[target]) >= MAX_GOLD_QUERIES:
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
            if len(pool) < CHOICES - len(mandatory):
                skip["distractor_pool"] += 1
                continue
            provisional[target].append(
                {
                    "doc_index": doc_index,
                    "position": index,
                    "context": context,
                    "target": target,
                    "bucket": key,
                    "mandatory": mandatory,
                    "pool": pool,
                }
            )

    queries: list[dict[str, Any]] = []
    gold_counts = Counter()
    bucket_counts = Counter()
    candidate_exposure = Counter()
    gold_words = sorted(provisional)
    for round_index in range(MAX_GOLD_QUERIES):
        round_words = gold_words.copy()
        rng.shuffle(round_words)
        for target in round_words:
            if len(queries) >= MAX_QUERIES:
                break
            if round_index >= len(provisional[target]):
                continue
            row = provisional[target][round_index]
            key = row["bucket"]
            if bucket_counts[key] >= MAX_BUCKET_QUERIES:
                skip["bucket_quota"] += 1
                continue
            ranked_pool = row["pool"].copy()
            rng.shuffle(ranked_pool)
            ranked_pool.sort(key=lambda word: candidate_exposure[word])
            candidates = row["mandatory"] + ranked_pool[: CHOICES - len(row["mandatory"])]
            non_target = [word for word in candidates if word != target]
            rng.shuffle(non_target)
            answer_position = len(queries) % CHOICES
            candidates = non_target.copy()
            candidates.insert(answer_position, target)
            query = {
                "doc_index": row["doc_index"],
                "position": row["position"],
                "context": row["context"],
                "target": target,
                "candidates": tuple(candidates),
                "answer": candidates.index(target),
                "bucket": key,
            }
            queries.append(query)
            gold_counts[target] += 1
            bucket_counts[key] += 1
            candidate_exposure.update(candidates)
        if len(queries) >= MAX_QUERIES:
            break

    # 배차는 균형화로 끝내되, 시간 덩어리 감사를 위해 평가 순서는 원문 좌표로 복원한다.
    queries.sort(key=lambda query: (query["doc_index"], query["position"]))
    answer_positions = Counter(query["answer"] for query in queries)
    candidate_mean = (
        sum(candidate_exposure.values()) / max(1, len(candidate_exposure))
    )
    answer_mean = len(queries) / CHOICES if queries else 0.0
    answer_range = (
        max(answer_positions.values(), default=0)
        - min((answer_positions.get(index, 0) for index in range(CHOICES)), default=0)
    )
    mandatory_violations = 0
    unique_candidate_violations = 0
    same_bucket_violations = 0
    exposure_count_violations = 0
    chronological_order_violations = sum(
        (left["doc_index"], left["position"])
        > (right["doc_index"], right["position"])
        for left, right in zip(queries, queries[1:])
    )
    for query in queries:
        mandatory = {query["target"]} | {
            mapping[query["target"]] for mapping in target_mappings
        }
        mandatory_violations += int(not mandatory.issubset(query["candidates"]))
        unique_candidate_violations += int(
            len(query["candidates"]) != CHOICES
            or len(set(query["candidates"])) != CHOICES
        )
        same_bucket_violations += sum(
            word_bucket[word] != query["bucket"] for word in query["candidates"]
        )
        exposure_count_violations += int(
            len({target_counts[word] for word in query["candidates"]}) != 1
        )

    audit = {
        "queries": len(queries),
        "unique_gold": len(gold_counts),
        "used_buckets": len(bucket_counts),
        "used_docs": len({query["doc_index"] for query in queries}),
        "blocks_128": len(queries) // BOOTSTRAP_BLOCK,
        "skip": dict(skip),
        "gold_min_queries": min(gold_counts.values(), default=0),
        "gold_max_queries": max(gold_counts.values(), default=0),
        "bucket_max_queries": max(bucket_counts.values(), default=0),
        "candidate_unique": len(candidate_exposure),
        "candidate_exposure_min": min(candidate_exposure.values(), default=0),
        "candidate_exposure_max": max(candidate_exposure.values(), default=0),
        "candidate_exposure_mean": candidate_mean,
        "candidate_exposure_max_over_mean": (
            max(candidate_exposure.values(), default=0) / max(candidate_mean, 1e-12)
        ),
        "answer_position_counts": {
            str(index): answer_positions.get(index, 0) for index in range(CHOICES)
        },
        "answer_position_relative_range": answer_range / max(answer_mean, 1e-12),
        "mandatory_inclusion_violations": mandatory_violations,
        "unique_candidate_violations": unique_candidate_violations,
        "same_bucket_violations": same_bucket_violations,
        "exact_target_exposure_violations": exposure_count_violations,
        "chronological_order_violations": chronological_order_violations,
    }
    return queries, audit


def audit_manifest_support(
    queries: list[dict[str, Any]],
    word_to_id: dict[str, int],
    pair_support: np.ndarray,
    specific_support: np.ndarray,
    target_support: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, int]:
    aligned_pair = 0
    aligned_specific = 0
    control_pair = 0
    control_specific = 0
    context_candidate_overlap = 0
    for query in queries:
        for candidate in query["candidates"]:
            _, pair_hits, specific_hits = aligned_support_free(
                query["context"],
                candidate,
                word_to_id,
                len(word_to_id),
                pair_support,
                specific_support,
            )
            aligned_pair += pair_hits
            aligned_specific += specific_hits
            _, pair_hits, specific_hits = all_control_support_free(
                query["context"],
                candidate,
                target_support,
                word_to_id,
                len(word_to_id),
            )
            control_pair += pair_hits
            control_specific += specific_hits
            context_candidate_overlap += int(candidate in query["context"])
    return {
        "aligned_pair_violations": aligned_pair,
        "aligned_specific_violations": aligned_specific,
        "target_control_pair_violations": control_pair,
        "target_control_specific_violations": control_specific,
        "context_candidate_overlap": context_candidate_overlap,
    }


def evaluate(
    queries: list[dict[str, Any]],
    fields: dict[str, np.ndarray],
    shared: dict[str, tuple[int, ...]],
    random_codes: dict[str, tuple[int, ...]],
    representation_controls: list[dict[str, tuple[int, ...]]],
    output_codes: dict[str, tuple[int, ...]],
    target_counts: dict[str, int],
) -> tuple[dict[str, Any], dict[str, list[int]], dict[str, list[int | None]]]:
    carrier_by_arm = {"aligned": shared, "random": random_codes}
    for index, carriers in enumerate(representation_controls):
        carrier_by_arm[f"representation_deranged_{index}"] = carriers
    for index in range(len(CONTROL_SEEDS)):
        carrier_by_arm[f"target_deranged_{index}"] = shared

    correctness = {name: [] for name in fields}
    predictions: dict[str, list[int | None]] = {name: [] for name in fields}
    answered = Counter()
    density: dict[str, list[int]] = defaultdict(list)
    fifo_correct: list[int] = []
    frequency_correct: list[int] = []
    fifo_predictions: list[int | None] = []
    frequency_predictions: list[int | None] = []

    for query in queries:
        for name, field in fields.items():
            state = flow_state(query["context"], carrier_by_arm[name])
            density[name].append(len(state))
            scores = [
                score(field, state, output_codes[candidate])
                for candidate in query["candidates"]
            ]
            chosen = unique_top(scores)
            predictions[name].append(chosen)
            answered[name] += int(chosen is not None)
            correctness[name].append(int(chosen == query["answer"]))

        fifo_scores = [
            int(candidate in query["context"]) for candidate in query["candidates"]
        ]
        fifo = unique_top(fifo_scores) if max(fifo_scores) else None
        fifo_predictions.append(fifo)
        fifo_correct.append(int(fifo == query["answer"]))

        frequency_scores = [target_counts[candidate] for candidate in query["candidates"]]
        frequency = unique_top(frequency_scores)
        frequency_predictions.append(frequency)
        frequency_correct.append(int(frequency == query["answer"]))

    correctness["fifo"] = fifo_correct
    correctness["frequency"] = frequency_correct
    predictions["fifo"] = fifo_predictions
    predictions["frequency"] = frequency_predictions
    answered["fifo"] = sum(value is not None for value in fifo_predictions)
    answered["frequency"] = sum(value is not None for value in frequency_predictions)

    accuracy = {name: float(np.mean(rows)) for name, rows in correctness.items()}
    answered_rate = {
        name: answered[name] / len(queries) for name in correctness
    }
    return {
        "accuracy": accuracy,
        "answered_rate": answered_rate,
        "state_density": {
            name: {
                "minimum": min(values),
                "maximum": max(values),
                "mean": float(np.mean(values)),
            }
            for name, values in density.items()
        },
    }, correctness, predictions


def paired_block_bootstrap(
    aligned: list[int], control: list[int], block_size: int = 256, samples: int = 4000
) -> dict[str, Any]:
    differences = []
    for start in range(0, len(aligned), block_size):
        left = aligned[start : start + block_size]
        right = control[start : start + block_size]
        if len(left) < block_size:
            continue
        differences.append(float(np.mean(left) - np.mean(right)))
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(samples):
        draw = [rng.choice(differences) for _ in differences]
        means.append(sum(draw) / len(draw))
    means.sort()
    return {
        "blocks": len(differences),
        "samples": samples,
        "mean": float(np.mean(differences)),
        "lower_95": means[int(0.025 * samples)],
        "upper_95": means[min(samples - 1, int(0.975 * samples))],
    }


def macro_accuracy_by_gold(
    queries: list[dict[str, Any]], correctness: dict[str, list[int]]
) -> dict[str, float]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, query in enumerate(queries):
        groups[query["target"]].append(index)
    return {
        name: float(
            np.mean(
                [np.mean([rows[index] for index in indices]) for indices in groups.values()]
            )
        )
        for name, rows in correctness.items()
    }


def worst_control_block_bootstrap(
    correctness: dict[str, list[int]],
    block_size: int = BOOTSTRAP_BLOCK,
    samples: int = 4_000,
) -> dict[str, Any]:
    controls = [name for name in correctness if name != "aligned"]
    length = len(correctness["aligned"])
    blocks = [
        list(range(start, start + block_size))
        for start in range(0, length - block_size + 1, block_size)
    ]
    if not blocks:
        raise RuntimeError("시간덩어리 재표집을 할 블록이 없음")
    rng = random.Random(BOOTSTRAP_SEED)
    gaps = []
    strongest_counts = Counter()
    for _ in range(samples):
        chosen_blocks = [rng.choice(blocks) for _ in blocks]
        indices = [index for block in chosen_blocks for index in block]
        aligned = float(np.mean([correctness["aligned"][index] for index in indices]))
        control_scores = {
            name: float(np.mean([correctness[name][index] for index in indices]))
            for name in controls
        }
        strongest = max(control_scores, key=control_scores.get)
        strongest_counts[strongest] += 1
        gaps.append(aligned - control_scores[strongest])
    gaps.sort()
    return {
        "unit": f"chronological_{block_size}_query_block",
        "blocks": len(blocks),
        "samples": samples,
        "lower_95": gaps[int(0.025 * samples)],
        "median": gaps[int(0.5 * samples)],
        "upper_95": gaps[min(samples - 1, int(0.975 * samples))],
        "strongest_control_draw_counts": dict(strongest_counts),
    }


def worst_control_gold_bootstrap(
    queries: list[dict[str, Any]],
    correctness: dict[str, list[int]],
    samples: int = 4_000,
) -> dict[str, Any]:
    controls = [name for name in correctness if name != "aligned"]
    groups: dict[str, list[int]] = defaultdict(list)
    for index, query in enumerate(queries):
        groups[query["target"]].append(index)
    golds = sorted(groups)
    if not golds:
        raise RuntimeError("정답군 재표집을 할 낱말이 없음")
    per_gold = {
        name: {
            gold: float(np.mean([rows[index] for index in groups[gold]]))
            for gold in golds
        }
        for name, rows in correctness.items()
    }
    rng = random.Random(BOOTSTRAP_SEED ^ 0x209B00)
    gaps = []
    strongest_counts = Counter()
    for _ in range(samples):
        draw = [rng.choice(golds) for _ in golds]
        aligned = float(np.mean([per_gold["aligned"][gold] for gold in draw]))
        control_scores = {
            name: float(np.mean([per_gold[name][gold] for gold in draw]))
            for name in controls
        }
        strongest = max(control_scores, key=control_scores.get)
        strongest_counts[strongest] += 1
        gaps.append(aligned - control_scores[strongest])
    gaps.sort()
    return {
        "unit": "gold_cluster",
        "clusters": len(golds),
        "samples": samples,
        "lower_95": gaps[int(0.025 * samples)],
        "median": gaps[int(0.5 * samples)],
        "upper_95": gaps[min(samples - 1, int(0.975 * samples))],
        "strongest_control_draw_counts": dict(strongest_counts),
    }


def predictions_sha(predictions: dict[str, list[int | None]]) -> str:
    return canonical_sha256(predictions)


def run_legacy_never_call(corpus_path: Path, results_path: Path) -> dict[str, Any]:
    raise RuntimeError("V1 미감리 경로는 봉인됨; run() V2만 실행")
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(f"corpus SHA mismatch: {corpus_sha}")

    train_lines, train_window_audit = read_complete_lines(
        corpus_path, TRAIN_OFFSET, WINDOW_BYTES
    )
    eval_lines_raw, eval_window_audit = read_complete_lines(
        corpus_path, EVAL_OFFSET, WINDOW_BYTES
    )
    train_line_hashes = {line_sha(line) for line in train_lines}
    eval_seen: set[str] = set()
    eval_lines = []
    train_overlap_removed = 0
    eval_duplicate_removed = 0
    for line in eval_lines_raw:
        digest = line_sha(line)
        if digest in train_line_hashes:
            train_overlap_removed += 1
            continue
        if digest in eval_seen:
            eval_duplicate_removed += 1
            continue
        eval_seen.add(digest)
        eval_lines.append(line)

    train_docs, train_docs_audit = docs_from_lines(train_lines, TRAIN_WORDS)
    eval_docs, eval_docs_audit = docs_from_lines(eval_lines, EVAL_WORDS)
    train_flat = flatten(train_docs)
    frequency = Counter(train_flat)
    ordered_words = sorted(frequency)
    word_to_id = {word: index for index, word in enumerate(ordered_words)}
    train_docs_ids = [
        np.asarray([word_to_id[word] for word in doc], dtype=np.int32)
        for doc in train_docs
    ]

    profile_rows = space_saving_candidates(train_docs_ids, len(ordered_words))
    pair_support, specific_support, support_audit = build_support_arrays(
        train_docs_ids, len(ordered_words)
    )
    shared, repeat_count, representation_buckets, profile_audit = (
        compile_shared_carriers(profile_rows, ordered_words, frequency)
    )
    random_codes = make_random_carriers(shared)
    representation_controls, representation_control_audit = (
        make_representation_controls(shared, representation_buckets)
    )

    pre_events = make_pre_events(train_docs, set(shared))
    target_buckets, target_counts, events = build_target_buckets(pre_events)
    target_mappings, target_mapping_audit = make_target_controls(target_buckets)
    output_codes = make_output_carriers(
        word for words in target_buckets.values() for word in words
    )
    fields, target_support, training_health = train_fields(
        events,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_mappings,
    )

    manifest, manifest_audit = build_query_manifest(
        eval_docs,
        shared,
        target_buckets,
        target_counts,
        target_mappings,
        target_support,
        word_to_id,
        pair_support,
        specific_support,
    )
    manifest_sha = canonical_sha256(manifest)
    support_integrity = audit_manifest_support(
        manifest,
        word_to_id,
        pair_support,
        specific_support,
        target_support,
    )
    preflight_gates = {
        "queries_ge_2000": manifest_audit["queries"] >= MIN_QUERIES,
        "unique_gold_ge_256": manifest_audit["unique_gold"] >= MIN_UNIQUE_GOLD,
        "buckets_ge_32": manifest_audit["used_buckets"] >= MIN_BUCKETS,
        "blocks_256_ge_8": manifest_audit["blocks_256"] >= MIN_BLOCKS,
    }

    common_integrity = {
        "train_eval_line_hash_overlap_after_filter": len(
            train_line_hashes.intersection(eval_seen)
        ),
        "support_violations": support_integrity,
        "random_carrier": carrier_audit(random_codes),
        "output_carrier": carrier_audit(output_codes),
        "representation_control": representation_control_audit,
        "target_mapping": target_mapping_audit,
        "target_counter_mismatches": training_health["target_counter_mismatches"],
        "field_max_le_events": all(
            maximum <= len(events)
            for maximum in training_health["field_max"].values()
        ),
        "uint32_event_bound": len(events) <= np.iinfo(np.uint32).max,
        "float_learned_parameters": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "eval_updates": 0,
        "profile_uses_eval_words": 0,
    }
    integrity_pass = (
        common_integrity["train_eval_line_hash_overlap_after_filter"] == 0
        and all(value == 0 for value in support_integrity.values())
        and all(value == 0 for value in common_integrity["random_carrier"].values())
        and all(value == 0 for value in common_integrity["output_carrier"].values())
        and all(
            value == 0
            for values in representation_control_audit.values()
            for value in values
        )
        and all(value == 0 for value in target_mapping_audit["fixed_points"])
        and all(value == 0 for value in training_health["target_counter_mismatches"])
        and common_integrity["field_max_le_events"]
        and common_integrity["uint32_event_bound"]
    )

    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "question": "train-only raw4 공유분포표현이 자연 strict-support0 연결을 개선하는가",
        "config": {
            "train_offset": TRAIN_OFFSET,
            "eval_offset": EVAL_OFFSET,
            "window_bytes": WINDOW_BYTES,
            "train_words": TRAIN_WORDS,
            "eval_words": EVAL_WORDS,
            "profile_k": PROFILE_K,
            "min_repeat_features": MIN_REPEAT_FEATURES,
            "field_dim": FIELD_DIM,
            "lanes": LANES,
            "context_words": CONTEXT_WORDS,
            "choices": CHOICES,
            "max_queries": MAX_QUERIES,
        },
        "corpus": {
            "path": str(corpus_path),
            "sha256": corpus_sha,
            "train_window": train_window_audit,
            "eval_window": eval_window_audit,
            "train_docs": train_docs_audit,
            "eval_docs": eval_docs_audit,
            "train_line_hashes": len(train_line_hashes),
            "eval_line_hashes_after_filter": len(eval_seen),
            "train_overlap_removed": train_overlap_removed,
            "eval_duplicate_removed": eval_duplicate_removed,
        },
        "profile": profile_audit,
        "support": support_audit,
        "events": {
            "pre_events": len(pre_events),
            "final_events": len(events),
            "target_buckets": len(target_buckets),
            "eligible_targets": len(output_codes),
        },
        "training_health": training_health,
        "manifest_audit": manifest_audit,
        "manifest_sha256": manifest_sha,
        "preflight_gates": preflight_gates,
        "integrity": common_integrity,
        "integrity_pass": integrity_pass,
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
        },
    }

    if not all(preflight_gates.values()) or not integrity_pass:
        result["scores_opened"] = False
        result["verdict"] = (
            "GLIM3_209_PREFLIGHT_INSUFFICIENT__NO_SCORE"
            if integrity_pass
            else "GLIM3_209_INTEGRITY_FAIL__NO_SCORE"
        )
        atomic_json(result, results_path)
        return result

    evaluation, correctness, predictions = evaluate(
        manifest,
        fields,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    rerun_evaluation, rerun_correctness, rerun_predictions = evaluate(
        manifest,
        fields,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    prediction_sha = predictions_sha(predictions)
    rerun_prediction_sha = predictions_sha(rerun_predictions)
    if evaluation != rerun_evaluation or correctness != rerun_correctness:
        raise AssertionError("동결 field 재평가 결과 불일치")

    controls = [name for name in evaluation["accuracy"] if name != "aligned"]
    strongest_control = max(controls, key=lambda name: evaluation["accuracy"][name])
    control_gap = (
        evaluation["accuracy"]["aligned"]
        - evaluation["accuracy"][strongest_control]
    )
    bootstrap = paired_block_bootstrap(
        correctness["aligned"], correctness[strongest_control]
    )
    all_controls_positive = all(
        evaluation["accuracy"]["aligned"] > evaluation["accuracy"][name]
        for name in controls
    )
    roundtrip_words = {
        word for query in manifest for word in query["candidates"]
    }
    roundtrip_mismatches = v205.roundtrip_mismatches(roundtrip_words)
    performance_gates = {
        "aligned_accuracy_ge_020": evaluation["accuracy"]["aligned"]
        >= MIN_ACCURACY,
        "gap_vs_strongest_control_ge_005": control_gap >= MIN_CONTROL_GAP,
        "bootstrap_lower_gt_zero": bootstrap["lower_95"] > 0,
        "aligned_beats_every_control": all_controls_positive,
        "prediction_rerun_sha_exact": prediction_sha == rerun_prediction_sha,
        "word_body_roundtrip_mismatch_zero": roundtrip_mismatches == 0,
    }
    passed = integrity_pass and all(preflight_gates.values()) and all(
        performance_gates.values()
    )
    result.update(
        {
            "scores_opened": True,
            "evaluation": evaluation,
            "strongest_control": strongest_control,
            "control_gap": control_gap,
            "bootstrap": bootstrap,
            "performance_gates": performance_gates,
            "prediction_sha256": prediction_sha,
            "rerun_prediction_sha256": rerun_prediction_sha,
            "roundtrip_mismatches": roundtrip_mismatches,
            "verdict": (
                "GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW_PASS__PAUSE_FOR_WEBAPP_THEN_210"
                if passed
                else "GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW_FAIL__ALLOW_210_EXACT_REPLICATION"
            ),
            "claim_boundary": (
                "본 낱말 사이의 train-unseen 자연 다음연결 후보선택 시험이며 "
                "새 낱말/사건binding/BPC/자유생성 증거가 아님"
            ),
        }
    )
    atomic_json(result, results_path)
    return result


def run(corpus_path: Path, results_path: Path) -> dict[str, Any]:
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(f"corpus SHA mismatch: {corpus_sha}")

    # 평가 창을 읽기 전에 훈련 산출물을 먼저 만들고 동결한다.
    train_lines, train_window_audit = read_complete_lines(
        corpus_path, TRAIN_OFFSET, WINDOW_BYTES
    )
    train_line_hashes = {line_sha(line) for line in train_lines}
    train_docs, train_docs_audit = docs_from_lines(train_lines, TRAIN_WORDS)
    train_flat = flatten(train_docs)
    frequency = Counter(train_flat)
    ordered_words = sorted(frequency)
    word_to_id = {word: index for index, word in enumerate(ordered_words)}
    vocabulary = len(ordered_words)
    train_docs_ids = [
        np.asarray([word_to_id[word] for word in doc], dtype=np.int32)
        for doc in train_docs
    ]
    profile_rows = space_saving_candidates(train_docs_ids, vocabulary)
    pair_support, specific_support, support_audit = build_support_arrays(
        train_docs_ids, vocabulary
    )
    shared, repeat_count, representation_buckets, profile_audit = (
        compile_shared_carriers(profile_rows, ordered_words, frequency)
    )
    random_codes = make_random_carriers(shared)
    representation_controls, representation_control_audit = (
        make_representation_controls(shared, representation_buckets)
    )
    pre_events = make_pre_events(train_docs, set(shared))
    target_buckets, target_counts, events = build_target_buckets(pre_events)
    target_mappings, target_mapping_audit = make_target_controls(target_buckets)
    output_codes = make_output_carriers(
        word for words in target_buckets.values() for word in words
    )
    target_support = build_target_control_support(
        events, target_mappings, word_to_id, vocabulary
    )
    target_counter_mismatches = [
        int(
            Counter(mapping[target] for _, target in events)
            != Counter(target for _, target in events)
        )
        for mapping in target_mappings
    ]
    del profile_rows, train_docs_ids, train_docs, train_flat, repeat_count

    # 훈련 산출물이 동결된 뒤에만 평가 창을 연다.
    eval_lines_raw, eval_window_audit = read_complete_lines(
        corpus_path, EVAL_OFFSET, WINDOW_BYTES
    )
    eval_seen: set[str] = set()
    eval_lines = []
    train_overlap_removed = 0
    eval_duplicate_removed = 0
    for line in eval_lines_raw:
        digest = line_sha(line)
        if digest in train_line_hashes:
            train_overlap_removed += 1
            continue
        if digest in eval_seen:
            eval_duplicate_removed += 1
            continue
        eval_seen.add(digest)
        eval_lines.append(line)
    eval_docs, eval_docs_audit = docs_from_lines(eval_lines, EVAL_WORDS)

    manifest, manifest_audit = build_query_manifest_balanced(
        eval_docs,
        shared,
        target_buckets,
        target_counts,
        target_mappings,
        target_support,
        word_to_id,
        pair_support,
        specific_support,
    )
    manifest_sha = canonical_sha256(manifest)
    support_integrity = audit_manifest_support(
        manifest, word_to_id, pair_support, specific_support, target_support
    )
    roundtrip_words = {word for query in manifest for word in query["candidates"]}
    roundtrip_mismatches = v205.roundtrip_mismatches(roundtrip_words)

    representation_morph_ok = all(
        value <= MORPHOLOGY_EXCESS_MAX
        for key in ("prefix2_excess", "suffix2_excess")
        for value in representation_control_audit[key]
    )
    target_morph_ok = all(
        value <= MORPHOLOGY_EXCESS_MAX
        for key in ("prefix2_excess", "suffix2_excess")
        for value in target_mapping_audit[key]
    )
    manifest_structure_violations = sum(
        manifest_audit[key]
        for key in (
            "mandatory_inclusion_violations",
            "unique_candidate_violations",
            "same_bucket_violations",
            "exact_target_exposure_violations",
            "chronological_order_violations",
        )
    )
    preflight_gates = {
        "train_words_exact_500000": train_docs_audit["used_words"] == TRAIN_WORDS,
        "eval_words_exact_200000": eval_docs_audit["used_words"] == EVAL_WORDS,
        "queries_ge_4096": manifest_audit["queries"] >= MIN_QUERIES,
        "unique_gold_ge_512": manifest_audit["unique_gold"] >= MIN_UNIQUE_GOLD,
        "buckets_ge_32": manifest_audit["used_buckets"] >= MIN_BUCKETS,
        "docs_ge_128": manifest_audit["used_docs"] >= MIN_DOCS,
        "blocks_128_ge_20": manifest_audit["blocks_128"] >= MIN_BLOCKS,
        "candidate_exposure_max_over_mean_le_150": (
            manifest_audit["candidate_exposure_max_over_mean"]
            <= CANDIDATE_EXPOSURE_MAX_OVER_MEAN
        ),
        "answer_position_relative_range_le_010": (
            manifest_audit["answer_position_relative_range"]
            <= ANSWER_POSITION_RELATIVE_RANGE_MAX
        ),
    }
    prefield_integrity = {
        "train_artifacts_built_before_eval_read": True,
        "train_eval_line_hash_overlap_after_filter": len(
            train_line_hashes.intersection(eval_seen)
        ),
        "support_violations": support_integrity,
        "manifest_structure_violations": manifest_structure_violations,
        "random_carrier": carrier_audit(random_codes),
        "output_carrier": carrier_audit(output_codes),
        "output_identity_inverse_mismatches": exact_identity_inverse_mismatches(
            output_codes
        ),
        "representation_control": representation_control_audit,
        "target_mapping": target_mapping_audit,
        "representation_morphology_excess_ok": representation_morph_ok,
        "target_morphology_excess_ok": target_morph_ok,
        "target_counter_mismatches": target_counter_mismatches,
        "word_body_roundtrip_mismatches": roundtrip_mismatches,
        "uint32_event_bound": len(events) <= np.iinfo(np.uint32).max,
        "float_learned_parameters": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "eval_updates": 0,
    }
    prefield_integrity_pass = (
        prefield_integrity["train_eval_line_hash_overlap_after_filter"] == 0
        and all(value == 0 for value in support_integrity.values())
        and manifest_structure_violations == 0
        and all(value == 0 for value in prefield_integrity["random_carrier"].values())
        and all(value == 0 for value in prefield_integrity["output_carrier"].values())
        and prefield_integrity["output_identity_inverse_mismatches"] == 0
        and all(value == 0 for value in representation_control_audit["fixed_points"])
        and all(
            value == 0
            for value in representation_control_audit["carrier_multiset_mismatches"]
        )
        and all(value == 0 for value in target_mapping_audit["fixed_points"])
        and all(
            value == 0
            for value in target_mapping_audit["cross_control_image_collisions"]
        )
        and representation_morph_ok
        and target_morph_ok
        and all(value == 0 for value in target_counter_mismatches)
        and roundtrip_mismatches == 0
        and prefield_integrity["uint32_event_bound"]
    )

    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "actual_execution_path": "run_V2_audited",
        "question": "train-only raw4 공유분포표현이 자연 strict-support0 연결을 개선하는가",
        "config": {
            "train_offset": TRAIN_OFFSET,
            "eval_offset": EVAL_OFFSET,
            "window_bytes": WINDOW_BYTES,
            "train_words": TRAIN_WORDS,
            "eval_words": EVAL_WORDS,
            "profile_k": PROFILE_K,
            "min_repeat_features": MIN_REPEAT_FEATURES,
            "field_dim": FIELD_DIM,
            "lanes": LANES,
            "context_words": CONTEXT_WORDS,
            "choices": CHOICES,
            "max_queries": MAX_QUERIES,
            "bootstrap_block": BOOTSTRAP_BLOCK,
        },
        "corpus": {
            "path": str(corpus_path),
            "sha256": corpus_sha,
            "train_window": train_window_audit,
            "eval_window": eval_window_audit,
            "train_docs": train_docs_audit,
            "eval_docs": eval_docs_audit,
            "train_line_hashes": len(train_line_hashes),
            "eval_line_hashes_after_filter": len(eval_seen),
            "train_overlap_removed": train_overlap_removed,
            "eval_duplicate_removed": eval_duplicate_removed,
        },
        "profile": profile_audit,
        "support": support_audit,
        "events": {
            "pre_events": len(pre_events),
            "final_events": len(events),
            "target_buckets": len(target_buckets),
            "eligible_targets": len(output_codes),
        },
        "training_health": None,
        "manifest_audit": manifest_audit,
        "manifest_sha256": manifest_sha,
        "preflight_gates": preflight_gates,
        "integrity": prefield_integrity,
        "integrity_pass": prefield_integrity_pass,
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
        },
        "continuation_contract": {
            "pass": "후보일 뿐; 즉시 멈추고 퍼센트+웹앱 시운전 후 210 독립 PASS 필수; 211 수치수리 금지",
            "valid_fail": "FAIL 1/2; 수치 고정 210 독립 재현만 허용; 211 금지",
            "mixed_or_two_fail": "미승격 종료",
            "integrity_or_sample": "성능 FAIL이 아닌 무효판; 210 재시험권 자동 부여 없음",
        },
    }
    if not all(preflight_gates.values()) or not prefield_integrity_pass:
        result["scores_opened"] = False
        result["verdict"] = (
            "GLIM3_209_PREFLIGHT_INSUFFICIENT__NO_SCORE__NO_AUTOMATIC_210"
            if prefield_integrity_pass
            else "GLIM3_209_INTEGRITY_FAIL__NO_SCORE__NO_210"
        )
        atomic_json(result, results_path)
        return result

    # 표본과 무결성이 살아있을 때만 비싼 10개 연결장을 학습한다.
    fields, training_health = train_fields(
        events,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_mappings,
    )
    field_integrity = {
        "target_counter_mismatches": training_health["target_counter_mismatches"],
        "field_max_le_events": all(
            maximum <= len(events) for maximum in training_health["field_max"].values()
        ),
    }
    result["training_health"] = training_health
    result["integrity"]["field"] = field_integrity
    if (
        any(value != 0 for value in training_health["target_counter_mismatches"])
        or not field_integrity["field_max_le_events"]
    ):
        result["integrity_pass"] = False
        result["scores_opened"] = False
        result["verdict"] = "GLIM3_209_INTEGRITY_FAIL_AFTER_TRAIN__NO_SCORE__NO_210"
        atomic_json(result, results_path)
        return result

    evaluation, correctness, predictions = evaluate(
        manifest,
        fields,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    rerun_evaluation, rerun_correctness, rerun_predictions = evaluate(
        manifest,
        fields,
        shared,
        random_codes,
        representation_controls,
        output_codes,
        target_counts,
    )
    prediction_sha = predictions_sha(predictions)
    rerun_prediction_sha = predictions_sha(rerun_predictions)
    rerun_exact = (
        evaluation == rerun_evaluation
        and correctness == rerun_correctness
        and prediction_sha == rerun_prediction_sha
    )
    macro_accuracy = macro_accuracy_by_gold(manifest, correctness)
    controls = [name for name in macro_accuracy if name != "aligned"]
    strongest_control = max(controls, key=lambda name: macro_accuracy[name])
    control_gap = macro_accuracy["aligned"] - macro_accuracy[strongest_control]
    block_bootstrap = worst_control_block_bootstrap(correctness)
    gold_bootstrap = worst_control_gold_bootstrap(manifest, correctness)
    all_controls_positive = all(
        macro_accuracy["aligned"] > macro_accuracy[name] for name in controls
    )
    performance_gates = {
        "aligned_gold_macro_accuracy_ge_020": macro_accuracy["aligned"]
        >= MIN_ACCURACY,
        "gold_macro_gap_vs_strongest_control_ge_005": control_gap
        >= MIN_CONTROL_GAP,
        "time_block_worst_control_lower_gt_zero": block_bootstrap["lower_95"] > 0,
        "gold_cluster_worst_control_lower_gt_zero": gold_bootstrap["lower_95"] > 0,
        "aligned_beats_every_control_gold_macro": all_controls_positive,
    }
    result.update(
        {
            "scores_opened": True,
            "evaluation": evaluation,
            "gold_macro_accuracy": macro_accuracy,
            "strongest_control": strongest_control,
            "control_gap": control_gap,
            "bootstrap": {
                "time_block_worst_control": block_bootstrap,
                "gold_cluster_worst_control": gold_bootstrap,
            },
            "performance_gates": performance_gates,
            "prediction_sha256": prediction_sha,
            "rerun_prediction_sha256": rerun_prediction_sha,
            "roundtrip_mismatches": roundtrip_mismatches,
            "claim_boundary": (
                "본 낱말 사이의 train-unseen 자연 다음연결 후보선택 시험이며 "
                "새 낱말/사건결속/BPC/자유생성 증거가 아님"
            ),
        }
    )
    if not rerun_exact:
        result["integrity_pass"] = False
        result["verdict"] = "GLIM3_209_INTEGRITY_FAIL_RERUN__INVALID_RUN__NO_210"
    elif all(performance_gates.values()):
        result["verdict"] = (
            "GLIM3_209_PASS_CANDIDATE_ONLY__PAUSE_PERCENT_AND_WEBAPP__REQUIRE_210_PASS__NO_211"
        )
    else:
        result["verdict"] = (
            "GLIM3_209_VALID_FAIL_1_OF_2__ALLOW_210_EXACT_REPLICATION_ONLY__NO_211"
        )
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("[GLIM3-209]", json.dumps(result["config"], ensure_ascii=False))
    print("[CORPUS]", json.dumps(result["corpus"], ensure_ascii=False))
    print("[PROFILE]", json.dumps(result["profile"], ensure_ascii=False))
    print("[EVENTS]", json.dumps(result["events"], ensure_ascii=False))
    print("[MANIFEST]", json.dumps(result["manifest_audit"], ensure_ascii=False))
    print("[PREFLIGHT]", json.dumps(result["preflight_gates"], ensure_ascii=False))
    print("[INTEGRITY]", result["integrity_pass"])
    if result.get("scores_opened"):
        print("[ACCURACY]", json.dumps(result["evaluation"]["accuracy"], ensure_ascii=False))
        print("[ANSWERED]", json.dumps(result["evaluation"]["answered_rate"], ensure_ascii=False))
        print(
            "[CONTROL]",
            json.dumps(
                {
                    "strongest": result["strongest_control"],
                    "gap": result["control_gap"],
                    "bootstrap": result["bootstrap"],
                },
                ensure_ascii=False,
            ),
        )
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
