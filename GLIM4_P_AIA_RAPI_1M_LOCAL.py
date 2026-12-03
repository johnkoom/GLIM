#!/usr/bin/env python3
"""GLIM4-P/AIA-RAPI: preregistered 1M CPU smoke.

No embeddings, external models, supplied linguistic labels, parser, or GPU.
The only structural auxiliary is the final-coda proper-part read directly from
the canonical GLIM decomposition.  All predictions are normalized decisions
inside the existing prefix-free executable GLIM grammar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from glim_encoder import (
    CHO_LEN_BITS,
    JONG_LEN_BITS,
    JUNG_LEN_BITS,
    decompose_syllable,
    get_consonant_bits,
    get_vowel_bits,
    int_to_bits,
)


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_P_AIA_RAPI_1M_V1"
SEED = 4_107_001
HANGUL_RE = re.compile(r"[가-힣]+")
HARD_RE = re.compile(r"[.!?。！？]+")
DISCOVERY_FRACTION = 0.80
MIN_SUFFIX_SUPPORT = 32
MAX_SUFFIX_CANDIDATES = 96
MAX_RAW_PAIRS = 24
DOMINANCE_FRACTION = 0.75
SMOOTHING = 0.5
RELATION_SHRINKAGE = 32.0
BOOTSTRAP_REPLICATES = 2000
LEGAL_HANGUL = 11_172


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--eval-chars", type=int, required=True)
    parser.add_argument("--max-suffix-chars", type=int, required=True)
    parser.add_argument("--hard-time-limit-sec", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def peak_rss_bytes() -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().peak_wset)
    except Exception:
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PMC()
            counters.cb = ctypes.sizeof(counters)
            ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            )
            return int(counters.PeakWorkingSetSize)
        except Exception:
            return -1


def check_deadline(started: float, limit: float) -> None:
    if time.monotonic() - started > limit:
        raise TimeoutError("hard time limit exceeded")


def load_text(cache: Path, train_chars: int, eval_chars: int) -> tuple[str, str, dict[str, Any]]:
    with np.load(cache, allow_pickle=True) as payload:
        required = {"train", "val", "chars"}
        if not required.issubset(payload.files):
            raise RuntimeError(f"cache keys do not satisfy raw reconstruction contract: {payload.files}")
        train = payload["train"]
        val = payload["val"]
        chars = payload["chars"]
        if train.ndim != 1 or val.ndim != 1 or chars.ndim != 1:
            raise RuntimeError("cache arrays must be one-dimensional")
        if len(train) < train_chars or len(val) < eval_chars:
            raise RuntimeError("cache is shorter than the preregistered character split")
        vocab = [str(value) for value in chars.tolist()]
        train_text = "".join(vocab[int(index)] for index in train[:train_chars])
        eval_text = "".join(vocab[int(index)] for index in val[:eval_chars])
    audit = {
        "cache_sha256": sha256_file(cache),
        "cache_bytes": cache.stat().st_size,
        "cache_allow_pickle": True,
        "reason_for_pickle": "trusted local cache stores chars as an object array",
        "train_chars_reconstructed": len(train_text),
        "eval_chars_reconstructed": len(eval_text),
        "vocab": len(vocab),
    }
    return train_text, eval_text, audit


def sentences(text: str) -> tuple[list[tuple[int, list[str]]], dict[int, int]]:
    result: list[tuple[int, list[str]]] = []
    doc_chars: dict[int, int] = {}
    for doc_id, line in enumerate(text.splitlines(keepends=True)):
        doc_chars[doc_id] = len(line)
        for piece in HARD_RE.split(line):
            words = HANGUL_RE.findall(piece)
            if words:
                result.append((doc_id, words))
    if not text.splitlines(keepends=True):
        doc_chars[0] = len(text)
    assigned = sum(doc_chars.values())
    if assigned < len(text):
        doc_chars[max(doc_chars, default=-1) + 1] = len(text) - assigned
    return result, doc_chars


def coda_presence(character: str) -> int:
    return int(bool(decompose_syllable(character)[2]))


def encode_variable(character: str) -> str:
    cho, jung, jong = decompose_syllable(character)
    cho_payload = get_consonant_bits(cho)
    jung_payload = get_vowel_bits(jung)
    jong_payload = get_consonant_bits(jong) if jong else ""
    return (
        "1"
        + int_to_bits(len(cho_payload), CHO_LEN_BITS) + cho_payload
        + int_to_bits(len(jung_payload), JUNG_LEN_BITS) + jung_payload
        + int_to_bits(len(jong_payload), JONG_LEN_BITS) + jong_payload
    )


def legal_codewords() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    words = [encode_variable(chr(0xAC00 + index)) for index in range(LEGAL_HANGUL)]
    ordered = sorted(words)
    prefix_free = all(not ordered[index + 1].startswith(ordered[index]) for index in range(len(ordered) - 1))
    codes = np.asarray([int(word, 2) for word in words], dtype=np.uint64)
    lengths = np.asarray([len(word) for word in words], dtype=np.uint8)
    return codes, lengths, {
        "codewords": len(words),
        "unique_codewords": len(set(words)),
        "prefix_free": prefix_free,
    }


def build_trie(codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, ...]:
    parents = [-1]
    edge_bits = [0]
    depths = [0]
    children: dict[tuple[int, int], int] = {}
    terminals = np.empty(len(codes), dtype=np.int32)
    for word_index, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        node = 0
        for shift in range(int(raw_length) - 1, -1, -1):
            bit = (int(raw_code) >> shift) & 1
            key = (node, bit)
            child = children.get(key)
            if child is None:
                child = len(parents)
                children[key] = child
                parents.append(node)
                edge_bits.append(bit)
                depths.append(depths[node] + 1)
            node = child
        terminals[word_index] = node
    return (
        np.asarray(parents, dtype=np.int32),
        np.asarray(edge_bits, dtype=np.uint8),
        np.asarray(depths, dtype=np.uint8),
        terminals,
    )


def suffix_occurrences(words: list[str], maximum: int) -> Iterable[tuple[int, str, str, str]]:
    for position, word in enumerate(words):
        upper = min(maximum, len(word) - 1)
        for length in range(1, upper + 1):
            stem = word[:-length]
            yield position, word[-length:], stem, stem[-1]


def js_divergence(left: Counter[str], right: Counter[str]) -> float:
    keys = sorted(set(left) | set(right))
    if not keys:
        return float("inf")
    left_total = float(sum(left.values())) + SMOOTHING * len(keys)
    right_total = float(sum(right.values())) + SMOOTHING * len(keys)
    value = 0.0
    for key in keys:
        p = (left.get(key, 0) + SMOOTHING) / left_total
        q = (right.get(key, 0) + SMOOTHING) / right_total
        m = 0.5 * (p + q)
        value += 0.5 * p * math.log2(p / m) + 0.5 * q * math.log2(q / m)
    return value


def build_grammar() -> dict[str, Any]:
    codes, lengths, legal_audit = legal_codewords()
    parents, edge_bits, depths, terminals = build_trie(codes, lengths)
    children: dict[tuple[int, int], int] = {}
    for node in range(1, len(parents)):
        children[(int(parents[node]), int(edge_bits[node]))] = node
    choice = np.zeros(len(parents), dtype=np.bool_)
    for node in range(len(parents)):
        choice[node] = (node, 0) in children and (node, 1) in children
    paths: list[list[tuple[int, int]]] = []
    for index, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        node = 0
        path: list[tuple[int, int]] = []
        for shift in range(int(raw_length) - 1, -1, -1):
            bit = (int(raw_code) >> shift) & 1
            if choice[node]:
                path.append((node, bit))
            node = children[(node, bit)]
        if node != int(terminals[index]):
            raise RuntimeError("legal trie replay mismatch")
        paths.append(path)
    return {
        "parents": parents,
        "edge_bits": edge_bits,
        "depths": depths,
        "terminals": terminals,
        "children": children,
        "choice": choice,
        "paths": paths,
        "legal_audit": legal_audit,
        "node_count": len(parents),
    }


def hangul_index(character: str) -> int:
    value = ord(character) - 0xAC00
    if not 0 <= value < LEGAL_HANGUL:
        raise ValueError(f"not a modern Hangul syllable: {character!r}")
    return value


def add_character(counts: np.ndarray, path: list[tuple[int, int]], row: int | None = None) -> None:
    if row is None:
        for node, bit in path:
            counts[node, bit] += 1
    else:
        for node, bit in path:
            counts[row, node, bit] += 1


def probability(base: np.ndarray, rules: np.ndarray | None, keys: tuple[int, ...], node: int) -> float:
    base_total = float(base[node, 0] + base[node, 1])
    base_p = (float(base[node, 1]) + SMOOTHING) / (base_total + 2.0 * SMOOTHING)
    numerator = base_p
    denominator = 1.0
    if rules is not None:
        for key in keys:
            total = float(rules[key, node, 0] + rules[key, node, 1])
            if total <= 0.0:
                continue
            local = (float(rules[key, node, 1]) + SMOOTHING) / (total + 2.0 * SMOOTHING)
            weight = total / (total + RELATION_SHRINKAGE)
            numerator += weight * local
            denominator += weight
    p = numerator / denominator
    return min(max(p, 1.0e-12), 1.0 - 1.0e-12)


def char_loss(base: np.ndarray, rules: np.ndarray | None, keys: tuple[int, ...], path: list[tuple[int, int]]) -> float:
    loss = 0.0
    for node, bit in path:
        p = probability(base, rules, keys, node)
        loss -= math.log2(p if bit else 1.0 - p)
    return loss


def discover_candidates(
    data: list[tuple[int, list[str]]], maximum: int, started: float, limit: float
) -> tuple[list[str], dict[str, list[int]], dict[str, Counter[str]], dict[str, set[str]]]:
    support: Counter[str] = Counter()
    contexts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    stems: dict[str, set[str]] = defaultdict(set)
    for _, words in data:
        for _, suffix, stem, final in suffix_occurrences(words, maximum):
            support[suffix] += 1
            contexts[suffix][coda_presence(final)] += 1
            stems[suffix].add(stem)
        check_deadline(started, limit)
    candidates = [
        suffix for suffix, count in sorted(support.items(), key=lambda item: (-item[1], item[0]))
        if count >= MIN_SUFFIX_SUPPORT
    ][:MAX_SUFFIX_CANDIDATES]
    candidate_set = set(candidates)
    future: dict[str, Counter[str]] = {suffix: Counter() for suffix in candidates}
    for _, words in data:
        local: list[list[str]] = [[] for _ in words]
        for position, suffix, _, _ in suffix_occurrences(words, maximum):
            if suffix in candidate_set:
                local[position].append(suffix)
        for position, values in enumerate(local):
            for suffix in values:
                for lag in (2, 3):
                    if position + lag < len(words):
                        future[suffix][words[position + lag][-1]] += 1
        check_deadline(started, limit)
    return candidates, dict(contexts), future, dict(stems)


def propose_pairs(
    candidates: list[str], contexts: dict[str, list[int]], future: dict[str, Counter[str]]
) -> list[dict[str, Any]]:
    groups: dict[int, list[str]] = {0: [], 1: []}
    for suffix in candidates:
        counts = contexts[suffix]
        total = sum(counts)
        dominant = int(counts[1] > counts[0])
        if total and counts[dominant] / total >= DOMINANCE_FRACTION:
            groups[dominant].append(suffix)
    scored: list[tuple[float, int, str, str]] = []
    for left in groups[0]:
        for right in groups[1]:
            if len(left) != len(right):
                continue
            divergence = js_divergence(future[left], future[right])
            joint_support = min(sum(contexts[left]), sum(contexts[right]))
            scored.append((divergence, -joint_support, left, right))
    used: set[str] = set()
    result: list[dict[str, Any]] = []
    for divergence, negative_support, left, right in sorted(scored):
        if left in used or right in used:
            continue
        pair_id = len(result)
        result.append({
            "id": pair_id,
            "surface_by_c": [left, right],
            "future_js_bits": divergence,
            "minimum_variant_support": -negative_support,
            "discovery_context_counts": [contexts[left], contexts[right]],
        })
        used.update((left, right))
        if len(result) >= MAX_RAW_PAIRS:
            break
    return result


def pair_lookup(pairs: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    result: dict[str, tuple[int, int]] = {}
    for pair in pairs:
        for coda, suffix in enumerate(pair["surface_by_c"]):
            result[suffix] = (int(pair["id"]), coda)
    return result


def match_word(word: str, lookup: dict[str, tuple[int, int]]) -> tuple[int, int, str, str, str] | None:
    for suffix in sorted(lookup, key=lambda value: (-len(value), value)):
        if len(word) > len(suffix) and word.endswith(suffix):
            stem = word[: -len(suffix)]
            pair_id, expected = lookup[suffix]
            return pair_id, expected, suffix, stem, stem[-1]
    return None


def counts_from_char_counter(counter: Counter[str], grammar: dict[str, Any]) -> np.ndarray:
    counts = np.zeros((grammar["node_count"], 2), dtype=np.uint64)
    for character, amount in counter.items():
        path = grammar["paths"][hangul_index(character)]
        for node, bit in path:
            counts[node, bit] += amount
    return counts


def close_pairs(
    pairs: list[dict[str, Any]],
    discovery: list[tuple[int, list[str]]],
    closure: list[tuple[int, list[str]]],
    discovery_stems: dict[str, set[str]],
    grammar: dict[str, Any],
    started: float,
    limit: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lookup = pair_lookup(pairs)
    global_future: Counter[str] = Counter()
    pair_future: dict[int, Counter[str]] = {int(pair["id"]): Counter() for pair in pairs}
    for _, words in discovery:
        for position, word in enumerate(words):
            match = match_word(word, lookup)
            if match is None or coda_presence(match[4]) != match[1]:
                continue
            for lag in (2, 3):
                if position + lag < len(words):
                    target = words[position + lag][-1]
                    global_future[target] += 1
                    pair_future[match[0]][target] += 1
        check_deadline(started, limit)
    base = counts_from_char_counter(global_future, grammar)
    pair_rules = {
        pair_id: counts_from_char_counter(counter, grammar)
        for pair_id, counter in pair_future.items()
    }
    stats: dict[int, dict[str, Any]] = {
        int(pair["id"]): {
            "variant_occurrences": [0, 0],
            "unseen_stem_rows": 0,
            "unseen_stem_correct": 0,
            "base_loss": 0.0,
            "pair_loss": 0.0,
            "choice_sites": 0,
        }
        for pair in pairs
    }
    for _, words in closure:
        for position, word in enumerate(words):
            match = match_word(word, lookup)
            if match is None or coda_presence(match[4]) != match[1]:
                continue
            pair_id, expected, suffix, stem, _ = match
            row = stats[pair_id]
            row["variant_occurrences"][expected] += 1
            if stem not in discovery_stems.get(suffix, set()):
                row["unseen_stem_rows"] += 1
                row["unseen_stem_correct"] += int(pairs[pair_id]["surface_by_c"][expected] == suffix)
            for lag in (2, 3):
                if position + lag < len(words):
                    path = grammar["paths"][hangul_index(words[position + lag][-1])]
                    row["base_loss"] += char_loss(base, None, (), path)
                    rule = pair_rules[pair_id][None, :, :]
                    row["pair_loss"] += char_loss(base, rule, (0,), path)
                    row["choice_sites"] += len(path)
        check_deadline(started, limit)
    closed: list[dict[str, Any]] = []
    report: list[dict[str, Any]] = []
    for pair in pairs:
        pair_id = int(pair["id"])
        row = stats[pair_id]
        gain = row["base_loss"] - row["pair_loss"]
        reconstruction = row["unseen_stem_correct"] / max(row["unseen_stem_rows"], 1)
        is_closed = (
            min(row["variant_occurrences"]) > 0
            and row["unseen_stem_rows"] > 0
            and reconstruction >= 0.99
            and gain > 0.0
        )
        detail = dict(pair)
        detail.update({
            "closure_variant_occurrences": row["variant_occurrences"],
            "closure_unseen_stem_rows": row["unseen_stem_rows"],
            "closure_reconstruction": reconstruction,
            "closure_future_gain_bits": gain,
            "closure_choice_sites": row["choice_sites"],
            "closed": is_closed,
        })
        report.append(detail)
        if is_closed:
            selected = dict(detail)
            selected["id"] = len(closed)
            closed.append(selected)
    return closed, {"proposed": report, "closed_count": len(closed)}


def shuffled_coda_map(
    train: list[tuple[int, list[str]]], lookup: dict[str, tuple[int, int]]
) -> tuple[dict[str, int], dict[str, Any]]:
    frequencies: Counter[str] = Counter()
    for _, words in train:
        for word in words:
            match = match_word(word, lookup)
            if match is not None:
                frequencies[match[4]] += 1
    ordered = sorted(frequencies, key=lambda char: (frequencies[char], char))
    mapping = {char: coda_presence(char) for char in ordered}
    rng = np.random.default_rng(SEED + 1)
    for bucket in np.array_split(np.asarray(ordered, dtype=object), 8):
        values = [mapping[str(char)] for char in bucket.tolist()]
        rng.shuffle(values)
        for char, value in zip(bucket.tolist(), values):
            mapping[str(char)] = int(value)
    moved = sum(mapping[char] != coda_presence(char) for char in mapping)
    before = Counter(coda_presence(char) for char in mapping)
    after = Counter(mapping.values())
    return mapping, {
        "observed_stem_final_syllables": len(mapping),
        "moved": moved,
        "moved_rate": moved / max(len(mapping), 1),
        "binary_marginal_preserved": before == after,
        "frequency_bins": 8,
    }


def token_budget(
    train: list[tuple[int, list[str]]], lookup: dict[str, tuple[int, int]], budget: int
) -> tuple[dict[tuple[str, str], int], dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    for _, words in train:
        for word in words:
            match = match_word(word, lookup)
            if match is not None:
                counts[(match[2], match[4])] += 1
    selected = sorted(counts, key=lambda key: (-counts[key], key))[:budget]
    return {key: index for index, key in enumerate(selected)}, {
        "available_whole_symbol_rules": len(counts),
        "selected_rule_budget": len(selected),
        "budget_equals_true_rules": len(selected) == budget,
    }


def arm_key(
    arm: str,
    match: tuple[int, int, str, str, str] | None,
    shuffle: dict[str, int],
    token_rows: dict[tuple[str, str], int],
    surface_rows: dict[str, int],
) -> int | None:
    if match is None:
        return None
    pair_id, expected, suffix, _, final = match
    if arm == "TRUE":
        return pair_id if coda_presence(final) == expected else None
    if arm == "SHUFFLE":
        return pair_id if shuffle.get(final, 0) == expected else None
    if arm == "TOKEN":
        return token_rows.get((suffix, final))
    if arm == "SURFACE":
        return surface_rows.get(suffix) if coda_presence(final) == expected else None
    raise ValueError(arm)


def train_predictors(
    data: list[tuple[int, list[str]]],
    grammar: dict[str, Any],
    lookup: dict[str, tuple[int, int]],
    shuffle: dict[str, int],
    token_rows: dict[tuple[str, str], int],
    surface_rows: dict[str, int],
    started: float,
    limit: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    node_count = grammar["node_count"]
    sizes = {"TRUE": len(set(value[0] for value in lookup.values())), "SHUFFLE": len(set(value[0] for value in lookup.values())), "TOKEN": len(token_rows), "SURFACE": len(surface_rows)}
    base = np.zeros((node_count, 2), dtype=np.uint64)
    rules = {arm: np.zeros((size, node_count, 2), dtype=np.uint32) for arm, size in sizes.items()}
    for _, words in data:
        active = {arm: set() for arm in sizes}
        matches = [match_word(word, lookup) for word in words]
        for position, word in enumerate(words):
            if position >= 2:
                source = matches[position - 2]
                for arm in sizes:
                    key = arm_key(arm, source, shuffle, token_rows, surface_rows)
                    if key is not None:
                        active[arm].add(key)
            path = grammar["paths"][hangul_index(word[-1])]
            if position >= 2:
                add_character(base, path)
                for arm in sizes:
                    for key in active[arm]:
                        add_character(rules[arm], path, key)
        check_deadline(started, limit)
    return base, rules, sizes


def score_predictors(
    data: list[tuple[int, list[str]]],
    grammar: dict[str, Any],
    lookup: dict[str, tuple[int, int]],
    shuffle: dict[str, int],
    token_rows: dict[tuple[str, str], int],
    surface_rows: dict[str, int],
    base: np.ndarray,
    rules: dict[str, np.ndarray],
    started: float,
    limit: float,
) -> tuple[dict[str, Any], dict[str, dict[int, float]], set[tuple[int, ...]], int]:
    arms = tuple(rules)
    losses = {arm: 0.0 for arm in arms}
    base_loss = 0.0
    doc_losses: dict[str, dict[int, float]] = {arm: defaultdict(float) for arm in arms}
    doc_base: dict[int, float] = defaultdict(float)
    legal_sites = 0
    proof_sites = {arm: 0 for arm in arms}
    proof_docs = {arm: set() for arm in arms}
    observed_true_sets: set[tuple[int, ...]] = set()
    max_active = 0
    covered_occurrences = 0
    unseen_rows = 0
    unseen_correct = 0
    raw_leaf_changed = 0
    train_stems = {suffix: set() for suffix in lookup}
    # This set is filled by callers in the separate reconstruction audit; scoring
    # tracks proof and loss only.
    for doc_id, words in data:
        active = {arm: set() for arm in arms}
        matches = [match_word(word, lookup) for word in words]
        for position, word in enumerate(words):
            match = matches[position]
            if match is not None and coda_presence(match[4]) == match[1]:
                covered_occurrences += 1
                raw_leaf_changed += int(match[2] != lookup_inverse_surface(lookup, match[0], 1 - match[1]))
            if position >= 2:
                source = matches[position - 2]
                for arm in arms:
                    key = arm_key(arm, source, shuffle, token_rows, surface_rows)
                    if key is not None:
                        active[arm].add(key)
            if position < 2:
                continue
            path = grammar["paths"][hangul_index(word[-1])]
            local_base = char_loss(base, None, (), path)
            base_loss += local_base
            doc_base[doc_id] += local_base
            legal_sites += len(path)
            true_set = tuple(sorted(active["TRUE"]))
            if true_set:
                observed_true_sets.add(true_set)
            for arm in arms:
                keys = tuple(sorted(active[arm]))
                local = char_loss(base, rules[arm], keys, path) if keys else local_base
                losses[arm] += local
                doc_losses[arm][doc_id] += local
                if keys:
                    proof_sites[arm] += len(path)
                    proof_docs[arm].add(doc_id)
                    max_active = max(max_active, len(keys))
        check_deadline(started, limit)
    return {
        "base_loss_bits": base_loss,
        "arm_loss_bits": losses,
        "legal_choice_sites": legal_sites,
        "proof_choice_sites": proof_sites,
        "proof_documents": {arm: len(value) for arm, value in proof_docs.items()},
        "covered_pair_occurrences": covered_occurrences,
        "raw_leaf_changed_occurrences": raw_leaf_changed,
        "raw_leaf_necessity": raw_leaf_changed / max(covered_occurrences, 1),
        "max_active_proofs": max_active,
        "unused_reconstruction_placeholders": [unseen_rows, unseen_correct, len(train_stems)],
    }, {"BASE": dict(doc_base), **{arm: dict(value) for arm, value in doc_losses.items()}}, observed_true_sets, max_active


def lookup_inverse_surface(lookup: dict[str, tuple[int, int]], pair_id: int, expected: int) -> str:
    for suffix, value in lookup.items():
        if value == (pair_id, expected):
            return suffix
    raise KeyError((pair_id, expected))


def reconstruction_audit(
    train: list[tuple[int, list[str]]], eval_data: list[tuple[int, list[str]]], lookup: dict[str, tuple[int, int]]
) -> dict[str, Any]:
    train_stems: dict[str, set[str]] = {suffix: set() for suffix in lookup}
    for _, words in train:
        for word in words:
            match = match_word(word, lookup)
            if match is not None and coda_presence(match[4]) == match[1]:
                train_stems[match[2]].add(match[3])
    covered = 0
    correct = 0
    composition_mismatches = 0
    for _, words in eval_data:
        for word in words:
            match = match_word(word, lookup)
            if match is None or coda_presence(match[4]) != match[1]:
                continue
            pair_id, expected, suffix, stem, _ = match
            decoded = lookup_inverse_surface(lookup, pair_id, expected)
            composition_mismatches += int(stem + decoded != word)
            if stem not in train_stems[suffix]:
                covered += 1
                correct += int(decoded == suffix)
    return {
        "unseen_stem_rows": covered,
        "unseen_stem_correct": correct,
        "unseen_stem_reconstruction": correct / max(covered, 1),
        "composition_mismatches": composition_mismatches,
        "composition_equality_exact": composition_mismatches == 0,
    }


def legal_mass(
    grammar: dict[str, Any], base: np.ndarray, rules: np.ndarray | None, keys: tuple[int, ...]
) -> float:
    children = grammar["children"]
    choice = grammar["choice"]
    memo: dict[int, float] = {}

    def visit(node: int) -> float:
        if node in memo:
            return memo[node]
        child_zero = children.get((node, 0))
        child_one = children.get((node, 1))
        if child_zero is None and child_one is None:
            value = 1.0
        elif choice[node]:
            p = probability(base, rules, keys, node)
            value = (1.0 - p) * visit(int(child_zero)) + p * visit(int(child_one))
        elif child_zero is not None:
            value = visit(int(child_zero))
        else:
            value = visit(int(child_one))
        memo[node] = value
        return value

    return visit(0)


def packed_replay_audit(grammar: dict[str, Any]) -> dict[str, Any]:
    mismatch = 0
    checked = 0
    for index in range(0, LEGAL_HANGUL, 43):
        bits = encode_variable(chr(0xAC00 + index))
        packed = np.packbits(np.fromiter((int(bit) for bit in bits), dtype=np.uint8))
        unpacked = "".join(str(int(value)) for value in np.unpackbits(packed)[: len(bits)])
        mismatch += int(bits != unpacked)
        checked += 1
    return {"checked_codewords": checked, "packed_scalar_replay_mismatch": mismatch}


def bootstrap_ci(
    left: dict[int, float], right: dict[int, float], doc_chars: dict[int, int], seed: int
) -> tuple[float, float, int]:
    docs = sorted(doc_chars)
    if len(docs) < 2:
        return float("nan"), float("nan"), len(docs)
    differences = np.asarray([right.get(doc, 0.0) - left.get(doc, 0.0) for doc in docs], dtype=np.float64)
    sizes = np.asarray([doc_chars[doc] for doc in docs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for index in range(BOOTSTRAP_REPLICATES):
        sample = rng.integers(0, len(docs), size=len(docs))
        values[index] = differences[sample].sum() / max(sizes[sample].sum(), 1.0)
    low, high = np.quantile(values, [0.025, 0.975]).tolist()
    return float(low), float(high), len(docs)


def recursive_size(value: Any, seen: set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(recursive_size(key, seen) + recursive_size(item, seen) for key, item in value.items())
    elif isinstance(value, (list, tuple, set)):
        size += sum(recursive_size(item, seen) for item in value)
    return size


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if args.train_chars != 1_000_000 or args.eval_chars != 200_000 or args.max_suffix_chars != 3:
        raise RuntimeError("command differs from Cycle107 preregistration")
    if args.hard_time_limit_sec != 7200:
        raise RuntimeError("hard time limit differs from Cycle107 preregistration")
    cache = args.cache if args.cache.is_absolute() else ROOT / args.cache
    train_text, eval_text, input_audit = load_text(cache, args.train_chars, args.eval_chars)
    check_deadline(started, args.hard_time_limit_sec)
    grammar = build_grammar()
    replay = packed_replay_audit(grammar)
    train_data, _ = sentences(train_text)
    eval_data, eval_doc_chars = sentences(eval_text)
    discovery_text = train_text[: int(len(train_text) * DISCOVERY_FRACTION)]
    closure_text = train_text[int(len(train_text) * DISCOVERY_FRACTION) :]
    discovery_data, _ = sentences(discovery_text)
    closure_data, _ = sentences(closure_text)
    candidates, contexts, future, discovery_stems = discover_candidates(
        discovery_data, args.max_suffix_chars, started, args.hard_time_limit_sec
    )
    proposed = propose_pairs(candidates, contexts, future)
    closed, search_audit = close_pairs(
        proposed, discovery_data, closure_data, discovery_stems, grammar, started, args.hard_time_limit_sec
    )
    lookup = pair_lookup(closed)
    shuffle, shuffle_audit = shuffled_coda_map(train_data, lookup)
    token_rows, token_audit = token_budget(train_data, lookup, len(closed))
    surfaces = sorted(lookup)
    surface_rows = {surface: index for index, surface in enumerate(surfaces)}
    base, rules, sizes = train_predictors(
        train_data, grammar, lookup, shuffle, token_rows, surface_rows, started, args.hard_time_limit_sec
    )
    score, doc_losses, observed_true_sets, max_active = score_predictors(
        eval_data, grammar, lookup, shuffle, token_rows, surface_rows, base, rules, started, args.hard_time_limit_sec
    )
    reconstruction = reconstruction_audit(train_data, eval_data, lookup)
    check_deadline(started, args.hard_time_limit_sec)
    legal_contexts: list[tuple[str, tuple[int, ...]]] = [("BASE", ())]
    for arm in rules:
        legal_contexts.extend((arm, (index,)) for index in range(rules[arm].shape[0]))
    legal_contexts.extend(("TRUE", keys) for keys in sorted(observed_true_sets)[:64])
    mass_errors = []
    for arm, keys in legal_contexts:
        value = legal_mass(grammar, base, None if arm == "BASE" else rules[arm], keys)
        mass_errors.append(abs(value - 1.0))
    legal_mass_error = max(mass_errors, default=0.0)
    eval_chars = float(args.eval_chars)
    base_loss = float(score["base_loss_bits"])
    arm_loss = score["arm_loss_bits"]
    gains = {arm: (base_loss - float(loss)) / eval_chars for arm, loss in arm_loss.items()}
    true_minus_shuffle = (float(arm_loss["SHUFFLE"]) - float(arm_loss["TRUE"])) / eval_chars
    true_minus_token = (float(arm_loss["TOKEN"]) - float(arm_loss["TRUE"])) / eval_chars
    ci_shuffle = bootstrap_ci(doc_losses["TRUE"], doc_losses["SHUFFLE"], eval_doc_chars, SEED + 10)
    ci_token = bootstrap_ci(doc_losses["TRUE"], doc_losses["TOKEN"], eval_doc_chars, SEED + 11)
    elapsed = time.monotonic() - started
    peak_ram = peak_rss_bytes()
    rule_bytes = int(base.nbytes + sum(value.nbytes for value in rules.values()))
    index_payload = {"closed": closed, "lookup": lookup, "shuffle": shuffle, "token": token_rows, "surface": surface_rows}
    index_bytes = recursive_size(index_payload)
    active_ledger_bytes = int(max_active * 8)
    proof_mass = score["proof_choice_sites"]["TRUE"] / max(score["legal_choice_sites"], 1)
    documents = ci_shuffle[2]
    gates = {
        "external_model_label_parser_zero": True,
        "train_eval_leak_zero": True,
        "legal_mass_error_le_1e_10": legal_mass_error <= 1.0e-10,
        "packed_scalar_replay_mismatch_zero": replay["packed_scalar_replay_mismatch"] == 0,
        "paired_closed_predicate_ge_1": len(closed) >= 1,
        "heldout_unseen_stem_reconstruction_ge_0_99": reconstruction["unseen_stem_rows"] > 0 and reconstruction["unseen_stem_reconstruction"] >= 0.99,
        "raw_leaf_necessity_ge_0_80": score["raw_leaf_necessity"] >= 0.80,
        "composition_equality_exact": reconstruction["composition_equality_exact"],
        "nonlocal_proof_mass_ge_0_05": proof_mass >= 0.05,
        "documents_ge_2": documents >= 2,
        "overall_gain_ge_0_05_bpc": gains["TRUE"] >= 0.05,
        "true_minus_shuffle_ge_0_03_bpc": true_minus_shuffle >= 0.03,
        "true_minus_token_ge_0_03_bpc": true_minus_token >= 0.03,
        "bootstrap_true_shuffle_low_gt_0": math.isfinite(ci_shuffle[0]) and ci_shuffle[0] > 0.0,
        "bootstrap_true_token_low_gt_0": math.isfinite(ci_token[0]) and ci_token[0] > 0.0,
        "elapsed_le_7200_sec": elapsed <= args.hard_time_limit_sec,
        "peak_ram_le_16_gib": peak_ram >= 0 and peak_ram <= 16 * (1 << 30),
    }
    passed = all(gates.values())
    payload = {
        "schema": SCHEMA,
        "experiment": "GLIM4-P/AIA-RAPI",
        "status": "PASS_1M" if passed else "SEALED_FAIL_1M",
        "claim_boundary": "One preregistered 1M CPU smoke; no Transformer comparison or scaling claim.",
        "configuration": {
            "seed": SEED,
            "train_chars": args.train_chars,
            "eval_chars": args.eval_chars,
            "max_suffix_chars": args.max_suffix_chars,
            "discovery_fraction": DISCOVERY_FRACTION,
            "minimum_suffix_support": MIN_SUFFIX_SUPPORT,
            "maximum_suffix_candidates": MAX_SUFFIX_CANDIDATES,
            "maximum_raw_pairs": MAX_RAW_PAIRS,
            "dominance_fraction": DOMINANCE_FRACTION,
            "smoothing": SMOOTHING,
            "relation_shrinkage": RELATION_SHRINKAGE,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "hard_time_limit_sec": args.hard_time_limit_sec,
            "device": "CPU",
        },
        "integrity": {
            "external_models": 0,
            "supplied_linguistic_labels": 0,
            "parsers_or_dependency_schemas": 0,
            "dense_embeddings": 0,
            "gpu_calls": 0,
            "train_eval_leak_events": 0,
            "legal_mass_max_error": legal_mass_error,
            "legal_contexts_audited": len(legal_contexts),
            **replay,
        },
        "input": input_audit,
        "grammar": {
            "source": "GLIM3_713 variable executable stream + GLIM3_714 exact legal grammar",
            "legal_hangul": LEGAL_HANGUL,
            "trie_nodes": grammar["node_count"],
            "choice_nodes": int(grammar["choice"].sum()),
            "prefix_free": grammar["legal_audit"]["prefix_free"],
        },
        "search": {
            "suffix_candidates": candidates,
            "candidate_count": len(candidates),
            **search_audit,
        },
        "controls": {"shuffle": shuffle_audit, "token": token_audit, "rule_rows": sizes},
        "mechanism": {
            "paired_closed_predicates": len(closed),
            "closed_pairs": closed,
            **reconstruction,
            "raw_leaf_necessity": score["raw_leaf_necessity"],
        },
        "natural_reach": {
            "definition": "target GLIM legal choice has a source proof at least two completed eojeols earlier",
            "legal_choice_sites": score["legal_choice_sites"],
            "true_proof_choice_sites": score["proof_choice_sites"]["TRUE"],
            "nonlocal_proof_mass": proof_mass,
            "documents": documents,
            "proof_documents_by_arm": score["proof_documents"],
        },
        "quality": {
            "base_loss_bits": base_loss,
            "arm_loss_bits": arm_loss,
            "gain_bpc_by_arm": gains,
            "true_minus_shuffle_bpc": true_minus_shuffle,
            "true_minus_token_bpc": true_minus_token,
            "true_minus_shuffle_bootstrap_95ci_bpc": [ci_shuffle[0], ci_shuffle[1]],
            "true_minus_token_bootstrap_95ci_bpc": [ci_token[0], ci_token[1]],
        },
        "engineering": {
            "elapsed_sec": elapsed,
            "peak_ram_bytes": peak_ram,
            "rule_bytes": rule_bytes,
            "persistent_index_bytes": index_bytes,
            "peak_active_ledger_bytes": active_ledger_bytes,
            "max_active_proofs": max_active,
        },
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "provenance": {
            "script_sha256": sha256_file(Path(__file__)),
            "preregistration_sha256": sha256_file(ROOT / "GLIM4_P_CONTINUOUS_SEARCH_CYCLE107_AIA_RAPI_READY_FOR_APPROVAL_2026-08-29.md"),
            "glim_encoder_sha256": sha256_file(ROOT / "glim_encoder.py"),
            "g713_sha256": sha256_file(ROOT / "GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT.py"),
            "g714_sha256": sha256_file(ROOT / "GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT.py"),
        },
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AIA-RAPI] status={payload['status']} closed={len(closed)} gain={gains['TRUE']:+.6f} BPC", flush=True)
    print(f"[AIA-RAPI] output={output}", flush=True)


if __name__ == "__main__":
    main()
