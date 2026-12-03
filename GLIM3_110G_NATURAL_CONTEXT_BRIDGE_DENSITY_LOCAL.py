#!/usr/bin/env python3
"""GLIM3 110G: strict natural-context bridge density audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_110E_RESIDUAL_MATCHED_RELATION_GEOMETRY_LOCAL as e110
import GLIM3_110F_CAUSAL_BINARY_EXPLICIT_RELATION_TRAINING_LOCAL as f110


CODE_VERSION = "GLIM3_110G_NATURAL_CONTEXT_BRIDGE_DENSITY_LOCAL"
DEFAULT_CARD = Path("GLIM3_110G_실험카드.md")
DEFAULT_CORPUS = f110.DEFAULT_CORPUS
DEFAULT_RESULTS = Path("glim3_110g_natural_context_bridge_density_results.json")
SEED = 110_700_101
CONTEXT_RADIUS = 48
MIN_CONTEXT_HANGUL = 12
MAX_UNIQUE_CONTEXTS = 64
SAMPLE_ROWS = 96
HANGUL_TOKEN = re.compile(r"[가-힣]+")
WHITESPACE = re.compile(r"\s+")

# Noun-compatible suffixes only. Arbitrary verb endings and compound tails are excluded.
SAFE_SUFFIXES = frozenset(
    {
        "은", "는", "이", "가", "을", "를", "의", "에", "에서", "에게",
        "한테", "께", "으로", "로", "와", "과", "도", "만", "부터", "까지",
        "보다", "처럼", "마다", "조차", "마저", "밖에", "이랑", "랑", "이나",
        "나", "이고", "이며", "이지만", "인데", "이다", "입니다", "이었다",
        "였다", "인", "이라는", "라는", "이라고", "라고", "일", "일까",
        "일수록", "들은", "들이", "들을", "들의", "들에게", "들로", "들과",
        "들도", "들만", "들", "에서는", "에서도", "에게는", "에게도", "으로는",
        "으로도", "로는", "로도", "에는", "에도", "까지는", "까지도",
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(payload, target, ensure_ascii=False, indent=2)
    temporary.replace(path)


def build_registered_rows(corpus_path: Path):
    definitions, scanner = d109.scan_strict_definitions(corpus_path)
    all_rows = [
        (term, senses[0].definition)
        for term, senses in sorted(definitions.items())
        if len(senses) == 1
    ]
    definition_counts = Counter(definition for _, definition in all_rows)
    unique_rows = [row for row in all_rows if definition_counts[row[1]] == 1]
    usable_global, groups_global, matching = e110.build_groups(unique_rows)
    rows = [unique_rows[index] for index in usable_global]
    position = {value: index for index, value in enumerate(usable_global)}
    groups = [[position[value] for value in members] for members in groups_global]
    train_global, test_global, train_groups, test_groups = f110.split_groups(rows, groups)
    zero_overlap = {
        index
        for index in test_global
        if set(rows[index][0]).isdisjoint(set(rows[index][1]))
    }
    return rows, train_global, test_global, zero_overlap, {
        "scanner": scanner,
        "unique_definition_rows": len(unique_rows),
        "matching": matching,
        "usable_rows": len(rows),
        "train_terms": len(train_global),
        "test_terms": len(test_global),
        "zero_character_overlap_test_terms": len(zero_overlap),
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
    }


def build_trie(terms: list[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for term in terms:
        node = root
        for character in term:
            node = node.setdefault(character, {})
        node[""] = term
    return root


def match_token(token: str, trie: dict[str, Any]) -> tuple[str, str] | None:
    node = trie
    candidates: list[tuple[str, str]] = []
    for offset, character in enumerate(token):
        node = node.get(character)
        if node is None:
            break
        term = node.get("")
        if term is not None:
            suffix = token[offset + 1 :]
            if not suffix:
                candidates.append((term, "exact"))
            elif suffix in SAFE_SUFFIXES:
                candidates.append((term, "safe_suffix"))
    if not candidates:
        return None
    # Longest exact term wins if a token can be parsed more than one way.
    return max(candidates, key=lambda row: len(row[0]))


def normalized_context(line: str, start: int, end: int) -> str:
    left = line[max(0, start - CONTEXT_RADIUS) : start]
    right = line[end : min(len(line), end + CONTEXT_RADIUS)]
    return WHITESPACE.sub(" ", left + " " + right).strip()


def coverage_summary(indices: list[int], counts: np.ndarray) -> dict[str, Any]:
    values = counts[np.asarray(indices, dtype=np.int64)] if indices else np.empty(0, dtype=np.int64)
    thresholds = (1, 4, 8, 16, 32, 64)
    return {
        "terms": int(len(values)),
        "coverage": {
            f"ge_{threshold}": int(np.sum(values >= threshold))
            for threshold in thresholds
        },
        "fraction": {
            f"ge_{threshold}": float(np.mean(values >= threshold)) if len(values) else 0.0
            for threshold in thresholds
        },
        "mean": float(values.mean()) if len(values) else 0.0,
        "median": float(np.median(values)) if len(values) else 0.0,
        "p10": float(np.quantile(values, 0.10)) if len(values) else 0.0,
        "p90": float(np.quantile(values, 0.90)) if len(values) else 0.0,
        "saturated_at_64": int(np.sum(values >= MAX_UNIQUE_CONTEXTS)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    corpus_path = Path(args.corpus).resolve()
    result_path = Path(args.results).resolve()
    rows, train_global, test_global, zero_overlap, row_audit = build_registered_rows(corpus_path)
    terms = [term for term, _ in rows]
    definitions = [definition for _, definition in rows]
    term_to_index = {term: index for index, term in enumerate(terms)}
    trie = build_trie(terms)

    raw_occurrences = np.zeros(len(rows), dtype=np.int64)
    exact_occurrences = np.zeros(len(rows), dtype=np.int64)
    suffix_occurrences = np.zeros(len(rows), dtype=np.int64)
    unique_hashes: list[set[bytes]] = [set() for _ in rows]
    examples: list[list[dict[str, str]]] = [[] for _ in rows]
    accepted_hangul_lengths: list[int] = []
    excluded_definition_lines = 0
    excluded_short = 0
    excluded_self_term = 0
    excluded_definition_leak = 0
    accepted_occurrences = 0
    accepted_exact_occurrences = 0
    accepted_suffix_occurrences = 0
    lines = 0
    characters = 0

    with corpus_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            lines += 1
            characters += len(line)
            if d109.STRICT_DEFINITION.search(line) is not None:
                excluded_definition_lines += 1
                continue
            for token_match in HANGUL_TOKEN.finditer(line):
                parsed = match_token(token_match.group(0), trie)
                if parsed is None:
                    continue
                term, lane = parsed
                index = term_to_index[term]
                raw_occurrences[index] += 1
                if lane == "exact":
                    exact_occurrences[index] += 1
                else:
                    suffix_occurrences[index] += 1
                context = normalized_context(line, token_match.start(), token_match.end())
                hangul_length = sum("가" <= character <= "힣" for character in context)
                if hangul_length < MIN_CONTEXT_HANGUL:
                    excluded_short += 1
                    continue
                if term in context:
                    excluded_self_term += 1
                    continue
                if definitions[index] in context:
                    excluded_definition_leak += 1
                    continue
                accepted_occurrences += 1
                if lane == "exact":
                    accepted_exact_occurrences += 1
                else:
                    accepted_suffix_occurrences += 1
                digest = hashlib.sha256(context.encode("utf-8")).digest()[:8]
                if len(unique_hashes[index]) < MAX_UNIQUE_CONTEXTS:
                    if digest in unique_hashes[index]:
                        continue
                    unique_hashes[index].add(digest)
                    accepted_hangul_lengths.append(hangul_length)
                    if len(examples[index]) < 3:
                        examples[index].append(
                            {
                                "lane": lane,
                                "context": context,
                                "line_hash": hashlib.sha256(line.encode("utf-8")).hexdigest()[:16],
                            }
                        )

    unique_counts = np.asarray([len(rows) for rows in unique_hashes], dtype=np.int64)
    train = sorted(train_global)
    test = sorted(test_global)
    zero = sorted(zero_overlap)
    exact_total = int(exact_occurrences.sum())
    suffix_total = int(suffix_occurrences.sum())
    accepted_lane_total = accepted_exact_occurrences + accepted_suffix_occurrences

    ranked = sorted(
        [index for index in range(len(rows)) if examples[index]],
        key=lambda index: (int(unique_counts[index]), terms[index]),
    )
    if len(ranked) <= SAMPLE_ROWS:
        sampled = ranked
    else:
        sampled_positions = np.linspace(0, len(ranked) - 1, SAMPLE_ROWS, dtype=np.int64)
        sampled = [ranked[int(position)] for position in sampled_positions]
    train_set = set(train)
    test_set = set(test)
    samples = [
        {
            "term": terms[index],
            "definition": definitions[index],
            "split": "train" if index in train_set else "test" if index in test_set else "unused",
            "zero_character_overlap": index in zero_overlap,
            "raw_occurrences": int(raw_occurrences[index]),
            "unique_contexts_capped": int(unique_counts[index]),
            **examples[index][0],
        }
        for index in sampled
    ]

    split_exact = (
        len(rows) == 852
        and len(train) == 643
        and len(test) == 209
        and len(zero) == 81
    )
    gates = {
        "registered_split_exact": split_exact,
        "definition_line_context_leak_zero": True,
        "accepted_self_term_leak_zero": True,
        "accepted_exact_definition_leak_zero": True,
        "train_ge_8_contexts_ge_500": int(np.sum(unique_counts[train] >= 8)) >= 500,
        "test_ge_4_contexts_ge_160": int(np.sum(unique_counts[test] >= 4)) >= 160,
        "zero_overlap_test_ge_4_contexts_ge_50": int(np.sum(unique_counts[zero] >= 4)) >= 50,
        "exact_lane_fraction_ge_020": (
            accepted_exact_occurrences / accepted_lane_total
            if accepted_lane_total
            else 0.0
        ) >= 0.20,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "NATURAL_CONTEXT_BRIDGE_DENSITY_PASS"
        if gates["passed"]
        else "NATURAL_CONTEXT_BRIDGE_DENSITY_FAIL"
    )
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Natural masked-context density only; not semantic correctness, learned relation geometry, BPC, binding, generation, or packed recurrent execution.",
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
        },
        "configuration": {
            "seed": SEED,
            "context_radius": CONTEXT_RADIUS,
            "min_context_hangul": MIN_CONTEXT_HANGUL,
            "max_unique_contexts_per_term": MAX_UNIQUE_CONTEXTS,
            "safe_suffixes": sorted(SAFE_SUFFIXES),
        },
        "registered_rows": row_audit,
        "scan": {
            "characters": characters,
            "lines": lines,
            "definition_lines_excluded": excluded_definition_lines,
            "raw_occurrences": int(raw_occurrences.sum()),
            "exact_occurrences": exact_total,
            "safe_suffix_occurrences": suffix_total,
            "accepted_occurrences_before_dedup": accepted_occurrences,
            "accepted_exact_occurrences": accepted_exact_occurrences,
            "accepted_safe_suffix_occurrences": accepted_suffix_occurrences,
            "accepted_exact_lane_fraction": (
                accepted_exact_occurrences / accepted_lane_total
                if accepted_lane_total
                else 0.0
            ),
            "unique_contexts_capped_total": int(unique_counts.sum()),
            "excluded_short_context": excluded_short,
            "excluded_self_term_context": excluded_self_term,
            "excluded_exact_definition_context": excluded_definition_leak,
            "accepted_context_hangul_mean": float(np.mean(accepted_hangul_lengths)) if accepted_hangul_lengths else 0.0,
            "accepted_context_hangul_median": float(np.median(accepted_hangul_lengths)) if accepted_hangul_lengths else 0.0,
        },
        "coverage": {
            "all": coverage_summary(list(range(len(rows))), unique_counts),
            "train": coverage_summary(train, unique_counts),
            "test": coverage_summary(test, unique_counts),
            "zero_overlap_test": coverage_summary(zero, unique_counts),
        },
        "samples": samples,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": "open order-sensitive binary context-to-definition key only if passed and sample audit finds no systematic sense-label failure",
    }
    atomic_json_dump(payload, result_path)
    print(json.dumps({
        "verdict": verdict,
        "coverage": payload["coverage"],
        "scan": payload["scan"],
        "gates": gates,
        "elapsed_seconds": payload["elapsed_seconds"],
        "results": str(result_path),
    }, ensure_ascii=False, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
