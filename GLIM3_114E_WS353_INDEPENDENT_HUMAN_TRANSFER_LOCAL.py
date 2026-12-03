#!/usr/bin/env python3
"""GLIM3 114E: sealed independent Korean human-judgement transfer.

The compile stage is score blind.  It builds the frozen raw4 relation
signatures, freezes the raw4-valid rows and matched controls, and writes a
hashed artifact.  Only the score stage parses the WS-353 human score column.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import rankdata

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_114E_WS353_SCORE_BLIND_CONTROL_PREFLIGHT as control114e


CODE_VERSION = "GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER"
SELECTION_CHARS = 200_000_000
COLLISION_CHARS = 450_000_000
BOOTSTRAP_REPEATS = 4_000
BOOTSTRAP_SEED = 114_530_101
ALTERNATE_HASH_SEEDS = 8
EXPECTED_COLUMNS = ("word 1", "word 2", "kor_score")

DEFAULT_CORPUS = (
    Path("..")
    / "AI경진대회(챔피언)"
    / "한글AI말평대회"
    / "korean_corpus.txt"
)
DEFAULT_PAIRS = (
    Path("external_eval") / "korean_ws353" / "WS353_korean.csv"
)
DEFAULT_PREFLIGHT = Path("glim3_114e_ws353_score_blind_preflight.json")
DEFAULT_CONTROL_PREFLIGHT = Path(
    "glim3_114e_ws353_score_blind_control_preflight.json"
)
DEFAULT_CARD = Path("GLIM3_114E_WS353_독립인간평가_실험카드.md")
DEFAULT_COMPILED = Path(
    "glim3_114e_ws353_score_blind_compiled.json"
)
DEFAULT_COMPILED_SHA = Path(
    "glim3_114e_ws353_score_blind_compiled.sha256"
)
DEFAULT_RESULTS = Path(
    "glim3_114e_ws353_independent_human_transfer_results.json"
)

EXPECTED_SHA256 = {
    "pairs": "1a2d9048dfde1a63e864c59f292db42ebe62b63469900d08bb87b074cc96306e",
    "preflight": "9f8ba596b0857fbb0f6a8d0be8f57cbd611014ead6a36660175ba18eab173a43",
    "control_preflight": "48044e54e2cb9e4217247864d88082c3cca17e1978809fd415caa4cae34eab99",
    "card": "39ceb5131a36f60883217a7b2ba9675949db0767bf98fc1d2a1257faeb8b4233",
    "dependency_104a": "e96e1ed608202a4581ff0917278875bf00c6d951d055cbdaf6d2913b88806a0c",
    "dependency_104c": "60447869b6c5d9b1082120a057b9c2eb4229de331286b4601beddc14a58015f6",
    "dependency_114a": "43838a2ccc97bd8b32d4be71748d80a9cf41e2443f7b1f58f08d24c23474333b",
    "dependency_114c": "fccdda6e90c6320b85bd8fe941e4161285ee30e7c95e3631f57540f54aa89518",
    "parent_114c_results": "478942b5eac29da83818922223e243ad723f821473f9c724c7ec1f866dd2905f",
}
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sha256_text_chunked(text: str, chunk_chars: int = 1_000_000) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(text), chunk_chars):
        digest.update(text[start : start + chunk_chars].encode("utf-8"))
    return digest.hexdigest()


def assert_sha256(path: Path, expected: str, name: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise AssertionError(
            f"{name} SHA-256 drifted: {actual} != {expected}"
        )
    return actual


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def percentile_higher(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("empty percentile input")
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return float(ordered[index])


def decode_exact_address(address: bytes) -> str:
    if len(address) < 2:
        raise ValueError("truncated exact address")
    length = int.from_bytes(address[:2], "little")
    required_bits = length * a104.glim.TOTAL_BITS
    unpacked = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8),
        bitorder="little",
    )
    if len(unpacked) < required_bits:
        raise ValueError("truncated exact frame payload")
    characters: list[str] = []
    for start in range(0, required_bits, a104.glim.TOTAL_BITS):
        bits = "".join(
            "1" if bit else "0"
            for bit in unpacked[start : start + a104.glim.TOTAL_BITS]
        )
        characters.append(a104.glim.decode_syllable(bits))
    return "".join(characters)


def xnor_popcount(left: int, right: int) -> int:
    mask = (1 << c104.SIGNATURE_BITS) - 1
    return c104.SIGNATURE_BITS - ((left ^ right) & mask).bit_count()


def connected_component_rows(
    rows: list[dict[str, Any]],
) -> list[list[int]]:
    words = sorted(
        {str(row[side]) for row in rows for side in ("left", "right")}
    )
    word_to_id = {word: index for index, word in enumerate(words)}
    parent = list(range(len(words)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for row in rows:
        left = find(word_to_id[str(row["left"])])
        right = find(word_to_id[str(row["right"])])
        if left != right:
            parent[right] = left
    groups: dict[int, list[int]] = {}
    for row_index, row in enumerate(rows):
        root = find(word_to_id[str(row["left"])])
        groups.setdefault(root, []).append(row_index)
    return [
        groups[root]
        for root in sorted(
            groups,
            key=lambda key: (
                min(groups[key]),
                len(groups[key]),
            ),
        )
    ]


def build_control_mappings(
    rows: list[dict[str, Any]],
) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    cells = control114e.build_cells(rows)
    mappings: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while (
        len(mappings) < control114e.CONTROL_COUNT
        and attempts < control114e.CONTROL_COUNT * 100
    ):
        mapping = control114e.one_control(
            rows,
            cells,
            control114e.CONTROL_SEED
            + attempts * control114e.CONTROL_SEED_STRIDE,
        )
        attempts += 1
        if mapping in seen:
            continue
        seen.add(mapping)
        mappings.append(mapping)

    right_reference = sorted(str(row["right"]) for row in rows)
    fixed_points = 0
    shared_syllable_leaks = 0
    multiset_mismatches = 0
    max_length_bucket_delta = 0
    max_frequency_bin_delta = 0
    for mapping in mappings:
        multiset_mismatches += int(
            sorted(str(rows[column]["right"]) for column in mapping)
            != right_reference
        )
        for row_index, column in enumerate(mapping):
            source = rows[row_index]
            replacement = rows[column]
            fixed_points += int(
                str(source["right"]) == str(replacement["right"])
            )
            shared_syllable_leaks += int(
                not control114e.shared_syllable_disjoint(
                    str(source["left"]), str(replacement["right"])
                )
            )
            source_cell = control114e.base_cell(source)
            replacement_cell = control114e.base_cell(replacement)
            max_length_bucket_delta = max(
                max_length_bucket_delta,
                abs(source_cell[0] - replacement_cell[0]),
            )
            max_frequency_bin_delta = max(
                max_frequency_bin_delta,
                abs(source_cell[1] - replacement_cell[1]),
            )
    audit = {
        "cells": [
            {"key": list(cell), "rows": len(indices)}
            for cell, indices in cells.items()
        ],
        "controls": len(mappings),
        "attempts": attempts,
        "unique_mappings": len(seen),
        "fixed_right_word_points": fixed_points,
        "shared_syllable_leaks": shared_syllable_leaks,
        "right_endpoint_multiset_mismatches": multiset_mismatches,
        "maximum_length_bucket_delta": max_length_bucket_delta,
        "maximum_frequency_bin_delta": max_frequency_bin_delta,
        "mappings_sha256": canonical_json_sha256(mappings),
    }
    return mappings, audit


def build_frozen_selection(
    frequencies: Any,
    forced_words: list[str],
) -> dict[str, Any]:
    selected = a104.select_vocabulary(frequencies)
    forced_set = set(forced_words)
    selected = forced_words + [
        word for word in selected if word not in forced_set
    ]
    selected = selected[: a104.MAX_VOCAB]
    if len(selected) != a104.MAX_VOCAB:
        raise AssertionError("frozen vocabulary did not reach MAX_VOCAB")
    missing = [word for word in forced_words if word not in set(selected)]
    if missing:
        raise AssertionError(f"forced endpoints missing: {missing}")
    interner = a104.ExactWordInterner.build(selected)
    return {
        "frequencies": frequencies,
        "sealed_endpoints": forced_words,
        "selected_words": selected,
        "vocabulary_sha256": c114.ordered_vocabulary_sha256(interner),
    }


def source_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "pairs": Path(args.pairs).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "control_preflight": Path(args.control_preflight).resolve(),
        "card": Path(args.card).resolve(),
        "dependency_104a": Path(a104.__file__).resolve(),
        "dependency_104c": Path(c104.__file__).resolve(),
        "dependency_114a": Path(a114.__file__).resolve(),
        "dependency_114c": Path(c114.__file__).resolve(),
        "parent_114c_results": Path(
            "glim3_114c_raw4_gleom_relation_scale_results.json"
        ).resolve(),
    }


def verify_locked_sources(args: argparse.Namespace) -> dict[str, str]:
    paths = source_paths(args)
    hashes: dict[str, str] = {}
    for name, expected in EXPECTED_SHA256.items():
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = assert_sha256(path, expected, name)
    return hashes


def compile_score_blind(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    hashes = verify_locked_sources(args)
    preflight = json.loads(
        Path(args.preflight).read_text(encoding="utf-8")
    )
    control_preflight = json.loads(
        Path(args.control_preflight).read_text(encoding="utf-8")
    )
    if preflight["schema_audit"]["score_values_parsed"] != 0:
        raise AssertionError("preflight parsed human scores")
    if control_preflight["score_blind"]["human_score_values_read"] != 0:
        raise AssertionError("control preflight read human scores")
    primary_rows = list(control_preflight["selection"]["primary_rows"])
    if canonical_json_sha256(primary_rows) != control_preflight["selection"][
        "primary_rows_sha256"
    ]:
        raise AssertionError("primary score-blind rows drifted")

    corpus_path = Path(args.corpus).resolve()
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    print(f"[114E-DATA] reading selection prefix {SELECTION_CHARS:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        selection_text = source.read(SELECTION_CHARS)
    if len(selection_text) != SELECTION_CHARS:
        raise RuntimeError("corpus selection prefix is too short")
    selection_sha256 = sha256_text_chunked(selection_text)
    expected_prefix = preflight["source"]["corpus_prefix_utf8_sha256"]
    if selection_sha256 != expected_prefix:
        raise AssertionError(
            f"selection prefix drifted: {selection_sha256} != {expected_prefix}"
        )
    frequencies, selection_words, selection_boundaries = (
        a104.word_frequencies(selection_text)
    )
    del selection_text
    gc.collect()

    forced_words = sorted(
        {
            str(row[side])
            for row in primary_rows
            for side in ("left", "right")
        }
    )
    frequency_mismatches = 0
    for row in primary_rows:
        frequency_mismatches += int(
            frequencies[str(row["left"])]
            != int(row["left_count_first_200m"])
        )
        frequency_mismatches += int(
            frequencies[str(row["right"])]
            != int(row["right_count_first_200m"])
        )
    if frequency_mismatches:
        raise AssertionError(
            f"score-blind frequency manifest drift: {frequency_mismatches}"
        )

    frozen = build_frozen_selection(frequencies, forced_words)
    print(f"[114E-DATA] reading collision prefix {COLLISION_CHARS:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        collision_text = source.read(COLLISION_CHARS)
    if len(collision_text) != COLLISION_CHARS:
        raise RuntimeError("corpus collision prefix is too short")
    collision_sha256 = sha256_text_chunked(collision_text)

    interner, snapshot, graph_audit = c114.build_frozen_snapshot(
        collision_text,
        forced_words,
        frequencies,
        selection_words,
        selection_boundaries,
        frozen,
    )
    del collision_text, frequencies
    gc.collect()

    print("[114E-COMPILE] raw4 base signature")
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    base_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    del out_codes, in_codes, tie_codes

    valid_words = {
        word
        for word in forced_words
        if bool(base_context.valid[interner.word_to_id[word]])
    }
    scoreable_rows = [
        row
        for row in primary_rows
        if str(row["left"]) in valid_words
        and str(row["right"]) in valid_words
    ]
    scoreable_endpoints = sorted(
        {
            str(row[side])
            for row in scoreable_rows
            for side in ("left", "right")
        }
    )
    component_rows = connected_component_rows(scoreable_rows)
    mappings, control_audit = build_control_mappings(scoreable_rows)

    packed_by_seed: dict[str, list[str]] = {}

    def retain_context(name: str, context: Any) -> None:
        packed_by_seed[name] = [
            format(
                int(context.packed[interner.word_to_id[word]]),
                "064x",
            )
            for word in scoreable_endpoints
        ]

    retain_context("base", base_context)
    packed_xnor_mismatches = 0
    for row in scoreable_rows:
        left_id = interner.word_to_id[str(row["left"])]
        right_id = interner.word_to_id[str(row["right"])]
        scalar = int(
            np.count_nonzero(
                base_context.signatures[left_id]
                == base_context.signatures[right_id]
            )
        )
        packed = xnor_popcount(
            int(base_context.packed[left_id]),
            int(base_context.packed[right_id]),
        )
        packed_xnor_mismatches += int(scalar != packed)

    print(f"[114E-COMPILE] alternate hashes={ALTERNATE_HASH_SEEDS}")
    for alternate in range(ALTERNATE_HASH_SEEDS):
        out_codes, in_codes, tie_codes = a114.code_triplet(
            interner, alternate
        )
        context = a114.build_compiled_context(
            snapshot, out_codes, in_codes, tie_codes, "raw"
        )
        retain_context(f"alt_{alternate}", context)
        del out_codes, in_codes, tie_codes, context
        gc.collect()

    inverse_decode_mismatches = 0
    inverse_examples: list[dict[str, str]] = []
    for word, address in zip(interner.words, interner.addresses):
        decoded = decode_exact_address(address)
        if decoded != word:
            inverse_decode_mismatches += 1
            if len(inverse_examples) < 8:
                inverse_examples.append(
                    {"word": word, "decoded": decoded}
                )

    compile_gates = {
        "scoreable_pairs_ge_256": len(scoreable_rows) >= 256,
        "scoreable_endpoints_ge_320": len(scoreable_endpoints) >= 320,
        "components_ge_50": len(component_rows) >= 50,
        "controls_64_unique": (
            control_audit["controls"] == 64
            and control_audit["unique_mappings"] == 64
        ),
        "fixed_points_zero": (
            control_audit["fixed_right_word_points"] == 0
        ),
        "shared_syllable_leaks_zero": (
            control_audit["shared_syllable_leaks"] == 0
        ),
        "right_multiset_mismatch_zero": (
            control_audit["right_endpoint_multiset_mismatches"] == 0
        ),
        "length_bucket_delta_zero": (
            control_audit["maximum_length_bucket_delta"] == 0
        ),
        "frequency_bin_delta_le_1": (
            control_audit["maximum_frequency_bin_delta"] <= 1
        ),
        "address_collision_zero": graph_audit["address_collisions"] == 0,
        "inverse_decode_mismatch_zero": inverse_decode_mismatches == 0,
        "packed_xnor_mismatch_zero": packed_xnor_mismatches == 0,
        "row_max_le_16": graph_audit["row_max"] <= 16,
    }
    compile_gates["passed"] = all(compile_gates.values())

    artifact = {
        "code_version": CODE_VERSION,
        "stage": "SCORE_BLIND_COMPILE",
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
            "corpus_bytes": corpus_path.stat().st_size,
            "selection_prefix_utf8_sha256": selection_sha256,
            "collision_prefix_utf8_sha256": collision_sha256,
        },
        "configuration": {
            "selection_chars": SELECTION_CHARS,
            "collision_chars": COLLISION_CHARS,
            "vocabulary": a104.MAX_VOCAB,
            "top_k_per_direction": a104.TOP_K,
            "minimum_exact_edge_count": c104.MIN_EXACT_EDGE_COUNT,
            "minimum_raw4_features": c104.MIN_PPMI_FEATURES,
            "raw4_max_weight": c104.PPMI_MAX_WEIGHT,
            "signature_bits": c104.SIGNATURE_BITS,
            "alternate_hash_seeds": ALTERNATE_HASH_SEEDS,
            "control_count": control114e.CONTROL_COUNT,
        },
        "score_blind_selection": {
            "preflight_primary_pairs": len(primary_rows),
            "preflight_primary_endpoints": len(forced_words),
            "raw4_valid_endpoints": len(valid_words),
            "scoreable_pairs": len(scoreable_rows),
            "scoreable_endpoints": len(scoreable_endpoints),
            "scoreable_rows": scoreable_rows,
            "scoreable_rows_sha256": canonical_json_sha256(
                scoreable_rows
            ),
            "component_rows": component_rows,
            "components": len(component_rows),
            "component_pair_sizes": sorted(
                (len(group) for group in component_rows), reverse=True
            ),
        },
        "control_audit": {
            **control_audit,
            "mappings": [list(mapping) for mapping in mappings],
        },
        "compiled_signatures": {
            "endpoint_order": scoreable_endpoints,
            "endpoint_order_sha256": canonical_json_sha256(
                scoreable_endpoints
            ),
            "packed_hex_by_seed": packed_by_seed,
            "packed_hex_sha256": canonical_json_sha256(
                packed_by_seed
            ),
        },
        "graph": graph_audit,
        "integrity": {
            "frequency_manifest_mismatches": frequency_mismatches,
            "inverse_decode_mismatches": inverse_decode_mismatches,
            "inverse_decode_examples": inverse_examples,
            "exact_address_collisions": graph_audit[
                "address_collisions"
            ],
            "packed_xnor_mismatches": packed_xnor_mismatches,
        },
        "efficiency": {
            "storage_order": "O(V*K)",
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "runtime_similarity": "packed XNOR + popcount over 256 bits",
            "offline_float_evaluator_in_compile": False,
        },
        "human_score_audit": {
            "score_column_opened": False,
            "score_values_parsed": 0,
            "score_distribution_inspected": False,
        },
        "gates": compile_gates,
        "elapsed_seconds": time.time() - started,
    }
    compiled_path = Path(args.compiled).resolve()
    compiled_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    compiled_sha = sha256_file(compiled_path)
    Path(args.compiled_sha).resolve().write_text(
        compiled_sha + "\n", encoding="ascii"
    )
    print(
        f"[114E-SCORE-BLIND] pairs={len(scoreable_rows)} "
        f"endpoints={len(scoreable_endpoints)} "
        f"components={len(component_rows)} "
        f"controls={control_audit['controls']} "
        f"pass={compile_gates['passed']}"
    )
    print(f"[114E-SCORE-BLIND] artifact_sha256={compiled_sha}")
    return artifact


def read_human_scores(path: Path) -> tuple[dict[int, Decimal], dict[str, Any]]:
    scores: dict[int, Decimal] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = tuple(reader.fieldnames or ())
        if columns != EXPECTED_COLUMNS:
            raise AssertionError("WS353 columns drifted")
        for row_id, row in enumerate(reader, start=1):
            raw = (row["kor_score"] or "").strip()
            try:
                score = Decimal(raw)
            except InvalidOperation as error:
                raise ValueError(
                    f"invalid human score at row {row_id}: {raw!r}"
                ) from error
            if not score.is_finite():
                raise ValueError(f"non-finite human score at row {row_id}")
            scores[row_id] = score
    return scores, {
        "rows_parsed": len(scores),
        "minimum": str(min(scores.values())),
        "maximum": str(max(scores.values())),
        "unique_values": len(set(scores.values())),
    }


def spearman_rows(
    score_matrix: np.ndarray,
    human_scores: np.ndarray,
) -> np.ndarray:
    if score_matrix.ndim != 2 or human_scores.ndim != 1:
        raise ValueError("invalid Spearman input rank")
    if score_matrix.shape[1] != human_scores.shape[0]:
        raise ValueError("Spearman row width mismatch")
    score_ranks = rankdata(score_matrix, axis=1, method="average")
    human_ranks = rankdata(human_scores, method="average")
    score_centered = score_ranks - score_ranks.mean(axis=1, keepdims=True)
    human_centered = human_ranks - human_ranks.mean()
    numerator = score_centered @ human_centered
    denominator = np.sqrt(
        np.sum(score_centered * score_centered, axis=1)
        * np.sum(human_centered * human_centered)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(score_matrix.shape[0], np.nan, dtype=np.float64),
        where=denominator != 0,
    )


def score_matrix_for_seed(
    rows: list[dict[str, Any]],
    mappings: list[list[int]],
    endpoint_to_packed: dict[str, int],
) -> np.ndarray:
    matrix = np.empty(
        (1 + len(mappings), len(rows)), dtype=np.int16
    )
    for row_index, row in enumerate(rows):
        left = endpoint_to_packed[str(row["left"])]
        right = endpoint_to_packed[str(row["right"])]
        matrix[0, row_index] = xnor_popcount(left, right)
    for control_index, mapping in enumerate(mappings, start=1):
        for row_index, column in enumerate(mapping):
            left = endpoint_to_packed[str(rows[row_index]["left"])]
            right = endpoint_to_packed[str(rows[column]["right"])]
            matrix[control_index, row_index] = xnor_popcount(
                left, right
            )
    return matrix


def evaluate_seed(
    matrix: np.ndarray,
    human_scores: np.ndarray,
) -> dict[str, Any]:
    rhos = spearman_rows(matrix, human_scores)
    if np.any(~np.isfinite(rhos)):
        raise RuntimeError("non-finite Spearman correlation")
    control_values = [float(value) for value in rhos[1:]]
    control_p95 = percentile_higher(control_values, 0.95)
    return {
        "rho_raw4": float(rhos[0]),
        "rho_controls": control_values,
        "rho_control_p95": control_p95,
        "rho_control_max": max(control_values),
        "rho_gap": float(rhos[0]) - control_p95,
    }


def bootstrap_gap(
    matrix: np.ndarray,
    human_scores: np.ndarray,
    component_rows: list[list[int]],
) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    component_count = len(component_rows)
    arrays = [np.asarray(group, dtype=np.int32) for group in component_rows]
    for repeat in range(BOOTSTRAP_REPEATS):
        sampled_groups = rng.integers(
            0, component_count, size=component_count
        )
        sampled_rows = np.concatenate(
            [arrays[index] for index in sampled_groups]
        )
        rhos = spearman_rows(
            matrix[:, sampled_rows],
            human_scores[sampled_rows],
        )
        if np.any(~np.isfinite(rhos)):
            gaps[repeat] = np.nan
            continue
        gaps[repeat] = float(rhos[0]) - percentile_higher(
            [float(value) for value in rhos[1:]], 0.95
        )
    finite = gaps[np.isfinite(gaps)]
    if len(finite) < int(0.99 * BOOTSTRAP_REPEATS):
        raise RuntimeError("too many non-finite component bootstraps")
    return {
        "components": component_count,
        "samples": BOOTSTRAP_REPEATS,
        "finite_samples": len(finite),
        "mean": float(np.mean(finite)),
        "ci95_low": float(np.quantile(finite, 0.025)),
        "ci95_high": float(np.quantile(finite, 0.975)),
    }


def physical_frame_similarity(left: str, right: str) -> float:
    left_frames = [a104.glim.encode_syllable(char) for char in left]
    right_frames = [a104.glim.encode_syllable(char) for char in right]
    matched = 0
    for left_frame, right_frame in zip(left_frames, right_frames):
        matched += sum(
            left_bit == right_bit
            for left_bit, right_bit in zip(left_frame, right_frame)
        )
    denominator = (
        max(len(left_frames), len(right_frames)) * a104.glim.TOTAL_BITS
    )
    return matched / denominator


def score_compiled(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    hashes = verify_locked_sources(args)
    compiled_path = Path(args.compiled).resolve()
    sha_path = Path(args.compiled_sha).resolve()
    if not compiled_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError("score-blind compiled artifact is missing")
    expected_compiled_sha = sha_path.read_text(encoding="ascii").strip()
    actual_compiled_sha = sha256_file(compiled_path)
    if actual_compiled_sha != expected_compiled_sha:
        raise AssertionError("score-blind compiled artifact SHA drifted")
    artifact = json.loads(compiled_path.read_text(encoding="utf-8"))
    if not artifact["gates"]["passed"]:
        raise RuntimeError(
            "score-blind compile gates failed; human scores remain unopened"
        )
    if artifact["human_score_audit"]["score_values_parsed"] != 0:
        raise AssertionError("compiled artifact is not score blind")

    # The human score column is opened only after every source, compile gate,
    # scoreable row, control mapping, and packed signature is frozen above.
    human_by_row, score_audit = read_human_scores(
        Path(args.pairs).resolve()
    )
    rows = artifact["score_blind_selection"]["scoreable_rows"]
    human_scores = np.asarray(
        [float(human_by_row[int(row["row_id"])]) for row in rows],
        dtype=np.float64,
    )
    endpoint_order = artifact["compiled_signatures"]["endpoint_order"]
    mappings = artifact["control_audit"]["mappings"]
    packed_hex = artifact["compiled_signatures"]["packed_hex_by_seed"]

    matrices: dict[str, np.ndarray] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    for seed_name, packed_rows in packed_hex.items():
        endpoint_to_packed = {
            word: int(value, 16)
            for word, value in zip(endpoint_order, packed_rows)
        }
        matrix = score_matrix_for_seed(
            rows, mappings, endpoint_to_packed
        )
        matrices[seed_name] = matrix
        evaluations[seed_name] = evaluate_seed(matrix, human_scores)

    primary = evaluations["base"]
    bootstrap = bootstrap_gap(
        matrices["base"],
        human_scores,
        artifact["score_blind_selection"]["component_rows"],
    )
    alternate = [
        {
            "seed": seed,
            **{
                key: value
                for key, value in evaluations[f"alt_{seed}"].items()
                if key != "rho_controls"
            },
        }
        for seed in range(ALTERNATE_HASH_SEEDS)
    ]
    alternate_gaps = [float(row["rho_gap"]) for row in alternate]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    physical_scores = np.asarray(
        [
            physical_frame_similarity(
                str(row["left"]), str(row["right"])
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    physical_rho = float(
        spearman_rows(
            physical_scores.reshape(1, -1), human_scores
        )[0]
    )

    gates = {
        "scoreable_pairs_ge_256": len(rows) >= 256,
        "scoreable_endpoints_ge_320": len(endpoint_order) >= 320,
        "components_ge_50": artifact[
            "score_blind_selection"
        ]["components"]
        >= 50,
        "rho_raw4_ge_0100": float(primary["rho_raw4"]) >= 0.100,
        "rho_gap_ge_0050": float(primary["rho_gap"]) >= 0.050,
        "component_bootstrap_ci95_low_gt_zero": (
            float(bootstrap["ci95_low"]) > 0
        ),
        "alternate_positive_ge_6_of_8": alternate_positive >= 6,
        "alternate_median_gap_ge_0030": alternate_median >= 0.030,
        "controls_64_exact_and_clean": (
            artifact["control_audit"]["controls"] == 64
            and artifact["control_audit"]["unique_mappings"] == 64
            and artifact["control_audit"]["fixed_right_word_points"] == 0
            and artifact["control_audit"]["shared_syllable_leaks"] == 0
            and artifact["control_audit"][
                "right_endpoint_multiset_mismatches"
            ]
            == 0
        ),
        "exact_address_collision_zero": artifact["integrity"][
            "exact_address_collisions"
        ]
        == 0,
        "inverse_decode_mismatch_zero": artifact["integrity"][
            "inverse_decode_mismatches"
        ]
        == 0,
        "packed_xnor_mismatch_zero": artifact["integrity"][
            "packed_xnor_mismatches"
        ]
        == 0,
        "row_max_le_16": artifact["graph"]["row_max"] <= 16,
        "v2_table_entries_zero": artifact["efficiency"][
            "vocabulary_pair_table_entries"
        ]
        == 0,
        "no_learned_float_backward_optimizer_or_persistent_addition": (
            artifact["efficiency"]["learned_float_parameters"] == 0
            and artifact["efficiency"]["backward_calls"] == 0
            and artifact["efficiency"]["optimizer_steps"] == 0
            and not artifact["efficiency"][
                "persistent_hidden_or_logit_addition"
            ]
        ),
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "RAW4_WS353_INDEPENDENT_HUMAN_TRANSFER_PASS"
        if gates["passed"]
        else "RAW4_WS353_INDEPENDENT_HUMAN_TRANSFER_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Independent human lexical-judgement transfer only. This does "
            "not establish contextual event extraction, free-generation "
            "improvement, 101 coupling, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "compiled": str(compiled_path),
            "compiled_sha256": actual_compiled_sha,
        },
        "configuration": artifact["configuration"],
        "selection": {
            "scoreable_pairs": len(rows),
            "scoreable_endpoints": len(endpoint_order),
            "components": artifact[
                "score_blind_selection"
            ]["components"],
            "scoreable_rows_sha256": artifact[
                "score_blind_selection"
            ]["scoreable_rows_sha256"],
            "control_mappings_sha256": artifact["control_audit"][
                "mappings_sha256"
            ],
        },
        "human_score_audit": {
            **score_audit,
            "opened_after_compiled_artifact_hash_verified": True,
            "score_values_used_for_selection_or_controls": 0,
        },
        "semantic": {
            "primary": primary,
            "component_bootstrap_vs_control_p95": bootstrap,
            "alternate_hashes": alternate,
            "alternate_positive_seeds": alternate_positive,
            "alternate_gap_median": alternate_median,
            "physical_frame_xnor_rho_diagnostic": physical_rho,
        },
        "control_audit": {
            key: value
            for key, value in artifact["control_audit"].items()
            if key != "mappings"
        },
        "graph": artifact["graph"],
        "integrity": artifact["integrity"],
        "efficiency": {
            **artifact["efficiency"],
            "offline_float_evaluator": (
                "Spearman and component bootstrap only; not GLIM runtime"
            ),
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[114E-VERDICT] {verdict} "
        f"rho={primary['rho_raw4']:+.6f} "
        f"control_p95={primary['rho_control_p95']:+.6f} "
        f"gap={primary['rho_gap']:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={alternate_positive}/{ALTERNATE_HASH_SEEDS} "
        f"alt_median={alternate_median:+.6f}"
    )
    return result


def self_test() -> dict[str, Any]:
    address = a104.exact_word_address("한글")
    if decode_exact_address(address) != "한글":
        raise AssertionError("exact address inverse decode self-test failed")
    if xnor_popcount(0, 0) != c104.SIGNATURE_BITS:
        raise AssertionError("packed XNOR identity self-test failed")
    matrix = np.asarray([[1, 2, 3], [3, 2, 1]], dtype=np.int16)
    human = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    rho = spearman_rows(matrix, human)
    if not np.allclose(rho, np.asarray([1.0, -1.0])):
        raise AssertionError("Spearman self-test failed")
    return {
        "inverse_decode": True,
        "packed_xnor": True,
        "spearman": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("full", "compile", "score"),
        default="full",
    )
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument(
        "--control-preflight",
        default=str(DEFAULT_CONTROL_PREFLIGHT),
    )
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--compiled", default=str(DEFAULT_COMPILED))
    parser.add_argument(
        "--compiled-sha", default=str(DEFAULT_COMPILED_SHA)
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    verification = self_test()
    print(f"[114E-SELF-TEST] {verification}")
    if args.self_test:
        return
    if args.mode in {"full", "compile"}:
        compiled = compile_score_blind(args)
        if not compiled["gates"]["passed"]:
            print(
                "[114E-STOP] score-blind compile gate failed; "
                "human scores were not opened"
            )
            return
    if args.mode in {"full", "score"}:
        score_compiled(args)


if __name__ == "__main__":
    main()
