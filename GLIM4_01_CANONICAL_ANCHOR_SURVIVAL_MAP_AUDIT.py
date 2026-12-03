#!/usr/bin/env python3
"""Measure single-candidate causal survival for each canonical GLIM word suffix key."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_AUDIT as echo
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_STRUCTURAL_EPISODE_POINTER_AUDIT as pointer
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = pointer.CACHE
DESIGN = ROOT / "GLIM4_01_CANONICAL_ANCHOR_SURVIVAL_MAP_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CANONICAL_ANCHOR_SURVIVAL_MAP_500K.json"
TRAIN_SLICE = (10_000_000, 10_500_000)
MEMORY_BITS = 262_144
SURVIVAL_CAP = 256
SEED = 40_101_706
KEY_NAMES = (
    "CJ_LAST1", "JJ_LAST1", "CO_LAST1",
    "CJ_LAST2", "JJ_LAST2", "CO_LAST2",
    "CJ_LAST3", "JJ_LAST3", "CO_LAST3",
)


@njit(cache=True)
def encode_bits(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    total = 0
    for raw_token in ids:
        total += int(lengths[int(raw_token)])
    bits = np.empty(total, dtype=np.uint8)
    starts = np.empty(len(ids) + 1, dtype=np.int64)
    starts[0] = 0
    cursor = 0
    for character, raw_token in enumerate(ids):
        token = int(raw_token)
        code = codes[token]
        width = int(lengths[token])
        for shift in range(width - 1, -1, -1):
            bits[cursor] = np.uint8((code >> np.uint64(shift)) & np.uint64(1))
            cursor += 1
        starts[character + 1] = cursor
    return bits, starts


@njit(cache=True)
def common_survival(bits: np.ndarray, current: int, source: int, cap: int) -> int:
    maximum = min(cap, len(bits) - current, len(bits) - source)
    survived = 0
    while survived < maximum and bits[current + survived] == bits[source + survived]:
        survived += 1
    return survived


def run_arm(
    name: str,
    ids: np.ndarray,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, widths = hcpi.component_parts(codes, lengths)
    bits, starts = encode_bits(ids, codes, lengths)
    words = echo.build_words(ids, chars, codes, lengths, payloads, widths, starts)
    cache = pointer.AnchorCache()
    queries = np.zeros(len(KEY_NAMES), dtype=np.int64)
    survival_sum = np.zeros(len(KEY_NAMES), dtype=np.int64)
    useful_sum = np.zeros(len(KEY_NAMES), dtype=np.int64)
    thresholds = np.zeros((len(KEY_NAMES), 4), dtype=np.int64)
    exact_excluded = np.zeros(len(KEY_NAMES), dtype=np.int64)
    minimum_gap = MEMORY_BITS + 1
    maximum_gap = 0

    for index, current in enumerate(words):
        if index >= 2:
            cache.add(words[index - 2], words[index - 1])
        if index < 1:
            continue
        context = words[index - 1]
        for key_index, key in enumerate(context.canonical_keys):
            rows = cache._recent(cache.canonical_index, key, current.bit_start)
            chosen = None
            for record in rows:
                if record.context_exact == context.exact_key:
                    exact_excluded[key_index] += 1
                    continue
                chosen = record
                break
            if chosen is None:
                continue
            gap = current.bit_start - chosen.successor_bit_start
            if gap < pointer.MINIMUM_SOURCE_GAP_BITS or gap > MEMORY_BITS:
                continue
            survived = common_survival(bits, current.bit_start, chosen.successor_bit_start, SURVIVAL_CAP)
            queries[key_index] += 1
            survival_sum[key_index] += survived
            useful_sum[key_index] += max(0, survived - pointer.MINIMUM_MATCH_BITS)
            minimum_gap = min(minimum_gap, gap)
            maximum_gap = max(maximum_gap, gap)
            for threshold_index, threshold in enumerate((8, 16, 32, 64)):
                if survived >= threshold:
                    thresholds[key_index, threshold_index] += 1

    rows = {}
    for index, key_name in enumerate(KEY_NAMES):
        count = int(queries[index])
        rows[key_name] = {
            "queries": count,
            "mean_survival_bits": float(survival_sum[index] / max(count, 1)),
            "useful_bits_after_8_per_query": float(useful_sum[index] / max(count, 1)),
            "survival_rate_ge_8": float(thresholds[index, 0] / max(count, 1)),
            "survival_rate_ge_16": float(thresholds[index, 1] / max(count, 1)),
            "survival_rate_ge_32": float(thresholds[index, 2] / max(count, 1)),
            "survival_rate_ge_64": float(thresholds[index, 3] / max(count, 1)),
            "exact_context_candidates_excluded": int(exact_excluded[index]),
        }
    return {
        "arm": name,
        "keys": rows,
        "words": len(words),
        "stream_bits": len(bits),
        "minimum_source_gap_bits": 0 if minimum_gap > MEMORY_BITS else minimum_gap,
        "maximum_source_gap_bits": maximum_gap,
        "cache": cache.audit(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    ids = all_train[TRAIN_SLICE[0]:TRAIN_SLICE[1]]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:TRAIN_SLICE[0]], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        print(f"[CASM-{name}] single-candidate structural survival", flush=True)
        arms[name] = run_arm(name, ids, chars, codes, lengths)
    comparisons = {}
    surviving_keys = []
    for key in KEY_NAMES:
        true = arms["TRUE"]["keys"][key]
        shuffle = arms["SHUFFLE"]["keys"][key]
        token = arms["TOKEN"]["keys"][key]
        row = {
            "true_minus_shuffle_useful_bits_per_query": (
                true["useful_bits_after_8_per_query"] - shuffle["useful_bits_after_8_per_query"]
            ),
            "true_minus_token_useful_bits_per_query": (
                true["useful_bits_after_8_per_query"] - token["useful_bits_after_8_per_query"]
            ),
            "true_minus_shuffle_survival8_rate": (
                true["survival_rate_ge_8"] - shuffle["survival_rate_ge_8"]
            ),
            "true_minus_token_survival8_rate": (
                true["survival_rate_ge_8"] - token["survival_rate_ge_8"]
            ),
        }
        row["true_beats_both_on_useful_bits"] = (
            row["true_minus_shuffle_useful_bits_per_query"] > 0.0
            and row["true_minus_token_useful_bits_per_query"] > 0.0
        )
        if row["true_beats_both_on_useful_bits"]:
            surviving_keys.append(key)
        comparisons[key] = row
    verdict = "STRUCTURAL_KEYS_EXIST_FOR_NEXT_ALGORITHM" if surviving_keys else "CLOSE_WORD_SUFFIX_ANCHOR_AXIS"
    result = {
        "schema": "GLIM4_01_CANONICAL_ANCHOR_SURVIVAL_MAP_V1",
        "verdict": verdict,
        "configuration": {
            "train_slice": list(TRAIN_SLICE),
            "memory_bits": MEMORY_BITS,
            "cache_records": pointer.CACHE_RECORDS,
            "max_scan_per_key": pointer.MAX_SCAN_PER_KEY,
            "single_candidate_per_key": True,
            "survival_cap_bits": SURVIVAL_CAP,
            "maturity_bits": pointer.MINIMUM_MATCH_BITS,
            "key_names": list(KEY_NAMES),
        },
        "arms": arms,
        "comparisons": comparisons,
        "surviving_keys": surviving_keys,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "diagnostic_ids_sha256": provenance.array_sha256(ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict} keys={surviving_keys}", flush=True)


if __name__ == "__main__":
    main()

