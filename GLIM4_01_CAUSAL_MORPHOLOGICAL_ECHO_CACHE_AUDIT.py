#!/usr/bin/env python3
"""Bounded GLIM word-path echo cache with canonical morphological fallback."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_AUDIT as edit
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
DESIGN = ROOT / "GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_10M.json"
TRAIN_CHARS = 10_000_000
TABLE_BITS = 25
CALIBRATION_SLICE = (1_100_000, 1_200_000)
TEST_SLICE = (1_200_000, 1_400_000)
WARMUP_CHARS = 100_000
CACHE_RECORDS = 4_096
MAX_SCAN_PER_KEY = 8
TOP_K = 4
MINIMUM_SOURCE_GAP_BITS = 64
CANONICAL_LANES = 3
CANONICAL_HORIZONS = (1, 2, 3)
MINIMUM_CANONICAL_KEY_MATCHES = 2
MINIMUM_CANONICAL_CONTEXTS = 2
MINIMUM_EXACT_SUPPORT = 2
ALPHAS = np.asarray((0.0, 0.125, 0.25, 0.5, 1.0), dtype=np.float64)
SEED = 40_101_703


@dataclass(slots=True)
class WordFrame:
    character_start: int
    character_end: int
    bit_start: int
    bit_end: int
    raw: int
    length: int
    exact_key: tuple[int, int]
    canonical_keys: tuple[tuple[Any, ...], ...]


@dataclass(slots=True)
class EchoRecord:
    record_id: int
    context_exact: tuple[int, int]
    context_canonical: tuple[tuple[Any, ...], ...]
    successor_raw: int
    successor_length: int
    successor_end_bit: int


def field_atom(payloads: np.ndarray, widths: np.ndarray, token: int, role: int) -> int:
    return (int(widths[token, role]) << 32) | int(payloads[token, role])


def canonical_suffix_keys(
    tokens: list[int],
    payloads: np.ndarray,
    widths: np.ndarray,
) -> tuple[tuple[Any, ...], ...]:
    per_character: list[tuple[int, int, int]] = []
    for token in tokens:
        cho = field_atom(payloads, widths, token, 0)
        jung = field_atom(payloads, widths, token, 1)
        jong = field_atom(payloads, widths, token, 2)
        per_character.append(((cho << 40) | jung, (jung << 40) | jong, (cho << 40) | jong))
    keys: list[tuple[Any, ...]] = []
    for horizon in CANONICAL_HORIZONS:
        if len(per_character) < horizon:
            continue
        suffix = per_character[-horizon:]
        for lane in range(CANONICAL_LANES):
            keys.append((lane, horizon, tuple(row[lane] for row in suffix)))
    return tuple(keys)


def build_words(
    ids: np.ndarray,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    widths: np.ndarray,
    character_starts: np.ndarray,
) -> list[WordFrame]:
    words: list[WordFrame] = []
    token_buffer: list[int] = []
    first_character = 0

    def flush(end_character: int) -> None:
        nonlocal token_buffer, first_character
        if not token_buffer:
            return
        raw = 0
        total_length = 0
        for token in token_buffer:
            width = int(lengths[token])
            raw = (raw << width) | int(codes[token])
            total_length += width
        words.append(WordFrame(
            character_start=first_character,
            character_end=end_character,
            bit_start=int(character_starts[first_character]),
            bit_end=int(character_starts[end_character]),
            raw=raw,
            length=total_length,
            exact_key=(raw, total_length),
            canonical_keys=canonical_suffix_keys(token_buffer, payloads, widths),
        ))
        token_buffer = []

    for character, raw_token in enumerate(ids):
        token = int(raw_token)
        if g713.g712.is_hangul(chars[token]):
            if not token_buffer:
                first_character = character
            token_buffer.append(token)
        else:
            flush(character)
    flush(len(ids))
    return words


def compatible_successor(record: EchoRecord, current: WordFrame, prefix_length: int) -> bool:
    if record.successor_length <= prefix_length:
        return False
    if prefix_length == 0:
        return True
    candidate_prefix = record.successor_raw >> (record.successor_length - prefix_length)
    current_prefix = current.raw >> (current.length - prefix_length)
    return candidate_prefix == current_prefix


def successor_bit(record: EchoRecord, prefix_length: int) -> int:
    return (record.successor_raw >> (record.successor_length - 1 - prefix_length)) & 1


def vote_logit(rows: list[tuple[EchoRecord, int]], prefix_length: int) -> float:
    one = 0.5
    zero = 0.5
    for record, weight in rows:
        if successor_bit(record, prefix_length):
            one += weight
        else:
            zero += weight
    return math.log(one / zero)


class EchoCache:
    def __init__(self) -> None:
        self.next_id = 0
        self.order: deque[int] = deque()
        self.records: dict[int, EchoRecord] = {}
        self.exact_index: dict[tuple[int, int], deque[int]] = defaultdict(deque)
        self.canonical_index: dict[tuple[Any, ...], deque[int]] = defaultdict(deque)

    def _clean_index(self, index: dict[Any, deque[int]], key: Any) -> None:
        row = index.get(key)
        if row is None:
            return
        while row and row[0] not in self.records:
            row.popleft()
        if not row:
            del index[key]

    def _evict(self) -> None:
        while len(self.order) > CACHE_RECORDS:
            record_id = self.order.popleft()
            record = self.records.pop(record_id)
            self._clean_index(self.exact_index, record.context_exact)
            for key in record.context_canonical:
                self._clean_index(self.canonical_index, key)

    def add(self, context: WordFrame, successor: WordFrame) -> None:
        record_id = self.next_id
        self.next_id += 1
        record = EchoRecord(
            record_id=record_id,
            context_exact=context.exact_key,
            context_canonical=context.canonical_keys,
            successor_raw=successor.raw,
            successor_length=successor.length,
            successor_end_bit=successor.bit_end,
        )
        self.records[record_id] = record
        self.order.append(record_id)
        self.exact_index[record.context_exact].append(record_id)
        for key in record.context_canonical:
            self.canonical_index[key].append(record_id)
        self._evict()

    def _recent(
        self,
        index: dict[Any, deque[int]],
        key: Any,
        current_bit_start: int,
    ) -> list[EchoRecord]:
        row = index.get(key)
        if row is None:
            return []
        output: list[EchoRecord] = []
        checked = 0
        for record_id in reversed(row):
            record = self.records.get(record_id)
            if record is None:
                continue
            checked += 1
            if checked > MAX_SCAN_PER_KEY:
                break
            if current_bit_start - record.successor_end_bit < MINIMUM_SOURCE_GAP_BITS:
                continue
            output.append(record)
        return output

    def candidates(
        self,
        context: WordFrame,
        current: WordFrame,
    ) -> tuple[list[EchoRecord], list[tuple[EchoRecord, int]], int]:
        exact = self._recent(self.exact_index, context.exact_key, current.bit_start)
        canonical_scores: dict[int, int] = {}
        maximum_reads = 0
        for key in context.canonical_keys:
            rows = self._recent(self.canonical_index, key, current.bit_start)
            maximum_reads += len(rows)
            for record in rows:
                if record.context_exact == context.exact_key:
                    continue
                canonical_scores[record.record_id] = canonical_scores.get(record.record_id, 0) + 1
        canonical = [
            (self.records[record_id], score)
            for record_id, score in canonical_scores.items()
            if score >= MINIMUM_CANONICAL_KEY_MATCHES
        ]
        canonical.sort(key=lambda row: (row[1], row[0].record_id), reverse=True)
        return exact, canonical, len(exact) + maximum_reads

    def audit(self) -> dict[str, int]:
        exact_refs = sum(len(row) for row in self.exact_index.values())
        canonical_refs = sum(len(row) for row in self.canonical_index.values())
        return {
            "records": len(self.records),
            "record_cap": CACHE_RECORDS,
            "exact_keys": len(self.exact_index),
            "canonical_keys": len(self.canonical_index),
            "exact_index_references": exact_refs,
            "canonical_index_references": canonical_refs,
        }


def score_grid(
    bits: np.ndarray,
    base_probability: np.ndarray,
    residual: np.ndarray,
    characters: int,
) -> np.ndarray:
    base_logit = edit.logit(base_probability)
    return np.asarray([
        edit.loss_bits(bits, base_logit + float(alpha) * residual).sum() / characters
        for alpha in ALPHAS
    ], dtype=np.float64)


def evaluate_slice(
    all_val: np.ndarray,
    score_slice: tuple[int, int],
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    widths: np.ndarray,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    region_start = score_slice[0] - WARMUP_CHARS
    if region_start < 0:
        raise ValueError("warmup slice underflow")
    region = all_val[region_start:score_slice[1]]
    scored_characters = score_slice[1] - score_slice[0]
    score_character_start = WARMUP_CHARS
    score_character_end = len(region)
    bits, base_probability, character_starts = core.encode_with_base_probability(
        region, codes, lengths, *base_arrays, base_stats,
    )
    words = build_words(
        region, chars, codes, lengths, payloads, widths, character_starts,
    )
    score_bit_start = int(character_starts[score_character_start])
    score_bit_end = int(character_starts[score_character_end])
    exact_residual = np.zeros(len(bits), dtype=np.float32)
    full_residual = np.zeros(len(bits), dtype=np.float32)
    cache = EchoCache()
    exact_active = 0
    canonical_active = 0
    exact_candidate_sum = 0
    canonical_candidate_sum = 0
    candidate_reads = 0
    predicted_word_bits = 0
    minimum_gap = sys.maxsize
    maximum_cache_records = 0

    for index, current in enumerate(words):
        if index >= 2:
            cache.add(words[index - 2], words[index - 1])
            maximum_cache_records = max(maximum_cache_records, len(cache.records))
        if index < 1:
            continue
        context = words[index - 1]
        exact_candidates, canonical_candidates, reads = cache.candidates(context, current)
        candidate_reads += reads
        for record in exact_candidates:
            minimum_gap = min(minimum_gap, current.bit_start - record.successor_end_bit)
        for record, _ in canonical_candidates:
            minimum_gap = min(minimum_gap, current.bit_start - record.successor_end_bit)
        if current.bit_start < score_bit_start or current.bit_end > score_bit_end:
            continue
        for prefix_length in range(current.length):
            position = current.bit_start + prefix_length
            exact_rows: list[tuple[EchoRecord, int]] = []
            for record in exact_candidates:
                if compatible_successor(record, current, prefix_length):
                    exact_rows.append((record, 1))
                    if len(exact_rows) == TOP_K:
                        break
            canonical_rows: list[tuple[EchoRecord, int]] = []
            canonical_contexts: set[tuple[int, int]] = set()
            for record, matches in canonical_candidates:
                if compatible_successor(record, current, prefix_length):
                    canonical_rows.append((record, matches))
                    canonical_contexts.add(record.context_exact)
                    if len(canonical_rows) == TOP_K:
                        break
            exact_value = 0.0
            exact_is_active = len(exact_rows) >= MINIMUM_EXACT_SUPPORT
            if exact_is_active:
                exact_value = vote_logit(exact_rows, prefix_length)
                exact_residual[position] = np.float32(exact_value)
                exact_active += 1
                exact_candidate_sum += len(exact_rows)
            canonical_is_active = (
                len(canonical_rows) >= MINIMUM_CANONICAL_CONTEXTS
                and len(canonical_contexts) >= MINIMUM_CANONICAL_CONTEXTS
            )
            if exact_is_active:
                full_residual[position] = np.float32(exact_value)
            elif canonical_is_active:
                full_residual[position] = np.float32(vote_logit(canonical_rows, prefix_length))
                canonical_active += 1
                canonical_candidate_sum += len(canonical_rows)
            predicted_word_bits += 1

    target = bits[score_bit_start:score_bit_end].astype(np.uint8, copy=True)
    base = base_probability[score_bit_start:score_bit_end].astype(np.float64, copy=True)
    exact = exact_residual[score_bit_start:score_bit_end].astype(np.float32, copy=True)
    full = full_residual[score_bit_start:score_bit_end].astype(np.float32, copy=True)
    cache_audit = cache.audit()
    audit = {
        "region_slice": [region_start, score_slice[1]],
        "score_slice": list(score_slice),
        "warmup_characters": WARMUP_CHARS,
        "score_characters": scored_characters,
        "score_bits": len(target),
        "words_in_region": len(words),
        "predicted_word_bits": predicted_word_bits,
        "exact_active_bits": exact_active,
        "canonical_fallback_active_bits": canonical_active,
        "exact_active_fraction_of_word_bits": exact_active / max(predicted_word_bits, 1),
        "canonical_active_fraction_of_word_bits": canonical_active / max(predicted_word_bits, 1),
        "mean_exact_candidates_when_active": exact_candidate_sum / max(exact_active, 1),
        "mean_canonical_candidates_when_active": canonical_candidate_sum / max(canonical_active, 1),
        "candidate_record_reads": candidate_reads,
        "maximum_cache_records": maximum_cache_records,
        "minimum_source_gap_bits": 0 if minimum_gap == sys.maxsize else minimum_gap,
        "cache": cache_audit,
    }
    del bits, base_probability, character_starts, words, exact_residual, full_residual
    return target, base, exact, full, audit


def run_arm(
    name: str,
    base_train: np.ndarray,
    all_val: np.ndarray,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, widths = hcpi.component_parts(codes, lengths)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    cal = evaluate_slice(
        all_val, CALIBRATION_SLICE, chars, codes, lengths, payloads, widths,
        base_arrays, base_stats,
    )
    test = evaluate_slice(
        all_val, TEST_SLICE, chars, codes, lengths, payloads, widths,
        base_arrays, base_stats,
    )
    cal_y, cal_base, cal_exact, cal_full, cal_audit = cal
    test_y, test_base, test_exact, test_full, test_audit = test
    cal_exact_grid = score_grid(cal_y, cal_base, cal_exact, CALIBRATION_SLICE[1] - CALIBRATION_SLICE[0])
    cal_full_grid = score_grid(cal_y, cal_base, cal_full, CALIBRATION_SLICE[1] - CALIBRATION_SLICE[0])
    exact_selected = min(range(len(ALPHAS)), key=lambda index: (cal_exact_grid[index], ALPHAS[index]))
    full_selected = min(range(len(ALPHAS)), key=lambda index: (cal_full_grid[index], ALPHAS[index]))
    test_exact_grid = score_grid(test_y, test_base, test_exact, TEST_SLICE[1] - TEST_SLICE[0])
    test_full_grid = score_grid(test_y, test_base, test_full, TEST_SLICE[1] - TEST_SLICE[0])
    base_bpc = float(test_full_grid[0])
    exact_bpc = float(test_exact_grid[exact_selected])
    full_bpc = float(test_full_grid[full_selected])
    result = {
        "arm": name,
        "selected_exact_alpha": float(ALPHAS[exact_selected]),
        "selected_full_alpha": float(ALPHAS[full_selected]),
        "base_bpc": base_bpc,
        "exact_only_bpc": exact_bpc,
        "full_bpc": full_bpc,
        "gain_over_base_bpc": base_bpc - full_bpc,
        "canonical_fallback_gain_over_exact_bpc": exact_bpc - full_bpc,
        "calibration_exact_bpc_by_alpha": {
            str(float(alpha)): float(cal_exact_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "calibration_full_bpc_by_alpha": {
            str(float(alpha)): float(cal_full_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "test_exact_bpc_by_alpha": {
            str(float(alpha)): float(test_exact_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "test_full_bpc_by_alpha": {
            str(float(alpha)): float(test_full_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "finite": bool(
            np.isfinite(cal_exact_grid).all() and np.isfinite(cal_full_grid).all()
            and np.isfinite(test_exact_grid).all() and np.isfinite(test_full_grid).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, cal, test
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:TRAIN_CHARS]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(base_train, minlength=len(chars))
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
        print(f"[CMEC-{name}] bounded morphological echo cache", flush=True)
        arms[name] = run_arm(name, base_train, all_val, chars, codes, lengths)
        print(
            f"[CMEC-{name}] base={arms[name]['base_bpc']:.6f} "
            f"exact={arms[name]['exact_only_bpc']:.6f} full={arms[name]['full_bpc']:.6f} "
            f"gain={arms[name]['gain_over_base_bpc']:+.6f} "
            f"canon={arms[name]['canonical_fallback_gain_over_exact_bpc']:+.6f}",
            flush=True,
        )
    gain_margins = {
        name: arms["TRUE"]["gain_over_base_bpc"] - arms[name]["gain_over_base_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    final_bpc_margins = {
        name: arms[name]["full_bpc"] - arms["TRUE"]["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "canonical_fallback_adds_ge_0_02": true["canonical_fallback_gain_over_exact_bpc"] >= 0.02,
        "true_gain_minus_shuffle_ge_0_01": gain_margins["SHUFFLE"] >= 0.01,
        "true_gain_minus_token_ge_0_02": gain_margins["TOKEN"] >= 0.02,
        "true_final_bpc_beats_controls": all(value > 0.0 for value in final_bpc_margins.values()),
        "true_canonical_fallback_active": true["test_audit"]["canonical_fallback_active_bits"] > 0,
        "sources_outside_order64": all(
            row["test_audit"]["minimum_source_gap_bits"] >= MINIMUM_SOURCE_GAP_BITS
            for row in arms.values()
        ),
        "cache_cap_respected": all(
            row["test_audit"]["maximum_cache_records"] <= CACHE_RECORDS
            for row in arms.values()
        ),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "control_pair_multisets_equal": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_MORPHOLOGICAL_ECHO_CACHE_TO_40M" if all(gates.values()) else "KILL_CAUSAL_MORPHOLOGICAL_ECHO_CACHE"
    result = {
        "schema": "GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "table_bits": TABLE_BITS,
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "warmup_chars": WARMUP_CHARS,
            "cache_records": CACHE_RECORDS,
            "max_scan_per_key": MAX_SCAN_PER_KEY,
            "top_k": TOP_K,
            "minimum_source_gap_bits": MINIMUM_SOURCE_GAP_BITS,
            "canonical_lanes": CANONICAL_LANES,
            "canonical_horizons": list(CANONICAL_HORIZONS),
            "minimum_canonical_key_matches": MINIMUM_CANONICAL_KEY_MATCHES,
            "minimum_canonical_contexts": MINIMUM_CANONICAL_CONTEXTS,
            "minimum_exact_support": MINIMUM_EXACT_SUPPORT,
            "alphas": ALPHAS.tolist(),
        },
        "algorithm": {
            "state": "bounded causal recent word-pair GLIM bit-path cache",
            "exact_rail": "exact previous word bit-path to observed successor path",
            "canonical_rail": "nonexact suffix field-path intersection with prefix-compatible successor",
            "token_id_embedding_hidden_vector_attention": False,
        },
        "arms": arms,
        "gain_margins": gain_margins,
        "final_bpc_margins": final_bpc_margins,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
            "calibration_sha256": provenance.array_sha256(all_val[CALIBRATION_SLICE[0]:CALIBRATION_SLICE[1]]),
            "test_sha256": provenance.array_sha256(all_val[TEST_SLICE[0]:TEST_SLICE[1]]),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()

