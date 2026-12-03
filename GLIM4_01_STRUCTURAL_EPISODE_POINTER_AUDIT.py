#!/usr/bin/env python3
"""Canonical GLIM anchors that launch persistent causal episode pointers."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_AUDIT as edit
import GLIM4_01_CAUSAL_MORPHOLOGICAL_ECHO_CACHE_AUDIT as echo
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
DESIGN = ROOT / "GLIM4_01_STRUCTURAL_EPISODE_POINTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_STRUCTURAL_EPISODE_POINTER_10M.json"
TRAIN_CHARS = 10_000_000
TABLE_BITS = 25
CALIBRATION_SLICE = (1_400_000, 1_500_000)
TEST_SLICE = (1_500_000, 1_700_000)
WARMUP_CHARS = 100_000
EPISODE_MEMORY_BITS = 262_144
CACHE_RECORDS = 4_096
MAX_SCAN_PER_KEY = 8
TRACK_CAP = 32
TOP_K = 4
MINIMUM_SOURCE_GAP_BITS = 64
MINIMUM_MATCH_BITS = 8
MINIMUM_CANONICAL_KEY_MATCHES = 2
MINIMUM_CANONICAL_CONTEXTS = 2
ALPHAS = np.asarray((0.0, 0.125, 0.25, 0.5, 1.0), dtype=np.float64)
SEED = 40_101_704


@dataclass(slots=True)
class AnchorRecord:
    record_id: int
    context_exact: tuple[int, int]
    context_canonical: tuple[tuple[Any, ...], ...]
    successor_bit_start: int


@dataclass(slots=True)
class EpisodeTrack:
    pointer: int
    age: int
    anchor_id: int


class AnchorCache:
    def __init__(self) -> None:
        self.next_id = 0
        self.order: deque[int] = deque()
        self.records: dict[int, AnchorRecord] = {}
        self.exact_index: dict[tuple[int, int], deque[int]] = defaultdict(deque)
        self.canonical_index: dict[tuple[Any, ...], deque[int]] = defaultdict(deque)

    def _clean(self, index: dict[Any, deque[int]], key: Any) -> None:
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
            self._clean(self.exact_index, record.context_exact)
            for key in record.context_canonical:
                self._clean(self.canonical_index, key)

    def add(self, context: echo.WordFrame, successor: echo.WordFrame) -> None:
        record_id = self.next_id
        self.next_id += 1
        record = AnchorRecord(
            record_id=record_id,
            context_exact=context.exact_key,
            context_canonical=context.canonical_keys,
            successor_bit_start=successor.bit_start,
        )
        self.records[record_id] = record
        self.order.append(record_id)
        self.exact_index[record.context_exact].append(record_id)
        for key in record.context_canonical:
            self.canonical_index[key].append(record_id)
        self._evict()

    def _recent(self, index: dict[Any, deque[int]], key: Any, current_position: int) -> list[AnchorRecord]:
        row = index.get(key)
        if row is None:
            return []
        output: list[AnchorRecord] = []
        checked = 0
        for record_id in reversed(row):
            record = self.records.get(record_id)
            if record is None:
                continue
            checked += 1
            if checked > MAX_SCAN_PER_KEY:
                break
            gap = current_position - record.successor_bit_start
            if gap < MINIMUM_SOURCE_GAP_BITS or gap > EPISODE_MEMORY_BITS:
                continue
            output.append(record)
        return output

    def candidates(
        self,
        context: echo.WordFrame,
        current_position: int,
    ) -> tuple[list[AnchorRecord], list[tuple[AnchorRecord, int]], int]:
        exact = self._recent(self.exact_index, context.exact_key, current_position)
        scores: dict[int, int] = {}
        reads = len(exact)
        for key in context.canonical_keys:
            rows = self._recent(self.canonical_index, key, current_position)
            reads += len(rows)
            for record in rows:
                if record.context_exact == context.exact_key:
                    continue
                scores[record.record_id] = scores.get(record.record_id, 0) + 1
        canonical = [
            (self.records[record_id], score)
            for record_id, score in scores.items()
            if score >= MINIMUM_CANONICAL_KEY_MATCHES
        ]
        canonical.sort(key=lambda row: (row[1], row[0].record_id), reverse=True)
        return exact, canonical, reads

    def audit(self) -> dict[str, int]:
        return {
            "records": len(self.records),
            "record_cap": CACHE_RECORDS,
            "exact_keys": len(self.exact_index),
            "canonical_keys": len(self.canonical_index),
            "exact_index_references": sum(len(row) for row in self.exact_index.values()),
            "canonical_index_references": sum(len(row) for row in self.canonical_index.values()),
        }


def merge_tracks(
    tracks: list[EpisodeTrack],
    records: list[AnchorRecord],
    current_position: int,
) -> list[EpisodeTrack]:
    by_offset: dict[int, EpisodeTrack] = {}
    for track in tracks:
        offset = current_position - track.pointer
        previous = by_offset.get(offset)
        if previous is None or track.age > previous.age:
            by_offset[offset] = track
    for record in records:
        offset = current_position - record.successor_bit_start
        if offset not in by_offset:
            by_offset[offset] = EpisodeTrack(record.successor_bit_start, 0, record.record_id)
    output = list(by_offset.values())
    output.sort(key=lambda row: (row.age, row.anchor_id), reverse=True)
    return output[:TRACK_CAP]


def predict_tracks(
    tracks: list[EpisodeTrack],
    bits: np.ndarray,
    current_position: int,
) -> tuple[float, int, float]:
    mature = [
        track for track in tracks
        if track.age >= MINIMUM_MATCH_BITS
        and MINIMUM_SOURCE_GAP_BITS <= current_position - track.pointer <= EPISODE_MEMORY_BITS
    ]
    mature.sort(key=lambda row: (row.age, row.anchor_id), reverse=True)
    selected = mature[:TOP_K]
    if not selected:
        return 0.0, 0, 0.0
    one = 0.5
    zero = 0.5
    age_sum = 0.0
    for track in selected:
        weight = min(track.age, 64)
        age_sum += track.age
        if bits[track.pointer]:
            one += weight
        else:
            zero += weight
    return math.log(one / zero), len(selected), age_sum / len(selected)


def advance_tracks(
    tracks: list[EpisodeTrack],
    bits: np.ndarray,
    current_position: int,
) -> list[EpisodeTrack]:
    target = int(bits[current_position])
    output: list[EpisodeTrack] = []
    for track in tracks:
        gap = current_position - track.pointer
        if gap < MINIMUM_SOURCE_GAP_BITS or gap > EPISODE_MEMORY_BITS:
            continue
        if int(bits[track.pointer]) != target:
            continue
        track.pointer += 1
        track.age += 1
        output.append(track)
    output.sort(key=lambda row: (row.age, row.anchor_id), reverse=True)
    return output[:TRACK_CAP]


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
    score_character_start = WARMUP_CHARS
    score_characters = score_slice[1] - score_slice[0]
    bits, base_probability, character_starts = core.encode_with_base_probability(
        region, codes, lengths, *base_arrays, base_stats,
    )
    words = echo.build_words(
        region, chars, codes, lengths, payloads, widths, character_starts,
    )
    score_bit_start = int(character_starts[score_character_start])
    score_bit_end = int(character_starts[len(region)])
    word_events = np.full(len(bits), -1, dtype=np.int32)
    for index, word in enumerate(words):
        word_events[word.bit_start] = index
    exact_residual = np.zeros(len(bits), dtype=np.float32)
    full_residual = np.zeros(len(bits), dtype=np.float32)
    cache = AnchorCache()
    exact_tracks: list[EpisodeTrack] = []
    canonical_tracks: list[EpisodeTrack] = []
    anchor_reads = 0
    exact_anchor_count = 0
    canonical_anchor_count = 0
    exact_active_bits = 0
    canonical_active_bits = 0
    exact_topk_sum = 0
    canonical_topk_sum = 0
    exact_age_sum = 0.0
    canonical_age_sum = 0.0
    maximum_exact_age = 0
    maximum_canonical_age = 0
    maximum_exact_tracks = 0
    maximum_canonical_tracks = 0
    minimum_source_gap = EPISODE_MEMORY_BITS + 1
    causal_pointer_violations = 0

    for position in range(len(bits)):
        word_index = int(word_events[position])
        if word_index >= 0:
            if word_index >= 2:
                cache.add(words[word_index - 2], words[word_index - 1])
            if word_index >= 1:
                context = words[word_index - 1]
                exact, canonical, reads = cache.candidates(context, position)
                anchor_reads += reads
                if exact:
                    exact_anchor_count += len(exact)
                    exact_tracks = merge_tracks(exact_tracks, exact, position)
                    for record in exact:
                        minimum_source_gap = min(minimum_source_gap, position - record.successor_bit_start)
                contexts = {record.context_exact for record, _ in canonical}
                if len(contexts) >= MINIMUM_CANONICAL_CONTEXTS:
                    selected_records = [record for record, _ in canonical[:MAX_SCAN_PER_KEY]]
                    canonical_anchor_count += len(selected_records)
                    canonical_tracks = merge_tracks(canonical_tracks, selected_records, position)
                    for record in selected_records:
                        minimum_source_gap = min(minimum_source_gap, position - record.successor_bit_start)
                maximum_exact_tracks = max(maximum_exact_tracks, len(exact_tracks))
                maximum_canonical_tracks = max(maximum_canonical_tracks, len(canonical_tracks))

        exact_value, exact_used, exact_age = predict_tracks(exact_tracks, bits, position)
        canonical_value, canonical_used, canonical_age = predict_tracks(canonical_tracks, bits, position)
        if exact_used:
            exact_residual[position] = np.float32(exact_value)
            full_residual[position] = np.float32(exact_value)
            if position >= score_bit_start:
                exact_active_bits += 1
                exact_topk_sum += exact_used
                exact_age_sum += exact_age
                maximum_exact_age = max(maximum_exact_age, max(track.age for track in exact_tracks))
        elif canonical_used:
            full_residual[position] = np.float32(canonical_value)
            if position >= score_bit_start:
                canonical_active_bits += 1
                canonical_topk_sum += canonical_used
                canonical_age_sum += canonical_age
                maximum_canonical_age = max(maximum_canonical_age, max(track.age for track in canonical_tracks))
        for track in exact_tracks:
            if track.pointer >= position:
                causal_pointer_violations += 1
        for track in canonical_tracks:
            if track.pointer >= position:
                causal_pointer_violations += 1
        exact_tracks = advance_tracks(exact_tracks, bits, position)
        canonical_tracks = advance_tracks(canonical_tracks, bits, position)

    target = bits[score_bit_start:score_bit_end].astype(np.uint8, copy=True)
    base = base_probability[score_bit_start:score_bit_end].astype(np.float64, copy=True)
    exact = exact_residual[score_bit_start:score_bit_end].astype(np.float32, copy=True)
    full = full_residual[score_bit_start:score_bit_end].astype(np.float32, copy=True)
    audit = {
        "region_slice": [region_start, score_slice[1]],
        "score_slice": list(score_slice),
        "warmup_characters": WARMUP_CHARS,
        "score_characters": score_characters,
        "score_bits": len(target),
        "words_in_region": len(words),
        "anchor_record_reads": anchor_reads,
        "exact_anchor_count": exact_anchor_count,
        "canonical_anchor_count": canonical_anchor_count,
        "exact_active_bits": exact_active_bits,
        "canonical_pointer_active_bits": canonical_active_bits,
        "exact_active_fraction": exact_active_bits / max(len(target), 1),
        "canonical_active_fraction": canonical_active_bits / max(len(target), 1),
        "mean_exact_topk": exact_topk_sum / max(exact_active_bits, 1),
        "mean_canonical_topk": canonical_topk_sum / max(canonical_active_bits, 1),
        "mean_exact_track_age": exact_age_sum / max(exact_active_bits, 1),
        "mean_canonical_track_age": canonical_age_sum / max(canonical_active_bits, 1),
        "maximum_exact_track_age": maximum_exact_age,
        "maximum_canonical_track_age": maximum_canonical_age,
        "maximum_exact_tracks": maximum_exact_tracks,
        "maximum_canonical_tracks": maximum_canonical_tracks,
        "minimum_source_gap_bits": 0 if minimum_source_gap > EPISODE_MEMORY_BITS else minimum_source_gap,
        "causal_pointer_violations": causal_pointer_violations,
        "cache": cache.audit(),
    }
    del bits, base_probability, character_starts, words, word_events, exact_residual, full_residual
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
        "canonical_pointer_gain_over_exact_bpc": exact_bpc - full_bpc,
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
        "runtime_packed_bit_ring_bytes": EPISODE_MEMORY_BITS // 8,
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
        print(f"[SEP-{name}] structural episode pointers", flush=True)
        arms[name] = run_arm(name, base_train, all_val, chars, codes, lengths)
        print(
            f"[SEP-{name}] base={arms[name]['base_bpc']:.6f} "
            f"exact={arms[name]['exact_only_bpc']:.6f} full={arms[name]['full_bpc']:.6f} "
            f"gain={arms[name]['gain_over_base_bpc']:+.6f} "
            f"canon={arms[name]['canonical_pointer_gain_over_exact_bpc']:+.6f}",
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
        "canonical_pointer_adds_ge_0_02": true["canonical_pointer_gain_over_exact_bpc"] >= 0.02,
        "true_gain_minus_shuffle_ge_0_01": gain_margins["SHUFFLE"] >= 0.01,
        "true_gain_minus_token_ge_0_02": gain_margins["TOKEN"] >= 0.02,
        "true_final_bpc_beats_controls": all(value > 0.0 for value in final_bpc_margins.values()),
        "canonical_pointer_active": true["test_audit"]["canonical_pointer_active_bits"] > 0,
        "canonical_pointer_mature": true["test_audit"]["maximum_canonical_track_age"] >= MINIMUM_MATCH_BITS,
        "sources_outside_order64": all(
            row["test_audit"]["minimum_source_gap_bits"] >= MINIMUM_SOURCE_GAP_BITS
            for row in arms.values()
        ),
        "no_causal_pointer_violation": all(
            row["test_audit"]["causal_pointer_violations"] == 0 for row in arms.values()
        ),
        "track_caps_respected": all(
            row["test_audit"]["maximum_exact_tracks"] <= TRACK_CAP
            and row["test_audit"]["maximum_canonical_tracks"] <= TRACK_CAP
            for row in arms.values()
        ),
        "cache_caps_respected": all(
            row["test_audit"]["cache"]["records"] <= CACHE_RECORDS for row in arms.values()
        ),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "control_pair_multisets_equal": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_STRUCTURAL_EPISODE_POINTER_TO_40M" if all(gates.values()) else "KILL_STRUCTURAL_EPISODE_POINTER"
    result = {
        "schema": "GLIM4_01_STRUCTURAL_EPISODE_POINTER_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "table_bits": TABLE_BITS,
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "warmup_chars": WARMUP_CHARS,
            "episode_memory_bits": EPISODE_MEMORY_BITS,
            "cache_records": CACHE_RECORDS,
            "max_scan_per_key": MAX_SCAN_PER_KEY,
            "track_cap_per_lane": TRACK_CAP,
            "top_k": TOP_K,
            "minimum_source_gap_bits": MINIMUM_SOURCE_GAP_BITS,
            "minimum_match_bits": MINIMUM_MATCH_BITS,
            "minimum_canonical_key_matches": MINIMUM_CANONICAL_KEY_MATCHES,
            "minimum_canonical_contexts": MINIMUM_CANONICAL_CONTEXTS,
            "alphas": ALPHAS.tolist(),
        },
        "algorithm": {
            "state": "word-path-addressed persistent pointers over the causal GLIM executable bitstream",
            "canonical_anchor_exact_context_excluded": True,
            "learned_projection_embedding_hidden_vector_attention": False,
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
