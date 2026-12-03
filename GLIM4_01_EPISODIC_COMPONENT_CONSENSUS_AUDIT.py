#!/usr/bin/env python3
"""Falsification audit for exact-episode-addressed GLIM component composition."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_AUDIT as component
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
DESIGN = ROOT / "GLIM4_01_EPISODIC_COMPONENT_CONSENSUS_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_EPISODIC_COMPONENT_CONSENSUS_10M.json"
TRAIN_CHARS = 10_000_000
REGION_SLICE = (1_400_000, 1_700_000)
SCORE_SLICE = (1_500_000, 1_700_000)
CACHE_RECORDS = 4_096
CANDIDATE_CAP = 8
MINIMUM_SOURCE_GAP_CHARACTERS = 64
PRIOR_PSEUDO_OBSERVATIONS = 1.0
SEED = 40_101_706


@dataclass(slots=True)
class Word:
    character_start: int
    character_end: int
    raw: int
    length: int

    @property
    def key(self) -> tuple[int, int]:
        return self.length, self.raw


@dataclass(slots=True)
class Transition:
    record_id: int
    context_key: tuple[int, int]
    successor_start: int
    successor_end: int


class TransitionCache:
    def __init__(self) -> None:
        self.next_id = 0
        self.order: deque[int] = deque()
        self.records: dict[int, Transition] = {}
        self.index: dict[tuple[int, int], deque[int]] = defaultdict(deque)
        self.maximum_records = 0

    def _clean(self, key: tuple[int, int]) -> None:
        row = self.index.get(key)
        if row is None:
            return
        while row and row[0] not in self.records:
            row.popleft()
        if not row:
            del self.index[key]

    def _evict(self) -> None:
        while len(self.order) > CACHE_RECORDS:
            record_id = self.order.popleft()
            record = self.records.pop(record_id)
            self._clean(record.context_key)

    def add(self, context: Word, successor: Word) -> None:
        record_id = self.next_id
        self.next_id += 1
        record = Transition(
            record_id=record_id,
            context_key=context.key,
            successor_start=successor.character_start,
            successor_end=successor.character_end,
        )
        self.records[record_id] = record
        self.order.append(record_id)
        self.index[record.context_key].append(record_id)
        self._evict()
        self.maximum_records = max(self.maximum_records, len(self.records))

    def query(self, context: Word, current_start: int) -> tuple[list[Transition], int]:
        row = self.index.get(context.key)
        if row is None:
            return [], 0
        selected: list[Transition] = []
        reads = 0
        for record_id in reversed(row):
            if reads >= CANDIDATE_CAP:
                break
            record = self.records.get(record_id)
            if record is None:
                continue
            reads += 1
            if current_start - record.successor_end < MINIMUM_SOURCE_GAP_CHARACTERS:
                continue
            selected.append(record)
        return selected, reads

    def audit(self) -> dict[str, int]:
        return {
            "records": len(self.records),
            "maximum_records": self.maximum_records,
            "record_cap": CACHE_RECORDS,
            "keys": len(self.index),
            "index_references": sum(len(row) for row in self.index.values()),
        }


def build_words(
    ids: np.ndarray,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
) -> list[Word]:
    words: list[Word] = []
    start = -1
    raw = 0
    width = 0
    for position, raw_token in enumerate(ids.tolist()):
        token = int(raw_token)
        if g713.g712.is_hangul(chars[token]):
            if start < 0:
                start = position
                raw = 0
                width = 0
            token_width = int(lengths[token])
            raw = (raw << token_width) | int(codes[token])
            width += token_width
        elif start >= 0:
            words.append(Word(start, position, raw, width))
            start = -1
    if start >= 0:
        words.append(Word(start, len(ids), raw, width))
    return words


def code_pair(codes: np.ndarray, lengths: np.ndarray, token: int) -> tuple[int, int]:
    return int(lengths[token]), int(codes[token])


def component_priors(
    train: np.ndarray,
    hangul: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = train[hangul[train]]
    output: list[np.ndarray] = []
    for classes, cardinality in ((cho, 19), (jung, 21), (jong, 28)):
        counts = np.bincount(classes[selected].astype(np.int64), minlength=cardinality).astype(np.float64)
        output.append((counts + 0.5) / (counts.sum() + 0.5 * cardinality))
    return output[0], output[1], output[2]


def run_arm(
    name: str,
    train: np.ndarray,
    region: np.ndarray,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    hangul, cho, jung, jong, _special, class_audit = component.component_classes(codes, lengths)
    priors = component_priors(train, hangul, cho, jung, jong)
    roles = (cho, jung, jong)
    words = build_words(region, chars, codes, lengths)
    cache = TransitionCache()
    score_start = SCORE_SLICE[0] - REGION_SLICE[0]
    query_hash = hashlib.sha256()
    event_hash = hashlib.sha256()
    query_words = 0
    query_reads = 0
    query_candidates = 0
    positions_considered = 0
    insufficient_candidates = 0
    single_distinct_excluded = 0
    exact_target_excluded = 0
    score_events = 0
    prior_loss = 0.0
    consensus_loss = 0.0
    role_hits = np.zeros(3, dtype=np.int64)
    composed_hits = 0
    candidate_sum = 0
    maximum_candidates = 0
    minimum_source_gap = len(region) + 1
    maximum_source_gap = 0
    causal_violations = 0

    for word_index, current in enumerate(words):
        if word_index >= 2:
            cache.add(words[word_index - 2], words[word_index - 1])
        if word_index < 1:
            continue
        records, reads = cache.query(words[word_index - 1], current.character_start)
        query_reads += reads
        if not records:
            continue
        query_words += 1
        query_candidates += len(records)
        query_hash.update(struct.pack("<qqq", current.character_start, len(records), reads))
        for record in records:
            query_hash.update(struct.pack("<qq", record.record_id, record.successor_start))
            gap = current.character_start - record.successor_end
            minimum_source_gap = min(minimum_source_gap, gap)
            maximum_source_gap = max(maximum_source_gap, gap)
            if record.successor_end >= current.character_start:
                causal_violations += 1

        active = records
        for offset in range(current.character_end - current.character_start):
            target_position = current.character_start + offset
            target_token = int(region[target_position])
            candidates = [
                record for record in active
                if record.successor_start + offset < record.successor_end
            ]
            if target_position >= score_start:
                positions_considered += 1
                if len(candidates) < 2:
                    insufficient_candidates += 1
                else:
                    candidate_tokens = [
                        int(region[record.successor_start + offset]) for record in candidates
                    ]
                    candidate_pairs = [code_pair(codes, lengths, token) for token in candidate_tokens]
                    distinct_pairs = set(candidate_pairs)
                    if len(distinct_pairs) < 2:
                        single_distinct_excluded += 1
                    elif code_pair(codes, lengths, target_token) in distinct_pairs:
                        exact_target_excluded += 1
                    else:
                        target_classes = (
                            int(cho[target_token]), int(jung[target_token]), int(jong[target_token])
                        )
                        event_prior_loss = 0.0
                        event_consensus_loss = 0.0
                        all_hit = True
                        for role, (classes, prior, target_class) in enumerate(
                            zip(roles, priors, target_classes)
                        ):
                            candidate_classes = [int(classes[token]) for token in candidate_tokens]
                            count = candidate_classes.count(target_class)
                            probability = (
                                count + PRIOR_PSEUDO_OBSERVATIONS * float(prior[target_class])
                            ) / (len(candidate_tokens) + PRIOR_PSEUDO_OBSERVATIONS)
                            event_prior_loss -= math.log2(float(prior[target_class]))
                            event_consensus_loss -= math.log2(probability)
                            hit = count > 0
                            if hit:
                                role_hits[role] += 1
                            all_hit = all_hit and hit
                        if all_hit:
                            composed_hits += 1
                        prior_loss += event_prior_loss
                        consensus_loss += event_consensus_loss
                        score_events += 1
                        candidate_sum += len(candidate_tokens)
                        maximum_candidates = max(maximum_candidates, len(candidate_tokens))
                        event_hash.update(struct.pack("<qqq", target_position, offset, len(candidates)))
                        for record in candidates:
                            event_hash.update(struct.pack("<qq", record.record_id, record.successor_start))

            next_active: list[Transition] = []
            target_pair = code_pair(codes, lengths, target_token)
            for record in active:
                source_position = record.successor_start + offset
                if source_position >= record.successor_end:
                    continue
                source_token = int(region[source_position])
                if code_pair(codes, lengths, source_token) == target_pair:
                    next_active.append(record)
            active = next_active
            if not active:
                break

    prior_bpc = prior_loss / max(score_events, 1)
    consensus_bpc = consensus_loss / max(score_events, 1)
    result = {
        "arm": name,
        "prior_component_bpc": prior_bpc,
        "consensus_component_bpc": consensus_bpc,
        "gain_over_prior_bpc": prior_bpc - consensus_bpc,
        "score_events": score_events,
        "role_coverage": {
            "cho": float(role_hits[0] / max(score_events, 1)),
            "jung": float(role_hits[1] / max(score_events, 1)),
            "jong": float(role_hits[2] / max(score_events, 1)),
        },
        "composed_unseen_coverage": float(composed_hits / max(score_events, 1)),
        "mean_candidates": float(candidate_sum / max(score_events, 1)),
        "maximum_candidates": maximum_candidates,
        "query_words": query_words,
        "query_reads": query_reads,
        "query_candidates": query_candidates,
        "positions_considered": positions_considered,
        "insufficient_candidates": insufficient_candidates,
        "single_distinct_excluded": single_distinct_excluded,
        "exact_target_excluded": exact_target_excluded,
        "minimum_source_gap_characters": 0 if minimum_source_gap > len(region) else minimum_source_gap,
        "maximum_source_gap_characters": maximum_source_gap,
        "causal_violations": causal_violations,
        "query_event_sha256": query_hash.hexdigest(),
        "score_event_sha256": event_hash.hexdigest(),
        "cache": cache.audit(),
        "component_classes": class_audit,
        "prior_normalization_error_max": float(max(abs(prior.sum() - 1.0) for prior in priors)),
        "finite": bool(
            math.isfinite(prior_bpc) and math.isfinite(consensus_bpc)
            and all(np.isfinite(prior).all() for prior in priors)
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train = all_train[:TRAIN_CHARS]
    region = all_val[REGION_SLICE[0]:REGION_SLICE[1]]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms: dict[str, Any] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        print(f"[ECC-{name}] exact episode -> component consensus", flush=True)
        arms[name] = run_arm(name, train, region, chars, codes, lengths)
        print(
            f"[ECC-{name}] events={arms[name]['score_events']} "
            f"gain={arms[name]['gain_over_prior_bpc']:+.6f} "
            f"compose={arms[name]['composed_unseen_coverage']:.6f}",
            flush=True,
        )

    true = arms["TRUE"]
    gain_margins = {
        name: true["gain_over_prior_bpc"] - arms[name]["gain_over_prior_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    coverage_margins = {
        name: true["composed_unseen_coverage"] - arms[name]["composed_unseen_coverage"]
        for name in ("SHUFFLE", "TOKEN")
    }
    query_hashes = {row["query_event_sha256"] for row in arms.values()}
    score_hashes = {row["score_event_sha256"] for row in arms.values()}
    gates = {
        "score_events_ge_10000": true["score_events"] >= 10_000,
        "true_gain_ge_0_10": true["gain_over_prior_bpc"] >= 0.10,
        "true_gain_minus_shuffle_ge_0_10": gain_margins["SHUFFLE"] >= 0.10,
        "true_gain_minus_token_ge_0_10": gain_margins["TOKEN"] >= 0.10,
        "true_composed_coverage_minus_shuffle_ge_0_05": coverage_margins["SHUFFLE"] >= 0.05,
        "true_composed_coverage_minus_token_ge_0_05": coverage_margins["TOKEN"] >= 0.05,
        "identical_query_events": len(query_hashes) == 1,
        "identical_score_events": len(score_hashes) == 1,
        "sources_at_least_64_characters_back": all(
            row["minimum_source_gap_characters"] >= MINIMUM_SOURCE_GAP_CHARACTERS
            for row in arms.values()
        ),
        "cache_and_candidate_caps_respected": all(
            row["cache"]["maximum_records"] <= CACHE_RECORDS
            and row["maximum_candidates"] <= CANDIDATE_CAP
            for row in arms.values()
        ),
        "causality_clean": all(row["causal_violations"] == 0 for row in arms.values()),
        "prior_normalized": all(row["prior_normalization_error_max"] <= 1e-12 for row in arms.values()),
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "control_pair_multisets_equal": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_EPISODIC_COMPONENT_CONSENSUS_TO_BASE_INTEGRATION"
        if all(gates.values()) else "KILL_EPISODIC_COMPONENT_CONSENSUS"
    )
    result = {
        "schema": "GLIM4_01_EPISODIC_COMPONENT_CONSENSUS_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars_for_component_prior": TRAIN_CHARS,
            "region_slice": list(REGION_SLICE),
            "score_slice": list(SCORE_SLICE),
            "warmup_characters": SCORE_SLICE[0] - REGION_SLICE[0],
            "cache_records": CACHE_RECORDS,
            "candidate_cap_and_max_reads": CANDIDATE_CAP,
            "minimum_source_gap_characters": MINIMUM_SOURCE_GAP_CHARACTERS,
            "prior_pseudo_observations": PRIOR_PSEUDO_OBSERVATIONS,
            "scored_subset": "at least two distinct candidates and target full codeword absent",
        },
        "algorithm": {
            "address": "exact previous-word GLIM bit-path plus causally matched current-word prefix",
            "value": "independent cho/jung/jong candidate marginals composed into a legal Hangul frame",
            "exact_copy_scored": False,
            "embedding_hidden_vector_attention": False,
        },
        "arms": arms,
        "gain_margins": gain_margins,
        "composed_coverage_margins": coverage_margins,
        "gates": gates,
        "claim_boundary": "mechanism falsification audit only; no base integration, full BPC, scaling, model, or 4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "region_sha256": provenance.array_sha256(region),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[ECC] gain margins shuffle={gain_margins['SHUFFLE']:+.6f} "
        f"token={gain_margins['TOKEN']:+.6f}; verdict={verdict}",
        flush=True,
    )


if __name__ == "__main__":
    main()
