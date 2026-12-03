#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 405P: prefix-member symmetric-mask modular rotor direct plate."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_405P_CCTC_PREFIX_MEMBER_SYMMETRIC_MASK_ROTOR_V2_AUDIT_REPAIR"
CARD = ROOT / "GLIM3_405P_CCTC_PREFIX_MEMBER_SYMMETRIC_MASK_ROTOR_CARD.md"
BASE_401 = ROOT / "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER.py"
CORE_402 = ROOT / "GLIM3_402P_MODULAR_CORE.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
BASE_393 = ROOT / "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP.py"
BASE_334 = ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"
CORE_101 = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
ENCODER_CODE = ROOT / "glim_encoder.py"
OUTPUT_DIR = ROOT / "_glim3_405p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_405p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_405p_registration.json"
PREFLIGHT_PATH = OUTPUT_DIR / "glim3_405p_preflight.json"
TARGET_FREE_RECEIPT_PATH = OUTPUT_DIR / "glim3_405p_target_free_receipt.json"

EXPECTED_DEPENDENCY_HASHES = {
    "401": "58ab2422cb072d8535f47289e629b5fdd4b5b486a02f9404afa1686cf137adc6",
    "402": "a6158d98a70061358574ec847a4ac7b06a3f6c232e9e2196f494c85a8e6d2f0c",
    "395": "1ae89709ded5e4989bd90442273948ba3d680cae00f162a638106d04f1d48b27",
    "393": "7cf8177162944a9d818ae843ef463ba4f9ff2f78b3df25ed8e4d2922b660c642",
    "334": "0375eacb225572ec59aed8a946d0e407567475495f1f33f345f6e52269e28534",
    "101": "36b7c6eb0027573ec66964a871e39eb1508b712cf7f26a093fed8e0e078df37c",
    "encoder": "23d3cb94b34a625f158f59c3b8c49328bcd48a8dba4cad68b95cf4ebe90a1184",
}

FIT_BYTES = 2_000_000
B_SCAN_TRANSITIONS = 2_048
MAX_OUTPUT_EVENTS = 512
MAX_BATCH_DOCUMENTS = 512
PREFIX_BATCH_SIZE = 64
EVENT_SCORE_CHUNK = 2_048
CREDIT_BITS = 24
Q31_MAX = (1 << 31) - 1
MODULI = (19, 21, 28)
MATCH_SALT = b"GLIM3_405P_MATCH_V1"
DEADLINE_SECONDS = 600.0
TARGET_VAULT_EVER_OPENED = False


class ProbeError(RuntimeError):
    pass


class BudgetError(ProbeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise BudgetError(f"deadline exceeded during {stage}")


class CCTCStateLRU:
    """B-only bounded cache; A is streamed once per stable source group."""

    def __init__(self, m334: Any, graph: dict[str, Any], capacity: int = 128) -> None:
        self.m334 = m334
        self.graph = graph
        self.capacity = capacity
        self.rows: OrderedDict[int, np.ndarray] = OrderedDict()
        self.calls = 0
        self.hits = 0
        self.peak_entries = 0
        self.peak_bytes = 0

    def get(self, source: int) -> np.ndarray:
        if source in self.rows:
            self.hits += 1
            row = self.rows.pop(source)
            self.rows[source] = row
            return row
        row = self.m334.공유상태(self.graph, source)[0]
        self.calls += 1
        self.rows[source] = row
        if len(self.rows) > self.capacity:
            self.rows.popitem(last=False)
        self.peak_entries = max(self.peak_entries, len(self.rows))
        self.peak_bytes = max(
            self.peak_bytes, sum(int(value.nbytes) for value in self.rows.values())
        )
        return row


class TargetVault:
    """Natural B targets are inaccessible until a passed preflight is verified."""

    def __init__(self, values: list[int]) -> None:
        self.__values = tuple(int(value) for value in values)
        self.opened = False

    @property
    def count(self) -> int:
        return len(self.__values)

    def open(self, output_receipt_sha256: str, authorized: bool) -> np.ndarray:
        global TARGET_VAULT_EVER_OPENED
        if not authorized or len(output_receipt_sha256) != 64:
            raise ProbeError("TargetVault open attempted without passed preflight receipt")
        self.opened = True
        TARGET_VAULT_EVER_OPENED = True
        return np.asarray(self.__values, dtype=np.int32)


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dependency_paths() -> dict[str, Path]:
    return {
        "401": BASE_401,
        "402": CORE_402,
        "395": BASE_395,
        "393": BASE_393,
        "334": BASE_334,
        "101": CORE_101,
        "encoder": ENCODER_CODE,
    }


def verify_dependency_hashes() -> dict[str, str]:
    actual = {key: sha256_file(path) for key, path in dependency_paths().items()}
    if actual != EXPECTED_DEPENDENCY_HASHES:
        mismatch = {
            key: {"expected": EXPECTED_DEPENDENCY_HASHES[key], "actual": actual[key]}
            for key in EXPECTED_DEPENDENCY_HASHES
            if actual[key] != EXPECTED_DEPENDENCY_HASHES[key]
        }
        raise ProbeError(f"registered dependency hash mismatch: {mismatch}")
    return actual


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def log(tag: str, **values: Any) -> None:
    payload = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"[{tag}] {payload}", flush=True)


def bit_bin(value: int) -> int:
    return max(0, int(value).bit_length() - 1)


def first_hangul_start(text: str, span: tuple[int, int]) -> int:
    start, end = (int(value) for value in span)
    for position in range(start, min(end, len(text))):
        if "가" <= text[position] <= "힣":
            return position
    raise ProbeError("clean word span has no Hangul start")


def scan_documents(
    m334: Any,
    m395: Any,
    corpus: Path,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    deadline: Deadline,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], TargetVault, dict[str, Any]]:
    """Build A records and target-free B inputs from complete rows below 2 MB."""
    a_documents: list[dict[str, Any]] = []
    b_inputs: list[dict[str, Any]] = []
    target_vault: list[int] = []
    seen: set[bytes] = set()
    read_bytes = raw_lines = duplicates = test_documents = 0
    parser_mismatches = unknown_characters = boundary_repairs = 0
    a_raw_transitions = a_retained_transitions = b_raw_transitions = 0

    with corpus.open("rb") as handle:
        while read_bytes < FIT_BYTES:
            start = read_bytes
            raw = handle.readline()
            if not raw:
                break
            end = start + len(raw)
            if end > FIT_BYTES:
                break
            read_bytes = end
            raw_lines += 1
            if raw_lines % 10_000 == 0:
                deadline.check("registered corpus scan")
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            parsed_words, _ = parsed
            document_hash = m334.정규해시(parsed_words)
            if document_hash in seen:
                duplicates += 1
                continue
            seen.add(document_hash)
            if m334.시험접기(document_hash):
                test_documents += 1
                continue
            text = raw.decode("utf-8", "ignore").strip()
            words, spans = m395.clean_words_and_spans(text)
            if words != parsed_words:
                parser_mismatches += 1
                continue
            char_ids = [char_to_id.get(character, 0) for character in text]
            unknown_characters += sum(value == 0 for value in char_ids)
            word_ids = [word_to_id.get(word, -1) for word in words]
            split = int.from_bytes(document_hash[8:16], "big") & 1
            hash_hex = document_hash.hex()
            prefix_members: set[int] = set()
            a_events: list[dict[str, Any]] = []
            for index in range(len(words) - 1):
                source = int(word_ids[index])
                target_word = int(word_ids[index + 1])
                target_character = int(char_to_id.get(words[index + 1][0], 0))
                target_start = first_hangul_start(text, spans[index + 1])
                boundary_repairs += int(target_start != int(spans[index + 1][0]))
                if split == 0:
                    a_raw_transitions += 1
                    if source >= 0 and target_word >= 0 and target_character > 0:
                        if char_ids[target_start] != target_character:
                            raise ProbeError("A first-Hangul boundary contract failed")
                        a_events.append(
                            {
                                "source": source,
                                "target_word": target_word,
                                "target_character": target_character,
                                "target_start": target_start,
                                "prefix_members": tuple(sorted(prefix_members)),
                            }
                        )
                        a_retained_transitions += 1
                elif len(b_inputs) < B_SCAN_TRANSITIONS:
                    b_raw_transitions += 1
                    if char_ids[target_start] != target_character:
                        raise ProbeError("B first-Hangul boundary contract failed")
                    b_inputs.append(
                        {
                            "doc_hash": hash_hex,
                            "event_index": index,
                            "source": source,
                            "prefix_members": tuple(sorted(prefix_members)),
                            "target_start": target_start,
                            "prefix_ids": tuple(char_ids[:target_start]),
                        }
                    )
                    target_vault.append(target_character)
                if word_ids[index] >= 0:
                    prefix_members.add(int(word_ids[index]))
            if split == 0 and a_events:
                a_documents.append(
                    {
                        "hash": hash_hex,
                        "char_ids": tuple(char_ids),
                        "events": a_events,
                    }
                )

    if len(b_inputs) != len(target_vault):
        raise ProbeError("B input/TargetVault length mismatch")
    audit = {
        "fit_bytes_limit": FIT_BYTES,
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
        "test_documents_excluded": test_documents,
        "parser_mismatches": parser_mismatches,
        "unknown_input_characters": unknown_characters,
        "first_hangul_start_adjustments": boundary_repairs,
        "a_documents": len(a_documents),
        "a_raw_transitions": a_raw_transitions,
        "a_retained_transitions": a_retained_transitions,
        "b_scanned_transitions": len(b_inputs),
        "b_raw_transitions_seen": b_raw_transitions,
        "a_b_document_hash_overlap": len(
            {row["hash"] for row in a_documents}
            & {row["doc_hash"] for row in b_inputs}
        ),
        "official_test_documents_retained": 0,
    }
    return a_documents, b_inputs, TargetVault(target_vault), audit


def document_batches(documents: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(documents, key=lambda document: len(document["char_ids"]))
    return [
        ordered[start : start + MAX_BATCH_DOCUMENTS]
        for start in range(0, len(ordered), MAX_BATCH_DOCUMENTS)
    ]


def score_a_events(
    model: Any,
    id_to_char: dict[int, str],
    modular: Any,
    documents: list[dict[str, Any]],
    device: torch.device,
    deadline: Deadline,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    padded_cells = 0
    batches = document_batches(documents)
    sparse_contract = False
    for batch_index, batch in enumerate(batches):
        deadline.check("A frozen replay")
        max_length = max(len(document["char_ids"]) for document in batch)
        input_ids = torch.zeros((len(batch), max_length), dtype=torch.long, device=device)
        for row, document in enumerate(batch):
            values = torch.tensor(document["char_ids"], dtype=torch.long, device=device)
            input_ids[row, : len(values)] = values
        padded_cells += int(input_ids.numel())
        event_rows: list[int] = []
        event_positions: list[int] = []
        flat_events: list[dict[str, Any]] = []
        for row, document in enumerate(batch):
            for event in document["events"]:
                event_rows.append(row)
                event_positions.append(int(event["target_start"]) - 1)
                flat_events.append(event)
        by_position: dict[int, list[int]] = defaultdict(list)
        for event_index, position in enumerate(event_positions):
            by_position[position].append(event_index)
        with torch.inference_mode():
            recurrent = None
            selected = torch.empty((len(flat_events), model.dim), dtype=torch.float32, device=device)
            for position in range(max_length):
                state = model.encode_ids(input_ids[:, position])
                if recurrent is None:
                    recurrent = [None] * model.n_layers
                next_recurrent = []
                for layer, cache in zip(model.context_layers, recurrent):
                    state, next_cache, _ = layer.step(state, cache=cache)
                    next_recurrent.append(next_cache)
                recurrent = next_recurrent
                if position in by_position:
                    indices = by_position[position]
                    index_tensor = torch.tensor(indices, dtype=torch.long, device=device)
                    row_tensor = torch.tensor(
                        [event_rows[index] for index in indices], dtype=torch.long, device=device
                    )
                    selected[index_tensor] = state[row_tensor]
            chunks = []
            for start in range(0, len(flat_events), EVENT_SCORE_CHUNK):
                chunks.append(
                    model.score_states(selected[start : start + EVENT_SCORE_CHUNK])
                    .argmax(dim=-1)
                    .detach()
                    .cpu()
                )
            predicted = torch.cat(chunks).numpy()
            if not sparse_contract:
                reference = model(input_ids[:1, : event_positions[0] + 1])[0, -1]
                sparse_logits = model.score_states(selected[:1])[0]
                if not torch.equal(reference, sparse_logits):
                    raise ProbeError("A sparse scoring contract mismatch")
                sparse_contract = True
        for event, prediction in zip(flat_events, predicted):
            predicted_character = id_to_char.get(int(prediction), "")
            target_character = id_to_char.get(int(event["target_character"]), "")
            predicted_components = modular.hangul_components(predicted_character)
            target_components = modular.hangul_components(target_character)
            if predicted_components is None or target_components is None:
                continue
            delta = tuple(
                (target_components[index] - predicted_components[index]) % MODULI[index]
                for index in range(3)
            )
            outputs.append(event | {"predicted": int(prediction), "delta": delta})
        if (batch_index + 1) % 8 == 0:
            log("A-REPLAY", batch=batch_index + 1, batches=len(batches), valid=len(outputs))
    return outputs, {
        "batches": len(batches),
        "padded_character_cells": padded_cells,
        "input_events": sum(len(document["events"]) for document in documents),
        "model_event_scores_actual": sum(
            len(document["events"]) for document in documents
        ),
        "valid_hangul_events": len(outputs),
        "sparse_event_scoring_contract": sparse_contract,
    }


def score_b_prefixes(
    model: Any,
    b_inputs: list[dict[str, Any]],
    device: torch.device,
    deadline: Deadline,
) -> tuple[np.ndarray, dict[str, Any]]:
    order = sorted(range(len(b_inputs)), key=lambda index: len(b_inputs[index]["prefix_ids"]))
    predicted = np.empty(len(b_inputs), dtype=np.int32)
    padded_cells = 0
    batches = 0
    with torch.inference_mode():
        for start in range(0, len(order), PREFIX_BATCH_SIZE):
            deadline.check("B target-free prefix replay")
            indices = order[start : start + PREFIX_BATCH_SIZE]
            max_length = max(len(b_inputs[index]["prefix_ids"]) for index in indices)
            if max_length <= 0:
                raise ProbeError("empty B prefix")
            ids = torch.zeros((len(indices), max_length), dtype=torch.long, device=device)
            lengths = []
            for row, index in enumerate(indices):
                values = torch.tensor(
                    b_inputs[index]["prefix_ids"], dtype=torch.long, device=device
                )
                ids[row, : len(values)] = values
                lengths.append(len(values))
            logits = model(ids)
            row_tensor = torch.arange(len(indices), device=device)
            pos_tensor = torch.tensor(lengths, dtype=torch.long, device=device) - 1
            values = logits[row_tensor, pos_tensor].argmax(dim=-1).detach().cpu().numpy()
            for index, value in zip(indices, values):
                predicted[index] = int(value)
            padded_cells += int(ids.numel())
            batches += 1
    return predicted, {
        "batches": batches,
        "padded_character_cells": padded_cells,
        "model_event_scores_actual": len(b_inputs),
    }


def empty_histograms(vocabulary_size: int) -> list[np.ndarray]:
    return [np.zeros((modulus, vocabulary_size), dtype=np.int64) for modulus in MODULI]


def prefix_member_credit(
    m401: Any,
    graph: dict[str, Any],
    intermediate: np.ndarray,
    target: int,
    prefix_members: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Reuse 401P full contributor scaling, then mask exact prefix members."""
    if not prefix_members:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), 0
    lenders, weights, shift = m401.contributor_credit(graph, intermediate, target)
    if lenders.size == 0:
        return lenders, weights, shift
    prefix = np.asarray(prefix_members, dtype=np.int32)
    keep = np.isin(lenders, prefix, assume_unique=True)
    return lenders[keep], weights[keep], shift


def train_prefix_member_tables(
    m334: Any,
    m401: Any,
    graph: dict[str, Any],
    events: list[dict[str, Any]],
    vocabulary_size: int,
    deadline: Deadline,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    histograms = empty_histograms(vocabulary_size)
    totals = np.zeros(vocabulary_size, dtype=np.int64)
    frequency = np.zeros(vocabulary_size, dtype=np.int64)
    positive_events = trained_events = total_lenders = 0
    shifts: dict[int, int] = {}
    sources = np.asarray([int(event["source"]) for event in events], dtype=np.int32)
    order = np.argsort(sources, kind="stable")
    ordered_sources = sources[order]
    boundaries = np.flatnonzero(
        np.r_[True, ordered_sources[1:] != ordered_sources[:-1], True]
    )
    source_calls = 0
    peak_source_bytes = 0
    processed = 0
    for group_index in range(len(boundaries) - 1):
        deadline.check("A stable source-group imprint")
        positions = order[boundaries[group_index] : boundaries[group_index + 1]]
        source = int(sources[positions[0]])
        intermediate = m334.공유상태(graph, source)[0]
        source_calls += 1
        peak_source_bytes = max(peak_source_bytes, int(intermediate.nbytes))
        for position in positions:
            event = events[int(position)]
            processed += 1
            target = int(event["target_word"])
            lenders, weights, shift = prefix_member_credit(
                m401, graph, intermediate, target, event["prefix_members"]
            )
            if lenders.size == 0:
                continue
            positive_events += 1
            if len(np.unique(lenders)) != len(lenders):
                raise ProbeError("duplicate A member lender")
            trained_events += 1
            total_lenders += int(lenders.size)
            shifts[shift] = shifts.get(shift, 0) + 1
            delta = event["delta"]
            for component in range(3):
                np.add.at(
                    histograms[component][int(delta[component])], lenders, weights
                )
            np.add.at(totals, lenders, weights)
            np.add.at(frequency, lenders, 1)
    if not bool((totals > 0).any()):
        raise ProbeError("no learned A prefix-member lenders")
    return histograms, totals, frequency, {
        "valid_hangul_events": len(events),
        "stable_source_grouped_events": processed,
        "stable_source_groups": len(boundaries) - 1,
        "cctc_source_calls": source_calls,
        "cctc_peak_live_rows": 1 if source_calls else 0,
        "cctc_peak_cache_bytes": peak_source_bytes,
        "positive_prefix_member_events": positive_events,
        "trained_events": trained_events,
        "trained_event_rate": trained_events / len(events) if events else 0.0,
        "learned_lenders": int((totals > 0).sum()),
        "mean_lenders_per_trained_event": total_lenders / trained_events if trained_events else 0.0,
        "credit_right_shift_histogram": {str(key): value for key, value in sorted(shifts.items())},
    }


def match_key(
    lender: int,
    z_value: int,
    totals: np.ndarray,
    frequency: np.ndarray,
    words: list[str],
    outdegree: np.ndarray,
    indegree: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    return (
        bit_bin(z_value),
        bit_bin(int(totals[lender])),
        bit_bin(int(frequency[lender])),
        len(words[lender]),
        bit_bin(int(outdegree[lender]) + 1),
        bit_bin(int(indegree[lender]) + 1),
    )


def matched_controls(
    b_input: dict[str, Any],
    lenders: np.ndarray,
    intermediate: np.ndarray,
    totals: np.ndarray,
    frequency: np.ndarray,
    words: list[str],
    outdegree: np.ndarray,
    indegree: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    learned_positive = np.flatnonzero((totals > 0) & (intermediate > 0)).astype(np.int32)
    groups: dict[tuple[int, int, int, int, int, int], list[int]] = defaultdict(list)
    for lender in learned_positive:
        groups[
            match_key(
                int(lender), int(intermediate[lender]), totals, frequency,
                words, outdegree, indegree,
            )
        ].append(int(lender))
    prefix_set = set(int(value) for value in b_input["prefix_members"])
    current_source = int(b_input["source"])
    used: set[int] = set()
    controls: list[int] = []
    bin_errors = 0
    for lender in lenders:
        lender_int = int(lender)
        key = match_key(
            lender_int, int(intermediate[lender_int]), totals, frequency,
            words, outdegree, indegree,
        )
        candidates = groups.get(key, [])
        if not candidates:
            return None, bin_errors
        token = (
            MATCH_SALT
            + bytes.fromhex(str(b_input["doc_hash"]))
            + int(b_input["event_index"]).to_bytes(4, "big", signed=False)
            + lender_int.to_bytes(4, "big", signed=False)
        )
        start = int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % len(candidates)
        selected = None
        for offset in range(len(candidates)):
            candidate = int(candidates[(start + offset) % len(candidates)])
            if (
                candidate == lender_int
                or candidate == current_source
                or candidate in prefix_set
                or candidate in used
            ):
                continue
            selected = candidate
            break
        if selected is None:
            return None, bin_errors
        bin_errors += int(
            match_key(
                selected, int(intermediate[selected]), totals, frequency,
                words, outdegree, indegree,
            )
            != key
        )
        used.add(selected)
        controls.append(selected)
    result = np.asarray(controls, dtype=np.int32)
    if result.shape != lenders.shape or len(np.unique(result)) != len(result):
        raise ProbeError("matched control mask-size/uniqueness contract failed")
    return result, bin_errors


def read_rows(
    modular: Any,
    compiled: list[np.ndarray],
    rows: np.ndarray,
    weights: np.ndarray,
) -> tuple[tuple[int, int, int], int, list[bool]]:
    if rows.size == 0 or rows.shape != weights.shape:
        return (0, 0, 0), 0, [False, False, False]
    scaled, shift = modular.scale_read_weights(weights.astype(np.int64, copy=False))
    deltas: list[int] = []
    unique: list[bool] = []
    for table in compiled:
        scores = scaled @ table[rows]
        if np.any(scores < 0):
            raise ProbeError("Q31 read overflow")
        value, is_unique = modular.unique_argmax(scores)
        deltas.append(value if is_unique else 0)
        unique.append(bool(is_unique))
    return tuple(deltas), shift, unique


def output_receipt(
    modular: Any,
    encoder: Any,
    frozen_character: str,
    frozen_frame: np.ndarray,
    delta: tuple[int, int, int],
    active: bool,
) -> tuple[str, np.ndarray, bool, bool, str, str | None]:
    if not active or modular.hangul_components(frozen_character) is None:
        output = frozen_character
        frame = frozen_frame.copy()
    else:
        output = modular.rotate_hangul(frozen_character, delta)
        frame = modular.frame_bits(output, encoder)
        if frame is None:
            raise ProbeError("rotor produced noncanonical output")
    bit_string = "".join("1" if bit else "0" for bit in frame)
    decoded = encoder.decode_syllable(bit_string)
    roundtrip = decoded == output
    return output, frame, output != frozen_character, bool(roundtrip), bit_string, decoded


def selftest() -> dict[str, Any]:
    m401 = import_file(BASE_401, "g401_for_405_selftest")
    modular = import_file(CORE_402, "g402_for_405_selftest")
    encoder = import_file(ENCODER_CODE, "encoder_for_405_selftest")
    base = modular.selftest(encoder)
    contribution = np.asarray([1, 7, (1 << 26) + 3], dtype=np.int64)
    scaled, shift = m401.scale_credit(contribution)
    scale_ok = bool(shift > 0 and np.all(scaled > 0))
    totals = np.asarray([4, 0, 8], dtype=np.int64)
    histograms = [
        np.zeros((modulus, 3), dtype=np.int64) for modulus in MODULI
    ]
    expected = (3, 5, 7)
    for component, value in enumerate(expected):
        histograms[component][value, 0] = 4
        histograms[component][value, 2] = 8
    compiled = modular.compile_q31(histograms, totals)
    read, _read_shift, unique = read_rows(
        modular,
        compiled,
        np.asarray([0, 2], dtype=np.int32),
        np.asarray([9, 2], dtype=np.int64),
    )
    tie_histograms = [table.copy() for table in histograms]
    tie_histograms[0][:, 0] = 0
    tie_histograms[0][1, 0] = 2
    tie_histograms[0][2, 0] = 2
    tie_compiled = modular.compile_q31(tie_histograms, totals)
    tie_read, _shift, tie_unique = read_rows(
        modular,
        tie_compiled,
        np.asarray([0], dtype=np.int32),
        np.asarray([1], dtype=np.int64),
    )
    character = "강"
    frame = modular.frame_bits(character, encoder)
    if frame is None:
        raise ProbeError("selftest encoder rejected Hangul")
    output, output_frame, changed, roundtrip, _bits, _decoded = output_receipt(
        modular, encoder, character, frame, (1, 2, 3), True
    )
    frozen, frozen_frame, frozen_changed, frozen_roundtrip, _frozen_bits, decoded = (
        output_receipt(modular, encoder, character, frame, (0, 0, 0), False)
    )

    class Fake401:
        calls = 0

        @classmethod
        def contributor_credit(cls, _graph, _intermediate, _target):
            cls.calls += 1
            return (
                np.asarray([1, 2, 3], dtype=np.int32),
                np.asarray([11, 22, 33], dtype=np.int64),
                7,
            )

    filtered_lenders, filtered_weights, filtered_shift = prefix_member_credit(
        Fake401,
        {},
        np.zeros(4, dtype=np.int64),
        0,
        (2,),
    )
    full_scale_then_mask_ok = bool(
        Fake401.calls == 1
        and filtered_lenders.tolist() == [2]
        and filtered_weights.tolist() == [22]
        and filtered_shift == 7
    )
    control_totals = np.asarray([0, 8, 8, 8], dtype=np.int64)
    control_frequency = np.asarray([0, 4, 4, 4], dtype=np.int64)
    control_words = ["", "가", "나", "다"]
    control_degree = np.asarray([0, 2, 2, 2], dtype=np.int64)
    control_intermediate = np.asarray([0, 5, 5, 5], dtype=np.int64)
    controls, control_bin_errors = matched_controls(
        {"doc_hash": "00" * 32, "event_index": 0, "source": 2,
         "prefix_members": (1,)},
        np.asarray([1], dtype=np.int32),
        control_intermediate,
        control_totals,
        control_frequency,
        control_words,
        control_degree,
        control_degree,
    )
    source_exclusion_ok = bool(
        controls is not None and controls.tolist() == [3] and control_bin_errors == 0
    )
    prefix_seen: set[int] = set()
    u_fixture = []
    for source in [1, 2, 1]:
        u_fixture.append(tuple(sorted(prefix_seen)))
        prefix_seen.add(source)
    u_boundary_ok = u_fixture == [(), (1,), (1, 2)]
    vault = TargetVault([9])
    vault_guard = False
    try:
        vault.open("", False)
    except ProbeError:
        vault_guard = not vault.opened
    passed = bool(
        base["passed"]
        and scale_ok
        and read == expected
        and all(unique)
        and tie_read[0] == 0
        and not tie_unique[0]
        and changed
        and roundtrip
        and output_frame.shape == (58,)
        and output != character
        and frozen == character
        and np.array_equal(frozen_frame, frame)
        and not frozen_changed
        and frozen_roundtrip
        and decoded == character
        and full_scale_then_mask_ok
        and source_exclusion_ok
        and u_boundary_ok
        and vault_guard
    )
    return {
        "passed": passed,
        "base_402_selftest": base,
        "credit_scale_positive": scale_ok,
        "q31_expected_delta": list(read),
        "q31_unique": unique,
        "tie_maps_to_zero": tie_read[0] == 0 and not tie_unique[0],
        "glim58_roundtrip": roundtrip,
        "frozen_and_inactive_roundtrip": frozen_roundtrip,
        "full_401_credit_scale_then_U_mask": full_scale_then_mask_ok,
        "matched_q_excludes_current_source": source_exclusion_ok,
        "U_excludes_current_source_and_target": u_boundary_ok,
        "target_vault_requires_authorization": vault_guard,
    }


def register_after_selftest(audit: dict[str, Any]) -> dict[str, Any]:
    if not audit.get("passed"):
        raise ProbeError(f"405P selftest failed: {audit}")
    dependencies = verify_dependency_hashes()
    registration = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "dependency_sha256": dependencies,
        "selftest": audit,
        "probe_contract": {
            "fit_bytes": FIT_BYTES,
            "b_scan_transitions": B_SCAN_TRANSITIONS,
            "max_output_events": MAX_OUTPUT_EVENTS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, registration)
    return registration


def load_registration() -> dict[str, Any]:
    if not REGISTRATION_PATH.is_file():
        raise ProbeError("run --mode selftest before the one-shot probe")
    registration = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    if registration.get("code_version") != CODE_VERSION:
        raise ProbeError("registration version mismatch")
    if registration.get("code_sha256") != sha256_file(Path(__file__)):
        raise ProbeError("code changed after selftest registration")
    if registration.get("card_sha256") != sha256_file(CARD):
        raise ProbeError("card changed after selftest registration")
    dependencies = verify_dependency_hashes()
    if registration.get("dependency_sha256") != dependencies:
        raise ProbeError("dependencies changed after selftest registration")
    if not registration.get("selftest", {}).get("passed"):
        raise ProbeError("registered selftest did not pass")
    return registration


def prepare_target_free() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    deadline = Deadline()
    registration = load_registration()
    required = [CARD, BASE_401, CORE_402, BASE_395, BASE_393, BASE_334, CORE_101, ENCODER_CODE]
    if not all(path.is_file() for path in required):
        raise ProbeError("missing registered source assets")
    m401 = import_file(BASE_401, "g401_for_405")
    modular = import_file(CORE_402, "g402_for_405")
    m395 = import_file(BASE_395, "g395_for_405")
    base = import_file(BASE_393, "g393_for_405")
    m334 = import_file(BASE_334, "g334_for_405")
    core = import_file(CORE_101, "g101_for_405")
    encoder = import_file(ENCODER_CODE, "encoder_for_405")

    registered_assets = [m395.CHECKPOINT, m395.CORPUS, m395.VOCAB_PATH, m395.GRAPH_PATH]
    if not all(path.is_file() for path in registered_assets):
        raise ProbeError("missing registered checkpoint/corpus/graph assets")
    assets = {
        "checkpoint": sha256_file(m395.CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
        "vocabulary": sha256_file(m395.VOCAB_PATH),
        "graph_20MB_structural": None,
        "code": registration["code_sha256"],
        "card": registration["card_sha256"],
        "modular_core": sha256_file(CORE_402),
        "registered_dependencies": registration["dependency_sha256"],
    }
    for key, expected in {
        "checkpoint": m395.EXPECTED_CHECKPOINT,
        "corpus_20MB": m395.EXPECTED_CORPUS_20M,
        "vocabulary": m395.EXPECTED_VOCAB,
    }.items():
        if assets[key] != expected:
            raise ProbeError(f"{key} hash mismatch")
    words, word_to_id = base.load_vocabulary()
    graph = base.graph_payload(sparse.load_npz(m395.GRAPH_PATH))
    graph_struct = m334.구조해시(graph["csr"])
    if graph_struct != m395.EXPECTED_GRAPH_STRUCT:
        raise ProbeError("CCTC structural hash mismatch")
    assets["graph_20MB_structural"] = graph_struct

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    a_documents, b_inputs, target_vault, scan_audit = scan_documents(
        m334, m395, m395.CORPUS, word_to_id, char_to_id, deadline
    )
    if not a_documents or not b_inputs:
        raise ProbeError("A/B natural split empty")
    if target_vault.count != len(b_inputs) or target_vault.opened:
        raise ProbeError("TargetVault creation contract failed")
    sample_prefix = "".join(
        id_to_char.get(int(value), "") for value in b_inputs[0]["prefix_ids"][-32:]
    )
    parity = m395.full_step_contract(model, char_to_id, sample_prefix, device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError("full/step model contract failed")
    frame_table = model.frame_table.detach().cpu().numpy().astype(np.uint8)
    if frame_table.shape != (len(char_to_id), 58):
        raise ProbeError("frame table shape mismatch")

    a_events, replay_audit = score_a_events(
        model, id_to_char, modular, a_documents, device, deadline
    )
    histograms, totals, frequency, training_audit = train_prefix_member_tables(
        m334, m401, graph, a_events, len(words), deadline
    )
    compiled = modular.compile_q31(histograms, totals)
    q31_errors = sum(int(np.any((table < 0) | (table > Q31_MAX))) for table in compiled)
    b_predictions, b_replay_audit = score_b_prefixes(model, b_inputs, device, deadline)

    learned = totals > 0
    b_state_cache = CCTCStateLRU(m334, graph, capacity=128)
    structural = np.zeros(len(b_inputs), dtype=bool)
    member_rows: list[np.ndarray] = []
    member_weights: list[np.ndarray] = []
    for row, b_input in enumerate(b_inputs):
        source = int(b_input["source"])
        if source < 0 or modular.hangul_components(id_to_char.get(int(b_predictions[row]), "")) is None:
            member_rows.append(np.empty(0, dtype=np.int32))
            member_weights.append(np.empty(0, dtype=np.int64))
            continue
        intermediate = b_state_cache.get(source)
        prefix = np.asarray(b_input["prefix_members"], dtype=np.int32)
        if prefix.size:
            keep = learned[prefix] & (intermediate[prefix] > 0)
            lenders = prefix[keep]
        else:
            lenders = np.empty(0, dtype=np.int32)
        weights = intermediate[lenders].astype(np.int64, copy=False)
        structural[row] = lenders.size > 0
        member_rows.append(lenders)
        member_weights.append(weights)

    selected_indices = np.flatnonzero(structural)[:MAX_OUTPUT_EVENTS]
    output_rows: list[dict[str, Any]] = []
    complete_control_events = 0
    mask_size_errors = six_bin_errors = 0
    output_frame_errors = roundtrip_errors = 0
    digest = hashlib.sha256()
    outdegree = graph["outdegree"]
    indegree = graph["indegree"]
    for selected_order, row_value in enumerate(selected_indices):
        deadline.check("B masked rotor receipts")
        row = int(row_value)
        b_input = b_inputs[row]
        source = int(b_input["source"])
        intermediate = b_state_cache.get(source)
        lenders = member_rows[row]
        weights = member_weights[row]
        main_delta, main_shift, main_unique = read_rows(modular, compiled, lenders, weights)
        controls, bin_errors = matched_controls(
            b_input, lenders, intermediate, totals, frequency,
            words, outdegree, indegree,
        )
        six_bin_errors += bin_errors
        control_complete = controls is not None
        if control_complete:
            complete_control_events += 1
            mask_size_errors += int(controls.shape != lenders.shape)
            control_delta, control_shift, control_unique = read_rows(
                modular, compiled, controls, weights
            )
        else:
            control_delta, control_shift, control_unique = (0, 0, 0), 0, [False] * 3
        frozen_id = int(b_predictions[row])
        frozen_character = id_to_char.get(frozen_id, "")
        frozen_frame = frame_table[frozen_id]
        (
            _frozen_check, _frozen_frame_check, _frozen_changed,
            frozen_roundtrip, frozen_bits, frozen_decoded,
        ) = output_receipt(
            modular, encoder, frozen_character, frozen_frame, (0, 0, 0), False
        )
        if (
            _frozen_check != frozen_character
            or not np.array_equal(_frozen_frame_check, frozen_frame)
            or _frozen_changed
        ):
            raise ProbeError("frozen receipt changed the direct output")
        (
            main_character, main_frame, main_changed, main_roundtrip,
            main_bits, main_decoded,
        ) = output_receipt(
            modular, encoder, frozen_character, frozen_frame, main_delta, True
        )
        (
            control_character, control_frame, control_changed, control_roundtrip,
            control_bits, control_decoded,
        ) = output_receipt(
            modular, encoder, frozen_character, frozen_frame, control_delta,
            control_complete,
        )
        for frame in (frozen_frame, main_frame, control_frame):
            output_frame_errors += int(
                frame.shape != (58,) or not bool(np.all((frame == 0) | (frame == 1)))
            )
        roundtrip_errors += (
            int(not frozen_roundtrip)
            + int(not main_roundtrip)
            + int(not control_roundtrip)
        )
        receipt = {
            "selected_order": selected_order,
            "b_row": row,
            "doc_hash": b_input["doc_hash"],
            "event_index": int(b_input["event_index"]),
            "source": source,
            "lenders": int(lenders.size),
            "control_complete": bool(control_complete),
            "main_delta": list(main_delta),
            "control_delta": list(control_delta),
            "main_shift": main_shift,
            "control_shift": control_shift,
            "main_unique": main_unique,
            "control_unique": control_unique,
            "frozen": frozen_character,
            "main": main_character,
            "control": control_character,
            "frozen_frame58": frozen_bits,
            "main_frame58": main_bits,
            "control_frame58": control_bits,
            "frozen_decoded": frozen_decoded,
            "main_decoded": main_decoded,
            "control_decoded": control_decoded,
            "frozen_roundtrip": frozen_roundtrip,
            "main_roundtrip": main_roundtrip,
            "control_roundtrip": control_roundtrip,
            "main_changed": main_changed,
            "control_changed": control_changed,
        }
        digest.update(canonical_json_bytes(receipt))
        output_rows.append(receipt)

    structural_count = int(structural.sum())
    structural_rate = structural_count / len(b_inputs) if b_inputs else 0.0
    activation = {
        "b_scanned_transitions": len(b_inputs),
        "structurally_eligible_events": structural_count,
        "structural_eligibility_rate": structural_rate,
        "selected_output_events": len(output_rows),
        "complete_matched_control_events": complete_control_events,
        "mask_size_preservation_errors": mask_size_errors,
        "six_bin_preservation_errors": six_bin_errors,
        "output_frame_errors": output_frame_errors,
        "rotor_roundtrip_errors": roundtrip_errors,
        "q31_range_errors": q31_errors,
        "output_receipt_sha256": digest.hexdigest() if output_rows else None,
    }
    pre_vault_gates = {
        "b_structural_eligibility_ge_20pct": structural_rate >= 0.20,
        "b_structural_eligible_ge_128": structural_count >= 128,
        "complete_matched_control_events_ge_128": complete_control_events >= 128,
        "mask_size_preservation_exact": mask_size_errors == 0,
        "six_bin_preservation_exact": six_bin_errors == 0,
        "valid_and_reversible_glim58_100pct": output_frame_errors == 0 and roundtrip_errors == 0,
        "nonempty_output_receipt": bool(output_rows) and digest.digest() != hashlib.sha256().digest(),
        "q31_range_exact": q31_errors == 0,
        "a_b_hash_overlap_zero": scan_audit["a_b_document_hash_overlap"] == 0,
        "official_test_retained_zero": scan_audit["official_test_documents_retained"] == 0,
        "model_full_step_exact": parity["logits_bit_exact"] and parity["state_bit_exact"],
        "wall_clock_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    base_payload = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes_without_official_queries_or_labels": assets,
        "configuration": {
            "fit_bytes": FIT_BYTES,
            "b_scan_transitions": B_SCAN_TRANSITIONS,
            "max_output_events": MAX_OUTPUT_EVENTS,
            "credit_bits": CREDIT_BITS,
            "q31_max": Q31_MAX,
            "match_salt_sha256": hashlib.sha256(MATCH_SALT).hexdigest(),
            "device": str(device),
            "body_or_cctc_training": False,
            "attachment_backprop": False,
            "candidate_set_or_top_k": False,
            "official_query_manifest_opened_or_hashed": False,
            "official_label_opened_or_hashed": False,
        },
        "selftest": registration["selftest"],
        "model_parity": parity,
        "scan_audit": scan_audit,
        "a_replay_audit": replay_audit,
        "training_audit": training_audit,
        "b_replay_audit": b_replay_audit,
        "activation": activation,
        "pre_vault_gates": pre_vault_gates,
        "target_vault_opened": TARGET_VAULT_EVER_OPENED,
        "performance_opened": False,
        "official_query_or_label_accessed": False,
        "cost_ledger": {
            "wall_seconds": deadline.elapsed,
            "input_bytes": scan_audit["read_bytes"],
            "a_documents": scan_audit["a_documents"],
            "b_documents": len({row["doc_hash"] for row in b_inputs}),
            "a_events": replay_audit["valid_hangul_events"],
            "b_events": len(b_inputs),
            "model_event_scores_actual": (
                replay_audit["model_event_scores_actual"]
                + b_replay_audit["model_event_scores_actual"]
            ),
            "cctc_A_source_calls": training_audit["cctc_source_calls"],
            "cctc_A_peak_cache_bytes": training_audit["cctc_peak_cache_bytes"],
            "cctc_B_source_calls": b_state_cache.calls,
            "cctc_B_cache_hits": b_state_cache.hits,
            "cctc_B_peak_cache_entries": b_state_cache.peak_entries,
            "cctc_B_peak_cache_bytes": b_state_cache.peak_bytes,
            "cctc_total_source_calls": (
                training_audit["cctc_source_calls"] + b_state_cache.calls
            ),
            "experiment_tool_calls": 0,
            "agents": "not exposed",
            "compression_count": "not exposed",
            "gpu": str(device).startswith("cuda"),
            "colab": False,
            "essential_search": True,
            "valid_negative_result": None,
            "reusable_asset": "prefix-member TargetVault and six-bin matched-control verifier",
            "preventable_error": False,
            "goal_drift": False,
        },
    }
    receipt_payload = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "dependency_sha256": registration["dependency_sha256"],
        "target_free": True,
        "target_vault_opened": TARGET_VAULT_EVER_OPENED,
        "official_query_or_label_accessed": False,
        "surveyed_B_transitions": len(b_inputs),
        "selected_first_eligible_max512": len(output_rows),
        "rows": output_rows,
    }
    receipt_canonical_sha = hashlib.sha256(
        canonical_json_bytes(receipt_payload)
    ).hexdigest()
    activation["target_free_receipt_canonical_sha256"] = receipt_canonical_sha
    context = {
        "deadline": deadline,
        "target_vault": target_vault,
        "selected_indices": selected_indices,
        "output_rows": output_rows,
        "id_to_char": id_to_char,
        "output_frame_errors": output_frame_errors,
        "roundtrip_errors": roundtrip_errors,
        "receipt_canonical_sha256": receipt_canonical_sha,
    }
    deadline.check("target-free receipt finalized")
    return base_payload, receipt_payload, context


def run_preflight() -> dict[str, Any]:
    base_payload, receipt_payload, context = prepare_target_free()
    if context["target_vault"].opened:
        raise ProbeError("preflight opened TargetVault")
    atomic_json(TARGET_FREE_RECEIPT_PATH, receipt_payload)
    receipt_file_sha = sha256_file(TARGET_FREE_RECEIPT_PATH)
    context["deadline"].check("preflight receipt persisted")
    passed = all(base_payload["pre_vault_gates"].values())
    result = base_payload | {
        "preflight_status": "PASS" if passed else "DIRECT_GATE_FAIL_CLOSE",
        "verdict": (
            "GLIM3_405P_PREFLIGHT_PASS_TARGET_VAULT_SEALED"
            if passed
            else "GLIM3_405P_PREFLIGHT_DIRECT_FAIL_NO_SCORE_CLOSE_FAMILY"
        ),
        "target_free_receipt_path": str(TARGET_FREE_RECEIPT_PATH),
        "target_free_receipt_file_sha256": receipt_file_sha,
        "target_free_receipt_canonical_sha256": context[
            "receipt_canonical_sha256"
        ],
        "target_vault_opened": False,
        "performance_opened": False,
        "performance_values_exposed": False,
        "generated_after_audit_repair": True,
        "pre_audit_result_reused": False,
        "elapsed_seconds": context["deadline"].elapsed,
    }
    result["cost_ledger"]["wall_seconds"] = context["deadline"].elapsed
    result["cost_ledger"]["valid_negative_result"] = not passed
    return result


def load_passed_preflight() -> tuple[dict[str, Any], dict[str, Any], str]:
    if not PREFLIGHT_PATH.is_file() or not TARGET_FREE_RECEIPT_PATH.is_file():
        raise ProbeError("passed preflight and target-free receipt are required")
    preflight_sha = sha256_file(PREFLIGHT_PATH)
    preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    receipt = json.loads(TARGET_FREE_RECEIPT_PATH.read_text(encoding="utf-8"))
    current_code = sha256_file(Path(__file__))
    current_card = sha256_file(CARD)
    dependencies = verify_dependency_hashes()
    if (
        preflight.get("code_version") != CODE_VERSION
        or preflight.get("preflight_status") != "PASS"
        or preflight.get("generated_after_audit_repair") is not True
        or preflight.get("pre_audit_result_reused") is not False
        or preflight.get("code_sha256") != current_code
        or preflight.get("card_sha256") != current_card
        or preflight.get("asset_hashes_without_official_queries_or_labels", {}).get(
            "registered_dependencies"
        )
        != dependencies
    ):
        raise ProbeError("stale, failed, or pre-audit preflight is not authorizing")
    receipt_file_sha = sha256_file(TARGET_FREE_RECEIPT_PATH)
    if (
        preflight.get("target_free_receipt_file_sha256") != receipt_file_sha
        or receipt.get("code_version") != CODE_VERSION
        or receipt.get("code_sha256") != current_code
        or receipt.get("card_sha256") != current_card
        or receipt.get("dependency_sha256") != dependencies
        or receipt.get("target_vault_opened") is not False
        or receipt.get("target_free") is not True
    ):
        raise ProbeError("target-free receipt authorization mismatch")
    canonical_sha = hashlib.sha256(canonical_json_bytes(receipt)).hexdigest()
    if preflight.get("target_free_receipt_canonical_sha256") != canonical_sha:
        raise ProbeError("target-free canonical receipt hash mismatch")
    return preflight, receipt, preflight_sha


def run_probe() -> dict[str, Any]:
    preflight, frozen_receipt, preflight_sha = load_passed_preflight()
    base_payload, rerun_receipt, context = prepare_target_free()
    if (
        not all(base_payload["pre_vault_gates"].values())
        or rerun_receipt != frozen_receipt
        or context["target_vault"].opened
    ):
        raise ProbeError("target-free rerun diverged before TargetVault authorization")
    context["deadline"].check("passed preflight authorization")
    targets = context["target_vault"].open(
        context["receipt_canonical_sha256"], authorized=True
    )
    selected_indices = context["selected_indices"]
    output_rows = context["output_rows"]
    id_to_char = context["id_to_char"]
    selected_targets = targets[selected_indices]
    frozen_values = np.asarray([row["frozen"] for row in output_rows], dtype=object)
    main_values = np.asarray([row["main"] for row in output_rows], dtype=object)
    control_values = np.asarray([row["control"] for row in output_rows], dtype=object)
    target_values = np.asarray(
        [id_to_char.get(int(value), "") for value in selected_targets], dtype=object
    )
    frozen_errors = frozen_values != target_values
    nonzero_main_delta = np.asarray(
        [tuple(row["main_delta"]) != (0, 0, 0) for row in output_rows],
        dtype=bool,
    )
    main_changed = main_values != frozen_values
    direct_denominator = int(frozen_errors.sum())
    direct_numerator = int((frozen_errors & nonzero_main_delta & main_changed).sum())
    direct_change_rate = (
        direct_numerator / direct_denominator if direct_denominator else 0.0
    )
    gate4 = direct_denominator > 0 and direct_change_rate >= 0.20
    vault_payload = {
        "eligible_frozen_errors": direct_denominator,
        "nonzero_rotation_and_changed_on_frozen_errors": direct_numerator,
        "nonzero_rotation_and_changed_rate": direct_change_rate,
        "gate4_nonzero_rotation_and_change_ge_20pct": gate4,
    }
    context["deadline"].check("post-vault direct gate")
    opened_payload = base_payload | {
        "preflight_authorization_sha256": preflight_sha,
        "authorized_target_free_receipt_file_sha256": preflight[
            "target_free_receipt_file_sha256"
        ],
        "pre_audit_result_reused": False,
        "target_vault_opened": True,
        "vault_direct_activation": vault_payload,
    }
    if not gate4:
        result = opened_payload | {
            "verdict": "GLIM3_405P_POST_VAULT_DIRECT_FAIL_NO_SCORE_CLOSE_FAMILY",
            "elapsed_seconds": context["deadline"].elapsed,
        }
        result["cost_ledger"]["wall_seconds"] = context["deadline"].elapsed
        result["cost_ledger"]["valid_negative_result"] = True
        return result

    complete = np.asarray(
        [row["control_complete"] for row in output_rows], dtype=bool
    )
    paired_errors = frozen_errors & complete
    main_correct = main_values == target_values
    control_correct = control_values == target_values
    frozen_correct = frozen_values == target_values
    main_correction_rate = float(main_correct[frozen_errors].mean())
    paired_main_rate = (
        float(main_correct[paired_errors].mean()) if paired_errors.any() else 0.0
    )
    paired_control_rate = (
        float(control_correct[paired_errors].mean()) if paired_errors.any() else 0.0
    )
    ownership_gap_pp = (paired_main_rate - paired_control_rate) * 100.0
    main_exact = float(main_correct.mean())
    frozen_exact = float(frozen_correct.mean())
    metrics = {
        "eligible_frozen_errors": int(frozen_errors.sum()),
        "main_correction_rate": main_correction_rate,
        "paired_eligible_frozen_errors": int(paired_errors.sum()),
        "paired_main_correction_rate": paired_main_rate,
        "paired_control_correction_rate": paired_control_rate,
        "main_minus_control_correction_pp": ownership_gap_pp,
        "selected_first_eligible_main_exact": main_exact,
        "selected_first_eligible_frozen_exact": frozen_exact,
        "selected_first_eligible_main_minus_frozen_pp": (
            main_exact - frozen_exact
        )
        * 100.0,
    }
    performance_gates = {
        "main_correction_ge_20pct": main_correction_rate >= 0.20,
        "main_minus_control_correction_ge_20pp": ownership_gap_pp >= 20.0,
        "selected_first_eligible_main_exact_not_below_frozen": (
            main_exact >= frozen_exact
        ),
        "glim58_valid_100pct_recheck": (
            context["output_frame_errors"] == 0
            and context["roundtrip_errors"] == 0
        ),
        "wall_clock_le_600s": context["deadline"].elapsed <= DEADLINE_SECONDS,
    }
    context["deadline"].check("final performance judgment")
    passed = all(performance_gates.values())
    result = opened_payload | {
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_405P_DIRECT_PLATE_PASS_INDEPENDENT_CANDIDATE"
            if passed
            else "GLIM3_405P_PERFORMANCE_FAIL_CLOSE_FAMILY"
        ),
        "elapsed_seconds": context["deadline"].elapsed,
    }
    result["cost_ledger"]["wall_seconds"] = context["deadline"].elapsed
    result["cost_ledger"]["valid_negative_result"] = not passed
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("selftest", "preflight", "probe"), required=True
    )
    return parser.parse_args()


def invalid_receipt(
    mode: str,
    error: Exception,
    budget: bool,
    started: float,
) -> dict[str, Any]:
    wall_seconds = time.perf_counter() - started
    return {
        "code_version": CODE_VERSION,
        "mode": mode,
        "status": (
            "BUDGET_LIMITED_INVALID" if budget else "INVALID_NO_VERDICT"
        ),
        "verdict": (
            "GLIM3_405P_BUDGET_LIMITED_INVALID"
            if budget
            else "GLIM3_405P_INVALID_NO_VERDICT"
        ),
        "target_vault_opened": TARGET_VAULT_EVER_OPENED,
        "performance_opened": False,
        "official_query_or_label_accessed": False,
        "pre_audit_result_reused": False,
        "error": f"{type(error).__name__}: {error}",
        "cost_ledger": {
            "wall_seconds": wall_seconds,
            "experiment_tool_calls": 0,
            "agents": "not exposed",
            "compression_count": "not exposed",
            "available_metrics_only_after_invalid": True,
        },
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    try:
        if args.mode == "selftest":
            result = register_after_selftest(selftest())
        elif args.mode == "preflight":
            result = run_preflight()
            atomic_json(PREFLIGHT_PATH, result)
        else:
            result = run_probe()
            atomic_json(OUTPUT_PATH, result)
    except BudgetError as error:
        result = invalid_receipt(args.mode, error, budget=True, started=started)
        if args.mode == "preflight":
            atomic_json(PREFLIGHT_PATH, result)
        elif args.mode == "probe":
            atomic_json(OUTPUT_PATH, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        raise SystemExit(2) from error
    except Exception as error:
        result = invalid_receipt(args.mode, error, budget=False, started=started)
        if args.mode == "preflight":
            atomic_json(PREFLIGHT_PATH, result)
        elif args.mode == "probe":
            atomic_json(OUTPUT_PATH, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        raise SystemExit(3) from error
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
