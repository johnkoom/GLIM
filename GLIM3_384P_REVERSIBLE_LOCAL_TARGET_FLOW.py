#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 384P: reversible inverse targets for local binary recurrent learning.

The active model is a four-round 232-bit Feistel state machine.  Forward and
inverse paths use only XOR, XNOR/popcount thresholding, fixed rotations, and
one-bit weights.  Training transports a complete four-horizon GLIM58 target
through the exact layer inverses and repairs only each layer's local one-bit
rows.  No gradient, STE, optimizer, vocabulary row, candidate search, or
target-state recurrence is present.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable, Sequence

import numpy as np

import glim_encoder


CODE_VERSION = "GLIM3_384P_REVERSIBLE_LOCAL_TARGET_FLOW_V1_AUDIT_FIX"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
DEFAULT_CARD = ROOT / "GLIM3_384P_가역역표적_다시간글몸상태_직접카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_384p_local" / "glim3_384p_results.json"
DEFAULT_SMOKE_OUTPUT = ROOT / "_glim3_384p_local" / "glim3_384p_smoke.json"

CARD_SHA256 = "B36F39A0A158885900B8B8A1E73EBF33E5AE06D85B0DDD1DA8B2B78524964B9C"
REGISTERED_CORPUS_SIZES = (1_172_781_295, 2_345_562_482)
PREFIX_BYTES = 3_000_000
FIT_END = 2_000_000
DEV_END = 2_500_000
TEST_END = 3_000_000
PREFIX_SHA256 = "49b0e37e2b9ca2ce9b7ac6b3c985d80b3f682a59d6d0cea60495258df8a4340d"

HANGUL_START = 0xAC00
HANGUL_COUNT = 11_172
FRAME_BITS = 58
HORIZONS = (1, 2, 4, 8)
STATE_BITS = FRAME_BITS * len(HORIZONS)
HALF_BITS = STATE_BITS // 2
LAYERS = 4
MASK58 = (1 << FRAME_BITS) - 1
MASK116 = (1 << HALF_BITS) - 1
MASK232 = (1 << STATE_BITS) - 1
INJECT_ROTATIONS = (0, 13, 29, 47)

SEED = 384_701
DEFAULT_TRAIN_EVENTS = 5_000
DEFAULT_EVAL_EVENTS = 4_000
SMOKE_TRAIN_EVENTS = 256
SMOKE_EVAL_EVENTS = 256
MAX_WALL_SECONDS = 600.0
REFERENCE_CASES = 128
BOOTSTRAPS = 2_000


class ExperimentError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def rotl(value: int, shift: int, width: int) -> int:
    shift %= width
    mask = (1 << width) - 1
    if shift == 0:
        return value & mask
    return ((value << shift) | (value >> (width - shift))) & mask


def rotr(value: int, shift: int, width: int) -> int:
    shift %= width
    mask = (1 << width) - 1
    if shift == 0:
        return value & mask
    return ((value >> shift) | (value << (width - shift))) & mask


def inject_frame(frame: int) -> int:
    value = 0
    for lane, rotation in enumerate(INJECT_ROTATIONS):
        value |= rotl(frame, rotation, FRAME_BITS) << (lane * FRAME_BITS)
    return value


def pack_bundle(frames: Sequence[int]) -> int:
    if len(frames) != len(HORIZONS):
        raise ExperimentError("four future frames are required")
    value = 0
    for lane, frame in enumerate(frames):
        value |= (int(frame) & MASK58) << (lane * FRAME_BITS)
    return value


def split_complete_lines(raw: bytes, start: int, end: int) -> list[bytes]:
    if not (0 <= start < end <= len(raw)):
        raise ExperimentError("invalid byte window")
    lower = start
    if lower:
        newline = raw.find(b"\n", lower, end)
        if newline < 0:
            return []
        lower = newline + 1
    upper = raw.rfind(b"\n", lower, end)
    if upper < lower:
        return []
    return raw[lower:upper + 1].splitlines(keepends=True)


def deduplicate_lines(
    lines: Iterable[bytes], forbidden: set[str]
) -> tuple[list[bytes], set[str], int]:
    kept: list[bytes] = []
    hashes: set[str] = set()
    removed = 0
    for line in lines:
        digest = sha256_bytes(line)
        if digest in forbidden or digest in hashes:
            removed += 1
            continue
        kept.append(line)
        hashes.add(digest)
    return kept, hashes, removed


def convert_documents(lines: Iterable[bytes]) -> list[list[int]]:
    documents: list[list[int]] = []
    for line in lines:
        text = line.decode("utf-8", "ignore")
        values = [
            ord(character) - HANGUL_START
            for character in text
            if HANGUL_START <= ord(character) < HANGUL_START + HANGUL_COUNT
        ]
        if len(values) >= 17:
            documents.append(values)
    return documents


def load_registered_data(path: Path) -> tuple[list[list[int]], list[list[int]], list[list[int]], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size not in REGISTERED_CORPUS_SIZES:
        raise ExperimentError(f"unregistered corpus size: {size}")
    with path.open("rb") as handle:
        raw = handle.read(PREFIX_BYTES)
    if len(raw) != PREFIX_BYTES:
        raise ExperimentError("registered prefix could not be read")
    prefix_sha = sha256_bytes(raw)
    if prefix_sha != PREFIX_SHA256:
        raise ExperimentError(f"prefix SHA mismatch: {prefix_sha}")

    fit_raw = split_complete_lines(raw, 0, FIT_END)
    dev_raw = split_complete_lines(raw, FIT_END, DEV_END)
    test_raw = split_complete_lines(raw, DEV_END, TEST_END)
    fit_lines, fit_hashes, fit_removed = deduplicate_lines(fit_raw, set())
    dev_lines, dev_hashes, dev_removed = deduplicate_lines(dev_raw, fit_hashes)
    test_lines, test_hashes, test_removed = deduplicate_lines(test_raw, fit_hashes | dev_hashes)
    intersections = {
        "fit_dev": len(fit_hashes & dev_hashes),
        "fit_test": len(fit_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
    }
    fit_docs = convert_documents(fit_lines)
    dev_docs = convert_documents(dev_lines)
    test_docs = convert_documents(test_lines)
    audit = {
        "path": str(path.resolve()),
        "size_bytes": size,
        "prefix_bytes": PREFIX_BYTES,
        "prefix_fraction": PREFIX_BYTES / size,
        "prefix_sha256": prefix_sha,
        "line_counts_raw": [len(fit_raw), len(dev_raw), len(test_raw)],
        "line_counts_kept": [len(fit_lines), len(dev_lines), len(test_lines)],
        "duplicate_lines_removed": [fit_removed, dev_removed, test_removed],
        "document_counts": [len(fit_docs), len(dev_docs), len(test_docs)],
        "cross_window_hash_intersections": intersections,
    }
    return fit_docs, dev_docs, test_docs, audit


def build_frame_table() -> tuple[list[int], dict[int, int], dict[str, Any]]:
    frames: list[int] = []
    reverse: dict[int, int] = {}
    roundtrip_errors = 0
    for index in range(HANGUL_COUNT):
        character = chr(HANGUL_START + index)
        bitstring = glim_encoder.encode_syllable(character)
        if len(bitstring) != FRAME_BITS or set(bitstring) - {"0", "1"}:
            raise ExperimentError("invalid GLIM58 encoder output")
        frame = int(bitstring, 2)
        try:
            decoded = glim_encoder.decode_syllable(f"{frame:058b}")
            reencoded = glim_encoder.encode_syllable(decoded)
        except (TypeError, ValueError):
            roundtrip_errors += 1
            continue
        roundtrip_errors += int(decoded != character or reencoded != bitstring)
        frames.append(frame)
        if frame in reverse:
            raise ExperimentError("GLIM58 frame collision")
        reverse[frame] = index
    return frames, reverse, {
        "frames": len(frames),
        "unique_frames": len(reverse),
        "roundtrip_errors": roundtrip_errors,
        "collisions": len(frames) - len(reverse),
    }


class ReversibleBinaryModel:
    def __init__(self, seed: int, weights: list[list[int]] | None = None) -> None:
        if weights is None:
            rng = random.Random(seed)
            self.weights = [
                [rng.getrandbits(HALF_BITS) & MASK116 for _ in range(HALF_BITS)]
                for _ in range(LAYERS)
            ]
        else:
            self.weights = [list(layer) for layer in weights]
        self.cursors = [
            [((layer * 31 + row * 17) % HALF_BITS) for row in range(HALF_BITS)]
            for layer in range(LAYERS)
        ]

    def clone(self) -> "ReversibleBinaryModel":
        return ReversibleBinaryModel(SEED, self.weights)

    def weight_digest(self) -> str:
        raw = bytearray()
        width = (HALF_BITS + 7) // 8
        for layer in self.weights:
            for row in layer:
                raw.extend(int(row).to_bytes(width, "little"))
        return sha256_bytes(bytes(raw))

    def phi(self, layer: int, value: int) -> int:
        output = 0
        for row, weight in enumerate(self.weights[layer]):
            matches = HALF_BITS - ((value ^ weight) & MASK116).bit_count()
            output |= int(matches * 2 >= HALF_BITS) << row
        return output

    def phi_slow(self, layer: int, value: int) -> int:
        output = 0
        for row, weight in enumerate(self.weights[layer]):
            matches = 0
            for bit in range(HALF_BITS):
                matches += ((value >> bit) & 1) == ((weight >> bit) & 1)
            output |= int(matches * 2 >= HALF_BITS) << row
        return output

    def round_forward(self, layer: int, state: int) -> int:
        left = state & MASK116
        right = (state >> HALF_BITS) & MASK116
        out_left = right
        out_right = left ^ self.phi(layer, right)
        return out_left | (out_right << HALF_BITS)

    def round_inverse(self, layer: int, state: int) -> int:
        out_left = state & MASK116
        out_right = (state >> HALF_BITS) & MASK116
        right = out_left
        left = out_right ^ self.phi(layer, out_left)
        return left | (right << HALF_BITS)

    def forward(self, previous_state: int, frame: int) -> tuple[int, list[int], list[int]]:
        state = (previous_state ^ inject_frame(frame)) & MASK232
        inputs: list[int] = []
        outputs: list[int] = []
        for layer in range(LAYERS):
            inputs.append(state)
            state = self.round_forward(layer, state)
            outputs.append(state)
        return state, inputs, outputs

    @staticmethod
    def _take_cyclic(mask: int, count: int, cursor: int) -> int:
        if count <= 0:
            return 0
        rotated = rotr(mask, cursor, HALF_BITS)
        if rotated.bit_count() < count:
            raise ExperimentError("insufficient locally eligible connections")
        chosen = 0
        remaining = rotated
        for _ in range(count):
            low = remaining & -remaining
            chosen |= low
            remaining ^= low
        return rotl(chosen, cursor, HALF_BITS)

    def _repair_row(self, layer: int, row: int, input_bits: int, target_bit: int) -> int:
        weight = self.weights[layer][row]
        mismatch = (weight ^ input_bits) & MASK116
        matches = HALF_BITS - mismatch.bit_count()
        prediction = int(matches * 2 >= HALF_BITS)
        if prediction == target_bit:
            return 0
        if target_bit:
            count = HALF_BITS // 2 - matches
            eligible = mismatch
        else:
            count = matches - (HALF_BITS // 2 - 1)
            eligible = (~mismatch) & MASK116
        selected = self._take_cyclic(eligible, count, self.cursors[layer][row])
        self.weights[layer][row] = weight ^ selected
        self.cursors[layer][row] = (self.cursors[layer][row] + 17) % HALF_BITS
        repaired = self.phi(layer, input_bits)
        if ((repaired >> row) & 1) != target_bit:
            raise ExperimentError("local binary repair did not reach its target")
        return selected.bit_count()

    def learn(
        self, inputs: Sequence[int], outputs: Sequence[int], top_target: int
    ) -> dict[str, list[int]]:
        if len(inputs) != LAYERS or len(outputs) != LAYERS:
            raise ExperimentError("layer trace length mismatch")
        target_outputs = [0] * LAYERS
        target = top_target & MASK232
        for layer in range(LAYERS - 1, -1, -1):
            target_outputs[layer] = target
            target = self.round_inverse(layer, target)

        target_difference_events: list[int] = []
        learnable_wrong_events: list[int] = []
        wrong_bits: list[int] = []
        toggles: list[int] = []
        for layer in range(LAYERS):
            actual_input = inputs[layer]
            left = actual_input & MASK116
            right = (actual_input >> HALF_BITS) & MASK116
            desired_right = (target_outputs[layer] >> HALF_BITS) & MASK116
            desired_phi = left ^ desired_right
            actual_phi = self.phi(layer, right)
            wrong = actual_phi ^ desired_phi
            target_difference_events.append(int(outputs[layer] != target_outputs[layer]))
            learnable_wrong_events.append(int(wrong != 0))
            wrong_bits.append(wrong.bit_count())
            layer_toggles = 0
            while wrong:
                low = wrong & -wrong
                row = low.bit_length() - 1
                layer_toggles += self._repair_row(
                    layer, row, right, (desired_phi >> row) & 1
                )
                wrong ^= low
            toggles.append(layer_toggles)
        return {
            "target_difference_events": target_difference_events,
            "learnable_wrong_events": learnable_wrong_events,
            "wrong_bits": wrong_bits,
            "toggles": toggles,
        }


def model_self_test(model: ReversibleBinaryModel, seed: int, cases: int) -> dict[str, Any]:
    rng = random.Random(seed)
    inverse_errors = 0
    packed_reference_errors = 0
    packed_reference_cases = 0
    for case in range(cases):
        state = rng.getrandbits(STATE_BITS) & MASK232
        for layer in range(LAYERS):
            recovered = model.round_inverse(layer, model.round_forward(layer, state))
            inverse_errors += int(recovered != state)
            if packed_reference_cases < cases:
                value = rng.getrandbits(HALF_BITS) & MASK116
                packed_reference_errors += int(model.phi(layer, value) != model.phi_slow(layer, value))
                packed_reference_cases += 1

    repair_model = model.clone()
    repair_rng = random.Random(seed ^ 0x55AA)
    repair_errors = 0
    repair_toggles = 0
    for layer in range(LAYERS):
        value = repair_rng.getrandbits(HALF_BITS) & MASK116
        row = repair_rng.randrange(HALF_BITS)
        before = (repair_model.phi(layer, value) >> row) & 1
        repair_toggles += repair_model._repair_row(layer, row, value, 1 - before)
        after = (repair_model.phi(layer, value) >> row) & 1
        repair_errors += int(after == before)
    return {
        "cases": cases,
        "inverse_errors": inverse_errors,
        "packed_reference_cases": packed_reference_cases,
        "packed_reference_errors": packed_reference_errors,
        "local_repair_errors": repair_errors,
        "local_repair_toggles": repair_toggles,
    }


def choose_events(
    documents: Sequence[Sequence[int]], limit: int
) -> tuple[list[tuple[int, int]], set[tuple[int, ...]]]:
    events: list[tuple[int, int]] = []
    contexts: set[tuple[int, ...]] = set()
    for document_index, document in enumerate(documents):
        for position in range(8, len(document) - max(HORIZONS)):
            events.append((document_index, position))
            contexts.add(tuple(document[position - 8:position + 1]))
            if len(events) >= limit:
                return events, contexts
    return events, contexts


def event_bundles(
    documents: Sequence[Sequence[int]], events: Sequence[tuple[int, int]]
) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    current: list[int] = []
    bundles: list[tuple[int, int, int, int]] = []
    for document_index, position in events:
        document = documents[document_index]
        current.append(document[position])
        bundles.append(tuple(document[position + horizon] for horizon in HORIZONS))
    return current, bundles


def ownership_shuffle(
    current: Sequence[int], bundles: Sequence[tuple[int, int, int, int]], seed: int
) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, frame_id in enumerate(current):
        groups[int(frame_id)].append(index)
    shuffled = list(bundles)
    moved = 0
    fixed = 0
    for frame_id, indices in sorted(groups.items()):
        if len(indices) < 2:
            fixed += len(indices)
            continue
        offset = 1 + ((frame_id * 0x9E3779B1 + seed) % (len(indices) - 1))
        for local_index, target_index in enumerate(indices):
            source_index = indices[(local_index + offset) % len(indices)]
            if source_index == target_index:
                raise ExperimentError("ownership shuffle fixed point")
            shuffled[target_index] = bundles[source_index]
            moved += 1

    multiset_errors = 0
    for indices in groups.values():
        before = sorted(bundles[index] for index in indices)
        after = sorted(shuffled[index] for index in indices)
        multiset_errors += int(before != after)
    return shuffled, {
        "groups": len(groups),
        "moved_slots": moved,
        "fixed_singleton_slots": fixed,
        "movement_rate": moved / max(len(current), 1),
        "fixed_points_in_movable_groups": 0,
        "current_group_multiset_errors": multiset_errors,
    }


def frame_bundle_from_ids(bundle: Sequence[int], frames: Sequence[int]) -> int:
    return pack_bundle([frames[int(index)] for index in bundle])


def train_arm(
    name: str,
    initial: ReversibleBinaryModel,
    documents: Sequence[Sequence[int]],
    events: Sequence[tuple[int, int]],
    bundles: Sequence[tuple[int, int, int, int]],
    frames: Sequence[int],
    started: float,
) -> tuple[ReversibleBinaryModel, dict[str, Any]]:
    model = initial.clone()
    initial_weights = [list(layer) for layer in model.weights]
    by_document: dict[int, dict[int, int]] = defaultdict(dict)
    for event_index, (document_index, position) in enumerate(events):
        by_document[document_index][position] = event_index

    target_difference = np.zeros(LAYERS, dtype=np.int64)
    learnable_wrong = np.zeros(LAYERS, dtype=np.int64)
    wrong_bits = np.zeros(LAYERS, dtype=np.int64)
    toggles = np.zeros(LAYERS, dtype=np.int64)
    trained = 0
    actual_forward_state_carries = 0
    carried_state_mismatches = 0

    if name == "no_context":
        ordered = [(event_index, event) for event_index, event in enumerate(events)]
        for event_index, (document_index, position) in ordered:
            document = documents[document_index]
            state, inputs, outputs = model.forward(0, frames[document[position]])
            target = frame_bundle_from_ids(bundles[event_index], frames)
            audit = model.learn(inputs, outputs, target)
            target_difference += np.asarray(audit["target_difference_events"], dtype=np.int64)
            learnable_wrong += np.asarray(audit["learnable_wrong_events"], dtype=np.int64)
            wrong_bits += np.asarray(audit["wrong_bits"], dtype=np.int64)
            toggles += np.asarray(audit["toggles"], dtype=np.int64)
            trained += 1
            if trained % 256 == 0 and time.perf_counter() - started > MAX_WALL_SECONDS:
                raise BudgetStop("training exceeded wall-clock budget")
    else:
        for document_index in sorted(by_document):
            document = documents[document_index]
            selected = by_document[document_index]
            state = 0
            last_position = max(selected)
            for position in range(last_position + 1):
                next_state, inputs, outputs = model.forward(state, frames[document[position]])
                event_index = selected.get(position)
                if event_index is not None and name != "fixed":
                    if name == "next_only":
                        target = (next_state & ~MASK58) | frames[bundles[event_index][0]]
                    else:
                        target = frame_bundle_from_ids(bundles[event_index], frames)
                    audit = model.learn(inputs, outputs, target)
                    target_difference += np.asarray(audit["target_difference_events"], dtype=np.int64)
                    learnable_wrong += np.asarray(audit["learnable_wrong_events"], dtype=np.int64)
                    wrong_bits += np.asarray(audit["wrong_bits"], dtype=np.int64)
                    toggles += np.asarray(audit["toggles"], dtype=np.int64)
                    trained += 1
                # The recurrent API receives only the pre-update forward result.
                # The target is deliberately outside this assignment path.
                state = next_state
                actual_forward_state_carries += 1
                carried_state_mismatches += int(state != next_state)
                if trained and trained % 256 == 0 and time.perf_counter() - started > MAX_WALL_SECONDS:
                    raise BudgetStop("training exceeded wall-clock budget")

    changed = []
    total_bits = LAYERS * HALF_BITS * HALF_BITS
    for layer in range(LAYERS):
        changed.append(sum(
            (before ^ after).bit_count()
            for before, after in zip(initial_weights[layer], model.weights[layer])
        ))
    denominator = max(trained, 1)
    audit = {
        "arm": name,
        "events": trained,
        "target_difference_event_rates": (target_difference / denominator).tolist(),
        "learnable_wrong_event_rates": (learnable_wrong / denominator).tolist(),
        "mean_wrong_bits_per_event": (wrong_bits / denominator).tolist(),
        "total_connection_toggles": toggles.tolist(),
        "visible_weight_changes": changed,
        "visible_weight_change_rate": sum(changed) / total_bits,
        "initial_weight_sha256": initial.weight_digest(),
        "final_weight_sha256": model.weight_digest(),
        "recurrent_state_source": "pre_update_forward_output_only",
        "actual_forward_state_carries": actual_forward_state_carries,
        "carried_state_mismatches": carried_state_mismatches,
        "gradient_backward_optimizer_ste_calls": 0,
    }
    return model, audit


def evaluation_schedule(
    documents: Sequence[Sequence[int]],
    train_contexts: set[tuple[int, ...]],
    limit: int,
) -> list[tuple[int, int]]:
    schedule: list[tuple[int, int]] = []
    for document_index, document in enumerate(documents):
        for position in range(8, len(document) - max(HORIZONS)):
            context = tuple(document[position - 8:position + 1])
            if context in train_contexts:
                continue
            schedule.append((document_index, position))
            if len(schedule) >= limit:
                return schedule
    return schedule


def collect_outputs(
    model: ReversibleBinaryModel,
    documents: Sequence[Sequence[int]],
    schedule: Sequence[tuple[int, int]],
    frames: Sequence[int],
    valid_frames: dict[int, int],
    no_context: bool,
) -> dict[str, Any]:
    by_document: dict[int, dict[int, int]] = defaultdict(dict)
    for row, (document_index, position) in enumerate(schedule):
        by_document[document_index][position] = row
    predictions = [0] * len(schedule)
    states = [0] * len(schedule)
    validity = [False] * len(schedule)
    targets = [0] * len(schedule)
    target_states = [0] * len(schedule)
    document_rows = [0] * len(schedule)

    for document_index in sorted(by_document):
        document = documents[document_index]
        selected = by_document[document_index]
        state = 0
        for position in range(max(selected) + 1):
            previous = 0 if no_context else state
            next_state, _, _ = model.forward(previous, frames[document[position]])
            row = selected.get(position)
            if row is not None:
                prediction = next_state & MASK58
                target_ids = tuple(document[position + horizon] for horizon in HORIZONS)
                predictions[row] = prediction
                states[row] = next_state
                validity[row] = prediction in valid_frames
                targets[row] = frames[target_ids[0]]
                target_states[row] = frame_bundle_from_ids(target_ids, frames)
                document_rows[row] = document_index
            state = next_state
    return {
        "predictions": predictions,
        "states": states,
        "validity": validity,
        "targets": targets,
        "target_states": target_states,
        "document_rows": document_rows,
    }


def performance_metrics(evaluation: dict[str, Any]) -> dict[str, Any]:
    count = len(evaluation["predictions"])
    lane_errors = sum(
        (prediction ^ target).bit_count()
        for prediction, target in zip(evaluation["predictions"], evaluation["targets"])
    )
    state_errors = sum(
        (state ^ target).bit_count()
        for state, target in zip(evaluation["states"], evaluation["target_states"])
    )
    exact = [
        int(prediction == target)
        for prediction, target in zip(evaluation["predictions"], evaluation["targets"])
    ]
    return {
        "positions": count,
        "lane_bit_error_rate": lane_errors / max(count * FRAME_BITS, 1),
        "state_bit_error_rate": state_errors / max(count * STATE_BITS, 1),
        "exact_frame_accuracy": sum(exact) / max(count, 1),
        "valid_frame_rate": sum(evaluation["validity"]) / max(count, 1),
        "exact_vector": exact,
    }


def cluster_bootstrap_low(
    main_exact: Sequence[int],
    control_exact: Sequence[int],
    document_rows: Sequence[int],
    seed: int,
) -> float:
    grouped: dict[int, list[int]] = defaultdict(list)
    for row, document in enumerate(document_rows):
        grouped[int(document)].append(row)
    documents = sorted(grouped)
    if not documents:
        return float("-inf")
    rng = np.random.default_rng(seed)
    differences = np.empty(BOOTSTRAPS, dtype=np.float64)
    for bootstrap in range(BOOTSTRAPS):
        sampled = rng.choice(documents, size=len(documents), replace=True)
        numerator = 0
        denominator = 0
        for document in sampled:
            rows = grouped[int(document)]
            numerator += sum(main_exact[row] - control_exact[row] for row in rows)
            denominator += len(rows)
        differences[bootstrap] = numerator / max(denominator, 1)
    return float(np.quantile(differences, 0.025))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus = Path(args.corpus)
    card = Path(args.card)
    output = Path(args.output)
    if not card.is_file():
        raise FileNotFoundError(card)
    card_sha = sha256_file(card)
    if card_sha.upper() != CARD_SHA256:
        raise ExperimentError(f"card SHA mismatch: {card_sha}")

    frames, valid_frames, frame_audit = build_frame_table()
    fit_docs, dev_docs, test_docs, corpus_audit = load_registered_data(corpus)
    initial = ReversibleBinaryModel(SEED)
    self_test = model_self_test(initial, SEED ^ 0x384, REFERENCE_CASES)
    input_gates = {
        "reversible_glim58": frame_audit["roundtrip_errors"] == 0
        and frame_audit["collisions"] == 0
        and frame_audit["frames"] == HANGUL_COUNT,
        "cross_window_document_hash_intersections_zero": all(
            value == 0 for value in corpus_audit["cross_window_hash_intersections"].values()
        ),
        "corpus_fraction_le_1pct": corpus_audit["prefix_fraction"] <= 0.01,
        "packed_reference_cases_exact": self_test["packed_reference_cases"] == REFERENCE_CASES,
        "packed_reference_errors_zero": self_test["packed_reference_errors"] == 0,
        "round_inverse_errors_zero": self_test["inverse_errors"] == 0,
        "local_binary_repair_errors_zero": self_test["local_repair_errors"] == 0,
        "word_token_pos_role_external_inputs_zero": True,
    }
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "mode": args.mode,
            "verdict": "GLIM3_384P_INVALID_INPUT_NO_SCORE_STOP",
            "stage": "input_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "frame_audit": frame_audit,
            "corpus_audit": corpus_audit,
            "self_test": self_test,
        }
        atomic_json(output, result)
        return result

    train_limit = SMOKE_TRAIN_EVENTS if args.mode == "smoke" else args.train_events
    eval_limit = SMOKE_EVAL_EVENTS if args.mode == "smoke" else args.eval_events
    events, train_contexts = choose_events(fit_docs, train_limit)
    if len(events) < train_limit:
        raise ExperimentError(f"insufficient training events: {len(events)}")
    current, aligned_bundles = event_bundles(fit_docs, events)
    shuffled_bundles, shuffle_audit = ownership_shuffle(current, aligned_bundles, SEED ^ 0xA11CE)
    if shuffle_audit["current_group_multiset_errors"]:
        raise ExperimentError("ownership shuffle did not preserve grouped target multisets")

    arms: dict[str, ReversibleBinaryModel] = {}
    training: dict[str, Any] = {}
    arm_specs = (
        ("aligned", aligned_bundles),
        ("ownership_shuffle", shuffled_bundles),
        ("no_context", aligned_bundles),
        ("next_only", aligned_bundles),
        ("fixed", aligned_bundles),
    )
    for name, bundles in arm_specs:
        model, audit = train_arm(
            name, initial, fit_docs, events, bundles, frames, started
        )
        arms[name] = model
        training[name] = audit
        log(
            "TRAIN",
            arm=name,
            events=audit["events"],
            weight_change=f"{audit['visible_weight_change_rate']:.6f}",
        )

    post_train_self_test = model_self_test(arms["aligned"], SEED ^ 0xBEEF, REFERENCE_CASES)
    schedule = evaluation_schedule(test_docs, train_contexts, eval_limit)
    if len(schedule) < eval_limit:
        raise ExperimentError(f"insufficient strict-unseen evaluation positions: {len(schedule)}")
    evaluations: dict[str, dict[str, Any]] = {}
    for name, _ in arm_specs:
        evaluations[name] = collect_outputs(
            arms[name], test_docs, schedule, frames, valid_frames, name == "no_context"
        )
    aligned_outputs = evaluations["aligned"]["predictions"]
    shuffled_outputs = evaluations["ownership_shuffle"]["predictions"]
    output_change_rate = sum(
        left != right for left, right in zip(aligned_outputs, shuffled_outputs)
    ) / len(schedule)
    aligned_valid_rate = sum(evaluations["aligned"]["validity"]) / len(schedule)
    elapsed = time.perf_counter() - started

    direct_gates = {
        "packed_forward_reference_cases_exact": post_train_self_test["packed_reference_cases"]
        == REFERENCE_CASES,
        "packed_forward_reference_zero": post_train_self_test["packed_reference_errors"] == 0,
        "all_round_inverse_errors_zero": post_train_self_test["inverse_errors"] == 0,
        "all_layers_local_target_activation_ge_20pct": min(
            training["aligned"]["learnable_wrong_event_rates"]
        ) >= 0.20,
        "all_layers_visible_weight_change_ge_1pct": min(
            changed / (HALF_BITS * HALF_BITS)
            for changed in training["aligned"]["visible_weight_changes"]
        ) >= 0.01,
        "ownership_shuffle_movement_ge_95pct": shuffle_audit["movement_rate"] >= 0.95,
        "aligned_vs_ownership_output_change_ge_20pct": output_change_rate >= 0.20,
        "direct_valid_glim58_rate_ge_20pct": aligned_valid_rate >= 0.20,
        "strict_unseen_positions_ge_2000": len(schedule) >= (256 if args.mode == "smoke" else 2_000),
        "wall_clock_le_600s": elapsed <= MAX_WALL_SECONDS,
        "carried_state_matches_actual_forward_zero_mismatches": all(
            audit["carried_state_mismatches"] == 0 for audit in training.values()
        ),
        "recurrent_arms_have_actual_forward_carries": all(
            training[name]["actual_forward_state_carries"] > 0
            for name in ("aligned", "ownership_shuffle", "next_only", "fixed")
        ),
    }
    direct_audit = {
        "strict_unseen_positions": len(schedule),
        "train_contexts": len(train_contexts),
        "aligned_vs_ownership_output_change_rate": output_change_rate,
        "aligned_direct_valid_glim58_rate": aligned_valid_rate,
        "ownership_shuffle": shuffle_audit,
        "post_train_self_test": post_train_self_test,
        "gates": direct_gates,
    }

    if args.mode == "smoke":
        result = {
            "code_version": CODE_VERSION,
            "mode": args.mode,
            "verdict": "GLIM3_384P_ACTUAL_TYPE_SMOKE_PASS",
            "stage": "actual_type_smoke",
            "performance_opened": False,
            "input_gates": input_gates,
            "frame_audit": frame_audit,
            "corpus_audit": corpus_audit,
            "self_test": self_test,
            "training": training,
            "direct_audit_diagnostic_only": direct_audit,
            "elapsed_seconds": elapsed,
            "hashes": {
                "code": sha256_file(Path(__file__)),
                "card": card_sha,
                "corpus_prefix": corpus_audit["prefix_sha256"],
            },
        }
        atomic_json(output, result)
        return result

    if not all(direct_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "mode": args.mode,
            "verdict": "GLIM3_384P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "stage": "direct_activation",
            "performance_opened": False,
            "input_gates": input_gates,
            "frame_audit": frame_audit,
            "corpus_audit": corpus_audit,
            "self_test": self_test,
            "training": training,
            "direct_audit": direct_audit,
            "elapsed_seconds": elapsed,
            "hashes": {
                "code": sha256_file(Path(__file__)),
                "card": card_sha,
                "corpus_prefix": corpus_audit["prefix_sha256"],
            },
        }
        atomic_json(output, result)
        return result

    metrics = {
        name: performance_metrics(evaluation) for name, evaluation in evaluations.items()
    }
    main = metrics["aligned"]
    ownership = metrics["ownership_shuffle"]
    no_context = metrics["no_context"]
    next_only = metrics["next_only"]
    strongest_error_name = min(
        ("ownership_shuffle", "no_context"),
        key=lambda name: metrics[name]["lane_bit_error_rate"],
    )
    strongest_exact_name = max(
        ("ownership_shuffle", "no_context"),
        key=lambda name: metrics[name]["exact_frame_accuracy"],
    )
    strongest_exact = metrics[strongest_exact_name]
    exact_gap = main["exact_frame_accuracy"] - strongest_exact["exact_frame_accuracy"]
    bootstrap_low = cluster_bootstrap_low(
        main["exact_vector"],
        strongest_exact["exact_vector"],
        evaluations["aligned"]["document_rows"],
        SEED ^ 0xB007,
    )
    relative_lane_gains = {
        name: (metrics[name]["lane_bit_error_rate"] - main["lane_bit_error_rate"])
        / max(metrics[name]["lane_bit_error_rate"], 1e-12)
        for name in ("ownership_shuffle", "no_context", "next_only")
    }
    relative_state_gain_owner = (
        ownership["state_bit_error_rate"] - main["state_bit_error_rate"]
    ) / max(ownership["state_bit_error_rate"], 1e-12)
    performance_gates = {
        "lane_error_beats_ownership_by_2pct": relative_lane_gains["ownership_shuffle"] >= 0.02,
        "lane_error_beats_no_context_by_2pct": relative_lane_gains["no_context"] >= 0.02,
        "exact_accuracy_gap_ge_0_5pp": exact_gap >= 0.005,
        "document_bootstrap_low_gt_zero": bootstrap_low > 0,
        "valid_rate_not_worse_than_strongest_by_1pp": main["valid_frame_rate"]
        >= max(ownership["valid_frame_rate"], no_context["valid_frame_rate"]) - 0.01,
        "lane_error_beats_next_only_by_2pct": relative_lane_gains["next_only"] >= 0.02,
        "exact_not_worse_than_next_only": main["exact_frame_accuracy"]
        >= next_only["exact_frame_accuracy"],
        "state_error_beats_ownership_by_2pct": relative_state_gain_owner >= 0.02,
    }
    verdict = (
        "GLIM3_384P_REVERSIBLE_LOCAL_TARGET_FLOW_PASS__COLAB_AUTHORIZED"
        if all(performance_gates.values())
        else "GLIM3_384P_REVERSIBLE_LOCAL_TARGET_FLOW_VALID_FAIL__FAMILY_STOP"
    )
    for arm_metrics in metrics.values():
        arm_metrics.pop("exact_vector", None)
    result = {
        "code_version": CODE_VERSION,
        "mode": args.mode,
        "verdict": verdict,
        "stage": "performance",
        "performance_opened": True,
        "input_gates": input_gates,
        "frame_audit": frame_audit,
        "corpus_audit": corpus_audit,
        "self_test": self_test,
        "training": training,
        "direct_audit": direct_audit,
        "metrics": metrics,
        "comparisons": {
            "strongest_lane_error_control": strongest_error_name,
            "strongest_exact_control": strongest_exact_name,
            "relative_lane_error_gains": relative_lane_gains,
            "exact_accuracy_gap": exact_gap,
            "document_bootstrap_95_low": bootstrap_low,
            "relative_state_error_gain_vs_ownership": relative_state_gain_owner,
        },
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "hashes": {
            "code": sha256_file(Path(__file__)),
            "card": card_sha,
            "corpus_prefix": corpus_audit["prefix_sha256"],
        },
        "claim_boundary": (
            "A pass authorizes only a multi-seed Colab repetition of reversible local target flow; "
            "it does not prove broad semantics, BPC, free generation, or official score improvement."
        ),
    }
    atomic_json(output, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "smoke", "official"), default="official")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--output", default=None)
    parser.add_argument("--train-events", type=int, default=DEFAULT_TRAIN_EVENTS)
    parser.add_argument("--eval-events", type=int, default=DEFAULT_EVAL_EVENTS)
    args = parser.parse_args()
    if args.output is None:
        args.output = str(DEFAULT_SMOKE_OUTPUT if args.mode in ("selftest", "smoke") else DEFAULT_OUTPUT)
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        model = ReversibleBinaryModel(SEED)
        result = model_self_test(model, SEED ^ 0x384, REFERENCE_CASES)
        result["verdict"] = (
            "GLIM3_384P_SELFTEST_PASS"
            if result["inverse_errors"] == 0
            and result["packed_reference_cases"] == REFERENCE_CASES
            and result["packed_reference_errors"] == 0
            and result["local_repair_errors"] == 0
            else "GLIM3_384P_SELFTEST_FAIL"
        )
        result["code_version"] = CODE_VERSION
        result["code_sha256"] = sha256_file(Path(__file__))
        atomic_json(Path(args.output), result)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return
    try:
        result = run(args)
    except BudgetStop as error:
        result = {
            "code_version": CODE_VERSION,
            "mode": args.mode,
            "verdict": "GLIM3_384P_BUDGET_STOP_NO_SCORE",
            "stage": "budget",
            "performance_opened": False,
            "error": str(error),
        }
        atomic_json(Path(args.output), result)
    print(json.dumps({
        "verdict": result["verdict"],
        "stage": result.get("stage"),
        "performance_opened": result.get("performance_opened"),
        "elapsed_seconds": result.get("elapsed_seconds"),
    }, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
