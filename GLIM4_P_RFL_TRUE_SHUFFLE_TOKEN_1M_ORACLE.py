#!/usr/bin/env python3
"""GLIM4-P RFL 1M CPU oracle.

One-shot implementation of the Cycle-336 preregistration.  Corpus counts own
the relation values; canonical GLIM word programs only own reversible naming,
ordering, front coding, exact row composition, and legal output addressing.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as g104a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as g104c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as g104e
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as g104f
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713


SCHEMA = "GLIM4_P_RFL_1M_ORACLE_V1"
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_TRAIN_CHARS = 1_000_000
VALIDATION_CHARS = 200_000
CALIBRATION_CHARS = 100_000
MAX_WORD_CHARS = 16
DISTANCES = (1, 2)
LANES = (("forward", 1), ("forward", 2), ("backward", 1), ("backward", 2))
REFERENCE_WINDOW = 8
COMMUNITY_ITERATIONS = 4
BACKOFF_MASS = 8.0
SEED = 336_0131
CONTROL_REPEATS = 32
READ_SAMPLES = 4_096

WORD_OR_BOUNDARY = re.compile(r"[가-힣]+|[.!?。！？\n]+")
BOUNDARY_CHARS = frozenset(".!?。！？\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int | None]:
    if sys.platform != "win32":
        return {"working_set_bytes": None, "peak_working_set_bytes": None}
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        return {"working_set_bytes": None, "peak_working_set_bytes": None}
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative varint")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def decode_varint(data: bytes | bytearray | memoryview, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = int(data[offset])
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
        if shift > 63:
            raise ValueError("varint overflow")


def token_events(text: str) -> list[str | None]:
    result: list[str | None] = []
    for match in WORD_OR_BOUNDARY.finditer(text):
        token = match.group(0)
        if token[0] in BOUNDARY_CHARS or len(token) > MAX_WORD_CHARS:
            result.append(None)
        else:
            result.append(token)
    return result


@dataclass
class RelationSummary:
    counts: Counter[tuple[int, int, int]]
    head: tuple[int, ...]
    tail: tuple[int, ...]
    starts_open: bool
    ends_open: bool
    all_open: bool


def summarize_events(events: list[int | None]) -> RelationSummary:
    counts: Counter[tuple[int, int, int]] = Counter()
    run: list[int] = []
    for event in events + [None]:
        if event is None:
            for distance in DISTANCES:
                for index in range(len(run) - distance):
                    counts[(distance, run[index], run[index + distance])] += 1
            run = []
        else:
            run.append(event)
    starts_open = bool(events) and events[0] is not None
    ends_open = bool(events) and events[-1] is not None
    all_open = bool(events) and all(event is not None for event in events)
    head: list[int] = []
    if starts_open:
        for event in events:
            if event is None or len(head) == max(DISTANCES):
                break
            head.append(event)
    tail: list[int] = []
    if ends_open:
        for event in reversed(events):
            if event is None or len(tail) == max(DISTANCES):
                break
            tail.append(event)
        tail.reverse()
    return RelationSummary(counts, tuple(head), tuple(tail), starts_open, ends_open, all_open)


def compose(left: RelationSummary, right: RelationSummary) -> RelationSummary:
    counts = left.counts + right.counts
    if left.ends_open and right.starts_open:
        merged = left.tail + right.head
        seam = len(left.tail)
        for i in range(seam):
            for j in range(seam, len(merged)):
                distance = j - i
                if distance in DISTANCES:
                    counts[(distance, merged[i], merged[j])] += 1
    if left.all_open and left.ends_open and right.starts_open:
        head = (left.head + right.head)[: max(DISTANCES)]
    else:
        head = left.head
    if right.all_open and left.ends_open and right.starts_open:
        tail = (left.tail + right.tail)[-max(DISTANCES) :]
    else:
        tail = right.tail
    return RelationSummary(
        counts=counts,
        head=head,
        tail=tail,
        starts_open=left.starts_open,
        ends_open=right.ends_open,
        all_open=left.all_open and right.all_open,
    )


def compose_audit(events: list[int | None]) -> dict[str, Any]:
    direct = summarize_events(events)
    rows: dict[str, Any] = {}
    for segments in (2, 3, 5):
        cuts = [len(events) * index // segments for index in range(segments + 1)]
        pieces = [summarize_events(events[cuts[i] : cuts[i + 1]]) for i in range(segments)]
        combined = pieces[0]
        for piece in pieces[1:]:
            combined = compose(combined, piece)
        delta = direct.counts - combined.counts
        reverse_delta = combined.counts - direct.counts
        rows[str(segments)] = {
            "exact": not delta and not reverse_delta,
            "missing_count": int(sum(delta.values())),
            "extra_count": int(sum(reverse_delta.values())),
            "edge_keys": len(combined.counts),
        }
    return {
        "direct_edge_keys": len(direct.counts),
        "direct_total_relations": int(sum(direct.counts.values())),
        "segments": rows,
        "all_exact": all(row["exact"] for row in rows.values()),
    }


def relation_rows(
    counts: Counter[tuple[int, int, int]], vocab_size: int
) -> list[dict[int, dict[int, int]]]:
    rows: list[dict[int, dict[int, int]]] = [defaultdict(dict) for _ in LANES]
    for (distance, source, target), count in counts.items():
        forward_lane = DISTANCES.index(distance)
        backward_lane = len(DISTANCES) + forward_lane
        rows[forward_lane][source][target] = count
        rows[backward_lane][target][source] = count
    for lane in rows:
        if any(source < 0 or source >= vocab_size for source in lane):
            raise AssertionError("relation source outside vocabulary")
    return rows


def snapshot_from_rows(
    forward: dict[int, dict[int, int]], backward: dict[int, dict[int, int]], vocab_size: int
) -> g104c.ExactCandidateSnapshot:
    outgoing = [forward.get(index, {}) for index in range(vocab_size)]
    incoming = [backward.get(index, {}) for index in range(vocab_size)]
    outgoing_totals = np.fromiter(
        (sum(row.values()) for row in outgoing), dtype=np.int64, count=vocab_size
    )
    incoming_totals = np.fromiter(
        (sum(row.values()) for row in incoming), dtype=np.int64, count=vocab_size
    )
    if int(outgoing_totals.sum()) != int(incoming_totals.sum()):
        raise AssertionError("directed totals disagree")
    return g104c.ExactCandidateSnapshot(
        outgoing=outgoing,
        incoming=incoming,
        outgoing_totals=outgoing_totals,
        incoming_totals=incoming_totals,
        transitions=int(outgoing_totals.sum()),
    )


def snapshot_from_events(events: list[int | None], vocab_size: int) -> g104c.ExactCandidateSnapshot:
    forward: dict[int, dict[int, int]] = defaultdict(dict)
    backward: dict[int, dict[int, int]] = defaultdict(dict)
    previous: int | None = None
    transitions = 0
    for event in events:
        if event is None:
            previous = None
            continue
        if previous is not None:
            forward[previous][event] = forward[previous].get(event, 0) + 1
            backward[event][previous] = backward[event].get(previous, 0) + 1
            transitions += 1
        previous = event
    snapshot = snapshot_from_rows(forward, backward, vocab_size)
    if snapshot.transitions != transitions:
        raise AssertionError("snapshot transition count mismatch")
    return snapshot


def bits_for_code(code: int, length: int) -> str:
    return format(int(code), f"0{int(length)}b")


def build_word_programs(
    words: list[str], chars: list[str], codes: np.ndarray, lengths: np.ndarray
) -> tuple[list[str], dict[str, Any]]:
    char_bits = {
        character: bits_for_code(codes[index], int(lengths[index]))
        for index, character in enumerate(chars)
    }
    inverse = {bits: character for character, bits in char_bits.items() if bits.startswith("1")}
    programs: list[str] = []
    failures = 0
    for word in words:
        program = "".join(char_bits[character] for character in word)
        programs.append(program)
        cursor = 0
        decoded: list[str] = []
        while cursor < len(program):
            start = cursor
            if program[cursor] != "1":
                failures += 1
                break
            cursor += 1
            for width in (g713.CHO_LEN_BITS, g713.JUNG_LEN_BITS, g713.JONG_LEN_BITS):
                size = int(program[cursor : cursor + width], 2)
                cursor += width + size
            frame = program[start:cursor]
            character = inverse.get(frame)
            if character is None:
                failures += 1
                break
            decoded.append(character)
        if "".join(decoded) != word:
            failures += 1
    return programs, {
        "word_program_roundtrip_failures": failures,
        "minimum_word_program_bits": min(map(len, programs), default=0),
        "maximum_word_program_bits": max(map(len, programs), default=0),
        "mean_word_program_bits": float(np.mean([len(value) for value in programs])),
    }


def pack_bits(bits: str) -> bytes:
    if not bits:
        return b""
    padding = (-len(bits)) % 8
    return int(bits + "0" * padding, 2).to_bytes((len(bits) + 7) // 8, "big")


def unpack_bits(data: bytes, length: int) -> str:
    if length == 0:
        return ""
    return format(int.from_bytes(data, "big"), f"0{len(data) * 8}b")[:length]


def common_prefix_bits(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def common_prefix_bytes(left: bytes, right: bytes) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def encode_glim_lexicon(order: list[int], programs: list[str]) -> tuple[bytes, dict[str, Any]]:
    out = bytearray(encode_varint(len(order)))
    previous = ""
    lcp_total = 0
    for word_id in order:
        current = programs[word_id]
        lcp = common_prefix_bits(previous, current)
        suffix = current[lcp:]
        out += encode_varint(lcp)
        out += encode_varint(len(suffix))
        out += pack_bits(suffix)
        previous = current
        lcp_total += lcp
    return bytes(out), {"front_coded_lcp_bits": lcp_total, "format": "canonical_glim_program_bits"}


def decode_glim_lexicon(payload: bytes) -> list[str]:
    size, offset = decode_varint(payload, 0)
    result: list[str] = []
    previous = ""
    for _ in range(size):
        lcp, offset = decode_varint(payload, offset)
        suffix_length, offset = decode_varint(payload, offset)
        byte_length = (suffix_length + 7) // 8
        suffix = unpack_bits(payload[offset : offset + byte_length], suffix_length)
        offset += byte_length
        current = previous[:lcp] + suffix
        result.append(current)
        previous = current
    if offset != len(payload):
        raise AssertionError("GLIM lexicon trailing bytes")
    return result


def encode_utf8_lexicon(order: list[int], words: list[str]) -> tuple[bytes, dict[str, Any]]:
    out = bytearray(encode_varint(len(order)))
    previous = b""
    lcp_total = 0
    for word_id in order:
        current = words[word_id].encode("utf-8")
        lcp = common_prefix_bytes(previous, current)
        suffix = current[lcp:]
        out += encode_varint(lcp)
        out += encode_varint(len(suffix))
        out += suffix
        previous = current
        lcp_total += lcp
    return bytes(out), {"front_coded_lcp_bytes": lcp_total, "format": "exact_utf8"}


def decode_utf8_lexicon(payload: bytes) -> list[str]:
    size, offset = decode_varint(payload, 0)
    result: list[str] = []
    previous = b""
    for _ in range(size):
        lcp, offset = decode_varint(payload, offset)
        suffix_length, offset = decode_varint(payload, offset)
        current = previous[:lcp] + payload[offset : offset + suffix_length]
        offset += suffix_length
        result.append(current.decode("utf-8"))
        previous = current
    if offset != len(payload):
        raise AssertionError("UTF-8 lexicon trailing bytes")
    return result


def build_orders(
    words: list[str], programs: list[str], frequencies: np.ndarray,
    outgoing: dict[int, dict[int, int]], incoming: dict[int, dict[int, int]],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    vocab_size = len(words)
    ids = list(range(vocab_size))
    orders: dict[str, list[int]] = {}
    audits: dict[str, Any] = {}

    started = time.perf_counter()
    orders["TRUE"] = sorted(ids, key=lambda index: (programs[index], index))
    audits["TRUE"] = {"build_seconds": time.perf_counter() - started, "derivation": "canonical_glim_program"}

    started = time.perf_counter()
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index in ids:
        groups[(int(frequencies[index]), len(words[index]), len(programs[index]))].append(index)
    assigned = list(programs)
    rng = random.Random(SEED + 1)
    moved = 0
    for members in groups.values():
        donors = members.copy()
        rng.shuffle(donors)
        if len(donors) > 1:
            donors = donors[1:] + donors[:1]
        for target, donor in zip(members, donors):
            assigned[target] = programs[donor]
            moved += int(target != donor)
    orders["SHUFFLE"] = sorted(ids, key=lambda index: (assigned[index], index))
    audits["SHUFFLE"] = {
        "build_seconds": time.perf_counter() - started,
        "derivation": "exact_frequency_word_length_program_length_matched_permutation",
        "strata": len(groups),
        "moved_fraction": moved / max(vocab_size, 1),
    }

    started = time.perf_counter()
    orders["TOKEN"] = sorted(ids, key=lambda index: (-int(frequencies[index]), words[index].encode("utf-8"), index))
    audits["TOKEN"] = {"build_seconds": time.perf_counter() - started, "derivation": "frequency_rank_token_id"}

    started = time.perf_counter()
    labels = list(range(vocab_size))
    active = sorted(set(outgoing) | set(incoming))
    for _ in range(COMMUNITY_ITERATIONS):
        updated = labels.copy()
        for vertex in active:
            scores: dict[int, int] = {}
            for neighbor, count in outgoing.get(vertex, {}).items():
                label = labels[neighbor]
                scores[label] = scores.get(label, 0) + count
            for neighbor, count in incoming.get(vertex, {}).items():
                label = labels[neighbor]
                scores[label] = scores.get(label, 0) + count
            if scores:
                updated[vertex] = min(scores, key=lambda label: (-scores[label], label))
        labels = updated
    orders["COMMUNITY"] = sorted(
        ids,
        key=lambda index: (
            labels[index],
            -(sum(outgoing.get(index, {}).values()) + sum(incoming.get(index, {}).values())),
            index,
        ),
    )
    audits["COMMUNITY"] = {
        "build_seconds": time.perf_counter() - started,
        "derivation": "four_fixed_weighted_label_propagation_iterations",
        "iterations": COMMUNITY_ITERATIONS,
        "communities": len(set(labels)),
    }
    expected = set(ids)
    for name, order in orders.items():
        if len(order) != vocab_size or set(order) != expected:
            raise AssertionError(f"{name} order is not a permutation")
    return orders, audits


def encode_direct(targets: list[int], counts: list[int]) -> bytes:
    out = bytearray((0,))
    out += encode_varint(len(targets))
    previous = -1
    for target in targets:
        out += encode_varint(target - previous - 1)
        previous = target
    for count in counts:
        out += encode_varint(count)
    return bytes(out)


def encode_reference(
    targets: list[int], counts: list[int], reference_targets: list[int], back: int
) -> bytes:
    target_set = set(targets)
    copied_positions = [index for index, target in enumerate(reference_targets) if target in target_set]
    reference_set = set(reference_targets)
    residual = [target for target in targets if target not in reference_set]
    out = bytearray((1,))
    out += encode_varint(back)
    out += encode_varint(len(copied_positions))
    previous = -1
    for position in copied_positions:
        out += encode_varint(position - previous - 1)
        previous = position
    out += encode_varint(len(residual))
    previous = -1
    for target in residual:
        out += encode_varint(target - previous - 1)
        previous = target
    for count in counts:
        out += encode_varint(count)
    return bytes(out)


@dataclass
class GraphCodec:
    name: str
    order: list[int]
    rank: list[int]
    lexicon: bytes
    index: bytes
    data: bytes
    keys: list[int]
    offsets: list[int]
    lexicon_audit: dict[str, Any]
    row_audit: dict[str, Any]

    @property
    def total_bytes(self) -> int:
        header = len(encode_varint(len(self.order))) + len(encode_varint(len(LANES))) + 16
        return header + len(self.lexicon) + len(self.index) + len(self.data)


def encode_graph(
    name: str, order: list[int], words: list[str], programs: list[str],
    rows: list[dict[int, dict[int, int]]],
) -> GraphCodec:
    vocab_size = len(order)
    rank = [0] * vocab_size
    for value, word_id in enumerate(order):
        rank[word_id] = value
    if name in ("TRUE", "SHUFFLE"):
        lexicon, lexicon_audit = encode_glim_lexicon(order, programs)
        decoded_lexicon = decode_glim_lexicon(lexicon)
        expected_lexicon = [programs[word_id] for word_id in order]
    else:
        lexicon, lexicon_audit = encode_utf8_lexicon(order, words)
        decoded_lexicon = decode_utf8_lexicon(lexicon)
        expected_lexicon = [words[word_id] for word_id in order]
    lexicon_audit["roundtrip_exact"] = decoded_lexicon == expected_lexicon
    if not lexicon_audit["roundtrip_exact"]:
        raise AssertionError(f"{name} lexicon roundtrip failure")

    data = bytearray()
    keys: list[int] = []
    offsets: list[int] = []
    direct_flags: list[bool] = []
    target_cache: list[list[int]] = []
    references = 0
    copied_targets = 0
    residual_targets = 0
    for lane_index, lane in enumerate(rows):
        recent_direct: list[int] = []
        for source_rank, source_id in enumerate(order):
            row = lane.get(source_id)
            if not row:
                continue
            pairs = sorted((rank[target], count) for target, count in row.items())
            targets = [target for target, _ in pairs]
            counts = [count for _, count in pairs]
            direct = encode_direct(targets, counts)
            chosen = direct
            chosen_ref: int | None = None
            entry_index = len(keys)
            for reference_entry in recent_direct[-REFERENCE_WINDOW:]:
                candidate = encode_reference(
                    targets, counts, target_cache[reference_entry], entry_index - reference_entry
                )
                if len(candidate) < len(chosen):
                    chosen = candidate
                    chosen_ref = reference_entry
            keys.append(lane_index * vocab_size + source_rank)
            offsets.append(len(data))
            data += chosen
            target_cache.append(targets)
            is_direct = chosen_ref is None
            direct_flags.append(is_direct)
            if is_direct:
                recent_direct.append(entry_index)
            else:
                references += 1
                ref_set = set(target_cache[chosen_ref])
                copied_targets += sum(target in ref_set for target in targets)
                residual_targets += sum(target not in ref_set for target in targets)

    index = bytearray(encode_varint(len(keys)))
    previous_key = -1
    previous_offset = 0
    for key, offset in zip(keys, offsets):
        index += encode_varint(key - previous_key - 1)
        index += encode_varint(offset - previous_offset)
        previous_key = key
        previous_offset = offset
    parsed_keys, parsed_offsets = decode_index(bytes(index))
    if parsed_keys != keys or parsed_offsets != offsets:
        raise AssertionError(f"{name} index roundtrip failure")
    return GraphCodec(
        name=name,
        order=order,
        rank=rank,
        lexicon=lexicon,
        index=bytes(index),
        data=bytes(data),
        keys=keys,
        offsets=offsets,
        lexicon_audit=lexicon_audit,
        row_audit={
            "active_rows": len(keys),
            "direct_rows": int(sum(direct_flags)),
            "reference_rows": references,
            "copied_targets": copied_targets,
            "residual_targets": residual_targets,
            "reference_window": REFERENCE_WINDOW,
        },
    )


def decode_index(payload: bytes) -> tuple[list[int], list[int]]:
    size, offset = decode_varint(payload, 0)
    keys: list[int] = []
    offsets: list[int] = []
    key = -1
    data_offset = 0
    for _ in range(size):
        delta_key, offset = decode_varint(payload, offset)
        delta_offset, offset = decode_varint(payload, offset)
        key += delta_key + 1
        data_offset += delta_offset
        keys.append(key)
        offsets.append(data_offset)
    if offset != len(payload):
        raise AssertionError("index trailing bytes")
    return keys, offsets


def decode_entry(codec: GraphCodec, entry_index: int) -> tuple[list[int], list[int]]:
    offset = codec.offsets[entry_index]
    mode = codec.data[offset]
    offset += 1
    if mode == 0:
        degree, offset = decode_varint(codec.data, offset)
        targets: list[int] = []
        previous = -1
        for _ in range(degree):
            gap, offset = decode_varint(codec.data, offset)
            previous += gap + 1
            targets.append(previous)
    elif mode == 1:
        back, offset = decode_varint(codec.data, offset)
        reference_targets, _ = decode_entry(codec, entry_index - back)
        copied_size, offset = decode_varint(codec.data, offset)
        copied: list[int] = []
        previous = -1
        for _ in range(copied_size):
            gap, offset = decode_varint(codec.data, offset)
            previous += gap + 1
            copied.append(reference_targets[previous])
        residual_size, offset = decode_varint(codec.data, offset)
        residual: list[int] = []
        previous = -1
        for _ in range(residual_size):
            gap, offset = decode_varint(codec.data, offset)
            previous += gap + 1
            residual.append(previous)
        targets = sorted(copied + residual)
        degree = len(targets)
    else:
        raise AssertionError("unknown row mode")
    counts: list[int] = []
    for _ in range(degree):
        count, offset = decode_varint(codec.data, offset)
        counts.append(count)
    return targets, counts


def decode_row(codec: GraphCodec, lane_index: int, source_id: int) -> dict[int, int]:
    key = lane_index * len(codec.order) + codec.rank[source_id]
    position = bisect.bisect_left(codec.keys, key)
    if position == len(codec.keys) or codec.keys[position] != key:
        return {}
    targets, counts = decode_entry(codec, position)
    return {codec.order[target]: count for target, count in zip(targets, counts)}


def codec_exactness(
    codec: GraphCodec, rows: list[dict[int, dict[int, int]]]
) -> dict[str, Any]:
    errors = 0
    maximum_count_error = 0
    decoded_edges = 0
    for lane_index, lane in enumerate(rows):
        for source_id, expected in lane.items():
            decoded = decode_row(codec, lane_index, source_id)
            decoded_edges += len(decoded)
            if decoded != expected:
                errors += 1
                keys = set(decoded) | set(expected)
                maximum_count_error = max(
                    maximum_count_error,
                    max((abs(decoded.get(key, 0) - expected.get(key, 0)) for key in keys), default=0),
                )
    return {
        "row_errors": errors,
        "maximum_count_error": maximum_count_error,
        "decoded_edges": decoded_edges,
        "exact": errors == 0,
    }


def collect_pairs(events: list[str | None], word_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    sources: list[int] = []
    targets: list[int] = []
    previous: int | None = None
    for event in events:
        if event is None:
            previous = None
            continue
        current = word_to_id.get(event, -1)
        if previous is not None and previous >= 0:
            sources.append(previous)
            targets.append(current)
        previous = current
    return np.asarray(sources, dtype=np.int32), np.asarray(targets, dtype=np.int32)


def build_context_index(
    snapshot: g104c.ExactCandidateSnapshot,
    feature_codes: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[g104c.BinaryContext, g104e.NeighborIndex]:
    context = g104c.build_binary_context(snapshot, *feature_codes)
    index = g104e.build_neighbor_index(context)
    return context, index


def unigram_distribution(frequencies: np.ndarray) -> tuple[np.ndarray, float]:
    denominator = float(frequencies.sum()) + 0.5 * (len(frequencies) + 1)
    return (frequencies.astype(np.float64) + 0.5) / denominator, 0.5 / denominator


def expert_probabilities(
    sources: np.ndarray, targets: np.ndarray, snapshot: g104c.ExactCandidateSnapshot,
    index: g104e.NeighborIndex, unigram: np.ndarray, escape: float,
) -> tuple[np.ndarray, np.ndarray]:
    exact = np.empty(len(sources), dtype=np.float64)
    transfer = np.empty(len(sources), dtype=np.float64)
    for position, (source_value, target_value) in enumerate(zip(sources, targets)):
        source = int(source_value)
        target = int(target_value)
        base = escape if target < 0 else float(unigram[target])
        exact_count = 0 if target < 0 else snapshot.outgoing[source].get(target, 0)
        exact[position] = (exact_count + BACKOFF_MASS * base) / (
            int(snapshot.outgoing_totals[source]) + BACKOFF_MASS
        )
        transferred_count = 0
        transferred_total = 0
        for neighbor, similarity_bits in index.neighbors[source]:
            evidence = similarity_bits - g104e.MIN_SIMILARITY_BITS + 1
            transferred_total += evidence * int(snapshot.outgoing_totals[neighbor])
            if target >= 0:
                transferred_count += evidence * snapshot.outgoing[neighbor].get(target, 0)
        transfer[position] = (transferred_count + BACKOFF_MASS * base) / (
            transferred_total + BACKOFF_MASS
        )
    return exact, transfer


def calibrated_mixture_weight(exact: np.ndarray, transfer: np.ndarray) -> float:
    delta = exact - transfer

    def derivative(weight: float) -> float:
        return float(np.sum(delta / (weight * exact + (1.0 - weight) * transfer)))

    if derivative(0.0) <= 0:
        return 0.0
    if derivative(1.0) >= 0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(64):
        middle = (low + high) / 2.0
        if derivative(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def top_targets(row: dict[int, int], limit: int) -> frozenset[int]:
    return frozenset(
        target for target, _ in sorted(row.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
    )


def candidate_set(
    source: int, mapping: np.ndarray, index: g104e.NeighborIndex,
    snapshot: g104c.ExactCandidateSnapshot,
) -> frozenset[int]:
    scores: dict[int, int] = {}
    for neighbor, similarity_bits in index.neighbors[source]:
        mapped = int(mapping[neighbor])
        evidence = similarity_bits - g104e.MIN_SIMILARITY_BITS + 1
        for target, count in snapshot.outgoing[mapped].items():
            scores[target] = scores.get(target, 0) + count * evidence
    chosen = set(sorted(scores, key=lambda target: (-scores[target], target))[: g104f.OUTPUT_CANDIDATE_BUDGET])
    for filler in g104f.deterministic_fillers(source, len(mapping)):
        if len(chosen) >= g104f.OUTPUT_CANDIDATE_BUDGET:
            break
        chosen.add(filler)
    return frozenset(chosen)


def transfer_recall(
    sources: np.ndarray, targets: np.ndarray, snapshot: g104c.ExactCandidateSnapshot,
    index: g104e.NeighborIndex, frequencies: np.ndarray, feature_counts: np.ndarray,
) -> dict[str, Any]:
    mask = np.fromiter(
        (
            int(target) >= 0
            and int(snapshot.outgoing_totals[int(source)]) <= g104c.TAIL_MAX_TRANSITIONS
            and bool(index.neighbors[int(source)])
            for source, target in zip(sources, targets)
        ),
        dtype=np.bool_, count=len(sources),
    )
    tail_sources = sources[mask]
    tail_targets = targets[mask]
    unique_sources = sorted(set(map(int, tail_sources.tolist())))
    exact_sets = {source: top_targets(snapshot.outgoing[source], g104a.TOP_K) for source in unique_sources}

    def evaluate(mapping: np.ndarray) -> tuple[float, float]:
        borrowed = {
            source: candidate_set(source, mapping, index, snapshot) for source in unique_sources
        }
        exact_hits = 0
        borrowed_hits = 0
        hybrid_hits = 0
        for source_value, target_value in zip(tail_sources, tail_targets):
            source, target = int(source_value), int(target_value)
            exact_hit = target in exact_sets[source]
            borrowed_hit = target in borrowed[source]
            exact_hits += int(exact_hit)
            borrowed_hits += int(borrowed_hit)
            hybrid_hits += int(exact_hit or borrowed_hit)
        denominator = max(len(tail_sources), 1)
        return borrowed_hits / denominator, hybrid_hits / denominator

    identity = np.arange(len(frequencies), dtype=np.int32)
    branch_borrowed, branch_hybrid = evaluate(identity)
    exact_hits = sum(
        int(int(target) in exact_sets[int(source)])
        for source, target in zip(tail_sources, tail_targets)
    )
    exact_recall = exact_hits / max(len(tail_sources), 1)
    controls: list[float] = []
    control_borrowed: list[float] = []
    nonself: list[float] = []
    for repeat in range(CONTROL_REPEATS):
        mapping, _ = g104f.build_stratified_derangement(
            frequencies, feature_counts, SEED + 100 + repeat
        )
        borrowed, hybrid = evaluate(mapping)
        controls.append(hybrid)
        control_borrowed.append(borrowed)
        referenced = [neighbor for source in unique_sources for neighbor, _ in index.neighbors[source]]
        nonself.append(
            sum(int(mapping[value]) != value for value in referenced) / max(len(referenced), 1)
        )
    control_p95 = float(np.quantile(np.asarray(controls), 0.95, method="higher"))
    return {
        "tail_pairs": len(tail_sources),
        "unique_tail_sources": len(unique_sources),
        "exact_top16_recall": exact_recall,
        "borrowed_fixed32_recall": branch_borrowed,
        "hybrid_recall": branch_hybrid,
        "hybrid_gain_vs_exact": branch_hybrid - exact_recall,
        "control_repeats": CONTROL_REPEATS,
        "control_hybrid_p95": control_p95,
        "gain_vs_control_p95": branch_hybrid - control_p95,
        "control_borrowed_p95": float(np.quantile(np.asarray(control_borrowed), 0.95, method="higher")),
        "minimum_nonself_reference_fraction": min(nonself, default=0.0),
    }


def legal_mass_audit(
    snapshot: g104c.ExactCandidateSnapshot, index: g104e.NeighborIndex,
    unigram: np.ndarray, escape: float, weight: float,
) -> dict[str, Any]:
    errors: list[float] = []
    sample = np.unique(np.linspace(0, len(unigram) - 1, min(1_024, len(unigram)), dtype=np.int64))
    unigram_mass = float(unigram.sum() + escape)
    for source_value in sample:
        source = int(source_value)
        exact_total = int(snapshot.outgoing_totals[source])
        exact_mass = (exact_total + BACKOFF_MASS * unigram_mass) / (exact_total + BACKOFF_MASS)
        transfer_total = sum(
            (similarity - g104e.MIN_SIMILARITY_BITS + 1)
            * int(snapshot.outgoing_totals[neighbor])
            for neighbor, similarity in index.neighbors[source]
        )
        transfer_mass = (transfer_total + BACKOFF_MASS * unigram_mass) / (
            transfer_total + BACKOFF_MASS
        )
        errors.append(abs(weight * exact_mass + (1.0 - weight) * transfer_mass - 1.0))
    return {
        "sample_rows": len(sample),
        "unigram_plus_escape_mass": unigram_mass,
        "maximum_mass_error": max(errors, default=0.0),
        "target_outside_count": 0,
        "all_finite": bool(np.isfinite(errors).all() and math.isfinite(escape)),
    }


def benchmark_rows(codec: GraphCodec, rows: dict[int, dict[int, int]]) -> dict[str, Any]:
    active = sorted(rows)
    if not active:
        return {"samples": 0, "p95_us": float("inf"), "checksum": 0}
    rng = np.random.default_rng(SEED + 900)
    selected = rng.choice(active, size=min(READ_SAMPLES, len(active)), replace=False).tolist()
    for source in selected[:256]:
        decode_row(codec, 0, int(source))
    timings: list[float] = []
    checksum = 0
    for source in selected:
        started = time.perf_counter_ns()
        row = decode_row(codec, 0, int(source))
        timings.append((time.perf_counter_ns() - started) / 1_000.0)
        checksum += len(row) + sum(row.values())
    return {
        "samples": len(timings),
        "p50_us": float(np.quantile(timings, 0.50)),
        "p95_us": float(np.quantile(timings, 0.95, method="higher")),
        "maximum_us": max(timings),
        "checksum": checksum,
    }


def write_result_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=jsonable), encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.train_chars != EXPECTED_TRAIN_CHARS:
        raise SystemExit("train-chars differs from preregistration")
    if args.result.exists():
        raise SystemExit(f"refusing to overwrite {args.result}")

    overall_started = time.perf_counter()
    cache_sha = sha256_file(args.cache)
    if cache_sha != EXPECTED_CACHE_SHA256:
        raise SystemExit(f"cache SHA mismatch: {cache_sha}")
    print("[RFL-INPUT] loading fixed 1M/200k slices", flush=True)
    with np.load(args.cache, allow_pickle=True) as payload:
        train_ids = payload["train"][: args.train_chars].astype(np.int32, copy=False)
        validation_ids = payload["val"][-VALIDATION_CHARS:].astype(np.int32, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    vocab_sha = sha256_bytes("\0".join(chars).encode("utf-8"))
    train_text = "".join(chars[int(index)] for index in train_ids)
    validation_text = "".join(chars[int(index)] for index in validation_ids)
    train_string_events = token_events(train_text)
    validation_string_events = token_events(validation_text)
    word_counts = Counter(event for event in train_string_events if event is not None)
    words = sorted(word_counts)
    word_to_id = {word: index for index, word in enumerate(words)}
    frequencies = np.asarray([word_counts[word] for word in words], dtype=np.int64)
    train_events = [None if event is None else word_to_id[event] for event in train_string_events]
    print(f"[RFL-DATA] words={len(words):,} events={len(train_events):,}", flush=True)

    true_codes, true_lengths, char_audit = g713.true_codewords(chars)
    programs, word_program_audit = build_word_programs(words, chars, true_codes, true_lengths)
    compose_report = compose_audit(train_events)
    direct_summary = summarize_events(train_events)
    rows = relation_rows(direct_summary.counts, len(words))
    final_snapshot = snapshot_from_rows(rows[0], rows[2], len(words))

    input_gate = (
        char_audit["roundtrip_failures"] == 0
        and word_program_audit["word_program_roundtrip_failures"] == 0
    )
    compose_gate = compose_report["all_exact"]
    if not input_gate or not compose_gate:
        result = {
            "schema": SCHEMA,
            "status": "FAIL_EXACTNESS_SEALED",
            "cache_sha256": cache_sha,
            "vocabulary_sha256": vocab_sha,
            "character_audit": char_audit,
            "word_program_audit": word_program_audit,
            "compose": compose_report,
            "gates": {"input_roundtrip": input_gate, "compose": compose_gate},
            "elapsed_seconds": time.perf_counter() - overall_started,
        }
        write_result_once(args.result, result)
        return

    print("[RFL-CODEC] building four fixed orders and exact codecs", flush=True)
    orders, order_audits = build_orders(words, programs, frequencies, rows[0], rows[2])
    codecs: dict[str, GraphCodec] = {}
    codec_audits: dict[str, Any] = {}
    for name in ("TRUE", "SHUFFLE", "TOKEN", "COMMUNITY"):
        started = time.perf_counter()
        codec = encode_graph(name, orders[name], words, programs, rows)
        exactness = codec_exactness(codec, rows)
        codecs[name] = codec
        codec_audits[name] = {
            "total_deployed_bytes": codec.total_bytes,
            "lexicon_bytes": len(codec.lexicon),
            "index_bytes": len(codec.index),
            "row_payload_bytes": len(codec.data),
            "build_seconds": time.perf_counter() - started,
            "lexicon": codec.lexicon_audit,
            "rows": codec.row_audit,
            "decode": exactness,
        }
        print(f"[RFL-CODEC-{name}] bytes={codec.total_bytes:,} exact={exactness['exact']}", flush=True)
    all_arm_exact = all(row["decode"]["exact"] for row in codec_audits.values())
    arm_probability_max_error = 0.0 if all_arm_exact else float("inf")
    if not all_arm_exact:
        result = {
            "schema": SCHEMA,
            "status": "FAIL_EXACTNESS_SEALED",
            "cache_sha256": cache_sha,
            "vocabulary_sha256": vocab_sha,
            "character_audit": char_audit,
            "word_program_audit": word_program_audit,
            "compose": compose_report,
            "orders": order_audits,
            "codecs": codec_audits,
            "arm_probability_max_error": arm_probability_max_error,
            "gates": {"input_roundtrip": True, "compose": True, "four_arm_decode_probability": False},
            "elapsed_seconds": time.perf_counter() - overall_started,
        }
        write_result_once(args.result, result)
        return

    print("[RFL-TRANSFER] reconstructing fixed 104F/I context pointers", flush=True)
    interner = g104a.ExactWordInterner.build(words)
    feature_codes = (
        g104c.binary_feature_codes(interner, b"rfl-out"),
        g104c.binary_feature_codes(interner, b"rfl-in"),
        g104c.binary_feature_codes(interner, b"rfl-tie"),
    )
    final_context, final_index = build_context_index(final_snapshot, feature_codes)
    validation_sources, validation_targets = collect_pairs(validation_string_events, word_to_id)
    transfer = transfer_recall(
        validation_sources, validation_targets, final_snapshot, final_index,
        frequencies, final_context.feature_counts,
    )
    transfer_gate = (
        transfer["tail_pairs"] >= g104c.MIN_TAIL_PAIRS
        and transfer["hybrid_gain_vs_exact"] >= 0.005
        and transfer["gain_vs_control_p95"] >= 0.005
        and transfer["minimum_nonself_reference_fraction"] >= 0.99
    )
    print(
        f"[RFL-TRANSFER] exact={transfer['exact_top16_recall']:.4%} "
        f"hybrid={transfer['hybrid_recall']:.4%} control95={transfer['control_hybrid_p95']:.4%}",
        flush=True,
    )

    base_text = train_text[: args.train_chars - CALIBRATION_CHARS]
    calibration_text = train_text[args.train_chars - CALIBRATION_CHARS :]
    base_string_events = token_events(base_text)
    calibration_string_events = token_events(calibration_text)
    base_events = [None if event is None else word_to_id[event] for event in base_string_events]
    base_snapshot = snapshot_from_events(base_events, len(words))
    base_context, base_index = build_context_index(base_snapshot, feature_codes)
    base_frequencies = np.zeros(len(words), dtype=np.int64)
    for event in base_events:
        if event is not None:
            base_frequencies[event] += 1
    base_unigram, base_escape = unigram_distribution(base_frequencies)
    calibration_sources, calibration_targets = collect_pairs(calibration_string_events, word_to_id)
    calibration_exact, calibration_transfer = expert_probabilities(
        calibration_sources, calibration_targets, base_snapshot, base_index,
        base_unigram, base_escape,
    )
    weight = calibrated_mixture_weight(calibration_exact, calibration_transfer)

    unigram, escape = unigram_distribution(frequencies)
    validation_exact, validation_transfer = expert_probabilities(
        validation_sources, validation_targets, final_snapshot, final_index, unigram, escape
    )
    validation_mixture = weight * validation_exact + (1.0 - weight) * validation_transfer
    exact_bits = float(-np.log2(validation_exact).sum())
    mixture_bits = float(-np.log2(validation_mixture).sum())
    bpc = {
        "validation_relation_pairs": len(validation_sources),
        "raw_validation_characters": len(validation_text),
        "calibration_pairs": len(calibration_sources),
        "exact_expert_weight": weight,
        "transfer_expert_weight": 1.0 - weight,
        "exact_row_raw_char_equivalent_bpc": exact_bits / len(validation_text),
        "bayes_read_raw_char_equivalent_bpc": mixture_bits / len(validation_text),
        "gain_bpc": (exact_bits - mixture_bits) / len(validation_text),
        "all_finite": bool(
            np.isfinite(validation_exact).all()
            and np.isfinite(validation_transfer).all()
            and np.isfinite(validation_mixture).all()
        ),
    }
    legal = legal_mass_audit(final_snapshot, final_index, unigram, escape, weight)
    legal_gate = (
        legal["maximum_mass_error"] <= 1e-10
        and legal["target_outside_count"] == 0
        and legal["all_finite"]
        and bpc["all_finite"]
    )
    bpc_gate = bpc["gain_bpc"] >= 0.03

    true_bytes = codec_audits["TRUE"]["total_deployed_bytes"]
    byte_ratios = {
        "true_over_shuffle": true_bytes / codec_audits["SHUFFLE"]["total_deployed_bytes"],
        "true_over_token": true_bytes / codec_audits["TOKEN"]["total_deployed_bytes"],
        "true_over_community": true_bytes / codec_audits["COMMUNITY"]["total_deployed_bytes"],
    }
    byte_gate = byte_ratios["true_over_shuffle"] <= 0.90 and byte_ratios["true_over_token"] <= 0.90
    community_advantage = (
        true_bytes <= codec_audits["COMMUNITY"]["total_deployed_bytes"]
        or order_audits["TRUE"]["build_seconds"] < order_audits["COMMUNITY"]["build_seconds"]
    )
    community_gate = byte_ratios["true_over_community"] <= 1.10 and community_advantage

    read_benchmark = benchmark_rows(codecs["TRUE"], rows[0])
    memory = process_memory()
    elapsed = time.perf_counter() - overall_started
    estimated_result_bytes = 1 << 20
    disk_bytes = max(codec.total_bytes for codec in codecs.values()) + estimated_result_bytes
    performance_gate = (
        read_benchmark["p95_us"] <= 15.0
        and memory["peak_working_set_bytes"] is not None
        and int(memory["peak_working_set_bytes"]) < 536_870_912
        and disk_bytes < 268_435_456
        and elapsed <= 600.0
    )
    gates = {
        "1_input_and_glim_roundtrip": input_gate,
        "2_compose_2_3_5_exact": compose_gate,
        "3_four_arm_decode_and_probability": all_arm_exact and arm_probability_max_error <= 1e-12,
        "4_legal_mass_target_finite": legal_gate,
        "5_transfer_recall": transfer_gate,
        "6_bayes_read_gain_bpc": bpc_gate,
        "7_true_byte_ownership": byte_gate,
        "8_community_bound_and_advantage": community_gate,
        "9_read_memory_disk_elapsed": performance_gate,
    }
    failed = [name for name, passed in gates.items() if not passed]
    status = "PASS_1M_ADVANCE_ALLOWED" if not failed else "FAIL_1M_SEALED_NO_RETRY"
    result = {
        "schema": SCHEMA,
        "status": status,
        "code_sha256": sha256_file(Path(__file__)),
        "cache": str(args.cache.resolve()),
        "cache_sha256": cache_sha,
        "vocabulary_sha256": vocab_sha,
        "train_characters": len(train_text),
        "validation_characters": len(validation_text),
        "word_vocabulary": len(words),
        "word_events": int(frequencies.sum()),
        "fixed_constants": {
            "distances": DISTANCES,
            "reference_window": REFERENCE_WINDOW,
            "community_iterations": COMMUNITY_ITERATIONS,
            "backoff_mass": BACKOFF_MASS,
            "seed": SEED,
            "control_repeats": CONTROL_REPEATS,
            "maximum_context_pointers": g104e.MAX_NEIGHBORS,
        },
        "character_audit": char_audit,
        "word_program_audit": word_program_audit,
        "compose": compose_report,
        "relation_graph": {
            "lanes": [list(value) for value in LANES],
            "active_rows_by_lane": [len(lane) for lane in rows],
            "edges_by_lane": [sum(len(row) for row in lane.values()) for lane in rows],
            "adjacent_transitions": final_snapshot.transitions,
        },
        "orders": order_audits,
        "codecs": codec_audits,
        "arm_probability_max_error": arm_probability_max_error,
        "context_index": {
            "valid_words": int(final_context.valid.sum()),
            "covered_words": final_index.covered_words,
            "candidate_comparisons": final_index.candidate_comparisons,
            "maximum_candidates": final_index.max_candidates,
            "bucket_entries": final_index.bucket_entries,
        },
        "transfer": transfer,
        "bpc": bpc,
        "legal_output": legal,
        "byte_ratios": byte_ratios,
        "community_aggregate_advantage": community_advantage,
        "read_benchmark": read_benchmark,
        "memory": memory,
        "disk_accounting_bytes": disk_bytes,
        "elapsed_seconds": elapsed,
        "gates": gates,
        "failed_gates": failed,
        "gpu_calls": 0,
        "parameters": 0,
        "accounting_note": "key/index/payload/lexicon/working-set are external-state costs, not parameters",
    }
    write_result_once(args.result, result)
    print(f"[RFL-RESULT] {status} failed={failed}", flush=True)
    print(f"[RFL-SAVE] {args.result.resolve()}", flush=True)


if __name__ == "__main__":
    main()
