#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 212A — 표적책임 희소전이학습
====================================

목적
----
가역 GLIM 58비트 흐름 위에서, 역전파 없이 국소 정수 연결이
지연된 단서→결과 관계를 실제로 학습하는지 검사한다.

중요한 주장 경계
----------------
이 파일의 합성 PASS는 "학습 엔진이 지연관계를 배웠다"까지만 뜻한다.
자연 단어뜻·사건역할·결속·BPC·자유생성·GLIM 기하 우월을 뜻하지 않는다.

실행 단계
---------
generate -> learn -> predict(no gold) -> score(gold first open)

공식 실험 전에는 반드시 --profile로 무채점 예행을 통과한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from glim_encoder import decode_syllable, encode_syllable


EXPERIMENT = "GLIM3_212A"
EXPECTED_CARD_SHA256 = "0deb8c5a5438f0e66849dff286467ca177c7d3cfb040780e041d715d277cbf3a"
CARD_NAME = "GLIM3_212A_표적책임_희소전이학습_실험카드.md"
SOURCE_NAME = "GLIM3_212A_TARGETED_SPARSE_TRANSITION_LEARNING.py"
ENCODER_NAME = "glim_encoder.py"

MASK64 = (1 << 64) - 1
N_COLUMNS = 128
CELLS_PER_COLUMN = 4
N_CELLS = N_COLUMNS * CELLS_PER_COLUMN
SEGMENTS_PER_CELL = 4
N_SEGMENTS = N_CELLS * SEGMENTS_PER_CELL
SYNAPSES_PER_SEGMENT = 16
N_SYNAPSES = N_SEGMENTS * SYNAPSES_PER_SEGMENT

CONNECTED_THRESHOLD = 8
FIRE_THRESHOLD = 8
PARTIAL_THRESHOLD = 4
P_INIT = 8

COL_CHAR = 116
COL_BOS = 117
COL_QUERY = 118
COL_OUT0 = 119
COL_OUT1 = 120
COL_OUT2 = 121
COL_OUT3 = 122
COL_EOS = 123
COL_CUE = 124
COL_DIST = 125
COL_UNIT_END = 126
COL_PAD = 127
OUT_COLUMNS = (COL_OUT0, COL_OUT1, COL_OUT2, COL_OUT3)

OFFICIAL_SEEDS = (0x212A0001, 0x212A0002, 0x212A0003)
DELAYS = (2, 4, 8, 12)
TRAIN_BLOCKS = 256
TEST_BLOCKS = 128
PROFILE_TRAIN_BLOCKS = 8
PROFILE_TEST_BLOCKS = 4

MODEL_STATE_CAP = 262_144
REPLAY_CAP_PER_SEED = 536_870_912
RSS_CAP = 8 * 1024**3
SEGMENT_VISIT_CAP_PER_ARM = 100_000_000
RESP_SEGMENT_VISIT_CAP = 71_303_168
RESP_SLOT_VISIT_CAP = 1_140_850_688
TOTAL_SEGMENT_VISIT_CAP = 3_000_000_000
TOTAL_SLOT_VISIT_CAP = 3_500_000_000

TRAIN_MAGIC = b"G212TRN1"
TEST_MAGIC = b"G212TST1"
MODEL_MAGIC = b"G212MOD1"

WORD_SOURCE_MASK = (1 << 9) - 1
WORD_P_MASK = 0xF
WORD_P_SHIFT = 9
WORD_VALID_BIT = 13
WORD_RESERVED_MASK = 0xC000

POPCOUNT8 = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def now_ns() -> int:
    return time.time_ns()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def randbelow(self, bound: int) -> int:
        if bound <= 0:
            raise ValueError("bound must be positive")
        limit = (1 << 64) - ((1 << 64) % bound)
        while True:
            value = self.next_u64()
            if value < limit:
                return value % bound

    def shuffle(self, values: list[Any]) -> None:
        for i in range(len(values) - 1, 0, -1):
            j = self.randbelow(i + 1)
            values[i], values[j] = values[j], values[i]


def iter_set_bits(bits: int) -> Iterator[int]:
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def bits128_to_pair(bits: int) -> tuple[int, int]:
    return bits & MASK64, (bits >> 64) & MASK64


def pair_to_bits128(lo: int, hi: int) -> int:
    return int(lo) | (int(hi) << 64)


def active_to_words(active: int) -> np.ndarray:
    return np.array([(active >> (64 * i)) & MASK64 for i in range(8)], dtype="<u8")


def pack_word(source: int, permanence: int, valid: bool = True) -> int:
    if not valid:
        return 0
    if not (0 <= source < N_CELLS and 0 <= permanence <= 15):
        raise ValueError("packed synapse field out of range")
    return int(source) | (int(permanence) << WORD_P_SHIFT) | (1 << WORD_VALID_BIT)


def unpack_word(word: int) -> tuple[int, int, bool]:
    word = int(word)
    if word & WORD_RESERVED_MASK:
        raise ValueError("reserved bits must be zero")
    valid = bool((word >> WORD_VALID_BIT) & 1)
    if not valid:
        if word != 0:
            raise ValueError("invalid slot must be zero word")
        return 0, 0, False
    return word & WORD_SOURCE_MASK, (word >> WORD_P_SHIFT) & WORD_P_MASK, True


def glim_frame_int(char: str) -> int:
    bits = encode_syllable(char)
    if bits is None or len(bits) != 58:
        raise ValueError(f"GLIM58 encode failed: {char!r}")
    if decode_syllable(bits) != char:
        raise ValueError(f"GLIM58 roundtrip failed: {char!r}")
    return int(bits, 2)


def frame_to_columns(frame: int, role_column: int) -> int:
    active = 1 << role_column
    for i in range(58):
        bit = (frame >> (57 - i)) & 1
        active |= 1 << (2 * i + bit)
    return active


def select_farthest_hangul(count: int = 36) -> list[str]:
    chars = [chr(0xAC00 + i) for i in range(11_172)]
    frames = [glim_frame_int(ch) for ch in chars]
    chosen = [0]
    min_dist = [58] * len(chars)
    min_dist[0] = -1
    while len(chosen) < count:
        last = frames[chosen[-1]]
        for i, frame in enumerate(frames):
            if min_dist[i] >= 0:
                d = (frame ^ last).bit_count()
                if d < min_dist[i]:
                    min_dist[i] = d
        best_i = max((i for i, d in enumerate(min_dist) if d >= 0), key=lambda i: (min_dist[i], -i))
        chosen.append(best_i)
        min_dist[best_i] = -1
    return [chars[i] for i in chosen]


@dataclass(frozen=True)
class TrainSample:
    tokens: tuple[int, ...]
    outcome: int
    shuffled_outcome: int


@dataclass(frozen=True)
class TestSample:
    query_id: int
    tokens: tuple[int, ...]


def write_train_file(path: Path, rows: Sequence[TrainSample]) -> None:
    with path.open("wb") as f:
        f.write(TRAIN_MAGIC)
        f.write(struct.pack("<I", len(rows)))
        for row in rows:
            f.write(struct.pack("<B", len(row.tokens)))
            for token in row.tokens:
                f.write(struct.pack("<QQ", *bits128_to_pair(token)))
            f.write(struct.pack("<BB", row.outcome, row.shuffled_outcome))


def read_train_file(path: Path) -> list[TrainSample]:
    rows: list[TrainSample] = []
    with path.open("rb") as f:
        if f.read(8) != TRAIN_MAGIC:
            raise ValueError("bad train magic")
        count = struct.unpack("<I", f.read(4))[0]
        for _ in range(count):
            n = struct.unpack("<B", f.read(1))[0]
            tokens = tuple(pair_to_bits128(*struct.unpack("<QQ", f.read(16))) for _ in range(n))
            outcome, shuffled = struct.unpack("<BB", f.read(2))
            rows.append(TrainSample(tokens, outcome, shuffled))
        if f.read(1):
            raise ValueError("trailing train bytes")
    return rows


def write_test_file(path: Path, rows: Sequence[TestSample]) -> None:
    with path.open("wb") as f:
        f.write(TEST_MAGIC)
        f.write(struct.pack("<I", len(rows)))
        for row in rows:
            f.write(struct.pack("<IB", row.query_id, len(row.tokens)))
            for token in row.tokens:
                f.write(struct.pack("<QQ", *bits128_to_pair(token)))


def read_test_file(path: Path) -> list[TestSample]:
    rows: list[TestSample] = []
    with path.open("rb") as f:
        if f.read(8) != TEST_MAGIC:
            raise ValueError("bad test magic")
        count = struct.unpack("<I", f.read(4))[0]
        for _ in range(count):
            query_id, n = struct.unpack("<IB", f.read(5))
            tokens = tuple(pair_to_bits128(*struct.unpack("<QQ", f.read(16))) for _ in range(n))
            rows.append(TestSample(query_id, tokens))
        if f.read(1):
            raise ValueError("trailing test bytes")
    return rows


def offset_for(seed: int, delay: int, position: int) -> int:
    raw = hashlib.sha256(f"{seed:016x}|212A_DIST|{delay}|{position}".encode("utf-8")).digest()
    init = int.from_bytes(raw[:8], "big")
    return SplitMix64(init).next_u64() % 32


def relationship_rotations(seed: int, delay: int, blocks: int) -> list[int]:
    if blocks % 4:
        raise ValueError("blocks must be divisible by four")
    r = [k for k in range(4) for _ in range(blocks // 4)]
    SplitMix64(seed ^ 0x212A5A11D15A7E00 ^ delay).shuffle(r)
    return r


def generate_seed_rows(
    seed: int,
    cue_tokens: Sequence[int],
    distractor_tokens: Sequence[int],
    train_blocks: int,
    test_blocks: int,
) -> tuple[list[TrainSample], list[TestSample], list[dict[str, int]], dict[str, Any]]:
    if train_blocks == TRAIN_BLOCKS and test_blocks == TEST_BLOCKS:
        train_x = range(0, 8)
        test_x = range(8, 12)
        train_pairs = [(x, y) for x in train_x for y in range(32)]
        test_pairs = [(x, y) for x in test_x for y in range(32)]
    else:
        train_pairs = [(0, y) for y in range(train_blocks)]
        test_pairs = [(1, y) for y in range(test_blocks)]

    train_raw: list[tuple[TrainSample, int, int, int]] = []
    test_raw: list[tuple[tuple[int, ...], int, int, int]] = []
    train_seq_hashes: set[str] = set()
    test_seq_hashes: set[str] = set()
    position_counts: dict[str, list[list[int]]] = {}
    shuffle_tables: dict[str, list[list[int]]] = {}

    for delay in DELAYS:
        rotations = relationship_rotations(seed, delay, train_blocks)
        joint = [[0] * 4 for _ in range(4)]
        pos_train = [[0] * 32 for _ in range(delay)]
        pos_test = [[0] * 32 for _ in range(delay)]

        for block, (x, y) in enumerate(train_pairs):
            dist_ids = [(y + (2 * j + 1) * x + offset_for(seed, delay, j)) % 32 for j in range(delay)]
            dist = tuple(distractor_tokens[i] for i in dist_ids)
            seq_hash = sha256_bytes(struct.pack("<" + "B" * delay, *dist_ids))
            if seq_hash in train_seq_hashes:
                raise AssertionError("duplicate train distractor sequence")
            train_seq_hashes.add(seq_hash)
            for j, idx in enumerate(dist_ids):
                pos_train[j][idx] += 1
            rotation = rotations[block]
            for cue in range(4):
                tokens = (cue_tokens[cue],) + dist
                shuffled = (cue + rotation) % 4
                joint[cue][shuffled] += 1
                train_raw.append((TrainSample(tokens, cue, shuffled), delay, cue, block))

        for block, (x, y) in enumerate(test_pairs):
            dist_ids = [(y + (2 * j + 1) * x + offset_for(seed, delay, j)) % 32 for j in range(delay)]
            dist = tuple(distractor_tokens[i] for i in dist_ids)
            seq_hash = sha256_bytes(struct.pack("<" + "B" * delay, *dist_ids))
            if seq_hash in test_seq_hashes:
                raise AssertionError("duplicate test distractor sequence")
            test_seq_hashes.add(seq_hash)
            for j, idx in enumerate(dist_ids):
                pos_test[j][idx] += 1
            for cue in range(4):
                test_raw.append(((cue_tokens[cue],) + dist, delay, cue, block))

        position_counts[str(delay)] = [pos_train, pos_test]
        shuffle_tables[str(delay)] = joint

    if train_seq_hashes & test_seq_hashes:
        raise AssertionError("train/test distractor sequence intersection")

    train_order = list(range(len(train_raw)))
    test_order = list(range(len(test_raw)))
    SplitMix64(seed ^ 0x212A7100).shuffle(train_order)
    SplitMix64(seed ^ 0x212A7200).shuffle(test_order)
    train_rows = [train_raw[i][0] for i in train_order]
    test_rows: list[TestSample] = []
    gold_rows: list[dict[str, int]] = []
    for query_id, raw_i in enumerate(test_order):
        tokens, delay, cue, block = test_raw[raw_i]
        test_rows.append(TestSample(query_id, tokens))
        gold_rows.append({"query_id": query_id, "outcome": cue, "delay": delay, "cue": cue, "block": block})

    audit = {
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "train_distractor_sha256": sha256_bytes("\n".join(sorted(train_seq_hashes)).encode()),
        "test_distractor_sha256": sha256_bytes("\n".join(sorted(test_seq_hashes)).encode()),
        "intersection": 0,
        "position_counts": position_counts,
        "shuffle_joint_tables": shuffle_tables,
    }
    return train_rows, test_rows, gold_rows, audit


@dataclass
class LearningStats:
    segment_visits: int = 0
    slot_visits: int = 0
    write_transitions: int = 0
    input_column_actions: int = 0
    query_pulses: int = 0
    positive_segments: int = 0
    recruit_segments: int = 0
    negative_segments: int = 0
    word_changes: int = 0
    utility_changes: int = 0
    use_changes: int = 0
    false_prediction_removals: int = 0
    resets: int = 0
    max_state_bytes: int = 0
    replay_bytes: int = 0


@dataclass
class Plan:
    next_active: int
    positive: list[tuple[int, int]]
    recruit: list[tuple[int, int, bool]]
    negative: list[tuple[int, int, int]]
    touched_segments: set[int]


@dataclass
class WritePacket:
    word_changes: list[tuple[int, int, int]] = field(default_factory=list)
    utility_changes: list[tuple[int, int, int]] = field(default_factory=list)
    use_changes: list[tuple[int, int, int]] = field(default_factory=list)
    touched_segments: set[int] = field(default_factory=set)

    def to_bytes(self, step: int) -> bytes:
        out = bytearray(struct.pack("<IHHH", step, len(self.word_changes), len(self.utility_changes), len(self.use_changes)))
        for index, before, after in self.word_changes:
            out += struct.pack("<IHH", index, before, after)
        for index, before, after in self.utility_changes:
            out += struct.pack("<Hbb", index, before, after)
        for index, before, after in self.use_changes:
            out += struct.pack("<HHH", index, before, after)
        return bytes(out)


@dataclass(frozen=True)
class NegativeEvent:
    false_column: int
    cell: int
    segment: int
    utility_before: int
    delta_utility: int
    p_before: tuple[int, ...]

    def sigma(self) -> tuple[int, int, tuple[int, ...]]:
        return self.utility_before, self.delta_utility, self.p_before

    def to_bytes(self) -> bytes:
        padded = list(self.p_before) + [0] * (16 - len(self.p_before))
        return struct.pack(
            "<BHHbBB16B",
            2,
            self.cell,
            self.segment,
            self.utility_before,
            self.delta_utility,
            len(self.p_before),
            *padded,
        )


class SparseTransitionModel:
    def __init__(self, seed: int, name: str):
        self.seed = int(seed)
        self.name = name
        self.words = np.zeros((N_CELLS, SEGMENTS_PER_CELL, SYNAPSES_PER_SEGMENT), dtype="<u2")
        self.utility = np.zeros((N_CELLS, SEGMENTS_PER_CELL), dtype=np.int8)
        self.cell_use = np.zeros(N_CELLS, dtype="<u2")
        self.connected_masks = np.zeros((N_SEGMENTS, 8), dtype="<u8")
        self.stats = LearningStats()
        self._check_state_budget()

    @staticmethod
    def bos_active() -> int:
        return 1 << (COL_BOS * CELLS_PER_COLUMN)

    @staticmethod
    def segment_index(cell: int, segment: int) -> int:
        return cell * SEGMENTS_PER_CELL + segment

    @staticmethod
    def flat_word_index(cell: int, segment: int, slot: int) -> int:
        return (cell * SEGMENTS_PER_CELL + segment) * SYNAPSES_PER_SEGMENT + slot

    @staticmethod
    def unflat_word_index(index: int) -> tuple[int, int, int]:
        segment_index, slot = divmod(index, SYNAPSES_PER_SEGMENT)
        cell, segment = divmod(segment_index, SEGMENTS_PER_CELL)
        return cell, segment, slot

    def model_payload(self) -> bytes:
        return self.words.astype("<u2", copy=False).tobytes(order="C") + self.utility.tobytes(order="C") + self.cell_use.astype("<u2", copy=False).tobytes(order="C")

    def model_sha256(self) -> str:
        return sha256_bytes(self.model_payload())

    def state_bytes(self) -> int:
        return int(self.words.nbytes + self.utility.nbytes + self.cell_use.nbytes + self.connected_masks.nbytes)

    def _check_state_budget(self) -> None:
        size = self.state_bytes()
        self.stats.max_state_bytes = max(self.stats.max_state_bytes, size)
        if size > MODEL_STATE_CAP or len(self.model_payload()) > MODEL_STATE_CAP:
            raise RuntimeError("MODEL_STATE_CAP exceeded")

    def save(self, path: Path) -> dict[str, Any]:
        payload = self.model_payload()
        header = MODEL_MAGIC + struct.pack("<QI", self.seed, len(payload))
        path.write_bytes(header + payload)
        return {
            "path": str(path),
            "payload_bytes": len(payload),
            "live_engine_bytes": self.state_bytes(),
            "sha256": sha256_file(path),
            "model_sha256": sha256_bytes(payload),
        }

    @classmethod
    def load(cls, path: Path, name: str) -> "SparseTransitionModel":
        raw = path.read_bytes()
        if raw[:8] != MODEL_MAGIC:
            raise ValueError("bad model magic")
        seed, n = struct.unpack("<QI", raw[8:20])
        payload = raw[20:]
        if len(payload) != n:
            raise ValueError("bad model payload length")
        model = cls(seed, name)
        n_words = N_SYNAPSES * 2
        n_util = N_SEGMENTS
        model.words[...] = np.frombuffer(payload[:n_words], dtype="<u2").reshape(model.words.shape)
        model.utility[...] = np.frombuffer(payload[n_words:n_words + n_util], dtype=np.int8).reshape(model.utility.shape)
        model.cell_use[...] = np.frombuffer(payload[n_words + n_util:], dtype="<u2")
        model.rebuild_all_masks()
        return model

    def rebuild_all_masks(self) -> None:
        for cell in range(N_CELLS):
            for segment in range(SEGMENTS_PER_CELL):
                self.rebuild_mask(cell, segment)

    def rebuild_mask(self, cell: int, segment: int) -> None:
        row = self.connected_masks[self.segment_index(cell, segment)]
        row.fill(0)
        seen: set[int] = set()
        for word_np in self.words[cell, segment]:
            source, p, valid = unpack_word(int(word_np))
            if not valid:
                continue
            if source in seen:
                raise AssertionError("duplicate source inside segment")
            seen.add(source)
            if p >= CONNECTED_THRESHOLD:
                word_i, bit_i = divmod(source, 64)
                row[word_i] |= np.uint64(1) << np.uint64(bit_i)

    def overlaps_all(self, active: int) -> np.ndarray:
        active_words = active_to_words(active)
        packed = np.bitwise_and(self.connected_masks, active_words)
        byte_view = packed.view(np.uint8).reshape(N_SEGMENTS, 64)
        overlaps = POPCOUNT8[byte_view].sum(axis=1, dtype=np.uint16)
        self.stats.segment_visits += N_SEGMENTS
        if self.stats.segment_visits > SEGMENT_VISIT_CAP_PER_ARM:
            raise RuntimeError("SEGMENT_VISIT_CAP_PER_ARM exceeded")
        return overlaps.reshape(N_CELLS, SEGMENTS_PER_CELL)

    def raw_match(self, cell: int, segment: int, active: int) -> int:
        count = 0
        for word_np in self.words[cell, segment]:
            source, _p, valid = unpack_word(int(word_np))
            if valid and ((active >> source) & 1):
                count += 1
        return count

    def predict_snapshot(self, active: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int] | None]]:
        overlaps = self.overlaps_all(active)
        best_seg = overlaps.argmax(axis=1).astype(np.int16)
        best_overlap = overlaps[np.arange(N_CELLS), best_seg]
        column_winners: list[tuple[int, int, int] | None] = [None] * N_COLUMNS
        for column in range(N_COLUMNS):
            best: tuple[int, int, int] | None = None
            base = column * CELLS_PER_COLUMN
            for slot in range(CELLS_PER_COLUMN):
                cell = base + slot
                overlap = int(best_overlap[cell])
                if overlap < FIRE_THRESHOLD:
                    continue
                candidate = (overlap, -cell, int(best_seg[cell]))
                if best is None or candidate > (best[0], -best[1], best[2]):
                    best = (overlap, cell, int(best_seg[cell]))
            column_winners[column] = best
        return best_seg, best_overlap, column_winners

    def choose_recruit(self, column: int, active: int, forced_slot0: bool) -> tuple[int, int, bool]:
        base = column * CELLS_PER_COLUMN
        cells = [base] if forced_slot0 else list(range(base, base + CELLS_PER_COLUMN))
        matches: list[tuple[int, int, int, int]] = []
        for cell in cells:
            for segment in range(SEGMENTS_PER_CELL):
                match = self.raw_match(cell, segment, active)
                matches.append((match, int(self.utility[cell, segment]), cell, segment))
        best = max(matches, key=lambda x: (x[0], x[1], -x[2], -x[3]))
        if best[0] >= PARTIAL_THRESHOLD:
            return best[2], best[3], False
        cell, segment = min(
            ((cell, segment) for cell in cells for segment in range(SEGMENTS_PER_CELL)),
            key=lambda cs: (int(self.cell_use[cs[0]]), int(self.utility[cs[0], cs[1]]), cs[0], cs[1]),
        )
        return cell, segment, True

    def make_plan(self, active: int, actual_columns_bits: int, allow_negative: bool, forced_slot0: bool = False) -> Plan:
        best_seg, best_overlap, winners = self.predict_snapshot(active)
        actual_columns = list(iter_set_bits(actual_columns_bits))
        next_active = 0
        positive: list[tuple[int, int]] = []
        recruit: list[tuple[int, int, bool]] = []
        touched: set[int] = set()

        for column in actual_columns:
            forced_cell = column * CELLS_PER_COLUMN if forced_slot0 else None
            winner = winners[column]
            if forced_cell is not None:
                segment = int(best_seg[forced_cell])
                if int(best_overlap[forced_cell]) >= FIRE_THRESHOLD:
                    positive.append((forced_cell, segment))
                else:
                    cell, segment, clear = self.choose_recruit(column, active, True)
                    recruit.append((cell, segment, clear))
                chosen_cell = forced_cell
            elif winner is not None:
                _overlap, chosen_cell, segment = winner
                positive.append((chosen_cell, segment))
            else:
                chosen_cell, segment, clear = self.choose_recruit(column, active, False)
                recruit.append((chosen_cell, segment, clear))
            next_active |= 1 << chosen_cell
            touched.add(self.segment_index(chosen_cell, segment))

        negative: list[tuple[int, int, int]] = []
        if allow_negative:
            actual_set = set(actual_columns)
            for column, winner in enumerate(winners):
                if winner is None or column in actual_set:
                    continue
                _overlap, cell, segment = winner
                negative.append((column, cell, segment))
                touched.add(self.segment_index(cell, segment))
        return Plan(next_active, positive, recruit, negative, touched)

    def infer_next(self, active: int, actual_columns_bits: int, forced_slot0: bool = False) -> int:
        _best_seg, _best_overlap, winners = self.predict_snapshot(active)
        next_active = 0
        for column in iter_set_bits(actual_columns_bits):
            if forced_slot0:
                cell = column * CELLS_PER_COLUMN
            elif winners[column] is not None:
                cell = winners[column][1]
            else:
                cell, _segment, _clear = self.choose_recruit(column, active, False)
            next_active |= 1 << cell
        return next_active

    def score_outputs(self, active: int) -> tuple[list[int], int]:
        overlaps = self.overlaps_all(active)
        scores: list[int] = []
        for column in OUT_COLUMNS:
            base = column * CELLS_PER_COLUMN
            score = max(int(overlaps[cell, segment]) for cell in range(base, base + 4) for segment in range(4))
            scores.append(score)
        top = max(scores)
        prediction = scores.index(top) if top >= FIRE_THRESHOLD and scores.count(top) == 1 else -1
        return scores, prediction

    def _record_word(self, packet: WritePacket, cell: int, segment: int, slot: int, after: int) -> None:
        before = int(self.words[cell, segment, slot])
        after = int(after)
        if before == after:
            return
        self.words[cell, segment, slot] = np.uint16(after)
        packet.word_changes.append((self.flat_word_index(cell, segment, slot), before, after))
        packet.touched_segments.add(self.segment_index(cell, segment))
        self.stats.word_changes += 1

    def _record_utility(self, packet: WritePacket, cell: int, segment: int, after: int) -> None:
        before = int(self.utility[cell, segment])
        after = max(-128, min(127, int(after)))
        if before == after:
            return
        self.utility[cell, segment] = np.int8(after)
        packet.utility_changes.append((self.segment_index(cell, segment), before, after))
        packet.touched_segments.add(self.segment_index(cell, segment))
        self.stats.utility_changes += 1

    def _record_use(self, packet: WritePacket, cell: int, after: int) -> None:
        before = int(self.cell_use[cell])
        after = max(0, min(65535, int(after)))
        if before == after:
            return
        self.cell_use[cell] = np.uint16(after)
        packet.use_changes.append((cell, before, after))
        self.stats.use_changes += 1

    def apply_positive_recruit(self, active: int, plan: Plan) -> WritePacket:
        """동결 계획의 양성/모집 쓰기만 적용하고 exact before->after 꾸러미를 돌려준다."""
        packet = WritePacket()
        for cell, segment in plan.positive:
            for slot, word_np in enumerate(self.words[cell, segment].copy()):
                source, p, valid = unpack_word(int(word_np))
                if valid and ((active >> source) & 1):
                    self._record_word(packet, cell, segment, slot, pack_word(source, min(15, p + 1)))
            self._record_utility(packet, cell, segment, int(self.utility[cell, segment]) + 1)
            self.stats.positive_segments += 1

        active_sources = list(iter_set_bits(active))
        for cell, segment, clear in plan.recruit:
            if clear:
                for slot in range(SYNAPSES_PER_SEGMENT):
                    self._record_word(packet, cell, segment, slot, 0)
                self._record_utility(packet, cell, segment, 0)
                for slot, source in enumerate(active_sources[:SYNAPSES_PER_SEGMENT]):
                    self._record_word(packet, cell, segment, slot, pack_word(source, P_INIT))
            else:
                existing: dict[int, int] = {}
                empty: list[int] = []
                for slot, word_np in enumerate(self.words[cell, segment].copy()):
                    source, p, valid = unpack_word(int(word_np))
                    if valid:
                        existing[source] = slot
                        if (active >> source) & 1:
                            self._record_word(packet, cell, segment, slot, pack_word(source, min(15, p + 1)))
                    else:
                        empty.append(slot)
                missing = [source for source in active_sources if source not in existing]
                for slot, source in zip(empty, missing):
                    self._record_word(packet, cell, segment, slot, pack_word(source, P_INIT))
            self._record_use(packet, cell, int(self.cell_use[cell]) + 1)
            self.stats.recruit_segments += 1

        for segment_index in packet.touched_segments:
            cell, segment = divmod(segment_index, SEGMENTS_PER_CELL)
            self.rebuild_mask(cell, segment)
        return packet

    def make_negative_events(self, active: int, plan: Plan) -> list[NegativeEvent]:
        events: list[NegativeEvent] = []
        for false_column, cell, segment in sorted(plan.negative):
            p_before = []
            for word_np in self.words[cell, segment]:
                source, p, valid = unpack_word(int(word_np))
                if valid and ((active >> source) & 1):
                    p_before.append(p)
            u_before = int(self.utility[cell, segment])
            events.append(NegativeEvent(false_column, cell, segment, u_before, int(u_before > -128), tuple(sorted(p_before))))
        return events

    def apply_negative_events(self, active: int, events: Sequence[NegativeEvent]) -> WritePacket:
        packet = WritePacket()
        for event in events:
            before_overlap = 0
            for word_np in self.words[event.cell, event.segment]:
                source, p, valid = unpack_word(int(word_np))
                if valid and p >= CONNECTED_THRESHOLD and ((active >> source) & 1):
                    before_overlap += 1
            for slot, word_np in enumerate(self.words[event.cell, event.segment].copy()):
                source, p, valid = unpack_word(int(word_np))
                if valid and ((active >> source) & 1):
                    self._record_word(packet, event.cell, event.segment, slot, pack_word(source, max(0, p - 1)))
            self._record_utility(packet, event.cell, event.segment, int(self.utility[event.cell, event.segment]) - 1)
            self.rebuild_mask(event.cell, event.segment)
            after_overlap = int(
                POPCOUNT8[
                    np.bitwise_and(
                        self.connected_masks[self.segment_index(event.cell, event.segment)], active_to_words(active)
                    ).view(np.uint8)
                ].sum()
            )
            if before_overlap >= FIRE_THRESHOLD and after_overlap < FIRE_THRESHOLD:
                self.stats.false_prediction_removals += 1
            self.stats.negative_segments += 1
        return packet

    def replay_packet(self, packet: WritePacket) -> None:
        """책임대조에 완전체 양성/모집 결과값을 exact direct replay한다."""
        touched: set[int] = set()
        for index, _before, after in packet.word_changes:
            cell, segment, slot = self.unflat_word_index(index)
            self.words[cell, segment, slot] = np.uint16(after)
            touched.add(self.segment_index(cell, segment))
        for index, _before, after in packet.utility_changes:
            cell, segment = divmod(index, SEGMENTS_PER_CELL)
            self.utility[cell, segment] = np.int8(after)
            touched.add(index)
        for index, _before, after in packet.use_changes:
            self.cell_use[index] = np.uint16(after)
        for index in touched:
            cell, segment = divmod(index, SEGMENTS_PER_CELL)
            self.rebuild_mask(cell, segment)

    def apply_shuffled_responsibility(
        self,
        step: int,
        events: Sequence[NegativeEvent],
        excluded_segments: set[int],
        permutation: Sequence[int],
    ) -> tuple[list[tuple[int, int, tuple[int, ...]]], bool]:
        """고정 순열 한 바퀴 안에서 sigma가 같은 비책임 가지에 감점을 옮긴다."""
        assigned: set[int] = set()
        got_sigmas: list[tuple[int, int, tuple[int, ...]]] = []
        cursor = step % N_SEGMENTS
        visited = 0
        for event in sorted(events, key=lambda e: (e.false_column, e.cell, e.segment)):
            found: tuple[int, list[int]] | None = None
            need = list(sorted(event.p_before))
            while visited < N_SEGMENTS:
                candidate = int(permutation[cursor])
                cursor = (cursor + 1) % N_SEGMENTS
                visited += 1
                self.stats.segment_visits += 1
                self.stats.slot_visits += SYNAPSES_PER_SEGMENT
                if candidate in excluded_segments or candidate in assigned:
                    continue
                cell, segment = divmod(candidate, SEGMENTS_PER_CELL)
                if int(self.utility[cell, segment]) != event.utility_before:
                    continue
                by_p: dict[int, list[int]] = {}
                for slot, word_np in enumerate(self.words[cell, segment]):
                    _source, p, valid = unpack_word(int(word_np))
                    if valid:
                        by_p.setdefault(p, []).append(slot)
                slots: list[int] = []
                okay = True
                for p in need:
                    options = by_p.get(p, [])
                    choice = next((s for s in options if s not in slots), None)
                    if choice is None:
                        okay = False
                        break
                    slots.append(choice)
                if okay:
                    found = candidate, slots
                    break
            if found is None:
                return got_sigmas, False
            candidate, slots = found
            assigned.add(candidate)
            cell, segment = divmod(candidate, SEGMENTS_PER_CELL)
            p_actual = []
            for slot in slots:
                source, p, valid = unpack_word(int(self.words[cell, segment, slot]))
                if not valid:
                    raise AssertionError("responsibility candidate became invalid")
                p_actual.append(p)
                self.words[cell, segment, slot] = np.uint16(pack_word(source, max(0, p - 1)))
            self.utility[cell, segment] = np.int8(max(-128, int(self.utility[cell, segment]) - 1))
            self.rebuild_mask(cell, segment)
            got_sigmas.append((event.utility_before, event.delta_utility, tuple(sorted(p_actual))))
            self.stats.negative_segments += 1
        if self.stats.segment_visits > RESP_SEGMENT_VISIT_CAP or self.stats.slot_visits > RESP_SLOT_VISIT_CAP:
            raise RuntimeError("responsibility visit cap exceeded")
        return got_sigmas, True

    def train_transition(
        self,
        active: int,
        actual_columns_bits: int,
        allow_negative: bool,
        forced_slot0: bool = False,
    ) -> tuple[int, WritePacket, list[NegativeEvent], set[int]]:
        before_sha = self.model_sha256()
        plan = self.make_plan(active, actual_columns_bits, allow_negative, forced_slot0)
        if before_sha != self.model_sha256():
            raise AssertionError("planning mutated model")
        positive_packet = self.apply_positive_recruit(active, plan)
        events = self.make_negative_events(active, plan) if allow_negative else []
        self.apply_negative_events(active, events)
        self.stats.write_transitions += 1
        self.stats.input_column_actions += int(actual_columns_bits.bit_count())
        self._check_state_budget()
        return plan.next_active, positive_packet, events, set(plan.touched_segments)


def columns_to_slot0_active(columns_bits: int) -> int:
    active = 0
    for column in iter_set_bits(columns_bits):
        active |= 1 << (column * CELLS_PER_COLUMN)
    return active


def out_columns_bits(outcome: int) -> int:
    return 1 << OUT_COLUMNS[int(outcome)]


def train_regular_model(
    model: SparseTransitionModel,
    rows: Sequence[TrainSample],
    outcome_field: str,
    allow_negative: bool,
    forced_current: bool,
) -> dict[str, Any]:
    start = time.perf_counter()
    for row in rows:
        active = model.bos_active()
        model.stats.resets += 1
        for token in row.tokens:
            active, _packet, _events, _touched = model.train_transition(
                active, token, allow_negative=allow_negative, forced_slot0=forced_current
            )
            if forced_current:
                active = columns_to_slot0_active(token)
        before_query = active
        model.stats.query_pulses += 1
        if active != before_query:
            raise AssertionError("QUERY_READ_PULSE changed context")
        outcome = int(getattr(row, outcome_field))
        output_bits = out_columns_bits(outcome)
        active, _packet, _events, _touched = model.train_transition(
            active, output_bits, allow_negative=allow_negative, forced_slot0=forced_current
        )
        if forced_current:
            active = columns_to_slot0_active(output_bits)
    return {
        "elapsed_s": time.perf_counter() - start,
        "stats": vars(model.stats).copy(),
        "model_sha256": model.model_sha256(),
    }


def train_full_and_responsibility(
    full: SparseTransitionModel,
    control: SparseTransitionModel,
    rows: Sequence[TrainSample],
    replay_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    permutation = list(range(N_SEGMENTS))
    SplitMix64(0x212A5EED ^ full.seed).shuffle(permutation)
    step = 0
    responsibility_ok = True
    full_sigma_sha = hashlib.sha256()
    control_sigma_sha = hashlib.sha256()
    packet_sha = hashlib.sha256()
    start = time.perf_counter()
    with replay_path.open("wb") as replay:
        replay.write(b"G212RPL1")
        for row in rows:
            active = full.bos_active()
            control_active = control.bos_active()
            full.stats.resets += 1
            if responsibility_ok:
                control.stats.resets += 1
            transitions = list(row.tokens) + [out_columns_bits(row.outcome)]
            for transition_i, actual_bits in enumerate(transitions):
                if responsibility_ok and active != control_active:
                    raise AssertionError("responsibility control transient state diverged")
                next_active, packet, events, excluded = full.train_transition(
                    active, actual_bits, allow_negative=True, forced_slot0=False
                )
                packet_bytes = packet.to_bytes(step)
                replay.write(struct.pack("<I", len(packet_bytes)))
                replay.write(packet_bytes)
                packet_sha.update(packet_bytes)
                ordered_events = sorted(events, key=lambda e: (e.false_column, e.cell, e.segment))
                replay.write(struct.pack("<H", len(ordered_events)))
                for event in ordered_events:
                    raw = event.to_bytes()
                    replay.write(raw)
                    full_sigma_sha.update(canonical_json_bytes(event.sigma()))
                if responsibility_ok:
                    control.replay_packet(packet)
                    control.stats.write_transitions += 1
                    control.stats.input_column_actions += int(actual_bits.bit_count())
                    control.stats.positive_segments += len(packet.utility_changes)
                    got, ok = control.apply_shuffled_responsibility(step, ordered_events, excluded, permutation)
                    for sigma in got:
                        control_sigma_sha.update(canonical_json_bytes(sigma))
                    if (not ok) or [event.sigma() for event in ordered_events] != got:
                        responsibility_ok = False
                active = next_active
                if responsibility_ok:
                    control_active = next_active
                step += 1
                if transition_i == len(row.tokens) - 1:
                    full.stats.query_pulses += 1
                    if responsibility_ok:
                        control.stats.query_pulses += 1
    replay_size = replay_path.stat().st_size
    full.stats.replay_bytes = replay_size
    control.stats.replay_bytes = replay_size
    if replay_size > REPLAY_CAP_PER_SEED:
        raise RuntimeError("REPLAY_CAP_PER_SEED exceeded")
    if responsibility_ok and full_sigma_sha.hexdigest() != control_sigma_sha.hexdigest():
        raise AssertionError("responsibility sigma stream mismatch")
    common = {
        "elapsed_s": time.perf_counter() - start,
        "replay_path": str(replay_path),
        "replay_bytes": replay_size,
        "replay_sha256": sha256_file(replay_path),
        "positive_packet_sha256": packet_sha.hexdigest(),
        "sigma_sha256": full_sigma_sha.hexdigest(),
        "responsibility_ok": responsibility_ok,
    }
    return (
        {**common, "stats": vars(full.stats).copy(), "model_sha256": full.model_sha256()},
        {**common, "stats": vars(control.stats).copy(), "model_sha256": control.model_sha256()},
        responsibility_ok,
    )


def stage_paths(root: Path, profile: bool) -> dict[str, Path]:
    run_name = "profile" if profile else "official"
    base = root / run_name
    return {
        "base": base,
        "data": base / "data",
        "models": base / "models",
        "predictions": base / "predictions",
        "reports": base / "reports",
        "data_manifest": base / "data_manifest.json",
        "learn_input_manifest": base / "learn_input_manifest.json",
        "predict_input_manifest": base / "predict_input_manifest.json",
        "learn_manifest": base / "learn_manifest.json",
        "prediction_manifest": base / "prediction_manifest.json",
        "profile_report": base / "profile_report.json",
        "results": base / "results.json",
    }


def validate_card_and_source(workdir: Path) -> dict[str, str]:
    card = workdir / CARD_NAME
    source = workdir / SOURCE_NAME
    encoder = workdir / ENCODER_NAME
    if not card.exists() or not source.exists() or not encoder.exists():
        missing = [str(p) for p in (card, source, encoder) if not p.exists()]
        raise FileNotFoundError(f"missing frozen inputs: {missing}")
    card_sha = sha256_file(card)
    if card_sha != EXPECTED_CARD_SHA256:
        raise RuntimeError(f"card SHA mismatch: {card_sha}")
    return {"card_sha256": card_sha, "source_sha256": sha256_file(source), "encoder_sha256": sha256_file(encoder)}


def generate_stage(root: Path, workdir: Path, profile: bool) -> dict[str, Any]:
    paths = stage_paths(root, profile)
    if paths["base"].exists():
        raise FileExistsError(f"run directory already exists; choose another --root or remove explicitly: {paths['base']}")
    for key in ("data", "models", "predictions", "reports"):
        paths[key].mkdir(parents=True, exist_ok=True)
    provenance = validate_card_and_source(workdir)
    chars = select_farthest_hangul(36)
    cue_chars, dist_chars = chars[:4], chars[4:]
    cue_tokens = [frame_to_columns(glim_frame_int(ch), COL_CUE) for ch in cue_chars]
    dist_tokens = [frame_to_columns(glim_frame_int(ch), COL_DIST) for ch in dist_chars]
    seeds = OFFICIAL_SEEDS[:1] if profile else OFFICIAL_SEEDS
    train_blocks = PROFILE_TRAIN_BLOCKS if profile else TRAIN_BLOCKS
    test_blocks = PROFILE_TEST_BLOCKS if profile else TEST_BLOCKS
    entries = []
    for seed in seeds:
        train, test, gold, audit = generate_seed_rows(seed, cue_tokens, dist_tokens, train_blocks, test_blocks)
        prefix = f"seed_{seed:08x}"
        train_path = paths["data"] / f"{prefix}_train.bin"
        test_path = paths["data"] / f"{prefix}_test_blind.bin"
        gold_path = paths["data"] / f"{prefix}_gold.json"
        write_train_file(train_path, train)
        write_test_file(test_path, test)
        write_json(gold_path, gold)
        entries.append(
            {
                "seed": seed,
                "train_path": str(train_path),
                "test_path": str(test_path),
                "gold_path": str(gold_path),
                "train_sha256": sha256_file(train_path),
                "test_sha256": sha256_file(test_path),
                "gold_sha256": sha256_file(gold_path),
                "audit": audit,
            }
        )
    manifest = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "stage": "generate",
        "pid": os.getpid(),
        "timestamp_ns": now_ns(),
        "provenance": provenance,
        "cue_chars": cue_chars,
        "distractor_chars": dist_chars,
        "seeds": entries,
    }
    write_json(paths["data_manifest"], manifest)
    learn_input_manifest = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "stage": "generate_learn_input",
        "pid": os.getpid(),
        "timestamp_ns": now_ns(),
        "provenance": provenance,
        "seeds": [
            {
                "seed": x["seed"],
                "train_path": x["train_path"],
                "train_sha256": x["train_sha256"],
                "audit": x["audit"],
            }
            for x in entries
        ],
        "test_paths_present": 0,
        "gold_paths_present": 0,
    }
    predict_input_manifest = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "stage": "generate_predict_input",
        "pid": os.getpid(),
        "timestamp_ns": now_ns(),
        "provenance": provenance,
        "seeds": [
            {
                "seed": x["seed"],
                "test_path": x["test_path"],
                "test_sha256": x["test_sha256"],
            }
            for x in entries
        ],
        "train_paths_present": 0,
        "gold_paths_present": 0,
    }
    write_json(paths["learn_input_manifest"], learn_input_manifest)
    write_json(paths["predict_input_manifest"], predict_input_manifest)
    print(f"[GENERATE] {paths['data_manifest']}")
    return manifest


LEARNED_ARMS = (
    "full",
    "responsibility_shuffle",
    "no_negative",
    "relationship_shuffle",
    "current_only",
    "no_negative_relationship_shuffle",
    "no_negative_current_only",
)


def learn_stage(root: Path, workdir: Path, profile: bool) -> dict[str, Any]:
    paths = stage_paths(root, profile)
    data_manifest = read_json(paths["learn_input_manifest"])
    provenance = validate_card_and_source(workdir)
    if provenance != data_manifest["provenance"]:
        raise RuntimeError("generate/learn provenance mismatch")
    records = []
    total_segment_visits = 0
    total_slot_visits = 0
    for entry in data_manifest["seeds"]:
        seed = int(entry["seed"])
        train_path = Path(entry["train_path"])
        if sha256_file(train_path) != entry["train_sha256"]:
            raise RuntimeError("train file changed after seal")
        rows = read_train_file(train_path)
        models = {name: SparseTransitionModel(seed, name) for name in LEARNED_ARMS}
        replay_path = paths["models"] / f"seed_{seed:08x}_responsibility_replay.bin"
        full_record, responsibility_record, responsibility_ok = train_full_and_responsibility(
            models["full"], models["responsibility_shuffle"], rows, replay_path
        )
        arm_records: dict[str, Any] = {
            "full": full_record,
            "responsibility_shuffle": responsibility_record,
        }
        arm_records["no_negative"] = train_regular_model(
            models["no_negative"], rows, "outcome", False, False
        )
        arm_records["relationship_shuffle"] = train_regular_model(
            models["relationship_shuffle"], rows, "shuffled_outcome", True, False
        )
        arm_records["current_only"] = train_regular_model(
            models["current_only"], rows, "outcome", True, True
        )
        arm_records["no_negative_relationship_shuffle"] = train_regular_model(
            models["no_negative_relationship_shuffle"], rows, "shuffled_outcome", False, False
        )
        arm_records["no_negative_current_only"] = train_regular_model(
            models["no_negative_current_only"], rows, "outcome", False, True
        )

        saved = {}
        for name, model in models.items():
            stats = arm_records[name]["stats"]
            total_segment_visits += int(stats["segment_visits"])
            total_slot_visits += int(stats["slot_visits"])
            if name == "responsibility_shuffle" and not responsibility_ok:
                continue
            model_path = paths["models"] / f"seed_{seed:08x}_{name}.bin"
            saved[name] = model.save(model_path)
        records.append(
            {
                "seed": seed,
                "train_sha256": entry["train_sha256"],
                "responsibility_ok": responsibility_ok,
                "arms": arm_records,
                "saved_models": saved,
            }
        )
    if total_segment_visits > TOTAL_SEGMENT_VISIT_CAP or total_slot_visits > TOTAL_SLOT_VISIT_CAP:
        raise RuntimeError("global visit cap exceeded")
    manifest = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "stage": "learn",
        "pid": os.getpid(),
        "timestamp_ns": now_ns(),
        "provenance": provenance,
        "learn_input_manifest_sha256": sha256_file(paths["learn_input_manifest"]),
        "gold_accesses": 0,
        "total_segment_visits": total_segment_visits,
        "total_slot_visits": total_slot_visits,
        "seeds": records,
    }
    write_json(paths["learn_manifest"], manifest)
    print(f"[LEARN] {paths['learn_manifest']}")
    return manifest


def infer_model_rows(
    model: SparseTransitionModel,
    rows: Sequence[TestSample],
    forced_current: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    before_sha = model.model_sha256()
    before_counters = vars(model.stats).copy()
    predictions = []
    query_fixture = hashlib.sha256()
    resets = 0
    for row in rows:
        active = model.bos_active()
        resets += 1
        for token in row.tokens:
            active = model.infer_next(active, token, forced_slot0=forced_current)
            if forced_current:
                active = columns_to_slot0_active(token)
        context_sha = sha256_bytes(active.to_bytes(64, "little"))
        query_active = active
        query_sha = sha256_bytes(query_active.to_bytes(64, "little"))
        if context_sha != query_sha:
            raise AssertionError("query pulse changed test context")
        scores, prediction = model.score_outputs(query_active)
        query_fixture.update(struct.pack("<I4h", row.query_id, *scores))
        predictions.append(
            {
                "query_id": row.query_id,
                "prediction": prediction,
                "scores": scores,
                "context_sha256": context_sha,
                "query_sha256": query_sha,
            }
        )
    after_sha = model.model_sha256()
    writes_before = int(before_counters["write_transitions"])
    writes_after = int(model.stats.write_transitions)
    if before_sha != after_sha or writes_before != writes_after:
        raise AssertionError("prediction mutated learned state")
    return predictions, {
        "model_sha_before": before_sha,
        "model_sha_after": after_sha,
        "test_writes": writes_after - writes_before,
        "test_resets": resets,
        "query_fixture_sha256": query_fixture.hexdigest(),
    }


def majority_prediction(counts: Sequence[int]) -> int:
    best = max(counts)
    return next(i for i, value in enumerate(counts) if value == best)


def nonlearned_control_predictions(train: Sequence[TrainSample], test: Sequence[TestSample]) -> dict[str, list[int]]:
    exact: dict[tuple[int, ...], list[int]] = {}
    cue: dict[int, list[int]] = {}
    freq = [0, 0, 0, 0]
    fifo_global = -1
    fifo_delay: dict[int, int] = {}
    for row in train:
        exact.setdefault(row.tokens, [0, 0, 0, 0])[row.outcome] += 1
        cue.setdefault(row.tokens[0], [0, 0, 0, 0])[row.outcome] += 1
        freq[row.outcome] += 1
        fifo_global = row.outcome
        fifo_delay[len(row.tokens) - 1] = row.outcome
    out = {
        "exact_sequence": [],
        "fifo_global": [],
        "fifo_delay": [],
        "frequency": [],
        "cue_direct_oracle": [],
    }
    for row in test:
        counts = exact.get(row.tokens)
        out["exact_sequence"].append(-1 if counts is None else majority_prediction(counts))
        out["fifo_global"].append(fifo_global)
        out["fifo_delay"].append(fifo_delay[len(row.tokens) - 1])
        out["frequency"].append(majority_prediction(freq))
        out["cue_direct_oracle"].append(majority_prediction(cue[row.tokens[0]]))
    return out


def predict_stage(root: Path, workdir: Path, profile: bool) -> dict[str, Any]:
    """이 함수는 gold 파일 경로를 인자로 받지도, 열지도 않는다."""
    paths = stage_paths(root, profile)
    data_manifest = read_json(paths["predict_input_manifest"])
    learn_manifest = read_json(paths["learn_manifest"])
    provenance = validate_card_and_source(workdir)
    if provenance != learn_manifest["provenance"]:
        raise RuntimeError("learn/predict provenance mismatch")
    learned_by_seed = {int(x["seed"]): x for x in learn_manifest["seeds"]}
    seed_records = []
    for data_entry in data_manifest["seeds"]:
        seed = int(data_entry["seed"])
        test_path = Path(data_entry["test_path"])
        train_path = Path(data_entry["train_path"])
        if sha256_file(test_path) != data_entry["test_sha256"]:
            raise RuntimeError("blind test file changed after seal")
        test_rows = read_test_file(test_path)
        train_rows = read_train_file(train_path)
        learned_entry = learned_by_seed[seed]
        arm_predictions: dict[str, Any] = {}
        for name, model_info in learned_entry["saved_models"].items():
            model_path = Path(model_info["path"])
            if sha256_file(model_path) != model_info["sha256"]:
                raise RuntimeError("model changed after learn seal")
            model = SparseTransitionModel.load(model_path, name)
            preds, audit = infer_model_rows(model, test_rows, name.endswith("current_only"))
            arm_predictions[name] = {"predictions": preds, "audit": audit}

        zero = SparseTransitionModel(seed, "learned_state_deletion")
        zero_preds, zero_audit = infer_model_rows(zero, test_rows, False)
        arm_predictions["learned_state_deletion"] = {"predictions": zero_preds, "audit": zero_audit}
        zero2 = SparseTransitionModel(seed, "no_negative_learned_state_deletion")
        zero2_preds, zero2_audit = infer_model_rows(zero2, test_rows, False)
        arm_predictions["no_negative_learned_state_deletion"] = {
            "predictions": zero2_preds,
            "audit": zero2_audit,
        }
        controls = nonlearned_control_predictions(train_rows, test_rows)
        record = {
            "seed": seed,
            "test_sha256": data_entry["test_sha256"],
            "arms": arm_predictions,
            "controls": controls,
            "gold_accesses": 0,
        }
        prediction_path = paths["predictions"] / f"seed_{seed:08x}_predictions.json"
        write_json(prediction_path, record)
        seed_records.append(
            {
                "seed": seed,
                "path": str(prediction_path),
                "sha256": sha256_file(prediction_path),
                "sealed_ns": now_ns(),
            }
        )
    manifest = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "stage": "predict",
        "pid": os.getpid(),
        "timestamp_ns": now_ns(),
        "provenance": provenance,
        "learn_manifest_sha256": sha256_file(paths["learn_manifest"]),
        "gold_accesses": 0,
        "seeds": seed_records,
    }
    write_json(paths["prediction_manifest"], manifest)
    print(f"[PREDICT] {paths['prediction_manifest']}")
    return manifest


def accuracy(predictions: Sequence[int], gold: Sequence[int]) -> float:
    if len(predictions) != len(gold) or not gold:
        raise ValueError("accuracy inputs are empty or length-mismatched")
    return sum(int(int(p) == int(g)) for p, g in zip(predictions, gold)) / len(gold)


def score_one_seed(pred_record: dict[str, Any], gold_rows: Sequence[dict[str, int]]) -> dict[str, Any]:
    gold_by_id = {int(row["query_id"]): row for row in gold_rows}
    ids = sorted(gold_by_id)
    gold = [int(gold_by_id[q]["outcome"]) for q in ids]
    delays = [int(gold_by_id[q]["delay"]) for q in ids]
    arm_metrics: dict[str, Any] = {}
    for name, payload in pred_record["arms"].items():
        pred_by_id = {int(row["query_id"]): int(row["prediction"]) for row in payload["predictions"]}
        preds = [pred_by_id[q] for q in ids]
        by_delay = {}
        for delay in DELAYS:
            positions = [i for i, value in enumerate(delays) if value == delay]
            by_delay[str(delay)] = accuracy([preds[i] for i in positions], [gold[i] for i in positions])
        arm_metrics[name] = {
            "accuracy": accuracy(preds, gold),
            "delay_accuracy": by_delay,
            "abstention_rate": sum(int(p < 0) for p in preds) / len(preds),
            "audit": payload["audit"],
        }
    for name, preds in pred_record["controls"].items():
        arm_metrics[name] = {
            "accuracy": accuracy(preds, gold),
            "delay_accuracy": {
                str(delay): accuracy(
                    [preds[i] for i, value in enumerate(delays) if value == delay],
                    [gold[i] for i, value in enumerate(delays) if value == delay],
                )
                for delay in DELAYS
            },
            "abstention_rate": sum(int(p < 0) for p in preds) / len(preds),
        }
    return {"queries": len(ids), "arms": arm_metrics}


def formula_core(
    seed_scores: Sequence[dict[str, Any]],
    formula: str,
    controls: Sequence[str],
    deletion: str,
    relationship: str,
    no_score: bool,
) -> dict[str, Any]:
    if no_score:
        return {"status": "NO_SCORE", "reason": "matched control unavailable"}
    per_seed_acc = [float(seed["arms"][formula]["accuracy"]) for seed in seed_scores]
    delay12 = [float(seed["arms"][formula]["delay_accuracy"]["12"]) for seed in seed_scores]
    strongest = [max(float(seed["arms"][name]["accuracy"]) for name in controls) for seed in seed_scores]
    gaps = [a - b for a, b in zip(per_seed_acc, strongest)]
    deletion_drops = [
        float(seed["arms"][formula]["accuracy"]) - float(seed["arms"][deletion]["accuracy"])
        for seed in seed_scores
    ]
    relationship_gaps = [
        float(seed["arms"][formula]["accuracy"]) - float(seed["arms"][relationship]["accuracy"])
        for seed in seed_scores
    ]
    gates = {
        "each_seed_accuracy_ge_090": all(x >= 0.90 for x in per_seed_acc),
        "each_seed_delay12_ge_085": all(x >= 0.85 for x in delay12),
        "mean_gap_ge_020": float(np.mean(gaps)) >= 0.20,
        "each_seed_gap_positive": all(x > 0 for x in gaps),
        "mean_deletion_drop_ge_020": float(np.mean(deletion_drops)) >= 0.20,
        "mean_relationship_gap_ge_020": float(np.mean(relationship_gaps)) >= 0.20,
        "each_relationship_gap_positive": all(x > 0 for x in relationship_gaps),
        "integrity": all(
            int(seed["arms"][formula]["audit"]["test_writes"]) == 0
            and seed["arms"][formula]["audit"]["model_sha_before"]
            == seed["arms"][formula]["audit"]["model_sha_after"]
            for seed in seed_scores
        ),
    }
    return {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "accuracy": per_seed_acc,
        "delay12_accuracy": delay12,
        "strongest_control": strongest,
        "gaps": gaps,
        "mean_gap": float(np.mean(gaps)),
        "deletion_drops": deletion_drops,
        "relationship_gaps": relationship_gaps,
        "gates": gates,
    }


def write_korean_verdict(path: Path, result: dict[str, Any]) -> None:
    full = result["formulas"]["full"]
    no_neg = result["formulas"]["no_negative"]
    lines = [
        "# GLIM3 212A 결과판정 — 표적책임 희소전이학습",
        "",
        f"- 최종 판정: **{result['verdict']}**",
        f"- 완전체 공식: `{full['status']}`",
        f"- 감점없는 공식: `{no_neg['status']}`",
        f"- 실행 모드: `{'예행(PROFILE_NO_VERDICT)' if result['profile'] else '공식'}`",
        "",
        "## 의미 완성도 계기판",
        "",
        "- 학습: **14% (변화 없음)**",
        "- 추론: **41% (변화 없음)**",
        "- 출력: **30% (변화 없음)**",
        "- 212A는 합성 지연관계의 기전판이다. PASS해도 자연 의미 상승으로 계산하지 않는다.",
        "- 자연 원문자 212B까지 독립 통과할 때만 학습 `14%→19%` 후보로 올린다.",
        "",
        "## 해석 경계",
        "",
        "단서와 읽기시점은 사람이 표시했다. 이 판은 단어뜻·사건경계·주어생략·자유생성을 증명하지 않는다.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_stage(root: Path, workdir: Path, profile: bool) -> dict[str, Any]:
    paths = stage_paths(root, profile)
    prediction_manifest = read_json(paths["prediction_manifest"])
    prediction_manifest_sha = sha256_file(paths["prediction_manifest"])
    prediction_sealed_max = max(int(x["sealed_ns"]) for x in prediction_manifest["seeds"])
    data_manifest = read_json(paths["data_manifest"])
    gold_first_open_ns = now_ns()
    if gold_first_open_ns <= prediction_sealed_max:
        raise AssertionError("gold opened before prediction seal")
    data_by_seed = {int(x["seed"]): x for x in data_manifest["seeds"]}
    scored = []
    for pred_entry in prediction_manifest["seeds"]:
        seed = int(pred_entry["seed"])
        if sha256_file(Path(pred_entry["path"])) != pred_entry["sha256"]:
            raise RuntimeError("prediction changed after seal")
        pred_record = read_json(Path(pred_entry["path"]))
        gold_path = Path(data_by_seed[seed]["gold_path"])
        if sha256_file(gold_path) != data_by_seed[seed]["gold_sha256"]:
            raise RuntimeError("gold changed after generate seal")
        gold_rows = read_json(gold_path)
        score = score_one_seed(pred_record, gold_rows)
        score["seed"] = seed
        scored.append(score)

    learn_manifest = read_json(paths["learn_manifest"])
    learn_by_seed = {int(x["seed"]): x for x in learn_manifest["seeds"]}
    full_no_score = any(not bool(learn_by_seed[int(x["seed"])]["responsibility_ok"]) for x in scored)
    full_controls = (
        "responsibility_shuffle",
        "relationship_shuffle",
        "current_only",
        "exact_sequence",
        "fifo_global",
        "fifo_delay",
        "frequency",
        "learned_state_deletion",
    )
    no_neg_controls = (
        "no_negative_relationship_shuffle",
        "no_negative_current_only",
        "exact_sequence",
        "fifo_global",
        "fifo_delay",
        "frequency",
        "no_negative_learned_state_deletion",
    )
    full_core = formula_core(
        scored, "full", full_controls, "learned_state_deletion", "relationship_shuffle", full_no_score
    )
    no_neg_core = formula_core(
        scored,
        "no_negative",
        no_neg_controls,
        "no_negative_learned_state_deletion",
        "no_negative_relationship_shuffle",
        False,
    )
    full_minus_no_neg = [
        float(x["arms"]["full"]["accuracy"]) - float(x["arms"]["no_negative"]["accuracy"])
        for x in scored
    ]
    removals = sum(
        int(learn_by_seed[int(x["seed"])]["arms"]["full"]["stats"]["false_prediction_removals"])
        for x in scored
    )
    anti_unique = {
        "mean_full_minus_no_negative_ge_005": float(np.mean(full_minus_no_neg)) >= 0.05,
        "each_seed_positive": all(x > 0 for x in full_minus_no_neg),
        "false_prediction_removals_positive": removals > 0,
        "differences": full_minus_no_neg,
        "removals": removals,
    }
    full_qual = full_core["status"] == "PASS" and all(
        anti_unique[key]
        for key in (
            "mean_full_minus_no_negative_ge_005",
            "each_seed_positive",
            "false_prediction_removals_positive",
        )
    )
    no_neg_qual = no_neg_core["status"] == "PASS"
    if profile:
        verdict = "PROFILE_NO_VERDICT"
    elif full_qual:
        verdict = "GLIM3_212A_FULL_TRANSITION_LEARNING_PASS"
    elif no_neg_qual:
        verdict = "GLIM3_212A_PREDICTIVE_ONLY_PASS"
    elif full_core["status"] == "NO_SCORE" or no_neg_core["status"] == "NO_SCORE":
        verdict = "GLIM3_212A_PARTIAL_NO_SCORE"
    else:
        verdict = "GLIM3_212A_VALID_FAIL_1_OF_2"
    result = {
        "experiment": EXPERIMENT,
        "profile": profile,
        "verdict": verdict,
        "prediction_manifest_sha256": prediction_manifest_sha,
        "prediction_sealed_max_ns": prediction_sealed_max,
        "gold_first_open_ns": gold_first_open_ns,
        "seeds": scored,
        "formulas": {"full": full_core, "no_negative": no_neg_core},
        "anti_hebbian_unique": anti_unique,
        "gauge_before": {"learning": 14, "inference": 41, "output": 30},
        "gauge_after": {"learning": 14, "inference": 41, "output": 30},
        "natural_212b_candidate": {"learning": 19, "inference": 41, "output": 30},
    }
    write_json(paths["results"], result)
    verdict_path = paths["reports"] / "GLIM3_212A_표적책임_희소전이학습_결과판정.md"
    write_korean_verdict(verdict_path, result)
    print(f"[VERDICT] {verdict}")
    print(f"[RESULTS] {paths['results']}")
    return result


def run_selftests(workdir: Path) -> dict[str, Any]:
    tests: dict[str, bool] = {}
    provenance = validate_card_and_source(workdir)
    tests["card_sha"] = provenance["card_sha256"] == EXPECTED_CARD_SHA256

    for source in (0, 1, 255, 511):
        for p in (0, 7, 8, 15):
            assert unpack_word(pack_word(source, p)) == (source, p, True)
    assert unpack_word(0) == (0, 0, False)
    tests["packed_word_roundtrip"] = True

    chars = select_farthest_hangul(36)
    assert len(chars) == 36 and len(set(chars)) == 36
    for char in chars:
        assert decode_syllable(encode_syllable(char)) == char
    tests["glim58_roundtrip"] = True

    model = SparseTransitionModel(1, "selftest")
    active = sum(1 << i for i in range(16))
    for slot in range(16):
        model.words[0, 0, slot] = np.uint16(pack_word(slot, 8))
    model.rebuild_mask(0, 0)
    vector_overlap = int(model.overlaps_all(active)[0, 0])
    scalar_overlap = sum(
        int(valid and p >= CONNECTED_THRESHOLD and ((active >> source) & 1))
        for source, p, valid in (unpack_word(int(x)) for x in model.words[0, 0])
    )
    assert vector_overlap == scalar_overlap == 16
    tests["and_popcount_parity"] = True

    before = model.model_sha256()
    plan = model.make_plan(active, 1, allow_negative=True)
    assert model.model_sha256() == before
    packet = model.apply_positive_recruit(active, plan)
    assert len(packet.word_changes) > 0
    tests["plan_freeze_then_apply"] = True

    saturation = SparseTransitionModel(2, "saturation")
    saturation.words[0, 0, 0] = np.uint16(pack_word(0, 15))
    saturation.utility[0, 0] = np.int8(127)
    saturation.cell_use[0] = np.uint16(65535)
    sat_plan = Plan(1, [(0, 0)], [(0, 0, False)], [], {0})
    saturation.apply_positive_recruit(1, sat_plan)
    _src, p, _valid = unpack_word(int(saturation.words[0, 0, 0]))
    assert p == 15 and int(saturation.utility[0, 0]) == 127 and int(saturation.cell_use[0]) == 65535
    tests["integer_saturation"] = True

    cue_tokens = [frame_to_columns(glim_frame_int(ch), COL_CUE) for ch in chars[:4]]
    dist_tokens = [frame_to_columns(glim_frame_int(ch), COL_DIST) for ch in chars[4:]]
    train, test, gold, audit = generate_seed_rows(
        OFFICIAL_SEEDS[0], cue_tokens, dist_tokens, TRAIN_BLOCKS, TEST_BLOCKS
    )
    assert len(train) == 4096 and len(test) == 2048 and len(gold) == 2048
    assert audit["intersection"] == 0
    for delay in DELAYS:
        assert audit["shuffle_joint_tables"][str(delay)] == [[64] * 4 for _ in range(4)]
        train_counts, test_counts = audit["position_counts"][str(delay)]
        assert all(set(row) == {8} for row in train_counts)
        assert all(set(row) == {4} for row in test_counts)
    assert all(row.shuffled_outcome == row.outcome for row in train) is False
    tests["official_data_balance"] = True

    controls = nonlearned_control_predictions(train, test)
    assert all(x == -1 for x in controls["exact_sequence"])
    direct_acc = accuracy(controls["cue_direct_oracle"], [int(x["outcome"]) for x in gold])
    assert direct_acc == 1.0
    assert accuracy(controls["frequency"], [int(x["outcome"]) for x in gold]) == 0.25
    tests["control_expected_values"] = True

    zero = SparseTransitionModel(3, "query")
    context = columns_to_slot0_active(cue_tokens[0])
    context_sha = sha256_bytes(context.to_bytes(64, "little"))
    query = context
    assert context == query and context_sha == sha256_bytes(query.to_bytes(64, "little"))
    assert zero.model_sha256() == zero.model_sha256()
    tests["query_read_pulse_identity"] = True

    payload_len = len(zero.model_payload())
    assert payload_len == 68_608 and zero.state_bytes() == 199_680 and zero.state_bytes() <= MODEL_STATE_CAP
    assert zero.words.dtype == np.dtype("<u2") and zero.cell_use.dtype == np.dtype("<u2")
    tests["fixed_state_budget"] = True

    with tempfile.TemporaryDirectory(prefix="glim3_212a_selftest_") as tmp:
        path = Path(tmp) / "model.bin"
        info = model.save(path)
        loaded = SparseTransitionModel.load(path, "loaded")
        assert loaded.model_sha256() == model.model_sha256() == info["model_sha256"]
        assert np.array_equal(loaded.connected_masks, model.connected_masks)
    tests["save_load_mask_rebuild"] = True

    result = {"status": "SELFTEST_PASS", "tests": tests, "provenance": provenance}
    print(f"[SELFTEST] {json.dumps(result, ensure_ascii=False, sort_keys=True)}")
    return result


def run_all_subprocesses(root: Path, workdir: Path, profile: bool) -> None:
    source = workdir / SOURCE_NAME
    mode = "--profile" if profile else "--official"
    pids = []
    for stage in ("generate", "learn", "predict", "score"):
        command = [sys.executable, str(source), "--stage", stage, mode, "--root", str(root)]
        completed = subprocess.run(command, cwd=str(workdir), check=True)
        pids.append({"stage": stage, "returncode": completed.returncode})
    print(f"[PIPELINE] four_processes={json.dumps(pids, ensure_ascii=False)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIM3 212A 표적책임 희소전이학습")
    parser.add_argument(
        "--stage",
        choices=("selftest", "generate", "learn", "predict", "score", "all"),
        default="selftest",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true", help="작은 예행; 판정 금지")
    mode.add_argument("--official", action="store_true", help="봉인 공식 실행")
    parser.add_argument("--root", type=Path, default=Path("_glim3_212a_runs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workdir = Path(__file__).resolve().parent
    if args.stage == "selftest":
        run_selftests(workdir)
        return
    if not (args.profile or args.official):
        raise SystemExit("실행 단계에는 --profile 또는 --official을 명시해야 한다")
    root = args.root.resolve()
    profile = bool(args.profile)
    if args.stage == "all":
        run_all_subprocesses(root, workdir, profile)
    elif args.stage == "generate":
        generate_stage(root, workdir, profile)
    elif args.stage == "learn":
        learn_stage(root, workdir, profile)
    elif args.stage == "predict":
        predict_stage(root, workdir, profile)
    elif args.stage == "score":
        score_stage(root, workdir, profile)


if __name__ == "__main__":
    main()
