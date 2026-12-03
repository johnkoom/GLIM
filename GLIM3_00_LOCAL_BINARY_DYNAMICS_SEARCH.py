#!/usr/bin/env python3
"""GLIM3_00 local search for a GLIM-native binary recurrent operator.

This file does not train a language model. It searches integer/bit recurrence
rules on real Korean GLIM-frame streams, then uses detached ridge probes only
to measure which histories remain available to a later language learner.

Phase A: reject collisions, order blindness, frozen memories, and excessive
         state cost without fitting any parameters.
Phase B: fit one closed-form read-only probe for next-frame and lag recovery.

The search ledger is atomic and resumable. Re-run the same command to continue,
or pass --continuous to search until interrupted.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


CODE_VERSION = "GLIM3_00_LOCAL_BINARY_DYNAMICS_SEARCH_V4"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = ROOT / "한국어 데이터" / "korean_corpus.txt"
DEFAULT_CACHE = ROOT / "glim3_00_local_corpus_cache.npz"
DEFAULT_RESULTS = ROOT / "glim3_00_local_search_results.json"

FRAME_BITS = 58
N_BANKS = 4
PROBE_LAGS = (1, 4, 16, 64)
AB_A_MAX = 2047
AB_B_MAX = 255
TOP_VOCAB = 512
DEFAULT_SAMPLE_CHARS = 500_000
DEFAULT_SECONDS = 180
DEFAULT_ROUND_CANDIDATES = 24
DEFAULT_PHASE_B_TOP = 6
CONFIRMATION_REPLICATES = 2
CONFIRMATION_TOP = 3
STRESS_REPLICATES = 2
STRESS_TOP = 4
SEED = 42


# ---------------------------------------------------------------------------
# Deterministic reversible GLIM 58-bit frame
# ---------------------------------------------------------------------------

CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
JONGSUNG_LIST = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110",
    "ㄸ": "101110101110", "ㄹ": "1011101110", "ㅁ": "11101110",
    "ㅂ": "11111010", "ㅃ": "1111101011111010", "ㅅ": "1111",
    "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111", "ㅉ": "101111101111",
    "ㅊ": "11101111", "ㅋ": "101011", "ㅌ": "10111010",
    "ㅍ": "10111110", "ㅎ": "11100",
}
VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
}
COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
NONHANGUL_CODEPOINT_BITS = 21


def _int2b(value: int, width: int) -> str:
    return format(value, f"0{width}b")


def _pad(bits: str, width: int) -> str:
    return bits.ljust(width, "0")


def encode_char_58bit(char: str) -> np.ndarray:
    code = ord(char) - 0xAC00
    if 0 <= code <= 11171:
        cho_i = code // (21 * 28)
        jung_i = (code % (21 * 28)) // 28
        jong_i = code % 28
        cho = CHOSUNG_LIST[cho_i]
        jung = JUNGSUNG_LIST[jung_i]
        jong = JONGSUNG_LIST[jong_i]
        cho_bits = CONSONANT_BITS[cho]
        jung_bits = VOWEL_BITS[jung]
        jong_bits = (
            CONSONANT_BITS.get(jong, COMPOUND_JONG_BITS.get(jong, ""))
            if jong
            else ""
        )
        bits = (
            _int2b(len(cho_bits), CHO_LEN_B)
            + _pad(cho_bits, CHO_SLOT)
            + _int2b(len(jung_bits), JUNG_LEN_B)
            + _pad(jung_bits, JUNG_SLOT)
            + _int2b(len(jong_bits), JONG_LEN_B)
            + _pad(jong_bits, JONG_SLOT)
        )
    else:
        codepoint = ord(char)
        bits = (
            "0" * CHO_LEN_B
            + _int2b(codepoint, NONHANGUL_CODEPOINT_BITS)
            + "0" * (FRAME_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS)
        )
    frame = np.fromiter((1 if bit == "1" else -1 for bit in bits), dtype=np.int8)
    if frame.shape != (FRAME_BITS,):
        raise AssertionError(f"invalid GLIM frame for {char!r}: {frame.shape}")
    return frame


# ---------------------------------------------------------------------------
# Corpus cache and deterministic windows
# ---------------------------------------------------------------------------


@dataclass
class CorpusBundle:
    ids: np.ndarray
    frame_table: np.ndarray
    id_to_char: list[str]
    top_map: np.ndarray
    top_frame_table: np.ndarray
    source_signature: str


def _read_corpus_slices(path: Path, sample_chars: int) -> str:
    size = path.stat().st_size
    byte_budget = max(sample_chars * 4, 1_000_000)
    offsets = (0, size // 3, (2 * size) // 3)
    pieces = []
    with path.open("rb") as corpus:
        for offset in offsets:
            corpus.seek(max(0, offset))
            if offset:
                corpus.readline()
            raw = corpus.read(byte_budget // len(offsets))
            pieces.append(raw.decode("utf-8", errors="ignore"))
    text = "\n".join(pieces)
    return text[:sample_chars]


def build_or_load_corpus(
    corpus_path: Path,
    cache_path: Path,
    sample_chars: int,
) -> CorpusBundle:
    signature = f"{corpus_path.resolve()}:{corpus_path.stat().st_size}:{sample_chars}:{CODE_VERSION}"
    signature_hash = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:20]
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as cached:
            if str(cached["source_signature"].item()) == signature_hash:
                return CorpusBundle(
                    ids=cached["ids"].copy(),
                    frame_table=cached["frame_table"].copy(),
                    id_to_char=cached["id_to_char"].tolist(),
                    top_map=cached["top_map"].copy(),
                    top_frame_table=cached["top_frame_table"].copy(),
                    source_signature=signature_hash,
                )

    print(f"[DATA] caching {sample_chars:,} chars from {corpus_path}")
    text = _read_corpus_slices(corpus_path, sample_chars)
    counts = Counter(text)
    id_to_char = sorted(counts, key=lambda char: (-counts[char], ord(char)))
    char_to_id = {char: index for index, char in enumerate(id_to_char)}
    ids = np.fromiter((char_to_id[char] for char in text), dtype=np.int32)
    frame_table = np.stack([encode_char_58bit(char) for char in id_to_char])
    top_chars = id_to_char[: min(TOP_VOCAB, len(id_to_char))]
    top_map = np.full(len(id_to_char), -1, dtype=np.int32)
    for top_index, char in enumerate(top_chars):
        top_map[char_to_id[char]] = top_index
    top_frame_table = np.stack([encode_char_58bit(char) for char in top_chars])

    temporary = cache_path.with_name(
        f"{cache_path.stem}.{os.getpid()}.{time.time_ns()}.tmp.npz"
    )
    try:
        np.savez_compressed(
            temporary,
            ids=ids,
            frame_table=frame_table,
            id_to_char=np.asarray(id_to_char, dtype=object),
            top_map=top_map,
            top_frame_table=top_frame_table,
            source_signature=np.asarray(signature_hash),
        )
        for attempt in range(20):
            try:
                os.replace(temporary, cache_path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return CorpusBundle(
        ids=ids,
        frame_table=frame_table,
        id_to_char=id_to_char,
        top_map=top_map,
        top_frame_table=top_frame_table,
        source_signature=signature_hash,
    )


def sample_windows(
    bundle: CorpusBundle,
    batch: int,
    length: int,
    seed: int,
    split: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    split_point = int(len(bundle.ids) * 0.75)
    validation_midpoint = split_point + (len(bundle.ids) - split_point) // 2
    if split == "train":
        low, high = 0, split_point - length - 1
    elif split == "search_val":
        low, high = split_point, validation_midpoint - length - 1
    elif split == "holdout":
        low, high = validation_midpoint, len(bundle.ids) - length - 1
    elif split == "val":
        low, high = split_point, len(bundle.ids) - length - 1
    else:
        raise ValueError(split)
    if high <= low:
        raise RuntimeError("corpus sample is too short for requested windows")
    rng = np.random.default_rng(seed)
    starts = rng.integers(low, high, size=batch)
    offsets = np.arange(length + 1, dtype=np.int64)
    ids = bundle.ids[starts[:, None] + offsets[None, :]]
    frames = bundle.frame_table[ids]
    return (
        torch.from_numpy(frames).to(device=device, dtype=torch.int32),
        torch.from_numpy(ids).to(device=device, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Search grammar: four equal readout banks under one fixed feature budget
# ---------------------------------------------------------------------------


BANK_TYPES = ("ab", "counter", "xor", "last", "delay")
SOURCE_TYPES = ("content", "edge", "bound")
DELTA_MODES = ("bit", "slot_level", "slot_event")
READ_MODES = ("raw", "bind", "match", "mismatch")
FRAME_SLOTS = ((0, 5), (5, 21), (21, 25), (25, 35), (35, 40), (40, 58))


@dataclass(frozen=True)
class Candidate:
    bank_types: tuple[str, str, str, str]
    sources: tuple[str, str, str, str]
    shifts: tuple[int, int, int, int]
    rotations: tuple[int, int, int, int]
    delta_mode: str
    base_write: int
    delta_write: int
    novelty_write: int
    write_cap: int
    counter_max: int
    read_modes: tuple[str, str, str, str] = ("raw",) * N_BANKS

    def key(self) -> str:
        payload = asdict(self)
        # Preserve all pre-read-search ledger keys. Only a non-raw read geometry
        # creates a new identity.
        if all(mode == "raw" for mode in self.read_modes):
            payload.pop("read_modes")
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]

    def label(self) -> str:
        banks = "-".join(kind[0].upper() for kind in self.bank_types)
        read = "" if all(mode == "raw" for mode in self.read_modes) else (
            f"|read={','.join(mode[0] if mode != 'mismatch' else 'x' for mode in self.read_modes)}"
        )
        return (
            f"{banks}|src={','.join(source[0] for source in self.sources)}|"
            f"sh={','.join(map(str, self.shifts))}|rot={','.join(map(str, self.rotations))}|"
            f"delta={self.delta_mode}|"
            f"w={self.base_write}+{self.delta_write}d+{self.novelty_write}n/"
            f"{self.write_cap}|q={self.counter_max}{read}"
        )


def anchor_candidates() -> list[Candidate]:
    return [
        Candidate(
            ("ab", "ab", "ab", "ab"),
            ("content",) * 4,
            (1, 3, 5, 7),
            (0, 0, 0, 0),
            "bit",
            1, 0, 0, 1, 15,
        ),
        Candidate(
            ("ab", "ab", "counter", "xor"),
            ("content", "content", "edge", "bound"),
            (2, 4, 6, 8),
            (0, 0, 1, 3),
            "slot_level",
            0, 1, 1, 3, 15,
        ),
        Candidate(
            ("last", "ab", "counter", "xor"),
            ("content", "content", "edge", "bound"),
            (0, 4, 6, 0),
            (0, 0, 1, 5),
            "slot_event",
            0, 1, 1, 2, 15,
        ),
        Candidate(
            ("counter",) * 4,
            ("content", "content", "edge", "bound"),
            (1, 3, 5, 7),
            (0, 0, 1, 3),
            "bit",
            1, 1, 0, 3, 15,
        ),
        Candidate(
            ("xor",) * 4,
            ("content", "edge", "bound", "bound"),
            (0, 0, 0, 0),
            (1, 3, 5, 7),
            "bit",
            1, 0, 0, 1, 15,
        ),
        Candidate(
            ("ab", "counter", "counter", "last"),
            ("content", "content", "edge", "content"),
            (2, 3, 5, 0),
            (0, 1, 3, 0),
            "slot_level",
            0, 1, 2, 3, 31,
        ),
        Candidate(
            ("delay", "delay", "delay", "delay"),
            ("content",) * 4,
            (0, 2, 4, 6),
            (0, 0, 0, 0),
            "bit",
            1, 0, 0, 1, 15,
        ),
        Candidate(
            ("counter", "counter", "xor", "delay"),
            ("content", "edge", "bound", "content"),
            (2, 4, 6, 7),
            (0, 0, 1, 0),
            "slot_level",
            1, 1, 1, 3, 15,
        ),
        Candidate(
            ("counter", "counter", "xor", "delay"),
            ("content", "edge", "bound", "content"),
            (2, 4, 6, 7),
            (0, 0, 1, 0),
            "slot_level",
            1, 1, 1, 3, 15,
            ("raw", "bind", "match", "raw"),
        ),
        Candidate(
            ("counter", "counter", "xor", "delay"),
            ("content", "edge", "bound", "content"),
            (3, 5, 6, 7),
            (0, 1, 1, 0),
            "slot_level",
            1, 1, 1, 2, 31,
            ("bind", "raw", "mismatch", "raw"),
        ),
        Candidate(
            ("counter", "counter", "xor", "delay"),
            ("content", "edge", "bound", "content"),
            (2, 4, 6, 7),
            (2, 3, 1, 0),
            "slot_level",
            1, 1, 2, 2, 15,
        ),
        Candidate(
            ("ab", "counter", "xor", "delay"),
            ("content", "edge", "bound", "content"),
            (2, 4, 6, 7),
            (0, 0, 1, 0),
            "slot_level",
            1, 1, 1, 3, 15,
        ),
    ]


def random_candidate(rng: random.Random) -> Candidate:
    bank_templates = (
        ("ab", "ab", "counter", "xor"),
        ("ab", "counter", "counter", "last"),
        ("last", "ab", "counter", "xor"),
        ("ab", "ab", "ab", "counter"),
        ("counter", "counter", "xor", "last"),
        ("counter", "counter", "xor", "delay"),
        ("ab", "counter", "last", "delay"),
        ("delay", "delay", "delay", "delay"),
        ("counter",) * 4,
        ("ab",) * 4,
    )
    source_templates = (
        ("content", "content", "edge", "bound"),
        ("content", "edge", "bound", "bound"),
        ("content", "content", "content", "edge"),
        tuple(rng.choice(SOURCE_TYPES) for _ in range(N_BANKS)),
    )
    shift_templates = (
        (0, 2, 4, 6),
        (1, 3, 5, 7),
        (2, 4, 6, 8),
        (1, 2, 4, 6),
        (2, 3, 5, 7),
        tuple(rng.choice((1, 2, 3, 4, 5, 6, 7, 8)) for _ in range(N_BANKS)),
    )
    rotation_templates = (
        (0, 0, 0, 0),
        (0, 0, 1, 3),
        (0, 1, 3, 5),
        (1, 3, 5, 7),
        tuple(rng.choice((0, 1, 2, 3, 5, 7)) for _ in range(N_BANKS)),
    )
    read_templates = (
        ("raw", "raw", "raw", "raw"),
        ("raw", "bind", "match", "raw"),
        ("bind", "raw", "mismatch", "raw"),
        ("match", "mismatch", "bind", "raw"),
        tuple(rng.choice(READ_MODES) for _ in range(N_BANKS)),
    )
    base = rng.choice((0, 0, 1))
    delta = rng.choice((0, 1, 1, 2))
    novelty = rng.choice((0, 1, 1, 2))
    if base + delta + novelty == 0:
        delta = 1
    cap = rng.choice((1, 2, 3, 7))
    return Candidate(
        rng.choice(bank_templates),
        rng.choice(source_templates),
        rng.choice(shift_templates),
        rng.choice(rotation_templates),
        rng.choice(DELTA_MODES),
        base,
        delta,
        novelty,
        cap,
        rng.choice((7, 15, 31)),
        rng.choice(read_templates),
    )


def mutate_candidate(parent: Candidate, rng: random.Random) -> Candidate:
    config = asdict(parent)
    fields = [
        "bank_types",
        "sources",
        "shifts",
        "rotations",
        "read_modes",
        "delta_mode",
        "write_rule",
        "counter_max",
    ]
    for field in rng.sample(fields, k=rng.choice((1, 1, 2))):
        if field == "bank_types":
            values = list(config[field])
            values[rng.randrange(N_BANKS)] = rng.choice(BANK_TYPES)
            config[field] = values
        elif field == "sources":
            values = list(config[field])
            values[rng.randrange(N_BANKS)] = rng.choice(SOURCE_TYPES)
            config[field] = values
        elif field == "shifts":
            values = list(config[field])
            values[rng.randrange(N_BANKS)] = rng.choice((0, 1, 2, 3, 4, 5, 6, 7, 8))
            config[field] = values
        elif field == "rotations":
            values = list(config[field])
            values[rng.randrange(N_BANKS)] = rng.choice((0, 1, 2, 3, 5, 7))
            config[field] = values
        elif field == "read_modes":
            values = list(config.get(field, ("raw",) * N_BANKS))
            values[rng.randrange(N_BANKS)] = rng.choice(READ_MODES)
            config[field] = values
        elif field == "delta_mode":
            config[field] = rng.choice(DELTA_MODES)
        elif field == "write_rule":
            config["base_write"] = rng.choice((0, 0, 1))
            config["delta_write"] = rng.choice((0, 1, 1, 2))
            config["novelty_write"] = rng.choice((0, 1, 1, 2))
            config["write_cap"] = rng.choice((1, 2, 3, 7))
            if not (
                config["base_write"]
                + config["delta_write"]
                + config["novelty_write"]
            ):
                config["delta_write"] = 1
        elif field == "counter_max":
            config[field] = rng.choice((7, 15, 31))
    return candidate_from_config(config)


def crossover_candidates(
    left: Candidate, right: Candidate, rng: random.Random
) -> Candidate:
    a, b = asdict(left), asdict(right)
    child = {}
    for field in ("bank_types", "sources", "shifts", "rotations", "read_modes"):
        child[field] = [
            rng.choice((a[field][index], b[field][index]))
            for index in range(N_BANKS)
        ]
    for field in (
        "delta_mode",
        "base_write",
        "delta_write",
        "novelty_write",
        "write_cap",
        "counter_max",
    ):
        child[field] = rng.choice((a[field], b[field]))
    if not child["base_write"] + child["delta_write"] + child["novelty_write"]:
        child["delta_write"] = 1
    return candidate_from_config(child)


def ranked_parent_candidates(ledger: dict, limit: int = 12) -> list[Candidate]:
    ranked = []
    for entry in ledger["candidates"].values():
        phase_b = entry.get("phase_b")
        if phase_b is None or not phase_b.get("passed_probe_gate", False):
            continue
        stress = entry.get("stress")
        confirmation = entry.get("confirmation")
        ranked.append(
            (
                bool(stress and stress.get("passed_stress_gate", False)),
                -1.0 if stress is None else float(stress["stress_score"]),
                bool(confirmation and confirmation.get("confirmed_for_colab", False)),
                float(phase_b["phase_b_score"]),
                candidate_from_config(entry["config"]),
            )
        )
    ranked.sort(key=lambda row: row[:-1], reverse=True)
    return [row[-1] for row in ranked[:limit]]


def candidate_from_config(config: dict) -> Candidate:
    return Candidate(
        tuple(config["bank_types"]),
        tuple(config["sources"]),
        tuple(config["shifts"]),
        tuple(config["rotations"]),
        str(config["delta_mode"]),
        int(config["base_write"]),
        int(config["delta_write"]),
        int(config["novelty_write"]),
        int(config["write_cap"]),
        int(config["counter_max"]),
        tuple(config.get("read_modes", ("raw",) * N_BANKS)),
    )


def candidate_state_bits(candidate: Candidate) -> int:
    bits = FRAME_BITS  # previous frame is part of the recurrent state
    delay_shifts = [
        candidate.shifts[index]
        for index, bank_type in enumerate(candidate.bank_types)
        if bank_type == "delay"
    ]
    if delay_shifts:
        maximum_delay = 1 << max(delay_shifts)
        bits += FRAME_BITS * (maximum_delay + 1) + math.ceil(math.log2(maximum_delay + 1))
    for bank_type in candidate.bank_types:
        if bank_type == "ab":
            a_bits = math.ceil(math.log2(2 * AB_A_MAX + 1))
            b_bits = math.ceil(math.log2(AB_B_MAX + 1))
            bits += FRAME_BITS * (a_bits + b_bits)
        elif bank_type == "counter":
            bits += FRAME_BITS * math.ceil(math.log2(2 * candidate.counter_max + 1))
        elif bank_type == "delay":
            continue
        else:
            # Empty plus bipolar values require a transient ternary state.
            bits += FRAME_BITS * 2
    return bits


def candidate_ops_per_token(candidate: Candidate) -> int:
    per_bit = 4  # delta, novelty, weighted write and cap
    for bank_type in candidate.bank_types:
        per_bit += {"ab": 8, "counter": 5, "xor": 3, "last": 2, "delay": 1}[bank_type]
    return FRAME_BITS * per_bit


def _source_word(mode: str, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    if mode == "content":
        return current
    if mode == "edge":
        # Keep current polarity but invert unchanged positions. This carries both
        # the new frame and the transition without a separate float channel.
        changed = current.ne(previous)
        return torch.where(changed, current, -current)
    if mode == "bound":
        # Bipolar multiplication is XNOR. The rotation makes ordered pairs
        # non-commutative without a learned projection.
        return current * torch.roll(previous, shifts=1, dims=-1)
    raise ValueError(mode)


def _signed_leak(state: torch.Tensor, shift: int) -> torch.Tensor:
    if shift <= 0:
        return state
    leak = torch.div(state, 1 << shift, rounding_mode="trunc")
    return state - leak


def _delta_signal(delta_mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "bit":
        return delta_mask.to(torch.int32)
    signal = torch.zeros_like(delta_mask, dtype=torch.int32)
    for start, end in FRAME_SLOTS:
        changed = delta_mask[:, start:end].sum(dim=-1, keepdim=True)
        if mode == "slot_level":
            # 0..3 proportional slot-change word. Unlike slot_event, one changed
            # bit cannot force every bit in the slot to maximum write strength.
            level = torch.div(3 * changed + (end - start - 1), end - start, rounding_mode="floor")
        elif mode == "slot_event":
            # Deliberate negative control for the GLIM6_00 saturation failure.
            level = changed.gt(0).to(torch.int32)
        else:
            raise ValueError(mode)
        signal[:, start:end] = level
    return signal


class BinaryDynamics:
    def __init__(self, candidate: Candidate, batch: int, device: torch.device):
        self.candidate = candidate
        self.batch = batch
        self.device = device
        self.previous: torch.Tensor | None = None
        self.banks: list[dict[str, torch.Tensor]] = []
        delay_shifts = [
            candidate.shifts[index]
            for index, bank_type in enumerate(candidate.bank_types)
            if bank_type == "delay"
        ]
        self.delay_length = 0 if not delay_shifts else (1 << max(delay_shifts)) + 1
        self.delay_pointer = 0
        self.delay_filled = 0
        self.delay_buffer = (
            None
            if self.delay_length == 0
            else torch.zeros(
                batch,
                self.delay_length,
                FRAME_BITS,
                dtype=torch.int32,
                device=device,
            )
        )
        for bank_type in candidate.bank_types:
            if bank_type == "ab":
                self.banks.append(
                    {
                        "a": torch.zeros(batch, FRAME_BITS, dtype=torch.int32, device=device),
                        "b": torch.zeros(batch, FRAME_BITS, dtype=torch.int32, device=device),
                    }
                )
            elif bank_type == "delay":
                self.banks.append({})
            else:
                self.banks.append(
                    {
                        "state": torch.zeros(
                            batch, FRAME_BITS, dtype=torch.int32, device=device
                        )
                    }
                )

    def _read_bank(self, index: int) -> torch.Tensor:
        bank_type = self.candidate.bank_types[index]
        bank = self.banks[index]
        if bank_type == "ab":
            denominator = bank["b"].clamp_min(1).float()
            return bank["a"].float() / denominator
        if bank_type == "counter":
            return bank["state"].float() / float(self.candidate.counter_max)
        return bank["state"].float()

    def _memory_sign(self, index: int) -> torch.Tensor:
        bank_type = self.candidate.bank_types[index]
        bank = self.banks[index]
        if bank_type == "ab":
            return torch.sign(bank["a"])
        return torch.sign(bank["state"])

    def _condition_read(
        self, index: int, read: torch.Tensor, current: torch.Tensor
    ) -> torch.Tensor:
        mode = self.candidate.read_modes[index]
        if mode == "raw":
            return read
        current_float = current.float()
        if mode == "bind":
            # Bipolar multiply is an XNOR sign bind. It adds the current-frame
            # interaction that a linear detached probe cannot synthesize itself.
            return read * current_float
        same = torch.sign(read).eq(current)
        if mode == "match":
            return torch.where(same, read.abs(), torch.zeros_like(read))
        if mode == "mismatch":
            return torch.where(~same & read.ne(0), read.abs(), torch.zeros_like(read))
        raise ValueError(mode)

    def step(self, current: torch.Tensor) -> torch.Tensor:
        if current.dtype != torch.int32:
            current = current.to(torch.int32)
        first = self.previous is None
        previous = current if first else self.previous
        delta_mask = torch.ones_like(current, dtype=torch.bool) if first else current.ne(previous)
        delta_signal = _delta_signal(delta_mask, self.candidate.delta_mode)
        outputs = [current.float()]
        if self.delay_buffer is not None:
            self.delay_buffer[:, self.delay_pointer] = current

        for index, bank_type in enumerate(self.candidate.bank_types):
            if bank_type == "delay":
                delay = 1 << self.candidate.shifts[index]
                if self.delay_filled >= delay:
                    delayed = self.delay_buffer[
                        :, (self.delay_pointer - delay) % self.delay_length
                    ]
                else:
                    delayed = torch.zeros_like(current)
                outputs.append(self._condition_read(index, delayed.float(), current))
                continue
            source = _source_word(self.candidate.sources[index], current, previous)
            bank = self.banks[index]
            rotation = self.candidate.rotations[index]
            shift = self.candidate.shifts[index]

            if rotation:
                for key in bank:
                    bank[key] = torch.roll(bank[key], shifts=rotation, dims=-1)

            memory_sign = self._memory_sign(index).to(torch.int32)
            novelty_mask = memory_sign.eq(0) | memory_sign.ne(source)
            write = (
                self.candidate.base_write
                + self.candidate.delta_write * delta_signal
                + self.candidate.novelty_write * novelty_mask.to(torch.int32)
            ).clamp_(0, self.candidate.write_cap)

            if bank_type == "ab":
                bank["a"] = _signed_leak(bank["a"], shift)
                if shift > 0:
                    bank["b"] = bank["b"] - torch.bitwise_right_shift(bank["b"], shift)
                bank["a"] = (bank["a"] + write * source).clamp_(-AB_A_MAX, AB_A_MAX)
                bank["b"] = (bank["b"] + write).clamp_(0, AB_B_MAX)
            elif bank_type == "counter":
                bank["state"] = _signed_leak(bank["state"], shift)
                bank["state"] = (
                    bank["state"] + write * source
                ).clamp_(-self.candidate.counter_max, self.candidate.counter_max)
            elif bank_type == "xor":
                active = write.gt(0)
                empty = bank["state"].eq(0)
                toggled = torch.where(empty, source, bank["state"] * source)
                bank["state"] = torch.where(active, toggled, bank["state"])
            elif bank_type == "last":
                bank["state"] = torch.where(write.gt(0), source, bank["state"])
            else:
                raise ValueError(bank_type)
            outputs.append(self._condition_read(index, self._read_bank(index), current))

        if self.delay_buffer is not None:
            self.delay_pointer = (self.delay_pointer + 1) % self.delay_length
            self.delay_filled = min(self.delay_filled + 1, self.delay_length - 1)
        self.previous = current
        return torch.cat(outputs, dim=-1)


@torch.inference_mode()
def simulate(
    candidate: Candidate,
    frames: torch.Tensor,
    retain_all: bool,
) -> torch.Tensor:
    dynamics = BinaryDynamics(candidate, frames.size(0), frames.device)
    outputs = []
    last = None
    for position in range(frames.size(1)):
        last = dynamics.step(frames[:, position])
        if retain_all:
            outputs.append(last)
    if retain_all:
        return torch.stack(outputs, dim=1)
    if last is None:
        raise ValueError("empty frame sequence")
    return last


# ---------------------------------------------------------------------------
# Phase A: parameter-free state dynamics checks
# ---------------------------------------------------------------------------


def _binary_entropy(probability: torch.Tensor) -> torch.Tensor:
    p = probability.clamp(1e-6, 1 - 1e-6)
    return -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))


def _signature_uniqueness(features: torch.Tensor) -> float:
    signs = features.ge(0).to(torch.uint8).cpu().numpy()
    packed = np.packbits(signs, axis=1)
    return float(np.unique(packed, axis=0).shape[0] / packed.shape[0])


@torch.inference_mode()
def phase_a_metrics(candidate: Candidate, frames: torch.Tensor) -> dict[str, float | int]:
    sequence = frames[:, :-1]
    final = simulate(candidate, sequence, retain_all=False)
    bank_final = final[:, FRAME_BITS:]

    # Same frame multiset and same last frame; only the order of the prefix changes.
    permuted = torch.cat(
        (torch.flip(sequence[:, :-1], dims=(1,)), sequence[:, -1:]), dim=1
    )
    permuted_final = simulate(candidate, permuted, retain_all=False)[:, FRAME_BITS:]
    order_sensitivity = float(
        bank_final.ge(0).ne(permuted_final.ge(0)).float().mean().item()
    )

    positive = bank_final.ge(0).float().mean(dim=0)
    state_entropy = float(_binary_entropy(positive).mean().item())
    input_positive = sequence[:, -1].ge(0).float().mean(dim=0)
    input_entropy = float(_binary_entropy(input_positive).mean().item())
    entropy_retention = state_entropy / max(input_entropy, 1e-6)
    uniqueness = _signature_uniqueness(bank_final)

    prefix_length = min(32, sequence.size(1) // 2)
    repeat_length = min(16, sequence.size(1) - prefix_length - 1)
    repeated_token = sequence[:, prefix_length - 1 : prefix_length]
    novel_token = sequence[:, prefix_length : prefix_length + 1]
    repeated = repeated_token.expand(-1, repeat_length, -1)
    stress = torch.cat((sequence[:, :prefix_length], repeated, novel_token), dim=1)
    stress_trace = simulate(candidate, stress, retain_all=True)[:, :, FRAME_BITS:]
    repeated_end = prefix_length + repeat_length - 1
    repeat_motion = float(
        (stress_trace[:, repeated_end] - stress_trace[:, repeated_end - 1])
        .abs()
        .mean()
        .item()
    )
    novel_response = float(
        (stress_trace[:, repeated_end + 1] - stress_trace[:, repeated_end])
        .abs()
        .mean()
        .item()
    )
    novelty_ratio = novel_response / max(repeat_motion + 0.01, 0.01)

    state_bits = candidate_state_bits(candidate)
    efficiency = 1.0 / (1.0 + max(math.log2(state_bits / (N_BANKS * FRAME_BITS)), 0.0) / 8.0)
    novelty_score = min(novelty_ratio / 3.0, 1.0)
    phase_a_score = (
        0.35 * order_sensitivity
        + 0.20 * uniqueness
        + 0.15 * min(entropy_retention, 1.0)
        + 0.20 * novelty_score
        + 0.10 * efficiency
    )
    structural_pass = (
        uniqueness >= 0.90
        and entropy_retention >= 0.50
        and order_sensitivity >= 0.01
        and novelty_ratio >= 1.10
    )
    return {
        "phase_a_score": float(phase_a_score),
        "order_sensitivity": order_sensitivity,
        "state_entropy": state_entropy,
        "input_frame_entropy": input_entropy,
        "entropy_retention_ratio": float(entropy_retention),
        "signature_uniqueness": uniqueness,
        "repeat_motion": repeat_motion,
        "novel_response": novel_response,
        "novelty_ratio": float(novelty_ratio),
        "state_bits": int(state_bits),
        "integer_ops_per_token": int(candidate_ops_per_token(candidate)),
        "structural_pass": bool(structural_pass),
    }


# ---------------------------------------------------------------------------
# Phase B: detached closed-form probes on actual Korean frame streams
# ---------------------------------------------------------------------------


def _probe_rows(
    features: torch.Tensor,
    frames: torch.Tensor,
    ids: torch.Tensor,
    start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # State at t predicts frame t+1 and reconstructs selected earlier frames.
    end = frames.size(1) - 1
    x = features[:, start:end]
    targets = [frames[:, start + 1 : end + 1].float()]
    for lag in PROBE_LAGS:
        targets.append(frames[:, start - lag : end - lag].float())
    y = torch.cat(targets, dim=-1)
    next_ids = ids[:, start + 1 : end + 1]
    return x.flatten(0, 1), y.flatten(0, 1), next_ids.flatten()


def _balanced_bit_accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    predicted = prediction.ge(0)
    positive = target.gt(0)
    negative = ~positive
    positive_count = positive.sum(dim=0)
    negative_count = negative.sum(dim=0)
    positive_accuracy = ((predicted & positive).sum(dim=0).float() / positive_count.clamp_min(1))
    negative_accuracy = (((~predicted) & negative).sum(dim=0).float() / negative_count.clamp_min(1))
    valid = positive_count.gt(0) & negative_count.gt(0)
    balanced = 0.5 * (positive_accuracy + negative_accuracy)
    return float(balanced[valid].mean().item())


def fit_ridge_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    ridge: float = 0.05,
) -> torch.Tensor:
    mean = train_x.mean(dim=0, keepdim=True)
    scale = train_x.std(dim=0, keepdim=True).clamp_min(0.05)
    train = (train_x - mean) / scale
    val = (val_x - mean) / scale
    train = torch.cat((train, torch.ones_like(train[:, :1])), dim=-1).float()
    val = torch.cat((val, torch.ones_like(val[:, :1])), dim=-1).float()
    target = train_y.float()
    gram = train.transpose(0, 1) @ train / train.size(0)
    rhs = train.transpose(0, 1) @ target / train.size(0)
    identity = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    identity[-1, -1] = 0.0
    weights = torch.linalg.solve(gram + ridge * identity, rhs)
    return val @ weights


def _limit_rows(
    x: torch.Tensor,
    y: torch.Tensor,
    ids: torch.Tensor,
    maximum: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.size(0) <= maximum:
        return x, y, ids
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    indices = torch.randperm(x.size(0), generator=generator, device=x.device)[:maximum]
    return x[indices], y[indices], ids[indices]


def probe_metrics_from_features(
    train_features: torch.Tensor,
    val_features: torch.Tensor,
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    row_limit_train: int,
    row_limit_val: int,
) -> dict[str, float]:
    start = max(PROBE_LAGS)
    train_x, train_y, train_next_ids = _probe_rows(
        train_features, train_frames, train_ids, start
    )
    val_x, val_y, val_next_ids = _probe_rows(val_features, val_frames, val_ids, start)
    train_x, train_y, train_next_ids = _limit_rows(
        train_x, train_y, train_next_ids, row_limit_train, SEED + 700
    )
    val_x, val_y, val_next_ids = _limit_rows(
        val_x, val_y, val_next_ids, row_limit_val, SEED + 701
    )
    prediction = fit_ridge_probe(train_x, train_y, val_x)

    block_scores = []
    for block in range(1 + len(PROBE_LAGS)):
        low = block * FRAME_BITS
        high = low + FRAME_BITS
        block_scores.append(_balanced_bit_accuracy(prediction[:, low:high], val_y[:, low:high]))

    top_targets = top_map[val_next_ids]
    valid = top_targets.ge(0)
    if valid.any():
        next_prediction = prediction[valid, :FRAME_BITS]
        logits = next_prediction @ top_frames.transpose(0, 1).float()
        top1 = float(logits.argmax(dim=-1).eq(top_targets[valid]).float().mean().item())
    else:
        top1 = 0.0
    return {
        "next_balanced_bit_accuracy": block_scores[0],
        "lag1_balanced_bit_accuracy": block_scores[1],
        "lag4_balanced_bit_accuracy": block_scores[2],
        "lag16_balanced_bit_accuracy": block_scores[3],
        "lag64_balanced_bit_accuracy": block_scores[4],
        "lag_mean_balanced_bit_accuracy": float(np.mean(block_scores[1:])),
        "next_top_vocab_accuracy": top1,
    }


@torch.inference_mode()
def baseline_features(frames: torch.Tensor, mode: str) -> torch.Tensor:
    current = frames.float()
    if mode == "last_only":
        return current
    if mode == "exact_lags":
        pieces = [current]
        for lag in PROBE_LAGS:
            shifted = torch.zeros_like(current)
            shifted[:, lag:] = current[:, :-lag]
            pieces.append(shifted)
        return torch.cat(pieces, dim=-1)
    raise ValueError(mode)


@torch.inference_mode()
def phase_b_metrics(
    candidate: Candidate,
    phase_a: dict,
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    baselines: dict[str, dict[str, float]],
    row_limit_train: int,
    row_limit_val: int,
) -> dict[str, float | bool]:
    train_features = simulate(candidate, train_frames, retain_all=True)
    val_features = simulate(candidate, val_frames, retain_all=True)
    metrics = probe_metrics_from_features(
        train_features,
        val_features,
        train_frames,
        val_frames,
        train_ids,
        val_ids,
        top_map,
        top_frames,
        row_limit_train,
        row_limit_val,
    )
    last = baselines["last_only"]
    exact = baselines["exact_lags"]
    context_gain = (
        metrics["next_balanced_bit_accuracy"]
        - last["next_balanced_bit_accuracy"]
    )
    vocab_gain = (
        metrics["next_top_vocab_accuracy"]
        - last["next_top_vocab_accuracy"]
    )
    lag_denominator = max(
        exact["lag_mean_balanced_bit_accuracy"]
        - last["lag_mean_balanced_bit_accuracy"],
        1e-6,
    )
    lag_recovery = (
        metrics["lag_mean_balanced_bit_accuracy"]
        - last["lag_mean_balanced_bit_accuracy"]
    ) / lag_denominator
    efficiency = 1.0 / (
        1.0
        + max(math.log2(float(phase_a["state_bits"]) / (N_BANKS * FRAME_BITS)), 0.0)
        / 8.0
    )
    phase_b_score = (
        0.30 * max(min(context_gain / 0.02, 1.0), -1.0)
        + 0.15 * max(min(vocab_gain / 0.01, 1.0), -1.0)
        + 0.30 * max(min(lag_recovery, 1.0), -1.0)
        + 0.15 * float(phase_a["order_sensitivity"])
        + 0.10 * efficiency
    )
    passed_probe_gate = (
        bool(phase_a["structural_pass"])
        and context_gain > 0.0
        and vocab_gain >= -0.01
        and lag_recovery >= 0.15
        and float(phase_a["order_sensitivity"]) >= 0.01
    )
    return {
        **metrics,
        "context_gain_over_last_only": float(context_gain),
        "top_vocab_gain_over_last_only": float(vocab_gain),
        "lag_recovery_fraction_of_exact_oracle": float(lag_recovery),
        "phase_b_score": float(phase_b_score),
        "passed_probe_gate": bool(passed_probe_gate),
    }


def calculate_baselines(
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    row_limit_train: int,
    row_limit_val: int,
) -> dict[str, dict[str, float]]:
    baselines = {}
    for mode in ("last_only", "exact_lags"):
        baselines[mode] = probe_metrics_from_features(
            baseline_features(train_frames, mode),
            baseline_features(val_frames, mode),
            train_frames,
            val_frames,
            train_ids,
            val_ids,
            top_map,
            top_frames,
            row_limit_train,
            row_limit_val,
        )
    return baselines


@torch.inference_mode()
def confirm_candidate(
    candidate: Candidate,
    confirmation_sets: list[dict],
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    row_limit_train: int,
    row_limit_val: int,
) -> dict:
    """Re-run the complete gate on unseen validation-half windows."""
    replicates = []
    for item in confirmation_sets:
        phase_a = phase_a_metrics(candidate, item["phase_a_frames"])
        phase_b = phase_b_metrics(
            candidate,
            phase_a,
            item["train_frames"],
            item["val_frames"],
            item["train_ids"],
            item["val_ids"],
            top_map,
            top_frames,
            item["baselines"],
            row_limit_train,
            row_limit_val,
        )
        replicates.append({"phase_a": phase_a, "phase_b": phase_b})

    passed = all(
        replicate["phase_b"]["passed_probe_gate"] for replicate in replicates
    )
    return {
        "replicates": replicates,
        "confirmed_for_colab": bool(passed),
        "minimum_context_gain": float(
            min(r["phase_b"]["context_gain_over_last_only"] for r in replicates)
        ),
        "minimum_vocab_gain": float(
            min(r["phase_b"]["top_vocab_gain_over_last_only"] for r in replicates)
        ),
        "minimum_lag_recovery": float(
            min(
                r["phase_b"]["lag_recovery_fraction_of_exact_oracle"]
                for r in replicates
            )
        ),
    }


def _selective_memory_sequences(
    frame_table: torch.Tensor,
    batch: int,
    warmup: int,
    delay: int,
    seed: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=frame_table.device)
    generator.manual_seed(seed)
    marker = frame_table[
        torch.randint(
            frame_table.size(0),
            (batch,),
            generator=generator,
            device=frame_table.device,
        )
    ]
    if warmup:
        prefix_indices = torch.randint(
            frame_table.size(0),
            (batch, warmup),
            generator=generator,
            device=frame_table.device,
        )
        prefix = frame_table[prefix_indices]
    else:
        prefix = torch.empty(
            batch,
            0,
            FRAME_BITS,
            dtype=frame_table.dtype,
            device=frame_table.device,
        )
    first = frame_table[
        torch.randint(
            frame_table.size(0),
            (batch,),
            generator=generator,
            device=frame_table.device,
        )
    ]
    if mode == "repeat":
        tail = first[:, None, :].expand(-1, delay, -1).clone()
    elif mode == "alternate":
        second = frame_table[
            torch.randint(
                frame_table.size(0),
                (batch,),
                generator=generator,
                device=frame_table.device,
            )
        ]
        tail = torch.stack(
            [first if position % 2 == 0 else second for position in range(delay)],
            dim=1,
        )
    elif mode == "random":
        indices = torch.randint(
            frame_table.size(0),
            (batch, delay),
            generator=generator,
            device=frame_table.device,
        )
        tail = frame_table[indices]
    else:
        raise ValueError(mode)
    return torch.cat((prefix, marker[:, None, :], tail), dim=1), marker.float()


@torch.inference_mode()
def selective_memory_stress(
    candidate: Candidate,
    frame_table: torch.Tensor,
    train_batch: int,
    val_batch: int,
) -> dict:
    tasks = (
        ("start_random128", "random", 0, 128),
        ("warm64_repeat128", "repeat", 64, 128),
        ("warm64_alternate128", "alternate", 64, 128),
        ("warm64_random128", "random", 64, 128),
    )
    replicates = []
    for replicate in range(STRESS_REPLICATES):
        row = {}
        for task_index, (name, mode, warmup, delay) in enumerate(tasks):
            seed = SEED + 20_000 + 1000 * replicate + 10 * task_index
            train_frames, train_marker = _selective_memory_sequences(
                frame_table, train_batch, warmup, delay, seed, mode
            )
            val_frames, val_marker = _selective_memory_sequences(
                frame_table, val_batch, warmup, delay, seed + 1, mode
            )
            prediction = fit_ridge_probe(
                simulate(candidate, train_frames, retain_all=False),
                train_marker,
                simulate(candidate, val_frames, retain_all=False),
                ridge=0.1,
            )
            row[name] = _balanced_bit_accuracy(prediction, val_marker)
        replicates.append(row)

    minima = {
        name: float(min(row[name] for row in replicates))
        for name, _, _, _ in tasks
    }
    stress_score = float(np.mean([value - 0.5 for value in minima.values()]))
    passed = (
        minima["start_random128"] >= 0.60
        and minima["warm64_repeat128"] >= 0.60
        and minima["warm64_alternate128"] >= 0.60
        and minima["warm64_random128"] >= 0.60
    )
    return {
        "replicates": replicates,
        "minimum_accuracy": minima,
        "stress_score": stress_score,
        "passed_stress_gate": bool(passed),
        "claim_boundary": (
            "Warm-start fixed-age selective-memory stress only; it does not prove "
            "variable-age language use or GLIM-geometry advantage over matched codes."
        ),
    }


# ---------------------------------------------------------------------------
# Atomic resumable ledger
# ---------------------------------------------------------------------------


def load_ledger(path: Path, source_signature: str) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as stream:
            ledger = json.load(stream)
        if ledger.get("code_version") != CODE_VERSION:
            raise RuntimeError(
                f"result ledger belongs to {ledger.get('code_version')}; move it before running {CODE_VERSION}"
            )
        if ledger.get("source_signature") != source_signature:
            raise RuntimeError("result ledger corpus signature differs from current cache")
        ledger["search_revision"] = 4
        for entry in ledger.get("candidates", {}).values():
            entry["config"].setdefault("read_modes", ["raw"] * N_BANKS)
            entry.setdefault("origin", "legacy_random_or_anchor")
            entry.setdefault("stress", None)
        return ledger
    return {
        "code_version": CODE_VERSION,
        "question": (
            "Which integer/bit recurrence and input-conditioned read geometry preserve "
            "and use RWKV-required temporal information on real GLIM frame streams "
            "before language-model training?"
        ),
        "claim_boundary": (
            "Local state-information screening only; no semantic learning, sentence-quality, "
            "packed-kernel, or superiority claim."
        ),
        "source_signature": source_signature,
        "search_revision": 4,
        "round": 0,
        "baselines": None,
        "confirmation_signature": None,
        "confirmation_baselines": None,
        "stress_signature": None,
        "candidates": {},
        "leaderboard": [],
        "verdict": "SEARCH_INCOMPLETE",
    }


def atomic_json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(20):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def acquire_search_lock(results_path: Path) -> tuple[int, Path]:
    lock_path = results_path.with_suffix(results_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(descriptor, str(os.getpid()).encode("ascii"))
            os.fsync(descriptor)
            return descriptor, lock_path
        except FileExistsError:
            try:
                owner = int(lock_path.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                owner = -1
            if _process_is_alive(owner):
                raise RuntimeError(
                    f"another GLIM3_00 search is active: pid={owner}, lock={lock_path}"
                )
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
    raise RuntimeError(f"could not acquire search lock: {lock_path}")


def release_search_lock(descriptor: int, lock_path: Path) -> None:
    try:
        os.close(descriptor)
    except OSError:
        pass
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def refresh_leaderboard(ledger: dict) -> None:
    rows = []
    for key, entry in ledger["candidates"].items():
        phase_a = entry.get("phase_a")
        phase_b = entry.get("phase_b")
        confirmation = entry.get("confirmation")
        stress = entry.get("stress")
        if phase_a is None:
            continue
        development_pass = bool(
            phase_b is not None and phase_b["passed_probe_gate"]
        )
        holdout_pass = bool(
            confirmation is not None and confirmation["confirmed_for_colab"]
        )
        stress_pass = bool(stress is not None and stress["passed_stress_gate"])
        family = tuple(entry["config"]["bank_types"])
        storage_config = dict(entry["config"])
        storage_config.pop("read_modes", None)
        storage_signature = hashlib.sha256(
            json.dumps(storage_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        rows.append(
            {
                "key": key,
                "label": entry["label"],
                "phase_a_score": phase_a["phase_a_score"],
                "phase_b_score": None if phase_b is None else phase_b["phase_b_score"],
                "development_pass": development_pass,
                "holdout_pass": holdout_pass,
                "stress_pass": stress_pass,
                "stress_score": None if stress is None else stress["stress_score"],
                "family": list(family),
                "storage_signature": storage_signature,
                "promoted_to_colab": False,
                "state_bits": phase_a["state_bits"],
            }
        )
    rows.sort(
        key=lambda row: (
            row["stress_pass"],
            -1e9 if row["stress_score"] is None else row["stress_score"],
            row["holdout_pass"],
            row["development_pass"],
            row["phase_b_score"] is not None,
            -1e9 if row["phase_b_score"] is None else row["phase_b_score"],
            row["phase_a_score"],
        ),
        reverse=True,
    )
    stress_family_storage = {}
    for row in rows:
        if row["stress_pass"]:
            stress_family_storage.setdefault(tuple(row["family"]), set()).add(
                row["storage_signature"]
            )
    for row in rows:
        row["promoted_to_colab"] = bool(
            row["stress_pass"]
            and len(stress_family_storage.get(tuple(row["family"]), set())) >= 2
        )
    ledger["leaderboard"] = rows[:30]
    promoted = [row for row in rows if row["promoted_to_colab"]]
    stressed = [row for row in rows if row["stress_pass"]]
    confirmed = [row for row in rows if row["holdout_pass"]]
    development = [row for row in rows if row["development_pass"]]
    if promoted:
        ledger["verdict"] = "COLAB_CANDIDATE_CONFIRMED"
    elif stressed:
        ledger["verdict"] = "STRESS_CANDIDATE_NEEDS_FAMILY_REPLICATION"
    elif confirmed:
        ledger["verdict"] = "SHORT_MEMORY_CANDIDATE_ONLY"
    elif development:
        ledger["verdict"] = "DEVELOPMENT_CANDIDATE_ONLY"
    else:
        ledger["verdict"] = "SEARCH_INCOMPLETE"


def print_leaderboard(ledger: dict, limit: int = 10) -> None:
    print("\n" + "=" * 118)
    print("GLIM3 00 - LOCAL BINARY DYNAMICS SEARCH")
    print("=" * 118)
    print(
        f"round={ledger['round']} candidates={len(ledger['candidates'])} "
        f"verdict={ledger['verdict']}"
    )
    for rank, row in enumerate(ledger["leaderboard"][:limit], start=1):
        b_score = "-" if row["phase_b_score"] is None else f"{row['phase_b_score']:+.4f}"
        print(
            f"{rank:2d}. {row['key']} A={row['phase_a_score']:.4f} "
            f"B={b_score} dev={row['development_pass']} holdout={row['holdout_pass']} "
            f"stress={row['stress_pass']} promote={row['promoted_to_colab']} "
            f"bits={row['state_bits']} "
            f"{row['label']}"
        )


# ---------------------------------------------------------------------------
# Search driver and verification
# ---------------------------------------------------------------------------


def verify_encoder() -> None:
    frames = np.stack([encode_char_58bit(char) for char in ("가", "각", "한", " ", ".")])
    if frames.shape != (5, FRAME_BITS):
        raise AssertionError("GLIM frame width changed")
    if np.unique(frames, axis=0).shape[0] != len(frames):
        raise AssertionError("GLIM smoke frames collided")
    if not np.isin(frames, (-1, 1)).all():
        raise AssertionError("GLIM frames are not bipolar bits")
    print("[VERIFY] GLIM 58-bit width, polarity, and smoke uniqueness passed")


def verify_integer_core(device: torch.device) -> None:
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    frames = torch.randint(0, 2, (3, 140, FRAME_BITS), generator=generator, device=device)
    frames = frames.to(torch.int32).mul(2).sub(1)
    for candidate in (anchor_candidates()[1], anchor_candidates()[-1]):
        full = simulate(candidate, frames, retain_all=True)
        dynamics = BinaryDynamics(candidate, frames.size(0), device)
        steps = torch.stack(
            [dynamics.step(frames[:, index]) for index in range(frames.size(1))],
            dim=1,
        )
        error = float((full - steps).abs().max().item())
        if error != 0.0:
            raise AssertionError(f"integer full/step mismatch: {error}")
    delay_candidate = anchor_candidates()[-1]
    delayed_block = simulate(delay_candidate, frames, retain_all=True)[
        :, 128, 4 * FRAME_BITS : 5 * FRAME_BITS
    ]
    if not delayed_block.eq(frames[:, 0]).all():
        raise AssertionError("128-step binary temporal tape tap is misaligned")
    print("[VERIFY] integer full/step identity and 128-step tape alignment passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--round-candidates", type=int, default=DEFAULT_ROUND_CANDIDATES)
    parser.add_argument("--phase-b-top", type=int, default=DEFAULT_PHASE_B_TOP)
    parser.add_argument("--corpus", type=Path, default=Path(os.environ.get("GLIM_CORPUS_PATH", DEFAULT_CORPUS)))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    if not args.corpus.exists():
        raise FileNotFoundError(args.corpus)
    lock_descriptor, lock_path = acquire_search_lock(args.results)
    atexit.register(release_search_lock, lock_descriptor, lock_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print("[MODE] no LM training; integer dynamics search plus detached ridge probes")
    verify_encoder()
    verify_integer_core(device)

    sample_chars = 80_000 if args.smoke else DEFAULT_SAMPLE_CHARS
    bundle = build_or_load_corpus(args.corpus, args.cache, sample_chars)
    ledger = load_ledger(args.results, bundle.source_signature)

    phase_a_batch = 24 if args.smoke else 96
    phase_a_length = 40 if args.smoke else 80
    probe_train_batch = 24 if args.smoke else 160
    probe_val_batch = 16 if args.smoke else 80
    probe_length = 72 if args.smoke else 96
    row_limit_train = 512 if args.smoke else 8_192
    row_limit_val = 256 if args.smoke else 4_096
    phase_a_frames, _ = sample_windows(
        bundle, phase_a_batch, phase_a_length, SEED + 100, "search_val", device
    )
    train_frames, train_ids = sample_windows(
        bundle, probe_train_batch, probe_length, SEED + 200, "train", device
    )
    val_frames, val_ids = sample_windows(
        bundle, probe_val_batch, probe_length, SEED + 201, "search_val", device
    )
    top_map = torch.from_numpy(bundle.top_map).to(device=device, dtype=torch.long)
    top_frames = torch.from_numpy(bundle.top_frame_table).to(device=device, dtype=torch.float32)
    stress_frame_table = torch.from_numpy(
        bundle.top_frame_table[: min(512, len(bundle.top_frame_table))]
    ).to(device=device, dtype=torch.int32)
    stress_signature = {
        "revision": "warm64_midstream_v1",
        "replicates": STRESS_REPLICATES,
        "frame_count": int(stress_frame_table.size(0)),
    }
    if ledger.get("stress_signature") != stress_signature:
        print("[STRESS] invalidating start-only scores; warm-start gate is authoritative")
        ledger["stress_signature"] = stress_signature
        for entry in ledger["candidates"].values():
            entry["stress"] = None
        refresh_leaderboard(ledger)
        atomic_json_dump(args.results, ledger)

    baseline_signature = {
        "validation_split": "search_val_first_half",
        "probe_length": probe_length,
        "train_batch": probe_train_batch,
        "val_batch": probe_val_batch,
        "row_limit_train": row_limit_train,
        "row_limit_val": row_limit_val,
    }
    if ledger.get("baseline_signature") != baseline_signature:
        print("[BASELINE] calculating last-only and exact-lag oracle")
        ledger["baselines"] = calculate_baselines(
            train_frames,
            val_frames,
            train_ids,
            val_ids,
            top_map,
            top_frames,
            row_limit_train,
            row_limit_val,
        )
        ledger["baseline_signature"] = baseline_signature
        # Phase-B scores from another probe budget cannot be mixed.
        for entry in ledger["candidates"].values():
            entry["phase_b"] = None
            entry["confirmation"] = None
            entry["stress"] = None
        atomic_json_dump(args.results, ledger)
    print(f"[BASELINE] {json.dumps(ledger['baselines'], ensure_ascii=False)}")

    confirmation_sets = []
    for replicate in range(CONFIRMATION_REPLICATES):
        confirmation_phase_a, _ = sample_windows(
            bundle,
            phase_a_batch,
            phase_a_length,
            SEED + 1300 + replicate,
            "holdout",
            device,
        )
        confirmation_train_frames, confirmation_train_ids = sample_windows(
            bundle,
            probe_train_batch,
            probe_length,
            SEED + 1400 + replicate,
            "train",
            device,
        )
        confirmation_val_frames, confirmation_val_ids = sample_windows(
            bundle,
            probe_val_batch,
            probe_length,
            SEED + 1500 + replicate,
            "holdout",
            device,
        )
        confirmation_sets.append(
            {
                "phase_a_frames": confirmation_phase_a,
                "train_frames": confirmation_train_frames,
                "train_ids": confirmation_train_ids,
                "val_frames": confirmation_val_frames,
                "val_ids": confirmation_val_ids,
            }
        )

    confirmation_signature = {
        "validation_split": "holdout_second_half",
        "replicates": CONFIRMATION_REPLICATES,
        "probe_length": probe_length,
        "train_batch": probe_train_batch,
        "val_batch": probe_val_batch,
        "row_limit_train": row_limit_train,
        "row_limit_val": row_limit_val,
    }
    if ledger.get("confirmation_signature") != confirmation_signature:
        print("[HOLDOUT] calculating untouched-half baselines")
        ledger["confirmation_baselines"] = []
        for item in confirmation_sets:
            ledger["confirmation_baselines"].append(
                calculate_baselines(
                    item["train_frames"],
                    item["val_frames"],
                    item["train_ids"],
                    item["val_ids"],
                    top_map,
                    top_frames,
                    row_limit_train,
                    row_limit_val,
                )
            )
        ledger["confirmation_signature"] = confirmation_signature
        for entry in ledger["candidates"].values():
            entry["confirmation"] = None
            entry["stress"] = None
        atomic_json_dump(args.results, ledger)
    for item, baselines in zip(
        confirmation_sets, ledger["confirmation_baselines"], strict=True
    ):
        item["baselines"] = baselines

    deadline = math.inf if args.continuous else time.monotonic() + max(args.seconds, 1)
    anchors = anchor_candidates()
    try:
        while time.monotonic() < deadline:
            round_index = int(ledger["round"])
            rng = random.Random(SEED + round_index * 104729)
            pool: dict[str, Candidate] = {}
            origins: dict[str, str] = {}
            for candidate in anchors:
                pool[candidate.key()] = candidate
                origins[candidate.key()] = "anchor"
            parents = ranked_parent_candidates(ledger)
            def choose_parent() -> Candidate:
                # Square bias keeps exploration, while a stress-surviving leader
                # receives substantially more offspring than short-memory rows.
                index = min(int((rng.random() ** 2) * len(parents)), len(parents) - 1)
                return parents[index]

            attempts = 0
            while len(pool) < args.round_candidates and attempts < args.round_candidates * 30:
                if parents and rng.random() < 0.75:
                    if len(parents) > 1 and rng.random() < 0.35:
                        left = choose_parent()
                        right = choose_parent()
                        while right.key() == left.key():
                            right = choose_parent()
                        candidate = crossover_candidates(left, right, rng)
                        origin = f"crossover:{left.key()}:{right.key()}"
                    else:
                        parent = choose_parent()
                        candidate = mutate_candidate(parent, rng)
                        origin = f"mutation:{parent.key()}"
                else:
                    candidate = random_candidate(rng)
                    origin = "random"
                pool[candidate.key()] = candidate
                origins[candidate.key()] = origin
                attempts += 1

            new_phase_a = 0
            for key, candidate in pool.items():
                existing = ledger["candidates"].get(key)
                if existing is not None and existing.get("phase_a") is not None:
                    continue
                metrics = phase_a_metrics(candidate, phase_a_frames)
                ledger["candidates"][key] = {
                    "config": asdict(candidate),
                    "label": candidate.label(),
                    "phase_a": metrics,
                    "phase_b": None,
                    "confirmation": None,
                    "stress": None,
                    "origin": origins.get(key, "unknown"),
                }
                new_phase_a += 1
                print(
                    f"[A/{key}] score={metrics['phase_a_score']:.4f} "
                    f"order={metrics['order_sensitivity']:.3f} unique={metrics['signature_uniqueness']:.3f} "
                    f"novel={metrics['novelty_ratio']:.2f} pass={metrics['structural_pass']}"
                )
                atomic_json_dump(args.results, ledger)

            eligible = []
            for key, entry in ledger["candidates"].items():
                if entry.get("phase_b") is None and entry["phase_a"]["structural_pass"]:
                    delay_priority = int("delay" in entry["config"]["bank_types"])
                    eligible.append(
                        (delay_priority, entry["phase_a"]["phase_a_score"], key, entry)
                    )
            eligible.sort(reverse=True)
            phase_b_budget = args.phase_b_top if new_phase_a else max(1, args.phase_b_top // 2)
            for _, _, key, entry in eligible[:phase_b_budget]:
                candidate = candidate_from_config(entry["config"])
                metrics = phase_b_metrics(
                    candidate,
                    entry["phase_a"],
                    train_frames,
                    val_frames,
                    train_ids,
                    val_ids,
                    top_map,
                    top_frames,
                    ledger["baselines"],
                    row_limit_train,
                    row_limit_val,
                )
                entry["phase_b"] = metrics
                print(
                    f"[B/{key}] score={metrics['phase_b_score']:+.4f} "
                    f"ctx={metrics['context_gain_over_last_only']:+.4f} "
                    f"lag={metrics['lag_recovery_fraction_of_exact_oracle']:.3f} "
                    f"vocab={metrics['top_vocab_gain_over_last_only']:+.4f} "
                    f"dev-pass={metrics['passed_probe_gate']}"
                )
                atomic_json_dump(args.results, ledger)
                if time.monotonic() >= deadline:
                    break

            unconfirmed = []
            for key, entry in ledger["candidates"].items():
                phase_b = entry.get("phase_b")
                if (
                    phase_b is not None
                    and phase_b["passed_probe_gate"]
                    and entry.get("confirmation") is None
                ):
                    delay_priority = int("delay" in entry["config"]["bank_types"])
                    unconfirmed.append(
                        (delay_priority, phase_b["phase_b_score"], key, entry)
                    )
            unconfirmed.sort(reverse=True)
            for _, _, key, entry in unconfirmed[:CONFIRMATION_TOP]:
                candidate = candidate_from_config(entry["config"])
                confirmation = confirm_candidate(
                    candidate,
                    confirmation_sets,
                    top_map,
                    top_frames,
                    row_limit_train,
                    row_limit_val,
                )
                entry["confirmation"] = confirmation
                print(
                    f"[HOLDOUT/{key}] "
                    f"ctx-min={confirmation['minimum_context_gain']:+.4f} "
                    f"vocab-min={confirmation['minimum_vocab_gain']:+.4f} "
                    f"lag-min={confirmation['minimum_lag_recovery']:.3f} "
                    f"confirmed={confirmation['confirmed_for_colab']}"
                )
                atomic_json_dump(args.results, ledger)

            unstressed = []
            stress_pass_keys = {
                key
                for key, candidate_entry in ledger["candidates"].items()
                if candidate_entry.get("stress")
                and candidate_entry["stress"]["passed_stress_gate"]
            }
            stress_families = {
                tuple(ledger["candidates"][key]["config"]["bank_types"])
                for key in stress_pass_keys
            }
            for key, entry in ledger["candidates"].items():
                confirmation = entry.get("confirmation")
                if (
                    confirmation is not None
                    and confirmation["confirmed_for_colab"]
                    and entry.get("stress") is None
                ):
                    origin = str(entry.get("origin", ""))
                    family = tuple(entry["config"]["bank_types"])
                    priority = 3 if "delay" in entry["config"]["bank_types"] else (2 if any(
                        parent_key in origin for parent_key in stress_pass_keys
                    ) else (1 if family in stress_families else 0))
                    unstressed.append(
                        (priority, entry["phase_b"]["phase_b_score"], key, entry)
                    )
            unstressed.sort(reverse=True)
            stress_train_batch = 256 if args.smoke else 768
            stress_val_batch = 128 if args.smoke else 384
            for _, _, key, entry in unstressed[:STRESS_TOP]:
                candidate = candidate_from_config(entry["config"])
                stress = selective_memory_stress(
                    candidate,
                    stress_frame_table,
                    stress_train_batch,
                    stress_val_batch,
                )
                entry["stress"] = stress
                minima = stress["minimum_accuracy"]
                print(
                    f"[STRESS/{key}] start-random128={minima['start_random128']:.3f} "
                    f"warm-repeat128={minima['warm64_repeat128']:.3f} "
                    f"warm-alternate128={minima['warm64_alternate128']:.3f} "
                    f"warm-random128={minima['warm64_random128']:.3f} "
                    f"pass={stress['passed_stress_gate']}"
                )
                atomic_json_dump(args.results, ledger)

            ledger["round"] = round_index + 1
            refresh_leaderboard(ledger)
            atomic_json_dump(args.results, ledger)
            print_leaderboard(ledger)
            if args.smoke:
                break
            if new_phase_a == 0 and not eligible:
                # The deterministic round produced only prior candidates. Move
                # the seed forward rather than spinning.
                continue
    except KeyboardInterrupt:
        print("\n[STOP] interrupted; ledger is already current and resumable")
    finally:
        refresh_leaderboard(ledger)
        atomic_json_dump(args.results, ledger)
        print_leaderboard(ledger)
        print(f"[SAVE] {args.results}")


if __name__ == "__main__":
    main()
