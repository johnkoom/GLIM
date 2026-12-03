#!/usr/bin/env python3
"""Exact packed relation builder used by RPC scales above 1M."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_P_RPC_NATURAL_1M_FULL_LOOP as original


SCHEMA = "GLIM4_P_RPC_PACKED_RELATION_BUILDER_V1"
SMOKE_SYMBOLS = 100_000
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_text_once(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output exists: {temporary}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def make_words(
    ids: np.ndarray,
    characters: list[str],
    char_codes: np.ndarray,
    char_lengths: np.ndarray,
) -> tuple[list[str], list[str], dict[str, int], np.ndarray, dict[str, Any]]:
    counts_by_word = original.collect_word_counts(ids, characters)
    lexical_words = sorted(counts_by_word)
    lexical_programs, preliminary_audit = original.rfl.build_word_programs(
        lexical_words, characters, char_codes, char_lengths
    )
    ordering = sorted(
        range(len(lexical_words)), key=lambda index: lexical_programs[index]
    )
    words = [lexical_words[index] for index in ordering]
    programs = [lexical_programs[index] for index in ordering]
    if programs != sorted(programs) or len(programs) != len(set(programs)):
        raise RuntimeError("word programs are not sorted unique")
    word_to_id = {word: index for index, word in enumerate(words)}
    unigram = np.asarray([counts_by_word[word] for word in words], dtype=np.uint32)
    rebuilt, audit = original.rfl.build_word_programs(
        words, characters, char_codes, char_lengths
    )
    if rebuilt != programs:
        raise RuntimeError("word program rebuild mismatch")
    audit["preliminary_roundtrip_failures"] = preliminary_audit[
        "word_program_roundtrip_failures"
    ]
    return words, programs, word_to_id, unigram, audit


def make_events(
    ids: np.ndarray, characters: list[str], word_to_id: dict[str, int]
) -> np.ndarray:
    events = np.empty(len(ids), dtype=np.int32)
    cursor = 0
    position = 0
    while position < len(ids):
        character = characters[int(ids[position])]
        if original.is_hangul(character):
            end = position + 1
            while end < len(ids) and original.is_hangul(characters[int(ids[end])]):
                end += 1
            if end - position <= original.MAX_WORD_SYMBOLS:
                word = "".join(characters[int(value)] for value in ids[position:end])
                event = word_to_id.get(word, original.OOV)
            else:
                event = original.OOV
            events[cursor] = event
            cursor += 1
            position = end
        else:
            if character in original.RESET_SYMBOLS:
                events[cursor] = original.RESET
                cursor += 1
            position += 1
    return events[:cursor]


def edge_keys_for_target_range(
    events: np.ndarray, distance: int, target_start: int, target_end: int
) -> np.ndarray:
    low = max(distance, target_start)
    high = min(len(events), target_end)
    if low >= high:
        return np.empty(0, dtype=np.uint64)
    source = events[low - distance : high - distance]
    target = events[low:high]
    valid = (source >= 0) & (target >= 0)
    for middle in range(1, distance):
        valid &= events[low - distance + middle : high - distance + middle] != original.RESET
    source_u = source[valid].astype(np.uint64, copy=False)
    target_u = target[valid].astype(np.uint64, copy=False)
    return (source_u << np.uint64(32)) | target_u


def unique_counts(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(keys):
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    unique, counts = np.unique(keys, return_counts=True)
    if int(counts.max()) > np.iinfo(np.uint32).max:
        raise OverflowError("relation count exceeds uint32")
    return unique.astype(np.uint64, copy=False), counts.astype(np.uint32)


def direct_counts(events: np.ndarray, distance: int) -> tuple[np.ndarray, np.ndarray]:
    return unique_counts(edge_keys_for_target_range(events, distance, 0, len(events)))


def segmented_counts(
    events: np.ndarray, distance: int, segments: int
) -> tuple[np.ndarray, np.ndarray]:
    cuts = [len(events) * index // segments for index in range(segments + 1)]
    partial_keys: list[np.ndarray] = []
    partial_counts: list[np.ndarray] = []
    for index in range(segments):
        keys, counts = unique_counts(
            edge_keys_for_target_range(
                events, distance, cuts[index], cuts[index + 1]
            )
        )
        partial_keys.append(keys)
        partial_counts.append(counts)
    if not any(len(value) for value in partial_keys):
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    keys = np.concatenate(partial_keys)
    counts = np.concatenate(partial_counts).astype(np.uint64)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    counts = counts[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    combined_keys = keys[starts]
    combined_counts = np.add.reduceat(counts, starts)
    if int(combined_counts.max()) > np.iinfo(np.uint32).max:
        raise OverflowError("segmented relation count exceeds uint32")
    return combined_keys, combined_counts.astype(np.uint32)


def comparison(
    expected_keys: np.ndarray,
    expected_counts: np.ndarray,
    actual_keys: np.ndarray,
    actual_counts: np.ndarray,
) -> dict[str, Any]:
    exact = bool(
        np.array_equal(expected_keys, actual_keys)
        and np.array_equal(expected_counts, actual_counts)
    )
    if exact:
        return {"exact": True, "missing": 0, "extra": 0}
    union = np.union1d(expected_keys, actual_keys)
    expected = np.zeros(len(union), dtype=np.int64)
    actual = np.zeros(len(union), dtype=np.int64)
    expected[np.searchsorted(union, expected_keys)] = expected_counts.astype(np.int64)
    actual[np.searchsorted(union, actual_keys)] = actual_counts.astype(np.int64)
    return {
        "exact": False,
        "missing": int(np.maximum(expected - actual, 0).sum()),
        "extra": int(np.maximum(actual - expected, 0).sum()),
    }


def csr_from_packed(
    keys: np.ndarray, counts: np.ndarray, vocabulary: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sources = (keys >> np.uint64(32)).astype(np.int64)
    targets = (keys & np.uint64(0xFFFFFFFF)).astype(np.int32)
    row_sizes = np.bincount(sources, minlength=vocabulary).astype(np.int64)
    offsets = np.empty(vocabulary + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(row_sizes, out=offsets[1:])
    if int(offsets[-1]) != len(keys):
        raise RuntimeError("CSR edge count mismatch")
    return offsets, targets, counts.astype(np.uint32, copy=False)


def build_relation_artifact(
    ids: np.ndarray,
    characters: list[str],
    char_codes: np.ndarray,
    char_lengths: np.ndarray,
    directory: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    words, programs, word_to_id, unigram, word_program_audit = make_words(
        ids, characters, char_codes, char_lengths
    )
    events = make_events(ids, characters, word_to_id)
    packed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for distance in (1, 2):
        packed[distance] = direct_counts(events, distance)

    compose_rows: dict[str, Any] = {}
    for segments in (2, 3, 5):
        distance_rows: dict[str, Any] = {}
        for distance in (1, 2):
            keys, counts = segmented_counts(events, distance, segments)
            row = comparison(
                packed[distance][0], packed[distance][1], keys, counts
            )
            row["edge_keys"] = len(keys)
            distance_rows[str(distance)] = row
        compose_rows[str(segments)] = {
            "exact": all(row["exact"] for row in distance_rows.values()),
            "missing": sum(row["missing"] for row in distance_rows.values()),
            "extra": sum(row["extra"] for row in distance_rows.values()),
            "edge_keys": sum(row["edge_keys"] for row in distance_rows.values()),
            "distances": distance_rows,
        }
    compose = {
        "direct_edge_keys": sum(len(value[0]) for value in packed.values()),
        "direct_total": sum(int(value[1].astype(np.uint64).sum()) for value in packed.values()),
        "segments": compose_rows,
        "all_exact": all(row["exact"] for row in compose_rows.values()),
    }
    if not compose["all_exact"]:
        raise RuntimeError(f"packed Compose mismatch: {compose}")

    arrays: dict[str, np.ndarray] = {"unigram_counts.npy": unigram}
    for distance in (1, 2):
        offsets, targets, values = csr_from_packed(
            packed[distance][0], packed[distance][1], len(words)
        )
        arrays[f"d{distance}_offsets.npy"] = offsets
        arrays[f"d{distance}_targets.npy"] = targets
        arrays[f"d{distance}_counts.npy"] = values

    (directory / "words.json").write_text(
        json.dumps(words, ensure_ascii=False), encoding="utf-8"
    )
    for name, value in arrays.items():
        np.save(directory / name, value, allow_pickle=False)
    metadata = {
        "schema": SCHEMA,
        "vocabulary": len(words),
        "programs_sha256": hashlib.sha256(
            "\0".join(programs).encode("ascii")
        ).hexdigest(),
        "word_events": int(unigram.astype(np.uint64).sum()),
        "oov_events": int(np.count_nonzero(events == original.OOV)),
        "reset_events": int(np.count_nonzero(events == original.RESET)),
        "compose": compose,
        "word_program_audit": word_program_audit,
        "events": len(events),
        "files": {},
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata["files"] = {
        path.name: path.stat().st_size for path in directory.iterdir() if path.is_file()
    }
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def compare_artifacts(reference: Path, packed: Path) -> dict[str, Any]:
    file_rows: dict[str, Any] = {}
    for name in (
        "unigram_counts.npy",
        "d1_offsets.npy",
        "d1_targets.npy",
        "d1_counts.npy",
        "d2_offsets.npy",
        "d2_targets.npy",
        "d2_counts.npy",
    ):
        left = np.load(reference / name, allow_pickle=False)
        right = np.load(packed / name, allow_pickle=False)
        file_rows[name] = {
            "exact": bool(np.array_equal(left, right)),
            "reference_sha256": array_sha256(left),
            "packed_sha256": array_sha256(right),
            "shape": list(right.shape),
            "dtype": str(right.dtype),
        }
    reference_words = (reference / "words.json").read_bytes()
    packed_words = (packed / "words.json").read_bytes()
    return {
        "words_byte_exact": reference_words == packed_words,
        "arrays": file_rows,
        "all_exact": reference_words == packed_words
        and all(row["exact"] for row in file_rows.values()),
    }


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    if file_sha256(args.cache) != EXPECTED_CACHE_SHA256:
        raise RuntimeError("cache hash mismatch")
    if args.artifact_dir.exists():
        raise FileExistsError(args.artifact_dir)
    args.artifact_dir.mkdir(parents=True)
    characters = original.read_characters(args.cache)
    ids = original.read_numeric_member_slice(
        args.cache, "train.npy", 0, SMOKE_SYMBOLS
    )
    codes, lengths, character_audit = g713.true_codewords(characters)
    reference_dir = args.artifact_dir / "reference"
    packed_dir = args.artifact_dir / "packed"
    reference = original.build_relation_artifact(
        ids, characters, codes, lengths, reference_dir
    )
    packed = build_relation_artifact(ids, characters, codes, lengths, packed_dir)
    exact = compare_artifacts(reference_dir, packed_dir)
    _current, peak = original.process_memory(os.getpid())
    gates = {
        "character_roundtrip": character_audit["roundtrip_failures"] == 0,
        "reference_compose": reference.compose["all_exact"],
        "packed_compose": packed["compose"]["all_exact"],
        "artifact_byte_exact": exact["all_exact"],
        "peak_memory": peak is not None and peak <= args.max_peak_working_set_bytes,
    }
    return {
        "schema": SCHEMA,
        "status": "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL",
        "code_sha256": file_sha256(Path(__file__)),
        "configuration": {
            "symbols": SMOKE_SYMBOLS,
            "max_peak_working_set_bytes": args.max_peak_working_set_bytes,
        },
        "input": {
            "cache_sha256": EXPECTED_CACHE_SHA256,
            "slice_sha256": original.array_sha256(ids),
        },
        "reference": original.report_from_build(reference),
        "packed": packed,
        "comparison": exact,
        "peak_working_set_bytes": peak,
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "gpu_calls": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--max-peak-working-set-bytes", type=int, default=536_870_912)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        raise SystemExit("only --smoke is exposed; scale builds import this module")
    if args.result.exists():
        raise FileExistsError(args.result)
    payload = run_smoke(args)
    write_text_once(
        args.result, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"[PACKED-RELATION] status={payload['status']}", flush=True)
    print(f"[PACKED-RELATION] result={args.result}", flush=True)
    if payload["failed_gates"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
