#!/usr/bin/env python3
"""Locked GLIM4-A/HCTW TRUE 1M writer and exact Compose smoke.

HCTW emits order-64 events by canonical Hangul character-program depth.  It
never allocates an occurrence-major all-bit event array.  Natural-data work is
available only behind ``--natural``; importing the module and ``--help`` do not
open the cache.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import GLIM4_A_DCL_TRUE_1M_V2 as dcl


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_A_HCTW_TRUE_1M"
RESULT_SCHEMA = "GLIM4_A_HCTW_TRUE_1M_RESULT"

FIXED_PYTHON = (ROOT / ".python312" / "python.exe").resolve()
FIXED_CACHE = (ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz").resolve()
FIXED_REFERENCE = (ROOT / "GLIM4_A_DSW_TRUE_1M_20260830").resolve()
FIXED_REFERENCE_RESULT = (ROOT / "GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json").resolve()
FIXED_DCL_SOURCE = (ROOT / "GLIM4_A_DCL_TRUE_1M_V2.py").resolve()
FIXED_AUDIT = (ROOT / "GLIM4_A_HCTW_HYPOTHESIS_AUDIT_2026-08-31.md").resolve()
FIXED_PREREG = (ROOT / "GLIM4_A_HCTW_TRUE_1M_PREREG_2026-08-31.md").resolve()
FIXED_OUTPUT = (ROOT / "GLIM4_A_HCTW_TRUE_1M_20260831").resolve()
FIXED_RESULT = (ROOT / "GLIM4_A_HCTW_TRUE_1M_RESULT_20260831.json").resolve()

TRAIN_CHARS = 1_000_000
LOGICAL_SPLITS = (250_000, 500_000, 750_000)
MAX_CODE_LENGTH = 49
DEPTHS = tuple(range(MAX_CODE_LENGTH))
SEED = 714_101
MICRO_SEED = 714_164
PEAK_GATE = 536_870_912
SUPERVISOR_PEAK_GATE = 67_108_864
JOB_MEMORY_LIMIT = 469_762_048
TEMP_GATE = 469_762_048
WRITE_GATE = 536_870_912
ELAPSED_GATE = 60.0
FINAL_RESULT_WRITE_RESERVE = 1 << 20

CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
TRAIN_SHA256 = "20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98"
CODES_SHA256 = "10128558b155e47597706525e78dcf032a20bc97920c366c8c4f627ab9843417"
LENGTHS_SHA256 = "fe366eafbe644a08ffd1adf685aef64b4c2f168ef737a493a9770f217f3dda4a"
DCL_SOURCE_SHA256 = "2372454c04db2b539a197eaef06b4f5890958085591611cf8fbb46d442fe90f1"
AUDIT_SHA256 = "e20492e40401c9634f902f4a825969e8c4515d8b776455ffb5f4b4008f135764"
PREREG_SHA256 = "280260f05f907d3993f3c2ee3c2b9fcf1847d08693dd5ee63658df7ced7d6e2f"

EXPECTED = dict(dcl.EXPECTED)
EXPECTED_RAW_RAIL_BYTES = EXPECTED["long_events"] * 8
NPY_BLOCK_ITEMS = 65_536
LEAF_BLOCK = 4_096

# Heavy modules are loaded only in a requested audit or job-controlled role.
np = None
nb = None
_MERGE_U32_SIZE = None
_MERGE_U32_FILL = None
_LEAF_CACHE: dict[str, tuple[Any, Any, Any]] = {}


def file_sha256(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_contracts() -> dict[str, str]:
    expected = {
        FIXED_DCL_SOURCE: DCL_SOURCE_SHA256,
        FIXED_AUDIT: AUDIT_SHA256,
        FIXED_PREREG: PREREG_SHA256,
    }
    actual: dict[str, str] = {}
    for path, locked_hash in expected.items():
        digest = file_sha256(path)
        if digest != locked_hash:
            raise RuntimeError(f"locked source contract mismatch: {path.name}")
        actual[path.name] = digest
    return actual


def load_heavy() -> None:
    global np, nb
    if np is not None:
        return
    dcl.load_heavy()
    np = dcl.np
    nb = dcl.nb


def parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Locked GLIM4-A/HCTW TRUE 1M character-depth writer smoke"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--data-free-microaudit",
        action="store_true",
        help="run scalar HCTW and DCL Compose audits without opening natural data",
    )
    mode.add_argument(
        "--natural",
        action="store_true",
        help="run the locked TRUE 1M natural-data gate",
    )
    parser.add_argument("--cache", type=Path, default=FIXED_CACHE)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--logical-splits", default=",".join(map(str, LOGICAL_SPLITS)))
    parser.add_argument("--reference", type=Path, default=FIXED_REFERENCE)
    parser.add_argument("--reference-result", type=Path, default=FIXED_REFERENCE_RESULT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--peak-bytes-gate", type=int, default=PEAK_GATE)
    parser.add_argument("--temp-bytes-gate", type=int, default=TEMP_GATE)
    parser.add_argument("--write-bytes-gate", type=int, default=WRITE_GATE)
    parser.add_argument("--elapsed-gate", type=float, default=ELAPSED_GATE)
    parser.add_argument("--output", type=Path, default=FIXED_OUTPUT)
    parser.add_argument("--result", type=Path, default=FIXED_RESULT)

    hidden = argparse.SUPPRESS
    parser.add_argument("--runner", action="store_true", help=hidden)
    parser.add_argument("--worker", action="store_true", help=hidden)
    parser.add_argument("--run-root", type=Path, help=hidden)
    parser.add_argument("--started-ns", type=int, help=hidden)
    parser.add_argument("--logical-index", type=int, help=hidden)
    parser.add_argument("--char-start", type=int, help=hidden)
    parser.add_argument("--char-end", type=int, help=hidden)
    parser.add_argument("--bit-start", type=int, help=hidden)
    parser.add_argument("--bit-length", type=int, help=hidden)
    parser.add_argument("--train-stage", type=Path, help=hidden)
    parser.add_argument("--codes-stage", type=Path, help=hidden)
    parser.add_argument("--lengths-stage", type=Path, help=hidden)
    parser.add_argument("--summary-dir", type=Path, help=hidden)
    return parser


def normalized(path: Path) -> Path:
    return path.resolve()


def validate_locked_args(args: argparse.Namespace) -> None:
    checks = {
        "python": normalized(Path(sys.executable)) == FIXED_PYTHON,
        "cache": normalized(args.cache) == FIXED_CACHE,
        "train_chars": args.train_chars == TRAIN_CHARS,
        "logical_splits": parse_ints(args.logical_splits) == LOGICAL_SPLITS,
        "reference": normalized(args.reference) == FIXED_REFERENCE,
        "reference_result": normalized(args.reference_result) == FIXED_REFERENCE_RESULT,
        "seed": args.seed == SEED,
        "peak_gate": args.peak_bytes_gate == PEAK_GATE,
        "temp_gate": args.temp_bytes_gate == TEMP_GATE,
        "write_gate": args.write_bytes_gate == WRITE_GATE,
        "elapsed_gate": args.elapsed_gate == ELAPSED_GATE,
        "output": normalized(args.output) == FIXED_OUTPUT,
        "result": normalized(args.result) == FIXED_RESULT,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"locked preregistration mismatch: {failed}")


def public_cli(args: argparse.Namespace) -> list[str]:
    return [
        "--natural",
        "--cache", str(normalized(args.cache)),
        "--train-chars", str(args.train_chars),
        "--logical-splits", args.logical_splits,
        "--reference", str(normalized(args.reference)),
        "--reference-result", str(normalized(args.reference_result)),
        "--seed", str(args.seed),
        "--peak-bytes-gate", str(args.peak_bytes_gate),
        "--temp-bytes-gate", str(args.temp_bytes_gate),
        "--write-bytes-gate", str(args.write_bytes_gate),
        "--elapsed-gate", str(int(args.elapsed_gate)),
        "--output", str(normalized(args.output)),
        "--result", str(normalized(args.result)),
    ]


def code_bits(code: int, length: int) -> tuple[int, ...]:
    return tuple((code >> shift) & 1 for shift in range(length - 1, -1, -1))


def direct_program_counts(programs: tuple[tuple[int, int], ...]) -> dict[int, Counter[tuple[int, int]]]:
    bits = tuple(bit for code, length in programs for bit in code_bits(code, length))
    result: dict[int, Counter[tuple[int, int]]] = {}
    for order in (20, 64):
        counter: Counter[tuple[int, int]] = Counter()
        rolling = 0
        mask = (1 << order) - 1
        for index, bit in enumerate(bits):
            if index >= order:
                counter[(rolling, bit)] += 1
            rolling = ((rolling << 1) | bit) & mask
        result[order] = counter
    return result


def transposed_program_counts(
    programs: tuple[tuple[int, int], ...]
) -> dict[int, Counter[tuple[int, int]]]:
    result: dict[int, Counter[tuple[int, int]]] = {}
    for order in (20, 64):
        boundaries: list[int] = []
        offsets: list[int] = []
        rolling = 0
        seen = 0
        mask = (1 << order) - 1
        for code, length in programs:
            boundaries.append(rolling)
            offsets.append(seen)
            for bit in code_bits(code, length):
                rolling = ((rolling << 1) | bit) & mask
                seen += 1
        counter: Counter[tuple[int, int]] = Counter()
        maximum = max((length for _, length in programs), default=0)
        for depth in range(maximum):
            for index, (code, length) in enumerate(programs):
                if length <= depth or offsets[index] + depth < order:
                    continue
                prefix = code >> (length - depth) if depth else 0
                key = ((boundaries[index] << depth) | prefix) & mask
                target = (code >> (length - depth - 1)) & 1
                counter[(key, target)] += 1
        result[order] = counter
    return result


def static_source_audit() -> dict[str, Any]:
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "argsort":
                forbidden_calls.append("argsort")
    if forbidden_calls:
        raise RuntimeError(f"forbidden occurrence-major sort path: {forbidden_calls}")
    return {
        "forbidden_argsort_calls": 0,
        "all_bit_event_array_allocations": 0,
        "patricia_nodes": 0,
        "hash_probe_tables": 0,
    }


def scalar_hctw_microaudit() -> dict[str, Any]:
    rng = __import__("random").Random(MICRO_SEED)
    lengths = (5, 19, 20, 21, 48, 49)
    families: list[tuple[tuple[int, int], ...]] = []
    families.append(tuple((0, length) for length in lengths))
    families.append(tuple(((1 << length) - 1, length) for length in lengths))
    families.append(tuple((int(("01" * 25)[:length], 2), length) for length in lengths))
    families.append(tuple((rng.getrandbits(length), length) for length in lengths))
    families.append(
        (
            ((1 << 49) - 1, 49),
            ((1 << 49) - 1, 49),
            (0, 49),
            (0, 49),
            (1, 5),
            (0, 20),
            ((1 << 21) - 1, 21),
        )
    )
    observed_keys: set[int] = set()
    cases = 0
    for programs in families:
        direct = direct_program_counts(programs)
        transposed = transposed_program_counts(programs)
        if direct != transposed:
            raise RuntimeError(f"HCTW scalar identity failed: case {cases}")
        observed_keys.update(key for key, _ in direct[64])
        cases += 1
    if 0 not in observed_keys or (1 << 64) - 1 not in observed_keys:
        raise RuntimeError("HCTW scalar edge-key coverage missing")
    return {
        "seed": MICRO_SEED,
        "cases": cases,
        "lengths": list(lengths),
        "orders": [20, 64],
        "key_zero": True,
        "key_u64_max": True,
        "pass": True,
    }


def kernel_hctw_microaudit() -> dict[str, Any]:
    programs = (
        (0, 5),
        ((1 << 19) - 1, 19),
        (int("01" * 10, 2), 20),
        (int("10" * 11, 2) >> 1, 21),
        ((1 << 48) - 1, 48),
        (0, 49),
        ((1 << 49) - 1, 49),
    )
    ids = np.asarray((0, 1, 2, 3, 4, 5, 6, 0, 6, 5, 4, 3, 2, 1), dtype=np.int32)
    codes = np.asarray([code for code, _ in programs], dtype=np.uint64)
    lengths = np.asarray([length for _, length in programs], dtype=np.uint8)
    sequence = tuple(programs[int(token)] for token in ids)
    direct = direct_program_counts(sequence)

    boundary_kernel = nb.njit(cache=False)(_boundary_pass_impl)
    stripe_kernel = nb.njit(cache=False)(_fill_stripe_impl)
    (
        offsets,
        boundaries,
        short_zero,
        short_one,
        global_zero,
        global_one,
        head,
        tail,
        total_bits,
    ) = boundary_kernel(ids, codes, lengths)
    key_buffer = np.empty(len(ids), dtype=np.uint64)
    observed: Counter[tuple[int, int]] = Counter()
    emitted = 0
    for depth in DEPTHS:
        zero_count, one_start = stripe_kernel(
            ids, codes, lengths, offsets, boundaries, depth, key_buffer
        )
        zero_count = int(zero_count)
        one_start = int(one_start)
        for key in key_buffer[:zero_count]:
            observed[(int(key), 0)] += 1
        for key in key_buffer[one_start:]:
            observed[(int(key), 1)] += 1
        emitted += zero_count + len(ids) - one_start
    if observed != direct[64]:
        raise RuntimeError("compiled HCTW order64 kernel identity failed")
    direct_short_zero = np.zeros(1 << 20, dtype=np.uint32)
    direct_short_one = np.zeros(1 << 20, dtype=np.uint32)
    for (key, target), count in direct[20].items():
        if target == 0:
            direct_short_zero[key] = count
        else:
            direct_short_one[key] = count
    if not np.array_equal(short_zero, direct_short_zero):
        raise RuntimeError("compiled HCTW order20 zero identity failed")
    if not np.array_equal(short_one, direct_short_one):
        raise RuntimeError("compiled HCTW order20 one identity failed")
    bits = tuple(bit for code, length in sequence for bit in code_bits(code, length))
    expected_head = 0
    expected_tail = 0
    for bit in bits[:64]:
        expected_head = (expected_head << 1) | bit
    for bit in bits[-64:]:
        expected_tail = (expected_tail << 1) | bit
    if int(total_bits) != len(bits) or emitted != max(0, len(bits) - 64):
        raise RuntimeError("compiled HCTW event conservation failed")
    if int(global_zero + global_one) != len(bits):
        raise RuntimeError("compiled HCTW global conservation failed")
    if int(head) != expected_head or int(tail) != expected_tail:
        raise RuntimeError("compiled HCTW head/tail identity failed")
    return {
        "characters": len(ids),
        "bits": len(bits),
        "order64_events": emitted,
        "order20_events": int(short_zero.sum(dtype=np.uint64) + short_one.sum(dtype=np.uint64)),
        "pass": True,
    }


def data_free_microaudit() -> dict[str, Any]:
    sources = verify_source_contracts()
    load_heavy()
    scalar = scalar_hctw_microaudit()
    kernel = kernel_hctw_microaudit()
    compose = dcl.run_microaudit()
    static = static_source_audit()
    return {
        "schema": "GLIM4_A_HCTW_DATA_FREE_MICROAUDIT",
        "verdict": "PASS_HCTW_DATA_FREE_MICROAUDIT",
        "sources": sources,
        "scalar_hctw": scalar,
        "compiled_hctw": kernel,
        "dcl_compose": compose,
        "static": static,
        "natural_data_opened": False,
        "gpu": 0,
        "code_sha256": file_sha256(Path(__file__).resolve()),
    }


def _boundary_pass_impl(ids, codes, lengths):
    count = ids.size
    bit_offsets = np.empty(count, dtype=np.uint64)
    boundary64 = np.empty(count, dtype=np.uint64)
    short_zero = np.zeros(1 << 20, dtype=np.uint32)
    short_one = np.zeros(1 << 20, dtype=np.uint32)
    rolling = np.uint64(0)
    head = np.uint64(0)
    bits_seen = 0
    global_zero = 0
    global_one = 0
    short_mask = np.uint64((1 << 20) - 1)
    for index in range(count):
        bit_offsets[index] = np.uint64(bits_seen)
        boundary64[index] = rolling
        token = int(ids[index])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 20:
                short = int(rolling & short_mask)
                if bit == 0:
                    short_zero[short] += np.uint32(1)
                else:
                    short_one[short] += np.uint32(1)
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            if bits_seen == 64:
                head = rolling
    return (
        bit_offsets,
        boundary64,
        short_zero,
        short_one,
        global_zero,
        global_one,
        head,
        rolling,
        bits_seen,
    )


def _fill_stripe_impl(ids, codes, lengths, bit_offsets, boundary64, depth, key_buffer):
    zero_count = 0
    one_start = key_buffer.size
    for index in range(ids.size):
        token = int(ids[index])
        length = int(lengths[token])
        if length <= depth or int(bit_offsets[index]) + depth < 64:
            continue
        code = codes[token]
        prefix = np.uint64(0)
        if depth:
            prefix = code >> np.uint64(length - depth)
        key = (boundary64[index] << np.uint64(depth)) | prefix
        target = int((code >> np.uint64(length - depth - 1)) & np.uint64(1))
        if target == 0:
            key_buffer[zero_count] = key
            zero_count += 1
        else:
            one_start -= 1
            key_buffer[one_start] = key
    return zero_count, one_start


def write_raw_u64(path: Path, values: Any) -> None:
    array = np.ascontiguousarray(values, dtype="<u8")
    with path.open("xb") as handle:
        if array.size:
            handle.write(memoryview(array).cast("B"))
        handle.flush()
        os.fsync(handle.fileno())


def worker_main(args: argparse.Namespace) -> int:
    validate_locked_args(args)
    required = (
        "run_root", "logical_index", "char_start", "char_end", "bit_start",
        "bit_length", "train_stage", "codes_stage", "lengths_stage", "summary_dir",
    )
    if any(getattr(args, name) is None for name in required):
        raise RuntimeError("worker private arguments missing")
    verify_source_contracts()
    load_heavy()
    started = time.perf_counter()
    summary_dir = normalized(args.summary_dir)
    building = summary_dir.with_name(summary_dir.name + ".building")
    if summary_dir.exists() or building.exists():
        raise FileExistsError("logical summary already exists")
    building.mkdir(parents=True)
    try:
        train = np.load(normalized(args.train_stage), mmap_mode="r", allow_pickle=False)
        codes = np.load(normalized(args.codes_stage), mmap_mode="r", allow_pickle=False)
        lengths = np.load(normalized(args.lengths_stage), mmap_mode="r", allow_pickle=False)
        ids = train[args.char_start:args.char_end]
        if ids.dtype != np.int32 or codes.dtype != np.uint64 or lengths.dtype != np.uint8:
            raise RuntimeError("worker input dtype mismatch")
        if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(codes):
            raise RuntimeError("worker token range mismatch")
        if dcl.raw_array_sha256(codes) != CODES_SHA256:
            raise RuntimeError("worker code identity mismatch")
        if dcl.raw_array_sha256(lengths) != LENGTHS_SHA256:
            raise RuntimeError("worker length identity mismatch")
        ids_sha = dcl.raw_array_sha256(ids)

        boundary_kernel = nb.njit(cache=True)(_boundary_pass_impl)
        stripe_kernel = nb.njit(cache=True)(_fill_stripe_impl)
        (
            bit_offsets,
            boundary64,
            short_zero,
            short_one,
            global_zero,
            global_one,
            head,
            tail,
            bit_length,
        ) = boundary_kernel(ids, codes, lengths)
        if int(bit_length) != args.bit_length:
            raise RuntimeError("worker bit length mismatch")
        if int(short_zero.sum(dtype=np.uint64) + short_one.sum(dtype=np.uint64)) != bit_length - 20:
            raise RuntimeError("worker short event conservation failed")
        if int(global_zero + global_one) != bit_length:
            raise RuntimeError("worker global event conservation failed")

        key_buffer = np.empty(len(ids), dtype=np.uint64)
        rails: list[dict[str, Any]] = []
        emitted = 0
        stripe_peak = 0
        for depth in DEPTHS:
            zero_count, one_start = stripe_kernel(
                ids, codes, lengths, bit_offsets, boundary64, depth, key_buffer
            )
            zero_count = int(zero_count)
            one_start = int(one_start)
            one_count = len(ids) - one_start
            active = zero_count + one_count
            if active > len(ids) or zero_count > one_start:
                raise RuntimeError("stripe rail overlap")
            emitted += active
            stripe_peak = max(stripe_peak, active)
            zero = key_buffer[:zero_count]
            one = key_buffer[one_start:]
            zero.sort(kind="quicksort")
            one.sort(kind="quicksort")
            for target, values in ((0, zero), (1, one)):
                name = f"rail_d{depth:02d}_t{target}.u64"
                path = building / name
                write_raw_u64(path, values)
                rails.append({
                    "depth": depth,
                    "target": target,
                    "file": name,
                    "events": int(values.size),
                    "bytes": int(path.stat().st_size),
                    "sha256": file_sha256(path),
                })
        if emitted != bit_length - 64:
            raise RuntimeError("worker long event conservation failed")
        if len(rails) != MAX_CODE_LENGTH * 2:
            raise RuntimeError("worker rail namespace incomplete")

        np.save(building / "short_zero.npy", short_zero, allow_pickle=False)
        np.save(building / "short_one.npy", short_one, allow_pickle=False)
        short_files = {
            name: {
                "bytes": int((building / name).stat().st_size),
                "sha256": file_sha256(building / name),
            }
            for name in ("short_zero.npy", "short_one.npy")
        }
        state = {
            "schema": "GLIM4_A_HCTW_LOGICAL_STATE_V1",
            "logical_index": args.logical_index,
            "char_start": args.char_start,
            "char_end": args.char_end,
            "bit_start": args.bit_start,
            "bit_end": args.bit_start + bit_length,
            "bit_length": int(bit_length),
            "long_events": int(emitted),
            "short_events": int(bit_length - 20),
            "head_value": int(head),
            "head_length": min(64, int(bit_length)),
            "tail_value": int(tail),
            "tail_length": min(64, int(bit_length)),
            "global_zero": int(global_zero),
            "global_one": int(global_one),
            "ids_sha256": ids_sha,
            "cache_sha256": CACHE_SHA256,
            "train_sha256": TRAIN_SHA256,
            "codes_sha256": CODES_SHA256,
            "lengths_sha256": LENGTHS_SHA256,
            "rails": rails,
            "short_files": short_files,
            "stripe_peak_events": stripe_peak,
            "stripe_raw_key_bytes": int(emitted * 8),
            "all_bit_raw_event_array_bytes": 0,
            "argsort_index_bytes": 0,
            "patricia_nodes": 0,
            "hash_probe_slots": 0,
            "dropped_events": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }
        dcl.write_json_once(building / "state.json", state)
        building.replace(summary_dir)
        print(
            f"[HCTW worker] logical={args.logical_index} events={emitted:,} "
            f"stripe_peak={stripe_peak:,}",
            flush=True,
        )
        return 0
    except BaseException:
        if building.exists():
            shutil.rmtree(building, ignore_errors=True)
        raise


def partition_logical(train_path: Path, lengths_path: Path) -> tuple[list[dict[str, Any]], int]:
    train = np.load(train_path, mmap_mode="r", allow_pickle=False)
    lengths = np.load(lengths_path, mmap_mode="r", allow_pickle=False)
    if train.shape != (TRAIN_CHARS,) or train.dtype != np.int32:
        raise RuntimeError("staged train contract mismatch")
    if lengths.shape != (1_817,) or lengths.dtype != np.uint8:
        raise RuntimeError("staged lengths contract mismatch")
    bounds = (0,) + LOGICAL_SPLITS + (TRAIN_CHARS,)
    segments: list[dict[str, Any]] = []
    bit_cursor = 0
    for logical_index, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        ids = train[start:end]
        if int(ids.min()) < 0 or int(ids.max()) >= len(lengths):
            raise RuntimeError("staged token out of range")
        bit_length = int(np.asarray(lengths[ids], dtype=np.int64).sum(dtype=np.int64))
        segments.append({
            "logical_index": logical_index,
            "char_start": start,
            "char_end": end,
            "bit_start": bit_cursor,
            "bit_length": bit_length,
            "long_events": bit_length - 64,
            "ids_sha256": dcl.raw_array_sha256(ids),
        })
        bit_cursor += bit_length
    del train, lengths
    gc.collect()
    if bit_cursor != EXPECTED["train_bits"]:
        raise RuntimeError("total train bits mismatch")
    if sum(segment["long_events"] for segment in segments) != bit_cursor - 64 * len(segments):
        raise RuntimeError("logical long partition mismatch")
    return segments, bit_cursor


def worker_command(
    args: argparse.Namespace,
    segment: dict[str, Any],
    staging: Path,
    summary_dir: Path,
) -> list[str]:
    return [
        str(FIXED_PYTHON), "-B", "-X", "utf8", str(Path(__file__).resolve()),
        *public_cli(args),
        "--worker",
        "--run-root", str(normalized(args.run_root)),
        "--logical-index", str(segment["logical_index"]),
        "--char-start", str(segment["char_start"]),
        "--char-end", str(segment["char_end"]),
        "--bit-start", str(segment["bit_start"]),
        "--bit-length", str(segment["bit_length"]),
        "--train-stage", str(staging / "train1m.npy"),
        "--codes-stage", str(staging / "codes.npy"),
        "--lengths-stage", str(staging / "lengths.npy"),
        "--summary-dir", str(summary_dir),
    ]


def verify_rail_manifest(leaf_dir: Path, state: dict[str, Any]) -> None:
    rails = state.get("rails")
    if not isinstance(rails, list) or len(rails) != MAX_CODE_LENGTH * 2:
        raise RuntimeError("leaf rail manifest mismatch")
    namespace = {(entry["depth"], entry["target"]) for entry in rails}
    expected_namespace = {(depth, target) for depth in DEPTHS for target in (0, 1)}
    if namespace != expected_namespace:
        raise RuntimeError("leaf rail namespace mismatch")
    total = 0
    for entry in rails:
        path = leaf_dir / entry["file"]
        expected_bytes = int(entry["events"]) * 8
        if entry["bytes"] != expected_bytes or path.stat().st_size != expected_bytes:
            raise RuntimeError(f"leaf rail byte mismatch: {path.name}")
        if file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"leaf rail SHA mismatch: {path.name}")
        total += int(entry["events"])
    if total != state["long_events"]:
        raise RuntimeError("leaf rail event sum mismatch")


def load_leaf(
    segment: dict[str, Any], summary_dir: Path
) -> tuple[dcl.StateDesc, dict[str, Any]]:
    state = json.loads((summary_dir / "state.json").read_text(encoding="utf-8"))
    scalar = {
        "schema": "GLIM4_A_HCTW_LOGICAL_STATE_V1",
        "logical_index": segment["logical_index"],
        "char_start": segment["char_start"],
        "char_end": segment["char_end"],
        "bit_start": segment["bit_start"],
        "bit_end": segment["bit_start"] + segment["bit_length"],
        "bit_length": segment["bit_length"],
        "long_events": segment["bit_length"] - 64,
        "short_events": segment["bit_length"] - 20,
        "ids_sha256": segment["ids_sha256"],
        "cache_sha256": CACHE_SHA256,
        "train_sha256": TRAIN_SHA256,
        "codes_sha256": CODES_SHA256,
        "lengths_sha256": LENGTHS_SHA256,
        "all_bit_raw_event_array_bytes": 0,
        "argsort_index_bytes": 0,
        "patricia_nodes": 0,
        "hash_probe_slots": 0,
        "dropped_events": 0,
    }
    for key, expected in scalar.items():
        if state.get(key) != expected:
            raise RuntimeError(f"logical state mismatch: {segment['logical_index']}:{key}")
    verify_rail_manifest(summary_dir, state)
    for name, entry in state.get("short_files", {}).items():
        path = summary_dir / name
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"leaf short file mismatch: {name}")
    if set(state.get("short_files", {})) != {"short_zero.npy", "short_one.npy"}:
        raise RuntimeError("leaf short namespace mismatch")
    desc = dcl.StateDesc(
        char_start=state["char_start"],
        char_end=state["char_end"],
        bit_start=state["bit_start"],
        bit_end=state["bit_end"],
        bit_length=state["bit_length"],
        head_value=state["head_value"],
        head_length=state["head_length"],
        tail_value=state["tail_value"],
        tail_length=state["tail_length"],
        global_zero=state["global_zero"],
        global_one=state["global_one"],
        cache_sha256=state["cache_sha256"],
        train_sha256=state["train_sha256"],
        codes_sha256=state["codes_sha256"],
        lengths_sha256=state["lengths_sha256"],
        leaf_dir=summary_dir,
        leaf_rows=None,
    )
    if desc.global_zero + desc.global_one != desc.bit_length:
        raise RuntimeError("leaf global conservation mismatch")
    return desc, state


def _merge_u32_size_impl(a_key, b_key):
    ai = 0
    bi = 0
    count = 0
    while ai < a_key.size and bi < b_key.size:
        if a_key[ai] < b_key[bi]:
            ai += 1
        elif b_key[bi] < a_key[ai]:
            bi += 1
        else:
            ai += 1
            bi += 1
        count += 1
    return count + (a_key.size - ai) + (b_key.size - bi)


def _merge_u32_fill_impl(a_key, a_zero, a_one, b_key, b_zero, b_one, out_key, out_zero, out_one):
    ai = 0
    bi = 0
    oi = 0
    while ai < a_key.size and bi < b_key.size:
        ka = a_key[ai]
        kb = b_key[bi]
        if ka < kb:
            out_key[oi] = ka
            out_zero[oi] = a_zero[ai]
            out_one[oi] = a_one[ai]
            ai += 1
        elif kb < ka:
            out_key[oi] = kb
            out_zero[oi] = b_zero[bi]
            out_one[oi] = b_one[bi]
            bi += 1
        else:
            out_key[oi] = ka
            out_zero[oi] = a_zero[ai] + b_zero[bi]
            out_one[oi] = a_one[ai] + b_one[bi]
            ai += 1
            bi += 1
        oi += 1
    while ai < a_key.size:
        out_key[oi] = a_key[ai]
        out_zero[oi] = a_zero[ai]
        out_one[oi] = a_one[ai]
        ai += 1
        oi += 1
    while bi < b_key.size:
        out_key[oi] = b_key[bi]
        out_zero[oi] = b_zero[bi]
        out_one[oi] = b_one[bi]
        bi += 1
        oi += 1
    return oi


def merge_u32(left: tuple[Any, Any, Any], right: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
    global _MERGE_U32_SIZE, _MERGE_U32_FILL
    if _MERGE_U32_SIZE is None:
        _MERGE_U32_SIZE = nb.njit(cache=True)(_merge_u32_size_impl)
        _MERGE_U32_FILL = nb.njit(cache=True)(_merge_u32_fill_impl)
    size = int(_MERGE_U32_SIZE(left[0], right[0]))
    out_key = np.empty(size, dtype=np.uint64)
    out_zero = np.empty(size, dtype=np.uint32)
    out_one = np.empty(size, dtype=np.uint32)
    written = int(_MERGE_U32_FILL(*left, *right, out_key, out_zero, out_one))
    if written != size:
        raise RuntimeError("leaf materialization size mismatch")
    return out_key, out_zero, out_one


def rail_counts(path: Path, target: int) -> tuple[Any, Any, Any] | None:
    events = path.stat().st_size // 8
    if events == 0:
        return None
    raw = np.memmap(path, dtype="<u8", mode="r", shape=(events,))
    if events > 1 and bool(np.any(raw[1:] < raw[:-1])):
        raise RuntimeError(f"unsorted HCTW rail: {path.name}")
    keys, counts64 = np.unique(raw, return_counts=True)
    if int(counts64.max(initial=0)) > np.iinfo(np.uint32).max:
        raise RuntimeError("leaf rail count u32 overflow")
    counts = np.ascontiguousarray(counts64, dtype=np.uint32)
    zero = np.zeros(len(keys), dtype=np.uint32)
    one = np.zeros(len(keys), dtype=np.uint32)
    if target == 0:
        zero[:] = counts
    else:
        one[:] = counts
    result = (np.ascontiguousarray(keys, dtype=np.uint64), zero, one)
    del raw, keys, counts64, counts
    return result


def materialize_leaf(leaf_dir: Path, state: dict[str, Any]) -> tuple[Any, Any, Any]:
    levels: list[tuple[Any, Any, Any] | None] = []
    for entry in sorted(state["rails"], key=lambda item: (item["depth"], item["target"])):
        item = rail_counts(leaf_dir / entry["file"], int(entry["target"]))
        if item is None:
            continue
        level = 0
        while True:
            if level == len(levels):
                levels.append(item)
                break
            if levels[level] is None:
                levels[level] = item
                break
            item = merge_u32(levels[level], item)
            levels[level] = None
            level += 1
    result: tuple[Any, Any, Any] | None = None
    for item in levels:
        if item is None:
            continue
        result = item if result is None else merge_u32(result, item)
    if result is None:
        result = (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
        )
    total = int(result[1].sum(dtype=np.uint64) + result[2].sum(dtype=np.uint64))
    if total != int(state["long_events"]):
        raise RuntimeError("materialized leaf conservation mismatch")
    if len(result[0]) > 1 and bool(np.any(result[0][1:] <= result[0][:-1])):
        raise RuntimeError("materialized leaf keys are not strictly increasing")
    for array in result:
        array.flags.writeable = False
    return result


class HctwLeafStream:
    """Re-runnable leaf iterator backed by verified depth-target rails.

    The first read lazily merges each rail into an in-memory exact count cache;
    later Catalan reads reuse that immutable cache.  No segment count file is
    written.
    """

    def __init__(self, desc: dcl.StateDesc):
        if desc.leaf_dir is None:
            raise RuntimeError("HCTW leaf stream without directory")
        self.leaf_dir = desc.leaf_dir
        self.state = json.loads((self.leaf_dir / "state.json").read_text(encoding="utf-8"))
        verify_rail_manifest(self.leaf_dir, self.state)
        self.cache_key = str(self.leaf_dir.resolve())
        self.arrays = None
        self.cursor = 0
        self.zero64 = np.empty(LEAF_BLOCK, dtype=np.uint64)
        self.one64 = np.empty(LEAF_BLOCK, dtype=np.uint64)

    def next_block(self):
        if self.arrays is None:
            cached = _LEAF_CACHE.get(self.cache_key)
            if cached is None:
                cached = materialize_leaf(self.leaf_dir, self.state)
                _LEAF_CACHE[self.cache_key] = cached
            self.arrays = cached
        keys, zero, one = self.arrays
        if self.cursor >= len(keys):
            return None
        stop = min(len(keys), self.cursor + LEAF_BLOCK)
        count = stop - self.cursor
        self.zero64[:count] = zero[self.cursor:stop]
        self.one64[:count] = one[self.cursor:stop]
        block = keys[self.cursor:stop], self.zero64[:count], self.one64[:count]
        self.cursor = stop
        return block

    def close(self) -> None:
        return


def patch_dcl_leaf_stream() -> None:
    dcl.LeafStream = HctwLeafStream
    dcl.SCHEMA = SCHEMA


def check_deadline(started_ns: int) -> None:
    elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000
    if elapsed > ELAPSED_GATE:
        raise TimeoutError("locked 60 second elapsed gate exceeded")


def rewrite_hctw_manifest(
    artifact: Path,
    segment_states: list[dict[str, Any]],
    catalan_hashes: dict[str, str],
) -> dict[str, Any]:
    path = artifact / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema"] = SCHEMA
    manifest["writer"] = {
        "name": "HCTW",
        "loop_order": "character_depth_then_target",
        "max_code_length": MAX_CODE_LENGTH,
        "segment_count_files": 0,
        "all_bit_raw_event_array_bytes": 0,
        "argsort_index_bytes": 0,
        "stripe_raw_key_bytes": sum(state["stripe_raw_key_bytes"] for state in segment_states),
    }
    manifest["configuration"].pop("event_cap", None)
    manifest["configuration"].pop("raw_external_event_bytes", None)
    manifest["configuration"].update({
        "logical_splits": list(LOGICAL_SPLITS),
        "character_depths": list(DEPTHS),
        "rail_targets": [0, 1],
    })
    manifest["segments"] = manifest.pop("chunks")
    manifest["logical_internal_compose"] = "none; each logical range is one HCTW leaf"
    manifest["catalan_state_sha256"] = catalan_hashes
    data = dcl.json_bytes(manifest)
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return {
        "manifest_sha256": file_sha256(path),
        "deployed_bytes": manifest["deployed_bytes"],
        "raw_array_bytes": manifest["raw_array_bytes"],
        "array_file_sha_exact": True,
    }


def runner_work(args: argparse.Namespace) -> dict[str, Any]:
    validate_locked_args(args)
    if args.run_root is None or args.started_ns is None:
        raise RuntimeError("runner private arguments missing")
    dcl.wait_for_job_gate()
    run_root = normalized(args.run_root)
    os.environ["NUMBA_CACHE_DIR"] = str(run_root / "numba_cache")
    load_heavy()
    patch_dcl_leaf_stream()
    _LEAF_CACHE.clear()
    staging = run_root / "staging"
    summaries = run_root / "summaries"
    artifact = run_root / "artifact"
    staging.mkdir()
    summaries.mkdir()
    temp_peak = dcl.tree_bytes(run_root) + FINAL_RESULT_WRITE_RESERVE

    def note_temp() -> None:
        nonlocal temp_peak
        temp_peak = max(temp_peak, dcl.tree_bytes(run_root) + FINAL_RESULT_WRITE_RESERVE)
        if temp_peak > TEMP_GATE:
            raise RuntimeError("simultaneous temp disk gate exceeded")

    source_report = verify_source_contracts()
    reference_report = dcl.verify_reference(normalized(args.reference), normalized(args.reference_result))
    check_deadline(args.started_ns)
    scalar_microaudit = scalar_hctw_microaudit()
    compose_microaudit = dcl.run_microaudit()
    static_audit = static_source_audit()
    check_deadline(args.started_ns)
    train_path, codes_path, lengths_path, chars = dcl.extract_locked_inputs(
        normalized(args.cache), staging
    )
    canonical_report = {
        "vocab": len(chars),
        "hangul": sum(dcl.is_hangul(character) for character in chars),
        "specials": sum(not dcl.is_hangul(character) for character in chars),
        "codes_sha256": dcl.raw_npy_sha256(codes_path, np.uint64, (1_817,)),
        "lengths_sha256": dcl.raw_npy_sha256(lengths_path, np.uint8, (1_817,)),
        "full_table_byte_exact": True,
    }
    note_temp()
    check_deadline(args.started_ns)
    segments, total_bits = partition_logical(train_path, lengths_path)
    dcl.write_json_once(staging / "partition.json", {
        "schema": "GLIM4_A_HCTW_PARTITION_V1",
        "total_bits": total_bits,
        "segments": segments,
    })
    note_temp()

    leaves: list[dcl.StateDesc] = []
    segment_states: list[dict[str, Any]] = []
    for segment in segments:
        summary_dir = summaries / f"logical_{segment['logical_index']:02d}"
        completed = subprocess.run(
            worker_command(args, segment, staging, summary_dir), cwd=ROOT, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"HCTW logical worker failed: {segment['logical_index']}:{completed.returncode}"
            )
        desc, state = load_leaf(segment, summary_dir)
        leaves.append(desc)
        segment_states.append(state)
        note_temp()
        check_deadline(args.started_ns)

    local_long = sum(state["long_events"] for state in segment_states)
    if local_long != total_bits - 64 * len(segment_states):
        raise RuntimeError("logical long event sum mismatch")
    if sum(state["short_events"] for state in segment_states) != total_bits - 20 * len(segment_states):
        raise RuntimeError("logical short event sum mismatch")
    raw_rail_bytes = sum(state["stripe_raw_key_bytes"] for state in segment_states)
    if raw_rail_bytes != local_long * 8:
        raise RuntimeError("raw rail byte accounting mismatch")
    if any(state["stripe_peak_events"] > 250_000 for state in segment_states):
        raise RuntimeError("character-bounded stripe invariant failed")

    merge_kernel = nb.njit(cache=True)(dcl._merge_fill_impl)
    trees = dcl.catalan_trees(leaves)
    catalan_reports: dict[str, dict[str, Any]] = {}
    chosen_desc = None
    chosen_short_zero = None
    chosen_short_one = None
    for name, desc in trees:
        keep = name == "(A+B)+(C+D)"
        report, short_zero, short_one = dcl.hash_state_desc(
            desc, merge_kernel, keep_short=keep
        )
        if report["long_event_sum"] != EXPECTED["long_events"]:
            raise RuntimeError(f"Catalan long conservation failed: {name}")
        if report["short_event_sum"] != EXPECTED["short_events"]:
            raise RuntimeError(f"Catalan short conservation failed: {name}")
        if report["global_event_sum"] != EXPECTED["train_bits"]:
            raise RuntimeError(f"Catalan global conservation failed: {name}")
        catalan_reports[name] = report
        if keep:
            chosen_desc = desc
            chosen_short_zero = short_zero
            chosen_short_one = short_one
        check_deadline(args.started_ns)
    hashes = {name: report["state_sha256"] for name, report in catalan_reports.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError("Catalan full-state SHA mismatch")
    if chosen_desc is None or chosen_short_zero is None or chosen_short_one is None:
        raise RuntimeError("chosen final Compose missing")
    chosen_report = catalan_reports["(A+B)+(C+D)"]
    dcl.verify_first_pass(chosen_report)
    check_deadline(args.started_ns)

    numba_cache = run_root / "numba_cache"
    if numba_cache.exists():
        shutil.rmtree(numba_cache)
    dcl.write_final_artifact(
        artifact,
        chosen_desc,
        merge_kernel,
        chosen_report,
        chosen_short_zero,
        chosen_short_one,
        codes_path,
        lengths_path,
        segment_states,
        hashes,
    )
    final_report = rewrite_hctw_manifest(artifact, segment_states, hashes)
    note_temp()
    check_deadline(args.started_ns)
    return {
        "schema": RESULT_SCHEMA,
        "verdict": "PASS_HCTW_TRUE_1M",
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "logical_splits": list(LOGICAL_SPLITS),
            "character_depths": len(DEPTHS),
            "seed": SEED,
            "cache_sha256": CACHE_SHA256,
            "train_sha256": TRAIN_SHA256,
            "codes_sha256": CODES_SHA256,
            "lengths_sha256": LENGTHS_SHA256,
        },
        "sources": source_report,
        "reference": reference_report,
        "canonical_compiler": canonical_report,
        "microaudit": {
            "scalar_hctw": scalar_microaudit,
            "dcl_compose": compose_microaudit,
            "static": static_audit,
        },
        "segments": segment_states,
        "catalan": catalan_reports,
        "final": final_report,
        "temp_peak_bytes_with_result_reserve": temp_peak,
        "stripe_raw_key_bytes": raw_rail_bytes,
        "all_bit_raw_event_array_bytes": 0,
        "argsort_index_bytes": 0,
        "dropped_events": 0,
        "gpu": 0,
        "elapsed_seconds": (time.perf_counter_ns() - args.started_ns) / 1_000_000_000,
        "code_sha256": file_sha256(Path(__file__).resolve()),
    }


def runner_main(args: argparse.Namespace) -> int:
    if args.run_root is None:
        raise RuntimeError("runner root missing")
    report_path = normalized(args.run_root) / "runner_report.json"
    try:
        report = runner_work(args)
        code = 0
    except BaseException as exc:
        report = {
            "schema": RESULT_SCHEMA,
            "verdict": "HCTW_TRUE_1M_CLOSED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": (
                (time.perf_counter_ns() - args.started_ns) / 1_000_000_000
                if args.started_ns is not None else None
            ),
            "code_sha256": file_sha256(Path(__file__).resolve()),
        }
        code = 1
    try:
        dcl.write_json_once(report_path, report)
    except BaseException:
        traceback.print_exc()
        return 2
    return code


def supervisor_main(args: argparse.Namespace) -> int:
    validate_locked_args(args)
    if sys.platform != "win32":
        raise RuntimeError("HCTW locked supervisor requires Windows")
    output = normalized(args.output)
    result_path = normalized(args.result)
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite HCTW output/result")
    for required in (
        normalized(args.cache), normalized(args.reference), normalized(args.reference_result),
        FIXED_DCL_SOURCE, FIXED_AUDIT, FIXED_PREREG,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    started_ns = time.perf_counter_ns()
    initial_io = dcl.process_io()
    run_root = output.parent / f"._hctw_{uuid.uuid4().hex}"
    run_root.mkdir(parents=False)
    kernel32 = None
    job = None
    event = None
    runner_report: dict[str, Any] = {}
    runner_exit = None
    timed_out = False
    job_report: dict[str, int] = {}
    supervisor_error: dict[str, str] | None = None
    process = None
    try:
        kernel32, job = dcl.create_memory_job()
        event, event_name = dcl.create_gate_event(kernel32)
        command = [
            str(FIXED_PYTHON), "-B", "-X", "utf8", str(Path(__file__).resolve()),
            *public_cli(args),
            "--runner",
            "--run-root", str(run_root),
            "--started-ns", str(started_ns),
        ]
        environment = os.environ.copy()
        environment["GLIM_DCL_JOB_EVENT"] = event_name
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["NUMBA_DISABLE_CUDA"] = "1"
        process = subprocess.Popen(command, cwd=ROOT, env=environment)
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateJobObject.restype = ctypes.c_int
        if not kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(int(process._handle))):
            error_code = ctypes.get_last_error()
            kernel32.SetEvent(event)
            process.terminate()
            process.wait(timeout=10)
            raise ctypes.WinError(error_code)
        if not kernel32.SetEvent(event):
            process.terminate()
            process.wait(timeout=10)
            raise ctypes.WinError(ctypes.get_last_error())
        while process.poll() is None:
            elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000
            if elapsed > ELAPSED_GATE:
                timed_out = True
                kernel32.TerminateJobObject(job, 124)
                break
            time.sleep(0.05)
        runner_exit = process.wait(timeout=10)
        job_report = dcl.query_memory_job(kernel32, job)
        report_path = run_root / "runner_report.json"
        if report_path.exists():
            runner_report = json.loads(report_path.read_text(encoding="utf-8"))
    except BaseException as exc:
        supervisor_error = {"type": type(exc).__name__, "message": str(exc)}
        if process is not None and process.poll() is None:
            try:
                if kernel32 is not None and job:
                    kernel32.TerminateJobObject(job, 125)
                else:
                    process.terminate()
                runner_exit = process.wait(timeout=10)
            except BaseException:
                pass
        if kernel32 is not None and job and not job_report:
            try:
                job_report = dcl.query_memory_job(kernel32, job)
            except BaseException:
                pass
        report_path = run_root / "runner_report.json"
        if report_path.exists():
            try:
                runner_report = json.loads(report_path.read_text(encoding="utf-8"))
            except BaseException:
                pass
    finally:
        if kernel32 is not None and event:
            kernel32.CloseHandle(event)

    supervisor_memory = dcl.process_memory()
    current_io = dcl.process_io()
    supervisor_write_delta = int(current_io.WriteTransferCount - initial_io.WriteTransferCount)
    job_write = int(job_report.get("write_transfer_bytes", 0))
    cumulative_write_upper = job_write + supervisor_write_delta + FINAL_RESULT_WRITE_RESERVE
    combined_peak = supervisor_memory["peak_working_set_bytes"] + int(
        job_report.get("peak_job_memory_bytes", PEAK_GATE)
    )
    runner_elapsed = runner_report.get("elapsed_seconds")
    temp_peak = runner_report.get("temp_peak_bytes_with_result_reserve")
    local_raw_expected = (EXPECTED["train_bits"] - 64 * 4) * 8
    gates = {
        "supervisor_error_none": supervisor_error is None,
        "runner_exit_zero": runner_exit == 0,
        "runner_pass": runner_report.get("verdict") == "PASS_HCTW_TRUE_1M",
        "not_timed_out": not timed_out,
        "elapsed_le_60s": isinstance(runner_elapsed, (int, float)) and runner_elapsed <= ELAPSED_GATE,
        "supervisor_peak_lt_64mib": supervisor_memory["peak_working_set_bytes"] < SUPERVISOR_PEAK_GATE,
        "job_peak_lt_448mib": int(job_report.get("peak_job_memory_bytes", JOB_MEMORY_LIMIT)) < JOB_MEMORY_LIMIT,
        "combined_conservative_peak_lt_512mib": combined_peak < PEAK_GATE,
        "temp_peak_le_448mib": isinstance(temp_peak, int) and temp_peak <= TEMP_GATE,
        "cumulative_write_upper_le_512mib": cumulative_write_upper <= WRITE_GATE,
        "stripe_raw_key_bytes_exact": runner_report.get("stripe_raw_key_bytes") == local_raw_expected,
        "all_bit_raw_event_array_bytes_zero": runner_report.get("all_bit_raw_event_array_bytes") == 0,
        "argsort_index_bytes_zero": runner_report.get("argsort_index_bytes") == 0,
        "dropped_events_zero": runner_report.get("dropped_events") == 0,
        "gpu_zero": runner_report.get("gpu") == 0,
    }
    passed = all(gates.values())
    artifact = run_root / "artifact"
    if passed:
        if not artifact.is_dir():
            raise RuntimeError("runner passed without artifact")
        artifact.replace(output)
    final_result = {
        "schema": RESULT_SCHEMA,
        "verdict": "PASS_HCTW_TRUE_1M" if passed else "HCTW_TRUE_1M_CLOSED",
        "gates": gates,
        "resource": {
            "supervisor": supervisor_memory,
            "job": job_report,
            "combined_conservative_peak_bytes": combined_peak,
            "supervisor_write_transfer_delta": supervisor_write_delta,
            "final_result_write_reserve": FINAL_RESULT_WRITE_RESERVE,
            "cumulative_write_upper_bytes": cumulative_write_upper,
            "temp_peak_bytes_with_result_reserve": temp_peak,
        },
        "runner_exit": runner_exit,
        "timed_out": timed_out,
        "supervisor_error": supervisor_error,
        "runner": runner_report,
        "code_sha256": file_sha256(Path(__file__).resolve()),
        "claim_boundary": (
            "Exact canonical-Hangul HCTW Writer/Compose engineering gate only; "
            "no predictor-quality or Transformer-win claim."
        ),
    }
    encoded = dcl.json_bytes(final_result)
    if len(encoded) > FINAL_RESULT_WRITE_RESERVE:
        raise RuntimeError("final result exceeds locked write reserve")
    dcl.write_json_once(result_path, final_result)
    if run_root.exists():
        shutil.rmtree(run_root)
    if kernel32 is not None and job:
        kernel32.CloseHandle(job)
    return 0 if passed else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.runner and args.worker:
        parser.error("runner and worker roles are mutually exclusive")
    if args.worker:
        return worker_main(args)
    if args.runner:
        return runner_main(args)
    if args.data_free_microaudit:
        validate_locked_args(args)
        print(json.dumps(data_free_microaudit(), ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    if args.natural:
        return supervisor_main(args)
    parser.error("choose --data-free-microaudit or --natural")
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        print(f"[HCTW] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
