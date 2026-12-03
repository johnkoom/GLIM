#!/usr/bin/env python3
"""GLIM4-A DCL V2: exact chunk writer and associative lazy composer.

The public process is a stdlib-only supervisor.  NumPy/Numba and all data work
run in a memory-limited Windows Job Object only after the supervisor has
assigned the runner to that job.  This file intentionally has no import side
effects and refuses every configuration outside the locked 1M preregistration.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_A_DCL_TRUE_1M_V2"
RESULT_SCHEMA = "GLIM4_A_DCL_TRUE_1M_V2_RESULT"

FIXED_PYTHON = (ROOT / ".python312" / "python.exe").resolve()
FIXED_CACHE = (ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz").resolve()
FIXED_REFERENCE = (ROOT / "GLIM4_A_DSW_TRUE_1M_20260830").resolve()
FIXED_REFERENCE_RESULT = (ROOT / "GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json").resolve()
FIXED_REFERENCE_SOURCE = (ROOT / "GLIM4_A_DSW_TRUE_1M.py").resolve()
FIXED_OUTPUT = (ROOT / "GLIM4_A_DCL_TRUE_1M_V2_20260831").resolve()
FIXED_RESULT = (ROOT / "GLIM4_A_DCL_TRUE_1M_V2_RESULT_20260831.json").resolve()

TRAIN_CHARS = 1_000_000
LOGICAL_SPLITS = (250_000, 500_000, 750_000)
EVENT_CAP = 3_000_000
BOUNDARY_ORDERS = (20, 64)
BOUNDARY_MAX_LEN = 65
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
REFERENCE_SOURCE_SHA256 = "ff121f91249f942b1f9b3fb15ac7ae09220afc2dbea43295709e47ff3930b4df"
REFERENCE_RESULT_SHA256 = "a7a5eb542c7b029ec2b38babac15534544090843dda5e490b7ac5698d0872aa7"
REFERENCE_MANIFEST_SHA256 = "db7dcb34dcffd01379949d624842de0ef9e02b6f3b28f9b9cf7220ca1c991e7b"

EXPECTED = {
    "train_bits": 20_535_265,
    "long_events": 20_535_201,
    "short_events": 20_535_245,
    "unique_rows": 5_458_669,
    "singletons": 3_184_324,
    "live_rows": 2_274_345,
    "overflow_rows": 0,
    "deployed_bytes": 35_698_557,
    "raw_array_bytes": 35_697_149,
}

REFERENCE_ARRAYS = {
    "keys": ("uint64", (2_274_345,), 18_194_888, "ef3b50a1d446d33baef1787fedc2f4ce854d9c250a8399b735d2ad99be5239b1"),
    "zero16": ("uint16", (2_274_345,), 4_548_818, "0cf7d98867f26b19a3fc1627f8a86d0529a04e4a2f05392a2662ba0c010f787f"),
    "one16": ("uint16", (2_274_345,), 4_548_818, "8263ddc2e7aa07f05cdcdf026186a3832ed35624be94ebbfcf0a8338ab7dbf41"),
    "overflow_positions": ("uint32", (0,), 128, "b3806cfdd39c236e0175fa1cdf64c61dd3fc252e9a16b4cc5215c222a26a5255"),
    "overflow_zero": ("uint32", (0,), 128, "b3806cfdd39c236e0175fa1cdf64c61dd3fc252e9a16b4cc5215c222a26a5255"),
    "overflow_one": ("uint32", (0,), 128, "b3806cfdd39c236e0175fa1cdf64c61dd3fc252e9a16b4cc5215c222a26a5255"),
    "short_zero": ("uint32", (1_048_576,), 4_194_432, "a6fa45a062f5fcef27735e7f3eb91fe16f2c6bcfef2cddd8739ad6230b0051a3"),
    "short_one": ("uint32", (1_048_576,), 4_194_432, "bb1f74ee7e0474564e3cb80a45ee47bb8dc16c8c4b98e1a41b7de8bd4be1393c"),
    "stats": ("int64", (6,), 176, "19ed16201d4c8ac72dbb2dd923a0e52816076004189d1dda5dfc04a51f9b5406"),
    "codes": ("uint64", (1_817,), 14_664, "3b1f43b281fa7bfd41dedcd1a7baa97624d1f0ab50f8a1de6110f3c5b2a20ea5"),
    "lengths": ("uint8", (1_817,), 1_945, "bd0a5aa3bbdf9d9302ee7ba8ab3f1de5c15649e1230e83b441e292b574422aef"),
}

ZIP_BUFFER = 1 << 20
HASH_BUFFER = 1 << 20
ROW_BLOCK = 4_096
MERGE_BLOCK = 4_096
ROW_DISK_BYTES = 16
NPY_BLOCK_ITEMS = 65_536

# Heavy modules are populated only inside the job-controlled runner/worker.
np = None
nb = None
encoder = None
ROW_DISK_DTYPE = None
CANON_ROW_DTYPE = None


def parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Locked GLIM4-A DCL V2 TRUE 1M exact smoke")
    parser.add_argument("--cache", type=Path, default=FIXED_CACHE)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--logical-splits", default=",".join(map(str, LOGICAL_SPLITS)))
    parser.add_argument("--event-cap", type=int, default=EVENT_CAP)
    parser.add_argument("--reference", type=Path, default=FIXED_REFERENCE)
    parser.add_argument("--reference-result", type=Path, default=FIXED_REFERENCE_RESULT)
    parser.add_argument("--boundary-orders", default=",".join(map(str, BOUNDARY_ORDERS)))
    parser.add_argument("--boundary-max-len", type=int, default=BOUNDARY_MAX_LEN)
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
    parser.add_argument("--chunk-index", type=int, help=hidden)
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
        "event_cap": args.event_cap == EVENT_CAP,
        "reference": normalized(args.reference) == FIXED_REFERENCE,
        "reference_result": normalized(args.reference_result) == FIXED_REFERENCE_RESULT,
        "boundary_orders": parse_ints(args.boundary_orders) == BOUNDARY_ORDERS,
        "boundary_max_len": args.boundary_max_len == BOUNDARY_MAX_LEN,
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
        "--cache", str(normalized(args.cache)),
        "--train-chars", str(args.train_chars),
        "--logical-splits", args.logical_splits,
        "--event-cap", str(args.event_cap),
        "--reference", str(normalized(args.reference)),
        "--reference-result", str(normalized(args.reference_result)),
        "--boundary-orders", args.boundary_orders,
        "--boundary-max-len", str(args.boundary_max_len),
        "--seed", str(args.seed),
        "--peak-bytes-gate", str(args.peak_bytes_gate),
        "--temp-bytes-gate", str(args.temp_bytes_gate),
        "--write-bytes-gate", str(args.write_bytes_gate),
        "--elapsed-gate", str(int(args.elapsed_gate)),
        "--output", str(normalized(args.output)),
        "--result", str(normalized(args.result)),
    ]


def file_sha256(path: Path, block_size: int = HASH_BUFFER) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_json_once(path: Path, payload: dict[str, Any]) -> int:
    data = json_bytes(payload)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return len(data)


def canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def tree_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for base, _, names in os.walk(root):
        for name in names:
            try:
                total += (Path(base) / name).stat().st_size
            except FileNotFoundError:
                pass
    return total


def readinto_exact(handle: Any, view: memoryview, label: str) -> None:
    cursor = 0
    while cursor < len(view):
        got = handle.readinto(view[cursor:])
        if not got:
            raise RuntimeError(f"truncated stream: {label}")
        cursor += int(got)


def load_heavy() -> None:
    global np, nb, encoder, ROW_DISK_DTYPE, CANON_ROW_DTYPE
    if np is not None:
        return
    import numpy as _np
    import numba as _nb
    import glim_encoder as _encoder

    np = _np
    nb = _nb
    encoder = _encoder
    ROW_DISK_DTYPE = np.dtype([("key", "<u8"), ("zero", "<u4"), ("one", "<u4")], align=False)
    CANON_ROW_DTYPE = np.dtype([("key", "<u8"), ("zero", "<u8"), ("one", "<u8")], align=False)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def encode_variable(character: str, special_id: int | None = None) -> str:
    if is_hangul(character):
        cho, jung, jong = encoder.decompose_syllable(character)
        cho_payload = encoder.get_consonant_bits(cho)
        jung_payload = encoder.get_vowel_bits(jung)
        jong_payload = encoder.get_consonant_bits(jong) if jong else ""
        return (
            "1"
            + encoder.int_to_bits(len(cho_payload), encoder.CHO_LEN_BITS) + cho_payload
            + encoder.int_to_bits(len(jung_payload), encoder.JUNG_LEN_BITS) + jung_payload
            + encoder.int_to_bits(len(jong_payload), encoder.JONG_LEN_BITS) + jong_payload
        )
    if special_id is None or not 1 <= special_id <= 15:
        raise ValueError("special id must fit nonzero 4-bit field")
    return "0" + encoder.int_to_bits(special_id, 4)


def decode_variable(bits: str, specials: dict[int, str]) -> str:
    if bits[0] == "0":
        return specials[int(bits[1:], 2)]
    cursor = 1
    cho_len_bits = bits[cursor:cursor + encoder.CHO_LEN_BITS]
    cho_len = int(cho_len_bits, 2)
    cursor += encoder.CHO_LEN_BITS
    cho_payload = bits[cursor:cursor + cho_len]
    cursor += cho_len
    jung_len_bits = bits[cursor:cursor + encoder.JUNG_LEN_BITS]
    jung_len = int(jung_len_bits, 2)
    cursor += encoder.JUNG_LEN_BITS
    jung_payload = bits[cursor:cursor + jung_len]
    cursor += jung_len
    jong_len_bits = bits[cursor:cursor + encoder.JONG_LEN_BITS]
    jong_len = int(jong_len_bits, 2)
    cursor += encoder.JONG_LEN_BITS
    jong_payload = bits[cursor:cursor + jong_len]
    cursor += jong_len
    if cursor != len(bits):
        raise ValueError("variable frame has trailing bits")
    fixed = (
        cho_len_bits + cho_payload.ljust(encoder.CHO_SLOT_BITS, "0")
        + jung_len_bits + jung_payload.ljust(encoder.JUNG_SLOT_BITS, "0")
        + jong_len_bits + jong_payload.ljust(encoder.JONG_SLOT_BITS, "0")
    )
    return encoder.decode_syllable(fixed)


def canonical_true_codewords(chars: list[str]) -> tuple[Any, Any, dict[str, Any]]:
    codes = np.zeros(len(chars), dtype=np.uint64)
    lengths = np.zeros(len(chars), dtype=np.uint8)
    specials: dict[int, str] = {}
    next_special = 1
    failures = 0
    for token, character in enumerate(chars):
        special_id = None
        if not is_hangul(character):
            special_id = next_special
            specials[next_special] = character
            next_special += 1
        bits = encode_variable(character, special_id)
        codes[token] = np.uint64(int(bits, 2))
        lengths[token] = np.uint8(len(bits))
        if decode_variable(bits, specials) != character:
            failures += 1
    pairs = np.stack((lengths.astype(np.uint64), codes), axis=1)
    return codes, lengths, {
        "vocab": len(chars),
        "hangul": int(sum(is_hangul(character) for character in chars)),
        "specials": len(specials),
        "unique_code_length_pairs": int(len(np.unique(pairs, axis=0))),
        "roundtrip_failures": failures,
        "minimum_bits": int(lengths.min()),
        "maximum_bits": int(lengths.max()),
    }


def raw_array_sha256(array: Any) -> str:
    view = np.ascontiguousarray(array).view(np.uint8)
    return hashlib.sha256(view).hexdigest()


def update_raw_u64(digest: Any, values: Any) -> None:
    flat = np.asarray(values)
    for start in range(0, flat.size, NPY_BLOCK_ITEMS):
        block = np.asarray(flat[start:start + NPY_BLOCK_ITEMS], dtype="<u8")
        digest.update(block.view(np.uint8))


def open_npy_stream(path: Path, dtype: Any, shape: tuple[int, ...]):
    dtype = np.dtype(dtype)
    handle = path.open("xb")
    header = {
        "descr": np.lib.format.dtype_to_descr(dtype),
        "fortran_order": False,
        "shape": shape,
    }
    np.lib.format.write_array_header_1_0(handle, header)
    return handle


def npy_header(handle: Any) -> tuple[tuple[int, ...], bool, Any]:
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(handle)
    raise RuntimeError(f"unsupported NPY version: {version}")


def iter_npy_u32(path: Path, expected_shape: tuple[int, ...]):
    with path.open("rb") as handle:
        shape, fortran, dtype = npy_header(handle)
        if shape != expected_shape or fortran or np.dtype(dtype) != np.dtype("uint32"):
            raise RuntimeError(f"NPY u32 contract mismatch: {path.name}")
        remaining = int(np.prod(shape, dtype=np.int64))
        buffer = bytearray(NPY_BLOCK_ITEMS * 4)
        while remaining:
            count = min(remaining, NPY_BLOCK_ITEMS)
            need = count * 4
            view = memoryview(buffer)[:need]
            readinto_exact(handle, view, path.name)
            yield np.frombuffer(view, dtype="<u4", count=count)
            remaining -= count
        if handle.read(1):
            raise RuntimeError(f"trailing NPY data: {path.name}")


def raw_npy_sha256(path: Path, expected_dtype: Any, expected_shape: tuple[int, ...]) -> str:
    dtype = np.dtype(expected_dtype)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        shape, fortran, actual_dtype = npy_header(handle)
        if shape != expected_shape or fortran or np.dtype(actual_dtype) != dtype:
            raise RuntimeError(f"NPY raw-hash contract mismatch: {path.name}")
        remaining = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        buffer = bytearray(HASH_BUFFER)
        while remaining:
            need = min(remaining, len(buffer))
            view = memoryview(buffer)[:need]
            readinto_exact(handle, view, path.name)
            digest.update(view)
            remaining -= need
        if handle.read(1):
            raise RuntimeError(f"trailing NPY data: {path.name}")
    return digest.hexdigest()


@dataclass(frozen=True)
class StateDesc:
    char_start: int
    char_end: int
    bit_start: int
    bit_end: int
    bit_length: int
    head_value: int
    head_length: int
    tail_value: int
    tail_length: int
    global_zero: int
    global_one: int
    cache_sha256: str
    train_sha256: str
    codes_sha256: str
    lengths_sha256: str
    leaf_dir: Path | None = None
    leaf_rows: int | None = None
    left: "StateDesc | None" = None
    right: "StateDesc | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.leaf_dir is not None


def capsule_bits(value: int, length: int) -> list[int]:
    return [int((value >> shift) & 1) for shift in range(length - 1, -1, -1)]


def take_prefix(value: int, length: int, count: int) -> tuple[int, int]:
    count = min(length, max(0, count))
    if count == 0:
        return 0, 0
    return value >> (length - count), count


def take_suffix(value: int, length: int, count: int) -> tuple[int, int]:
    count = min(length, max(0, count))
    if count == 0:
        return 0, 0
    return value & ((1 << count) - 1), count


def compose_desc(left: StateDesc, right: StateDesc) -> StateDesc:
    if left.char_end != right.char_start or left.bit_end != right.bit_start:
        raise RuntimeError("non-contiguous Compose operands")
    identities = (
        "cache_sha256", "train_sha256", "codes_sha256", "lengths_sha256",
    )
    if any(getattr(left, name) != getattr(right, name) for name in identities):
        raise RuntimeError("Compose identity mismatch")

    total = left.bit_length + right.bit_length
    head_len = min(64, total)
    if left.bit_length >= 64:
        head_value = left.head_value
    else:
        need = 64 - left.head_length
        prefix, prefix_len = take_prefix(right.head_value, right.head_length, need)
        head_value = (left.head_value << prefix_len) | prefix

    tail_len = min(64, total)
    if right.bit_length >= 64:
        tail_value = right.tail_value
    else:
        need = 64 - right.tail_length
        suffix, _ = take_suffix(left.tail_value, left.tail_length, need)
        tail_value = (suffix << right.tail_length) | right.tail_value

    return StateDesc(
        char_start=left.char_start,
        char_end=right.char_end,
        bit_start=left.bit_start,
        bit_end=right.bit_end,
        bit_length=total,
        head_value=int(head_value),
        head_length=head_len,
        tail_value=int(tail_value),
        tail_length=tail_len,
        global_zero=left.global_zero + right.global_zero,
        global_one=left.global_one + right.global_one,
        cache_sha256=left.cache_sha256,
        train_sha256=left.train_sha256,
        codes_sha256=left.codes_sha256,
        lengths_sha256=left.lengths_sha256,
        left=left,
        right=right,
    )


def boundary_counter(left: StateDesc, right: StateDesc, order: int) -> Counter[tuple[int, int]]:
    left_bits = capsule_bits(left.tail_value, left.tail_length)
    right_bits = capsule_bits(right.head_value, right.head_length)
    j0 = max(0, order - left.bit_length)
    j1 = min(order, right.bit_length)
    result: Counter[tuple[int, int]] = Counter()
    for j in range(j0, j1):
        needed = order - j
        history_bits = (left_bits[-needed:] if needed else []) + right_bits[:j]
        if len(history_bits) != order:
            raise RuntimeError("boundary history length mismatch")
        key = 0
        for bit in history_bits:
            key = (key << 1) | bit
        target = right_bits[j]
        result[(key, target)] += 1
    return result


def walk_leaves(desc: StateDesc) -> Iterable[StateDesc]:
    if desc.is_leaf:
        yield desc
        return
    if desc.left is None or desc.right is None:
        raise RuntimeError("invalid composite descriptor")
    yield from walk_leaves(desc.left)
    yield from walk_leaves(desc.right)


def walk_internal(desc: StateDesc) -> Iterable[StateDesc]:
    if desc.is_leaf:
        return
    if desc.left is None or desc.right is None:
        raise RuntimeError("invalid composite descriptor")
    yield from walk_internal(desc.left)
    yield from walk_internal(desc.right)
    yield desc


class LeafStream:
    def __init__(self, desc: StateDesc):
        if desc.leaf_dir is None:
            raise RuntimeError("leaf stream without directory")
        if desc.leaf_rows is None:
            state = json.loads((desc.leaf_dir / "state.json").read_text(encoding="utf-8"))
            self.remaining = int(state["unique_rows"])
        else:
            self.remaining = int(desc.leaf_rows)
        self.handle = (desc.leaf_dir / "long_rows.bin").open("rb")
        self.buffer = bytearray(ROW_BLOCK * ROW_DISK_BYTES)
        self.key64 = np.empty(ROW_BLOCK, dtype=np.uint64)
        self.zero64 = np.empty(ROW_BLOCK, dtype=np.uint64)
        self.one64 = np.empty(ROW_BLOCK, dtype=np.uint64)

    def next_block(self):
        if self.remaining == 0:
            return None
        count = min(self.remaining, ROW_BLOCK)
        need = count * ROW_DISK_BYTES
        view = memoryview(self.buffer)[:need]
        readinto_exact(self.handle, view, "long_rows.bin")
        rows = np.frombuffer(view, dtype=ROW_DISK_DTYPE, count=count)
        self.key64[:count] = rows["key"]
        self.zero64[:count] = rows["zero"]
        self.one64[:count] = rows["one"]
        self.remaining -= count
        if self.remaining == 0 and self.handle.read(1):
            raise RuntimeError("trailing long_rows.bin data")
        return self.key64[:count], self.zero64[:count], self.one64[:count]

    def close(self) -> None:
        self.handle.close()


class ArrayStream:
    def __init__(self, keys: Any, zero: Any, one: Any):
        self.keys = np.ascontiguousarray(keys, dtype=np.uint64)
        self.zero = np.ascontiguousarray(zero, dtype=np.uint64)
        self.one = np.ascontiguousarray(one, dtype=np.uint64)
        self.cursor = 0

    def next_block(self):
        if self.cursor >= len(self.keys):
            return None
        stop = min(len(self.keys), self.cursor + MERGE_BLOCK)
        result = self.keys[self.cursor:stop], self.zero[self.cursor:stop], self.one[self.cursor:stop]
        self.cursor = stop
        return result

    def close(self) -> None:
        return


def _merge_fill_impl(
    akey, azero, aone, apos,
    bkey, bzero, bone, bpos,
    out_key, out_zero, out_one, out_pos,
):
    while apos < akey.size and bpos < bkey.size and out_pos < out_key.size:
        ka = akey[apos]
        kb = bkey[bpos]
        if ka < kb:
            out_key[out_pos] = ka
            out_zero[out_pos] = azero[apos]
            out_one[out_pos] = aone[apos]
            apos += 1
        elif kb < ka:
            out_key[out_pos] = kb
            out_zero[out_pos] = bzero[bpos]
            out_one[out_pos] = bone[bpos]
            bpos += 1
        else:
            out_key[out_pos] = ka
            out_zero[out_pos] = azero[apos] + bzero[bpos]
            out_one[out_pos] = aone[apos] + bone[bpos]
            apos += 1
            bpos += 1
        out_pos += 1
    return apos, bpos, out_pos


class MergeStream:
    def __init__(self, left: Any, right: Any, kernel: Any):
        self.left = left
        self.right = right
        self.kernel = kernel
        self.a = None
        self.b = None
        self.ai = 0
        self.bi = 0
        self.a_done = False
        self.b_done = False
        self.out_key = np.empty(MERGE_BLOCK, dtype=np.uint64)
        self.out_zero = np.empty(MERGE_BLOCK, dtype=np.uint64)
        self.out_one = np.empty(MERGE_BLOCK, dtype=np.uint64)

    def _ensure_a(self) -> None:
        if self.a_done or (self.a is not None and self.ai < len(self.a[0])):
            return
        self.a = self.left.next_block()
        self.ai = 0
        if self.a is None:
            self.a_done = True

    def _ensure_b(self) -> None:
        if self.b_done or (self.b is not None and self.bi < len(self.b[0])):
            return
        self.b = self.right.next_block()
        self.bi = 0
        if self.b is None:
            self.b_done = True

    def next_block(self):
        out = 0
        while out < MERGE_BLOCK:
            self._ensure_a()
            self._ensure_b()
            if self.a_done and self.b_done:
                break
            if self.a_done:
                available = min(MERGE_BLOCK - out, len(self.b[0]) - self.bi)
                end = self.bi + available
                self.out_key[out:out + available] = self.b[0][self.bi:end]
                self.out_zero[out:out + available] = self.b[1][self.bi:end]
                self.out_one[out:out + available] = self.b[2][self.bi:end]
                self.bi = end
                out += available
                continue
            if self.b_done:
                available = min(MERGE_BLOCK - out, len(self.a[0]) - self.ai)
                end = self.ai + available
                self.out_key[out:out + available] = self.a[0][self.ai:end]
                self.out_zero[out:out + available] = self.a[1][self.ai:end]
                self.out_one[out:out + available] = self.a[2][self.ai:end]
                self.ai = end
                out += available
                continue
            self.ai, self.bi, out = self.kernel(
                self.a[0], self.a[1], self.a[2], self.ai,
                self.b[0], self.b[1], self.b[2], self.bi,
                self.out_key, self.out_zero, self.out_one, out,
            )
        if out == 0:
            return None
        return self.out_key[:out], self.out_zero[:out], self.out_one[:out]

    def close(self) -> None:
        self.left.close()
        self.right.close()


def boundary_arrays(left: StateDesc, right: StateDesc, order: int):
    counter = boundary_counter(left, right, order)
    merged: dict[int, list[int]] = {}
    for (key, target), count in counter.items():
        pair = merged.setdefault(key, [0, 0])
        pair[target] += count
    keys = sorted(merged)
    return (
        np.asarray(keys, dtype=np.uint64),
        np.asarray([merged[key][0] for key in keys], dtype=np.uint64),
        np.asarray([merged[key][1] for key in keys], dtype=np.uint64),
    )


def build_long_stream(desc: StateDesc, kernel: Any):
    if desc.is_leaf:
        return LeafStream(desc)
    if desc.left is None or desc.right is None:
        raise RuntimeError("composite stream lacks children")
    left_stream = build_long_stream(desc.left, kernel)
    right_stream = build_long_stream(desc.right, kernel)
    base = MergeStream(left_stream, right_stream, kernel)
    keys, zero, one = boundary_arrays(desc.left, desc.right, 64)
    return MergeStream(base, ArrayStream(keys, zero, one), kernel)


def state_header(desc: StateDesc) -> bytes:
    return canonical_json({
        "schema": "DCL_STATE_V2",
        "char_range": [desc.char_start, desc.char_end],
        "bit_range": [desc.bit_start, desc.bit_end],
        "bit_length": desc.bit_length,
        "head_value": desc.head_value,
        "head_length": desc.head_length,
        "tail_value": desc.tail_value,
        "tail_length": desc.tail_length,
    }) + b"\n"


def state_identity(desc: StateDesc) -> bytes:
    return canonical_json({
        "cache_sha256": desc.cache_sha256,
        "train_sha256": desc.train_sha256,
        "codes_sha256": desc.codes_sha256,
        "lengths_sha256": desc.lengths_sha256,
    }) + b"\n"


def update_canonical_rows(digest: Any, keys: Any, zero: Any, one: Any) -> None:
    count = len(keys)
    rows = np.empty(count, dtype=CANON_ROW_DTYPE)
    rows["key"] = keys
    rows["zero"] = zero
    rows["one"] = one
    digest.update(rows.view(np.uint8))


def add_short_file(target: Any, path: Path) -> None:
    cursor = 0
    for block in iter_npy_u32(path, (1 << 20,)):
        stop = cursor + len(block)
        target[cursor:stop] += block
        cursor = stop
    if cursor != target.size:
        raise RuntimeError("short table length mismatch")


def evaluate_short(desc: StateDesc) -> tuple[Any, Any]:
    zero = np.zeros(1 << 20, dtype=np.uint64)
    one = np.zeros(1 << 20, dtype=np.uint64)
    for leaf in walk_leaves(desc):
        if leaf.leaf_dir is None:
            raise RuntimeError("leaf without files")
        add_short_file(zero, leaf.leaf_dir / "short_zero.npy")
        add_short_file(one, leaf.leaf_dir / "short_one.npy")
    for node in walk_internal(desc):
        if node.left is None or node.right is None:
            raise RuntimeError("internal node without operands")
        for (key, target), count in boundary_counter(node.left, node.right, 20).items():
            if target == 0:
                zero[key] += count
            else:
                one[key] += count
    return zero, one


def hash_state_desc(desc: StateDesc, kernel: Any, keep_short: bool = False) -> tuple[dict[str, Any], Any, Any]:
    digest = hashlib.sha256()
    digest.update(state_header(desc))
    stream = build_long_stream(desc, kernel)
    unique = 0
    singleton = 0
    live = 0
    overflow = 0
    event_sum = 0
    prior_key = None
    try:
        while True:
            block = stream.next_block()
            if block is None:
                break
            keys, zero, one = block
            if len(keys):
                if prior_key is not None and int(keys[0]) <= prior_key:
                    raise RuntimeError("composed long rows not strictly increasing")
                if len(keys) > 1 and bool(np.any(keys[1:] <= keys[:-1])):
                    raise RuntimeError("composed long block not strictly increasing")
                prior_key = int(keys[-1])
            totals = zero + one
            if bool(np.any(totals == 0)):
                raise RuntimeError("zero-count composed row")
            unique += len(keys)
            singleton += int(np.count_nonzero(totals == 1))
            live_mask = totals >= 2
            live += int(np.count_nonzero(live_mask))
            overflow += int(np.count_nonzero((zero[live_mask] > 65_535) | (one[live_mask] > 65_535)))
            event_sum += int(totals.sum(dtype=np.uint64))
            update_canonical_rows(digest, keys, zero, one)
    finally:
        stream.close()

    short_zero, short_one = evaluate_short(desc)
    update_raw_u64(digest, short_zero)
    update_raw_u64(digest, short_one)
    digest.update(struct.pack("<QQ", desc.global_zero, desc.global_one))
    digest.update(state_identity(desc))
    short_sum = int(short_zero.sum(dtype=np.uint64) + short_one.sum(dtype=np.uint64))
    report = {
        "state_sha256": digest.hexdigest(),
        "unique_rows": unique,
        "singletons": singleton,
        "live_rows": live,
        "overflow_rows": overflow,
        "long_event_sum": event_sum,
        "short_event_sum": short_sum,
        "global_event_sum": desc.global_zero + desc.global_one,
    }
    if not keep_short:
        short_zero = None
        short_one = None
    return report, short_zero, short_one


def hash_physical_arrays(
    desc: StateDesc,
    keys: Any,
    zero: Any,
    one: Any,
    short_zero: Any,
    short_one: Any,
) -> str:
    digest = hashlib.sha256()
    digest.update(state_header(desc))
    for start in range(0, len(keys), MERGE_BLOCK):
        stop = min(len(keys), start + MERGE_BLOCK)
        update_canonical_rows(digest, keys[start:stop], zero[start:stop], one[start:stop])
    update_raw_u64(digest, short_zero)
    update_raw_u64(digest, short_one)
    digest.update(struct.pack("<QQ", desc.global_zero, desc.global_one))
    digest.update(state_identity(desc))
    return digest.hexdigest()


def micro_write(bits: tuple[int, ...]) -> dict[str, Any]:
    counts: dict[int, Counter[tuple[int, int]]] = {20: Counter(), 64: Counter()}
    for order in (20, 64):
        rolling = 0
        mask = (1 << order) - 1
        for index, bit in enumerate(bits):
            if index >= order:
                counts[order][(rolling, bit)] += 1
            rolling = ((rolling << 1) | bit) & mask
    head = bits[:64]
    tail = bits[-64:]
    head_value = 0
    tail_value = 0
    for bit in head:
        head_value = (head_value << 1) | bit
    for bit in tail:
        tail_value = (tail_value << 1) | bit
    return {
        "bits": len(bits),
        "head": (head_value, len(head)),
        "tail": (tail_value, len(tail)),
        "global": (bits.count(0), bits.count(1)),
        "counts": counts,
    }


def micro_compose(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_desc = StateDesc(
        0, 0, 0, left["bits"], left["bits"], left["head"][0], left["head"][1],
        left["tail"][0], left["tail"][1], left["global"][0], left["global"][1],
        "x", "x", "x", "x",
    )
    right_desc = StateDesc(
        0, 0, left["bits"], left["bits"] + right["bits"], right["bits"],
        right["head"][0], right["head"][1], right["tail"][0], right["tail"][1],
        right["global"][0], right["global"][1], "x", "x", "x", "x",
    )
    total = left["bits"] + right["bits"]
    if left["bits"] >= 64:
        head = left["head"]
    else:
        need = 64 - left["head"][1]
        prefix, plen = take_prefix(right["head"][0], right["head"][1], need)
        head = ((left["head"][0] << plen) | prefix, min(64, total))
    if right["bits"] >= 64:
        tail = right["tail"]
    else:
        need = 64 - right["tail"][1]
        suffix, _ = take_suffix(left["tail"][0], left["tail"][1], need)
        tail = ((suffix << right["tail"][1]) | right["tail"][0], min(64, total))
    counts: dict[int, Counter[tuple[int, int]]] = {}
    for order in (20, 64):
        counter = left["counts"][order] + right["counts"][order]
        counter.update(boundary_counter(left_desc, right_desc, order))
        counts[order] = counter
    return {
        "bits": total,
        "head": head,
        "tail": tail,
        "global": (left["global"][0] + right["global"][0], left["global"][1] + right["global"][1]),
        "counts": counts,
    }


def micro_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        left["bits"] == right["bits"]
        and left["head"] == right["head"]
        and left["tail"] == right["tail"]
        and left["global"] == right["global"]
        and left["counts"] == right["counts"]
    )


def patterned_bits(length: int, family: str, rng: Any) -> tuple[int, ...]:
    if family == "ZERO":
        return (0,) * length
    if family == "ONE":
        return (1,) * length
    if family == "ALT0":
        return tuple(index & 1 for index in range(length))
    if family == "ALT1":
        return tuple(1 - (index & 1) for index in range(length))
    if family == "RANDOM":
        return tuple(int(value) for value in rng.integers(0, 2, size=length, dtype=np.uint8))
    raise RuntimeError(f"unknown family: {family}")


def run_microaudit() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(MICRO_SEED))
    families = ("ZERO", "ONE", "ALT0", "ALT1", "RANDOM")
    two_cases = 0
    three_cases = 0
    for len_a in range(66):
        for len_b in range(66):
            for family in families:
                a = patterned_bits(len_a, family, rng)
                b = patterned_bits(len_b, family, rng)
                direct = micro_write(a + b)
                composed = micro_compose(micro_write(a), micro_write(b))
                if not micro_equal(direct, composed):
                    raise RuntimeError(f"2-segment microaudit failed: {len_a},{len_b},{family}")
                two_cases += 1
    boundary_lengths = (0, 1, 19, 20, 21, 63, 64, 65)
    for len_a in boundary_lengths:
        for len_b in boundary_lengths:
            for len_c in boundary_lengths:
                for family in families:
                    a = patterned_bits(len_a, family, rng)
                    b = patterned_bits(len_b, family, rng)
                    c = patterned_bits(len_c, family, rng)
                    direct = micro_write(a + b + c)
                    left = micro_compose(micro_compose(micro_write(a), micro_write(b)), micro_write(c))
                    right = micro_compose(micro_write(a), micro_compose(micro_write(b), micro_write(c)))
                    if not (micro_equal(direct, left) and micro_equal(direct, right)):
                        raise RuntimeError(f"3-segment microaudit failed: {len_a},{len_b},{len_c},{family}")
                    three_cases += 1
    for case in range(4_096):
        lengths = tuple(int(value) for value in rng.integers(0, 66, size=3))
        a, b, c = (patterned_bits(length, "RANDOM", rng) for length in lengths)
        direct = micro_write(a + b + c)
        left = micro_compose(micro_compose(micro_write(a), micro_write(b)), micro_write(c))
        right = micro_compose(micro_write(a), micro_compose(micro_write(b), micro_write(c)))
        if not (micro_equal(direct, left) and micro_equal(direct, right)):
            raise RuntimeError(f"random microaudit failed: {case},{lengths}")
        three_cases += 1
    return {
        "seed": MICRO_SEED,
        "two_segment_cases": two_cases,
        "three_segment_cases": three_cases,
        "orders": [20, 64],
        "pass": True,
    }


def _emit_chunk_impl(ids, codes, lengths, total_bits):
    events = total_bits - 64
    keys = np.empty(events, dtype=np.uint64)
    targets = np.empty(events, dtype=np.uint8)
    short_zero = np.zeros(1 << 20, dtype=np.uint32)
    short_one = np.zeros(1 << 20, dtype=np.uint32)
    rolling = np.uint64(0)
    head = np.uint64(0)
    bits_seen = 0
    event_index = 0
    global_zero = 0
    global_one = 0
    short_mask = np.uint64((1 << 20) - 1)
    for token_value in ids:
        token = int(token_value)
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 64:
                keys[event_index] = rolling
                targets[event_index] = bit
                event_index += 1
            if bits_seen >= 20:
                short = int(rolling & short_mask)
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            if bits_seen == 64:
                head = rolling
    if event_index != events or bits_seen != total_bits:
        raise RuntimeError("event emission length mismatch")
    return keys, targets, short_zero, short_one, global_zero, global_one, head, rolling


def write_long_rows(path: Path, keys: Any, zero: Any, one: Any) -> None:
    with path.open("xb") as handle:
        for start in range(0, len(keys), ROW_BLOCK):
            stop = min(len(keys), start + ROW_BLOCK)
            rows = np.empty(stop - start, dtype=ROW_DISK_DTYPE)
            rows["key"] = keys[start:stop]
            rows["zero"] = zero[start:stop]
            rows["one"] = one[start:stop]
            handle.write(rows.tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def worker_main(args: argparse.Namespace) -> int:
    validate_locked_args(args)
    required = (
        "run_root", "chunk_index", "logical_index", "char_start", "char_end",
        "bit_start", "bit_length", "train_stage", "codes_stage", "lengths_stage", "summary_dir",
    )
    if any(getattr(args, name) is None for name in required):
        raise RuntimeError("worker private arguments missing")
    load_heavy()
    started = time.perf_counter()
    summary_dir = normalized(args.summary_dir)
    building = summary_dir.with_name(summary_dir.name + ".building")
    if summary_dir.exists() or building.exists():
        raise FileExistsError("chunk summary already exists")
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
        bit_length = int(np.asarray(lengths[ids], dtype=np.int64).sum(dtype=np.int64))
        if bit_length != args.bit_length:
            raise RuntimeError("worker bit length mismatch")
        events = bit_length - 64
        if events < 0 or events > EVENT_CAP:
            raise RuntimeError("worker event cap violated")
        ids_sha = raw_array_sha256(ids)
        codes_sha = raw_array_sha256(codes)
        lengths_sha = raw_array_sha256(lengths)
        if codes_sha != CODES_SHA256 or lengths_sha != LENGTHS_SHA256:
            raise RuntimeError("worker code identity mismatch")

        emit = nb.njit(cache=True)(_emit_chunk_impl)
        keys, targets, short_zero, short_one, global_zero, global_one, head, tail = emit(
            ids, codes, lengths, bit_length,
        )
        order = np.argsort(keys, kind="quicksort")
        sorted_keys = keys[order]
        sorted_targets = targets[order]
        del keys, targets, order
        gc.collect()

        starts = np.empty(events, dtype=bool)
        starts[0] = True
        starts[1:] = sorted_keys[1:] != sorted_keys[:-1]
        run_starts = np.flatnonzero(starts)
        unique_keys = np.ascontiguousarray(sorted_keys[run_starts], dtype=np.uint64)
        ones64 = np.add.reduceat(sorted_targets, run_starts, dtype=np.uint64)
        run_ends = np.empty(run_starts.size, dtype=np.int64)
        run_ends[:-1] = run_starts[1:]
        run_ends[-1] = events
        totals = (run_ends - run_starts).astype(np.uint64)
        zeros64 = totals - ones64
        del sorted_keys, sorted_targets, starts, run_starts, run_ends
        gc.collect()
        if int(totals.sum(dtype=np.uint64)) != events:
            raise RuntimeError("worker long event conservation failed")
        if len(unique_keys) > 1 and bool(np.any(unique_keys[1:] <= unique_keys[:-1])):
            raise RuntimeError("worker keys not sorted unique")
        if int(max(zeros64.max(initial=0), ones64.max(initial=0))) > np.iinfo(np.uint32).max:
            raise RuntimeError("worker u32 count overflow")
        zero = np.ascontiguousarray(zeros64, dtype=np.uint32)
        one = np.ascontiguousarray(ones64, dtype=np.uint32)
        singletons = int(np.count_nonzero(totals == 1))
        del zeros64, ones64, totals
        gc.collect()
        if int(short_zero.sum(dtype=np.uint64) + short_one.sum(dtype=np.uint64)) != bit_length - 20:
            raise RuntimeError("worker short event conservation failed")
        if int(global_zero + global_one) != bit_length:
            raise RuntimeError("worker global event conservation failed")

        desc = StateDesc(
            char_start=args.char_start,
            char_end=args.char_end,
            bit_start=args.bit_start,
            bit_end=args.bit_start + bit_length,
            bit_length=bit_length,
            head_value=int(head),
            head_length=min(64, bit_length),
            tail_value=int(tail),
            tail_length=min(64, bit_length),
            global_zero=int(global_zero),
            global_one=int(global_one),
            cache_sha256=CACHE_SHA256,
            train_sha256=TRAIN_SHA256,
            codes_sha256=CODES_SHA256,
            lengths_sha256=LENGTHS_SHA256,
            leaf_dir=building,
            leaf_rows=int(len(unique_keys)),
        )
        pre_state_sha = hash_physical_arrays(desc, unique_keys, zero, one, short_zero, short_one)
        write_long_rows(building / "long_rows.bin", unique_keys, zero, one)
        np.save(building / "short_zero.npy", short_zero, allow_pickle=False)
        np.save(building / "short_one.npy", short_one, allow_pickle=False)
        post_report, _, _ = hash_state_desc(desc, kernel=None, keep_short=False)
        if pre_state_sha != post_report["state_sha256"]:
            raise RuntimeError("worker serialize state hash mismatch")
        if post_report["unique_rows"] != len(unique_keys) or post_report["singletons"] != singletons:
            raise RuntimeError("worker serialized row/singleton mismatch")
        if post_report["long_event_sum"] != events:
            raise RuntimeError("worker serialized long conservation mismatch")
        if post_report["short_event_sum"] != bit_length - 20:
            raise RuntimeError("worker serialized short conservation mismatch")
        if post_report["global_event_sum"] != bit_length:
            raise RuntimeError("worker serialized global conservation mismatch")
        files = {
            name: {
                "bytes": int((building / name).stat().st_size),
                "sha256": file_sha256(building / name),
            }
            for name in ("long_rows.bin", "short_zero.npy", "short_one.npy")
        }
        state = {
            "schema": "GLIM4_A_DCL_PHYSICAL_STATE_V2",
            "chunk_index": args.chunk_index,
            "logical_index": args.logical_index,
            "char_start": args.char_start,
            "char_end": args.char_end,
            "bit_start": args.bit_start,
            "bit_end": args.bit_start + bit_length,
            "bit_length": bit_length,
            "long_events": events,
            "short_events": bit_length - 20,
            "unique_rows": int(len(unique_keys)),
            "singletons_before_serialize": singletons,
            "singletons_after_serialize": post_report["singletons"],
            "head_value": int(head),
            "head_length": min(64, bit_length),
            "tail_value": int(tail),
            "tail_length": min(64, bit_length),
            "global_zero": int(global_zero),
            "global_one": int(global_one),
            "ids_sha256": ids_sha,
            "cache_sha256": CACHE_SHA256,
            "train_sha256": TRAIN_SHA256,
            "codes_sha256": codes_sha,
            "lengths_sha256": lengths_sha,
            "pre_state_sha256": pre_state_sha,
            "post_state_sha256": post_report["state_sha256"],
            "files": files,
            "raw_external_event_bytes": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_json_once(building / "state.json", state)
        building.replace(summary_dir)
        print(f"[DCL-V2 worker] chunk={args.chunk_index} rows={len(unique_keys):,}", flush=True)
        return 0
    except BaseException:
        if building.exists():
            shutil.rmtree(building, ignore_errors=True)
        raise


def verify_reference(reference: Path, reference_result: Path) -> dict[str, Any]:
    if file_sha256(FIXED_REFERENCE_SOURCE) != REFERENCE_SOURCE_SHA256:
        raise RuntimeError("reference source SHA mismatch")
    if file_sha256(reference_result) != REFERENCE_RESULT_SHA256:
        raise RuntimeError("reference result SHA mismatch")
    manifest_path = reference / "manifest.json"
    if file_sha256(manifest_path) != REFERENCE_MANIFEST_SHA256:
        raise RuntimeError("reference manifest SHA mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = json.loads(reference_result.read_text(encoding="utf-8"))
    if result.get("verdict") != "PASS_DSW_TRUE_1M":
        raise RuntimeError("reference verdict mismatch")
    for name, (dtype, shape, file_bytes, file_hash) in REFERENCE_ARRAYS.items():
        entry = manifest["arrays"].get(name)
        if entry is None:
            raise RuntimeError(f"reference array missing: {name}")
        expected = {
            "dtype": dtype,
            "shape": list(shape),
            "file_bytes": file_bytes,
            "file_sha256": file_hash,
        }
        if any(entry.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"reference manifest entry mismatch: {name}")
        if file_sha256(reference / entry["file"]) != file_hash:
            raise RuntimeError(f"reference array file SHA mismatch: {name}")
    if manifest.get("deployed_bytes") != EXPECTED["deployed_bytes"]:
        raise RuntimeError("reference deployed bytes mismatch")
    if manifest.get("raw_array_bytes") != EXPECTED["raw_array_bytes"]:
        raise RuntimeError("reference raw bytes mismatch")
    return {
        "source_sha256": REFERENCE_SOURCE_SHA256,
        "result_sha256": REFERENCE_RESULT_SHA256,
        "manifest_sha256": REFERENCE_MANIFEST_SHA256,
        "arrays_verified": len(REFERENCE_ARRAYS),
    }


def extract_locked_inputs(cache: Path, staging: Path) -> tuple[Path, Path, Path, list[str]]:
    if file_sha256(cache) != CACHE_SHA256:
        raise RuntimeError("cache SHA mismatch")
    train_path = staging / "train1m.npy"
    codes_path = staging / "codes.npy"
    lengths_path = staging / "lengths.npy"
    with zipfile.ZipFile(cache, "r") as archive:
        if set(archive.namelist()) != {"train.npy", "val.npy", "chars.npy"}:
            raise RuntimeError("cache member set mismatch")
        with archive.open("train.npy", "r") as source:
            shape, fortran, dtype = npy_header(source)
            if shape != (100_000_000,) or fortran or np.dtype(dtype) != np.dtype("int32"):
                raise RuntimeError("cache train header mismatch")
            digest = hashlib.sha256()
            remaining = TRAIN_CHARS * 4
            buffer = bytearray(ZIP_BUFFER)
            with open_npy_stream(train_path, np.dtype("int32"), (TRAIN_CHARS,)) as target:
                while remaining:
                    need = min(remaining, len(buffer))
                    view = memoryview(buffer)[:need]
                    readinto_exact(source, view, "cache train prefix")
                    digest.update(view)
                    target.write(view)
                    remaining -= need
                target.flush()
                os.fsync(target.fileno())
            if digest.hexdigest() != TRAIN_SHA256:
                raise RuntimeError("cache train prefix raw SHA mismatch")
        if raw_npy_sha256(train_path, np.int32, (TRAIN_CHARS,)) != TRAIN_SHA256:
            raise RuntimeError("staged train raw SHA mismatch")
        with archive.open("chars.npy", "r") as source:
            payload = source.read(ZIP_BUFFER)
            if len(payload) >= ZIP_BUFFER or source.read(1):
                raise RuntimeError("chars member exceeds locked buffer")
        chars_array = np.load(io.BytesIO(payload), allow_pickle=True)
        chars = [str(value) for value in chars_array.tolist()]
    if len(chars) != 1_817:
        raise RuntimeError("character vocabulary size mismatch")
    codes, lengths, audit = canonical_true_codewords(chars)
    if audit["roundtrip_failures"] != 0 or audit["minimum_bits"] != 5 or audit["maximum_bits"] != 49:
        raise RuntimeError("canonical code audit mismatch")
    if raw_array_sha256(codes) != CODES_SHA256 or raw_array_sha256(lengths) != LENGTHS_SHA256:
        raise RuntimeError("canonical code SHA mismatch")
    np.save(codes_path, np.ascontiguousarray(codes, dtype=np.uint64), allow_pickle=False)
    np.save(lengths_path, np.ascontiguousarray(lengths, dtype=np.uint8), allow_pickle=False)
    if train_path.stat().st_size != 4_000_128:
        raise RuntimeError("train staging file size mismatch")
    return train_path, codes_path, lengths_path, chars


def partition_chunks(train_path: Path, lengths_path: Path) -> tuple[list[dict[str, Any]], int]:
    train = np.load(train_path, mmap_mode="r", allow_pickle=False)
    lengths = np.load(lengths_path, mmap_mode="r", allow_pickle=False)
    if train.shape != (TRAIN_CHARS,) or train.dtype != np.int32:
        raise RuntimeError("staged train contract mismatch")
    if lengths.shape != (1_817,) or lengths.dtype != np.uint8:
        raise RuntimeError("staged lengths contract mismatch")
    logical_bounds = (0,) + LOGICAL_SPLITS + (TRAIN_CHARS,)
    chunks: list[dict[str, Any]] = []
    bit_cursor = 0
    for logical_index in range(4):
        logical_start = logical_bounds[logical_index]
        logical_end = logical_bounds[logical_index + 1]
        chunk_start = logical_start
        chunk_bits = 0
        for char_index in range(logical_start, logical_end):
            token = int(train[char_index])
            if token < 0 or token >= len(lengths):
                raise RuntimeError("staged token out of range")
            code_bits = int(lengths[token])
            if chunk_bits and chunk_bits + code_bits > EVENT_CAP + 64:
                chunks.append({
                    "chunk_index": len(chunks),
                    "logical_index": logical_index,
                    "char_start": chunk_start,
                    "char_end": char_index,
                    "bit_start": bit_cursor,
                    "bit_length": chunk_bits,
                    "long_events": chunk_bits - 64,
                    "ids_sha256": raw_array_sha256(train[chunk_start:char_index]),
                })
                bit_cursor += chunk_bits
                chunk_start = char_index
                chunk_bits = 0
            chunk_bits += code_bits
        if chunk_start >= logical_end:
            raise RuntimeError("empty final logical chunk")
        chunks.append({
            "chunk_index": len(chunks),
            "logical_index": logical_index,
            "char_start": chunk_start,
            "char_end": logical_end,
            "bit_start": bit_cursor,
            "bit_length": chunk_bits,
            "long_events": chunk_bits - 64,
            "ids_sha256": raw_array_sha256(train[chunk_start:logical_end]),
        })
        bit_cursor += chunk_bits
    del train, lengths
    gc.collect()
    if len(chunks) > 10:
        raise RuntimeError("physical chunk count bound violated")
    if bit_cursor != EXPECTED["train_bits"]:
        raise RuntimeError("total train bits mismatch")
    prior_char = 0
    prior_bit = 0
    for chunk in chunks:
        if chunk["char_start"] != prior_char or chunk["bit_start"] != prior_bit:
            raise RuntimeError("physical range gap/overlap")
        if chunk["long_events"] < 0 or chunk["long_events"] > EVENT_CAP:
            raise RuntimeError("physical event cap mismatch")
        logical_start = (0,) + LOGICAL_SPLITS
        logical_end = LOGICAL_SPLITS + (TRAIN_CHARS,)
        index = chunk["logical_index"]
        if chunk["char_start"] < logical_start[index] or chunk["char_end"] > logical_end[index]:
            raise RuntimeError("physical chunk crosses logical boundary")
        prior_char = chunk["char_end"]
        prior_bit += chunk["bit_length"]
    if prior_char != TRAIN_CHARS or prior_bit != EXPECTED["train_bits"]:
        raise RuntimeError("physical ranges do not cover input")
    return chunks, bit_cursor


def worker_command(args: argparse.Namespace, chunk: dict[str, Any], staging: Path, summary_dir: Path) -> list[str]:
    return [
        str(FIXED_PYTHON), "-B", "-X", "utf8", str(Path(__file__).resolve()),
        *public_cli(args),
        "--worker",
        "--run-root", str(normalized(args.run_root)),
        "--chunk-index", str(chunk["chunk_index"]),
        "--logical-index", str(chunk["logical_index"]),
        "--char-start", str(chunk["char_start"]),
        "--char-end", str(chunk["char_end"]),
        "--bit-start", str(chunk["bit_start"]),
        "--bit-length", str(chunk["bit_length"]),
        "--train-stage", str(staging / "train1m.npy"),
        "--codes-stage", str(staging / "codes.npy"),
        "--lengths-stage", str(staging / "lengths.npy"),
        "--summary-dir", str(summary_dir),
    ]


def load_leaf(chunk: dict[str, Any], summary_dir: Path) -> tuple[StateDesc, dict[str, Any]]:
    state_path = summary_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    scalar_checks = {
        "schema": "GLIM4_A_DCL_PHYSICAL_STATE_V2",
        "chunk_index": chunk["chunk_index"],
        "logical_index": chunk["logical_index"],
        "char_start": chunk["char_start"],
        "char_end": chunk["char_end"],
        "bit_start": chunk["bit_start"],
        "bit_end": chunk["bit_start"] + chunk["bit_length"],
        "bit_length": chunk["bit_length"],
        "long_events": chunk["bit_length"] - 64,
        "short_events": chunk["bit_length"] - 20,
        "ids_sha256": chunk["ids_sha256"],
        "cache_sha256": CACHE_SHA256,
        "train_sha256": TRAIN_SHA256,
        "codes_sha256": CODES_SHA256,
        "lengths_sha256": LENGTHS_SHA256,
        "raw_external_event_bytes": 0,
    }
    for key, expected in scalar_checks.items():
        if state.get(key) != expected:
            raise RuntimeError(f"chunk state mismatch: {chunk['chunk_index']}:{key}")
    if state["pre_state_sha256"] != state["post_state_sha256"]:
        raise RuntimeError("chunk pre/post state SHA mismatch")
    if state["singletons_before_serialize"] != state["singletons_after_serialize"]:
        raise RuntimeError("chunk singleton serialization mismatch")
    if state["unique_rows"] < state["singletons_after_serialize"]:
        raise RuntimeError("chunk singleton count impossible")
    if set(state.get("files", {})) != {"long_rows.bin", "short_zero.npy", "short_one.npy"}:
        raise RuntimeError("chunk file set mismatch")
    for name, entry in state["files"].items():
        path = summary_dir / name
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise RuntimeError(f"chunk file verification failed: {name}")
    if state["files"]["long_rows.bin"]["bytes"] != state["unique_rows"] * ROW_DISK_BYTES:
        raise RuntimeError("chunk row file size mismatch")
    desc = StateDesc(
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
        leaf_rows=state["unique_rows"],
    )
    if desc.global_zero + desc.global_one != desc.bit_length:
        raise RuntimeError("chunk global conservation mismatch")
    return desc, state


def fold_descriptors(items: list[StateDesc]) -> StateDesc:
    if not items:
        raise RuntimeError("empty descriptor fold")
    result = items[0]
    for item in items[1:]:
        result = compose_desc(result, item)
    return result


def catalan_trees(logical: list[StateDesc]) -> list[tuple[str, StateDesc]]:
    if len(logical) != 4:
        raise RuntimeError("expected four logical descriptors")
    a, b, c, d = logical
    return [
        ("((A+B)+C)+D", compose_desc(compose_desc(compose_desc(a, b), c), d)),
        ("(A+(B+C))+D", compose_desc(compose_desc(a, compose_desc(b, c)), d)),
        ("A+((B+C)+D)", compose_desc(a, compose_desc(compose_desc(b, c), d))),
        ("A+(B+(C+D))", compose_desc(a, compose_desc(b, compose_desc(c, d)))),
        ("(A+B)+(C+D)", compose_desc(compose_desc(a, b), compose_desc(c, d))),
    ]


def projected_npy_bytes(dtype: Any, shape: tuple[int, ...]) -> int:
    probe = io.BytesIO()
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": shape,
    }
    np.lib.format.write_array_header_1_0(probe, header)
    return len(probe.getvalue()) + int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize


def verify_first_pass(report: dict[str, Any]) -> dict[str, int]:
    expected_map = {
        "unique_rows": EXPECTED["unique_rows"],
        "singletons": EXPECTED["singletons"],
        "live_rows": EXPECTED["live_rows"],
        "overflow_rows": EXPECTED["overflow_rows"],
        "long_event_sum": EXPECTED["long_events"],
        "short_event_sum": EXPECTED["short_events"],
        "global_event_sum": EXPECTED["train_bits"],
    }
    for key, expected in expected_map.items():
        if report.get(key) != expected:
            raise RuntimeError(f"first-pass reference cardinality mismatch: {key}")
    shapes = {
        "keys": (EXPECTED["live_rows"],),
        "zero16": (EXPECTED["live_rows"],),
        "one16": (EXPECTED["live_rows"],),
        "overflow_positions": (EXPECTED["overflow_rows"],),
        "overflow_zero": (EXPECTED["overflow_rows"],),
        "overflow_one": (EXPECTED["overflow_rows"],),
        "short_zero": (1 << 20,),
        "short_one": (1 << 20,),
        "stats": (6,),
        "codes": (1_817,),
        "lengths": (1_817,),
    }
    dtypes = {
        "keys": np.uint64,
        "zero16": np.uint16,
        "one16": np.uint16,
        "overflow_positions": np.uint32,
        "overflow_zero": np.uint32,
        "overflow_one": np.uint32,
        "short_zero": np.uint32,
        "short_one": np.uint32,
        "stats": np.int64,
        "codes": np.uint64,
        "lengths": np.uint8,
    }
    file_sizes = {name: projected_npy_bytes(dtypes[name], shapes[name]) for name in shapes}
    if sum(file_sizes.values()) != EXPECTED["deployed_bytes"]:
        raise RuntimeError("projected deployed bytes mismatch")
    raw_bytes = sum(int(np.prod(shapes[name], dtype=np.int64)) * np.dtype(dtypes[name]).itemsize for name in shapes)
    if raw_bytes != EXPECTED["raw_array_bytes"]:
        raise RuntimeError("projected raw array bytes mismatch")
    return file_sizes


def flush_close(handles: Iterable[Any]) -> None:
    first_error: BaseException | None = None
    for handle in handles:
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        finally:
            try:
                handle.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def write_final_artifact(
    artifact: Path,
    desc: StateDesc,
    kernel: Any,
    first_pass: dict[str, Any],
    short_zero: Any,
    short_one: Any,
    codes_path: Path,
    lengths_path: Path,
    chunk_records: list[dict[str, Any]],
    catalan_hashes: dict[str, str],
) -> dict[str, Any]:
    if artifact.exists():
        raise FileExistsError("artifact staging already exists")
    file_sizes = verify_first_pass(first_pass)
    artifact.mkdir(parents=True)
    handles = {
        "keys": open_npy_stream(artifact / "keys.npy", np.uint64, (EXPECTED["live_rows"],)),
        "zero16": open_npy_stream(artifact / "zero16.npy", np.uint16, (EXPECTED["live_rows"],)),
        "one16": open_npy_stream(artifact / "one16.npy", np.uint16, (EXPECTED["live_rows"],)),
        "overflow_positions": open_npy_stream(artifact / "overflow_positions.npy", np.uint32, (0,)),
        "overflow_zero": open_npy_stream(artifact / "overflow_zero.npy", np.uint32, (0,)),
        "overflow_one": open_npy_stream(artifact / "overflow_one.npy", np.uint32, (0,)),
    }
    stream = build_long_stream(desc, kernel)
    live_cursor = 0
    try:
        while True:
            block = stream.next_block()
            if block is None:
                break
            keys, zero, one = block
            totals = zero + one
            mask = totals >= 2
            if not bool(np.any(mask)):
                continue
            live_keys = np.ascontiguousarray(keys[mask], dtype="<u8")
            live_zero = np.ascontiguousarray(zero[mask], dtype=np.uint64)
            live_one = np.ascontiguousarray(one[mask], dtype=np.uint64)
            overflow = (live_zero > 65_535) | (live_one > 65_535)
            if bool(np.any(overflow)):
                raise RuntimeError("unexpected 1M overflow in final pass")
            zero16 = np.minimum(live_zero, 65_535).astype("<u2")
            one16 = np.minimum(live_one, 65_535).astype("<u2")
            handles["keys"].write(live_keys.tobytes(order="C"))
            handles["zero16"].write(zero16.tobytes(order="C"))
            handles["one16"].write(one16.tobytes(order="C"))
            live_cursor += len(live_keys)
    finally:
        stream.close()
        flush_close(handles.values())
    if live_cursor != EXPECTED["live_rows"]:
        raise RuntimeError("final live row count mismatch")

    if int(short_zero.max(initial=0)) > np.iinfo(np.uint32).max:
        raise RuntimeError("short_zero u32 overflow")
    if int(short_one.max(initial=0)) > np.iinfo(np.uint32).max:
        raise RuntimeError("short_one u32 overflow")
    short_zero32 = np.ascontiguousarray(short_zero, dtype=np.uint32)
    short_one32 = np.ascontiguousarray(short_one, dtype=np.uint32)
    np.save(artifact / "short_zero.npy", short_zero32, allow_pickle=False)
    np.save(artifact / "short_one.npy", short_one32, allow_pickle=False)
    stats = np.asarray([
        EXPECTED["unique_rows"],
        EXPECTED["long_events"] - EXPECTED["unique_rows"],
        0,
        desc.global_zero,
        desc.global_one,
        desc.bit_length,
    ], dtype=np.int64)
    np.save(artifact / "stats.npy", stats, allow_pickle=False)
    codes = np.load(codes_path, allow_pickle=False)
    lengths = np.load(lengths_path, allow_pickle=False)
    np.save(artifact / "codes.npy", np.ascontiguousarray(codes, dtype=np.uint64), allow_pickle=False)
    np.save(artifact / "lengths.npy", np.ascontiguousarray(lengths, dtype=np.uint8), allow_pickle=False)

    entries: dict[str, Any] = {}
    deployed = 0
    raw = 0
    for name, (dtype, shape, expected_file_bytes, expected_hash) in REFERENCE_ARRAYS.items():
        path = artifact / f"{name}.npy"
        actual_hash = file_sha256(path)
        actual_bytes = path.stat().st_size
        if actual_bytes != file_sizes[name] or actual_bytes != expected_file_bytes:
            raise RuntimeError(f"final array file size mismatch: {name}")
        if actual_hash != expected_hash:
            raise RuntimeError(f"final array file SHA mismatch: {name}")
        array_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        entries[name] = {
            "file": path.name,
            "dtype": dtype,
            "shape": list(shape),
            "array_bytes": array_bytes,
            "file_bytes": actual_bytes,
            "file_sha256": actual_hash,
        }
        deployed += actual_bytes
        raw += array_bytes
    if deployed != EXPECTED["deployed_bytes"] or raw != EXPECTED["raw_array_bytes"]:
        raise RuntimeError("final deployment accounting mismatch")
    manifest = {
        "schema": SCHEMA,
        "arm": "TRUE",
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "logical_splits": list(LOGICAL_SPLITS),
            "event_cap": EVENT_CAP,
            "seed": SEED,
            "cache_sha256": CACHE_SHA256,
            "train_sha256": TRAIN_SHA256,
            "codes_sha256": CODES_SHA256,
            "lengths_sha256": LENGTHS_SHA256,
            "raw_external_event_bytes": 0,
        },
        "chunks": chunk_records,
        "logical_internal_compose": "ordered left fold of physical chunks",
        "final_compose_tree": "(A+B)+(C+D)",
        "catalan_state_sha256": catalan_hashes,
        "arrays": entries,
        "deployed_bytes": deployed,
        "raw_array_bytes": raw,
        "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
    }
    write_json_once(artifact / "manifest.json", manifest)
    return {
        "manifest_sha256": file_sha256(artifact / "manifest.json"),
        "deployed_bytes": deployed,
        "raw_array_bytes": raw,
        "array_file_sha_exact": True,
    }


def check_deadline(started_ns: int) -> None:
    elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000
    if elapsed > ELAPSED_GATE:
        raise TimeoutError("locked 60 second elapsed gate exceeded")


def wait_for_job_gate() -> None:
    if sys.platform != "win32":
        raise RuntimeError("DCL V2 locked runner requires Windows")
    name = os.environ.get("GLIM_DCL_JOB_EVENT")
    if not name:
        raise RuntimeError("job assignment gate missing")
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.OpenEventW.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    event = kernel32.OpenEventW(0x00100000, False, name)  # SYNCHRONIZE
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        status = kernel32.WaitForSingleObject(event, 30_000)
        if status != 0:
            raise RuntimeError(f"job assignment gate wait failed: {status}")
    finally:
        kernel32.CloseHandle(event)


def runner_work(args: argparse.Namespace) -> dict[str, Any]:
    validate_locked_args(args)
    if args.run_root is None or args.started_ns is None:
        raise RuntimeError("runner private arguments missing")
    wait_for_job_gate()
    run_root = normalized(args.run_root)
    os.environ["NUMBA_CACHE_DIR"] = str(run_root / "numba_cache")
    load_heavy()
    staging = run_root / "staging"
    summaries = run_root / "summaries"
    artifact = run_root / "artifact"
    staging.mkdir()
    summaries.mkdir()
    temp_peak = tree_bytes(run_root) + FINAL_RESULT_WRITE_RESERVE

    def note_temp() -> None:
        nonlocal temp_peak
        temp_peak = max(temp_peak, tree_bytes(run_root) + FINAL_RESULT_WRITE_RESERVE)
        if temp_peak > TEMP_GATE:
            raise RuntimeError("simultaneous temp disk gate exceeded")

    reference_report = verify_reference(normalized(args.reference), normalized(args.reference_result))
    check_deadline(args.started_ns)
    microaudit = run_microaudit()
    check_deadline(args.started_ns)
    train_path, codes_path, lengths_path, chars = extract_locked_inputs(normalized(args.cache), staging)
    note_temp()
    check_deadline(args.started_ns)
    chunks, total_bits = partition_chunks(train_path, lengths_path)
    write_json_once(staging / "partition.json", {
        "schema": "GLIM4_A_DCL_PARTITION_V2",
        "total_bits": total_bits,
        "chunks": chunks,
    })
    note_temp()
    check_deadline(args.started_ns)

    leaves: list[StateDesc] = []
    chunk_states: list[dict[str, Any]] = []
    for chunk in chunks:
        summary_dir = summaries / f"chunk_{chunk['chunk_index']:03d}"
        command = worker_command(args, chunk, staging, summary_dir)
        completed = subprocess.run(command, cwd=ROOT, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"physical worker failed: {chunk['chunk_index']}:{completed.returncode}")
        desc, state = load_leaf(chunk, summary_dir)
        leaves.append(desc)
        chunk_states.append(state)
        note_temp()
        check_deadline(args.started_ns)

    if sum(state["long_events"] for state in chunk_states) != total_bits - 64 * len(chunks):
        raise RuntimeError("physical long event sum mismatch")
    if sum(state["short_events"] for state in chunk_states) != total_bits - 20 * len(chunks):
        raise RuntimeError("physical short event sum mismatch")
    logical: list[StateDesc] = []
    for logical_index in range(4):
        items = [leaf for leaf, chunk in zip(leaves, chunks) if chunk["logical_index"] == logical_index]
        logical.append(fold_descriptors(items))
    merge_kernel = nb.njit(cache=True)(_merge_fill_impl)
    trees = catalan_trees(logical)
    catalan_reports: dict[str, dict[str, Any]] = {}
    chosen_desc = None
    chosen_short_zero = None
    chosen_short_one = None
    for name, desc in trees:
        keep = name == "(A+B)+(C+D)"
        report, short_zero, short_one = hash_state_desc(desc, merge_kernel, keep_short=keep)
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
    verify_first_pass(chosen_report)
    check_deadline(args.started_ns)
    numba_cache = run_root / "numba_cache"
    if numba_cache.exists():
        shutil.rmtree(numba_cache)
    final_report = write_final_artifact(
        artifact,
        chosen_desc,
        merge_kernel,
        chosen_report,
        chosen_short_zero,
        chosen_short_one,
        codes_path,
        lengths_path,
        chunk_states,
        hashes,
    )
    note_temp()
    check_deadline(args.started_ns)
    return {
        "schema": RESULT_SCHEMA,
        "verdict": "PASS_DCL_V2_TRUE_1M",
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "logical_splits": list(LOGICAL_SPLITS),
            "event_cap": EVENT_CAP,
            "physical_chunk_count": len(chunks),
            "seed": SEED,
            "cache_sha256": CACHE_SHA256,
            "train_sha256": TRAIN_SHA256,
            "codes_sha256": CODES_SHA256,
            "lengths_sha256": LENGTHS_SHA256,
        },
        "reference": reference_report,
        "microaudit": microaudit,
        "chunks": chunk_states,
        "catalan": catalan_reports,
        "final": final_report,
        "temp_peak_bytes_with_result_reserve": temp_peak,
        "raw_external_event_bytes": 0,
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
            "verdict": "DCL_V2_1M_CLOSED",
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
        write_json_once(report_path, report)
    except BaseException:
        traceback.print_exc()
        return 2
    return code


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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


def process_memory() -> dict[str, int]:
    if sys.platform != "win32":
        raise RuntimeError("Windows process memory API required")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def process_io() -> IO_COUNTERS:
    if sys.platform != "win32":
        raise RuntimeError("Windows process IO API required")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessIoCounters.argtypes = [ctypes.c_void_p, ctypes.POINTER(IO_COUNTERS)]
    kernel32.GetProcessIoCounters.restype = ctypes.c_int
    counters = IO_COUNTERS()
    if not kernel32.GetProcessIoCounters(kernel32.GetCurrentProcess(), ctypes.byref(counters)):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters


def create_memory_job():
    if sys.platform != "win32":
        raise RuntimeError("DCL V2 locked supervisor requires Windows")
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x00000200 | 0x00002000  # JOB_MEMORY | KILL_ON_CLOSE
    info.JobMemoryLimit = JOB_MEMORY_LIMIT
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(job)
        raise error
    return kernel32, job


def query_memory_job(kernel32: Any, job: Any) -> dict[str, int]:
    from ctypes import wintypes

    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    returned = wintypes.DWORD()
    if not kernel32.QueryInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "peak_process_memory_bytes": int(info.PeakProcessMemoryUsed),
        "peak_job_memory_bytes": int(info.PeakJobMemoryUsed),
        "read_transfer_bytes": int(info.IoInfo.ReadTransferCount),
        "write_transfer_bytes": int(info.IoInfo.WriteTransferCount),
    }


def create_gate_event(kernel32: Any) -> tuple[Any, str]:
    from ctypes import wintypes

    kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.SetEvent.argtypes = [wintypes.HANDLE]
    kernel32.SetEvent.restype = wintypes.BOOL
    name = f"Local\\GLIM_DCL_V2_{uuid.uuid4().hex}"
    event = kernel32.CreateEventW(None, True, False, name)
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    return event, name


def supervisor_main(args: argparse.Namespace) -> int:
    validate_locked_args(args)
    if sys.platform != "win32":
        raise RuntimeError("DCL V2 locked supervisor requires Windows")
    output = normalized(args.output)
    result_path = normalized(args.result)
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite DCL V2 output/result")
    for required in (normalized(args.cache), normalized(args.reference), normalized(args.reference_result), FIXED_REFERENCE_SOURCE):
        if not required.exists():
            raise FileNotFoundError(required)

    started_ns = time.perf_counter_ns()
    initial_io = process_io()
    run_root = output.parent / f"._dclv2_{uuid.uuid4().hex}"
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
        kernel32, job = create_memory_job()
        event, event_name = create_gate_event(kernel32)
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
        job_report = query_memory_job(kernel32, job)
        runner_report_path = run_root / "runner_report.json"
        if runner_report_path.exists():
            runner_report = json.loads(runner_report_path.read_text(encoding="utf-8"))
    except BaseException as exc:
        supervisor_error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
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
                job_report = query_memory_job(kernel32, job)
            except BaseException:
                pass
        runner_report_path = run_root / "runner_report.json"
        if runner_report_path.exists():
            try:
                runner_report = json.loads(runner_report_path.read_text(encoding="utf-8"))
            except BaseException:
                pass
    finally:
        if kernel32 is not None and event:
            kernel32.CloseHandle(event)

    supervisor_memory = process_memory()
    current_io = process_io()
    supervisor_write_delta = int(current_io.WriteTransferCount - initial_io.WriteTransferCount)
    job_write = int(job_report.get("write_transfer_bytes", 0))
    cumulative_write_upper = job_write + supervisor_write_delta + FINAL_RESULT_WRITE_RESERVE
    combined_peak = supervisor_memory["peak_working_set_bytes"] + int(job_report.get("peak_job_memory_bytes", PEAK_GATE))
    runner_elapsed = runner_report.get("elapsed_seconds")
    temp_peak = runner_report.get("temp_peak_bytes_with_result_reserve")
    gates = {
        "supervisor_error_none": supervisor_error is None,
        "runner_exit_zero": runner_exit == 0,
        "runner_pass": runner_report.get("verdict") == "PASS_DCL_V2_TRUE_1M",
        "not_timed_out": not timed_out,
        "elapsed_le_60s": isinstance(runner_elapsed, (int, float)) and runner_elapsed <= ELAPSED_GATE,
        "supervisor_peak_lt_64mib": supervisor_memory["peak_working_set_bytes"] < SUPERVISOR_PEAK_GATE,
        "job_peak_lt_448mib": int(job_report.get("peak_job_memory_bytes", JOB_MEMORY_LIMIT)) < JOB_MEMORY_LIMIT,
        "combined_conservative_peak_lt_512mib": combined_peak < PEAK_GATE,
        "temp_peak_le_448mib": isinstance(temp_peak, int) and temp_peak <= TEMP_GATE,
        "cumulative_write_upper_le_512mib": cumulative_write_upper <= WRITE_GATE,
        "raw_external_event_bytes_zero": runner_report.get("raw_external_event_bytes") == 0,
    }
    passed = all(gates.values())
    artifact = run_root / "artifact"
    if passed:
        if not artifact.is_dir():
            raise RuntimeError("runner passed without artifact")
        artifact.replace(output)

    final_result = {
        "schema": RESULT_SCHEMA,
        "verdict": "PASS_DCL_V2_TRUE_1M" if passed else "DCL_V2_1M_CLOSED",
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
            "Exact DCL Writer/Compose engineering smoke only; no BPC, long-context, "
            "Transformer, speed, energy, or 10M claim."
        ),
    }
    encoded = json_bytes(final_result)
    if len(encoded) > FINAL_RESULT_WRITE_RESERVE:
        raise RuntimeError("final result exceeds locked write reserve")
    write_json_once(result_path, final_result)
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
    return supervisor_main(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        print(f"[DCL-V2] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
