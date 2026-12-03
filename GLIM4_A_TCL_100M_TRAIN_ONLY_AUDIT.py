#!/usr/bin/env python3
"""Train-only exact audit for the GLIM4-A Transition-Conserved Ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit


ROOT = Path(__file__).resolve().parent
ARMS = ("TRUE", "SHUFFLE", "TOKEN")
DEFAULT_INPUTS = {
    "TRUE": ROOT / "GLIM4_LCC_TRUE_100M_PACKED_20260826.npz",
    "SHUFFLE": ROOT / "GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz",
    "TOKEN": ROOT / "GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz",
}
DEFAULT_OUTPUT = ROOT / "GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json"
BLOCK_ROWS = 65_536
ZLIB_LEVEL = 9


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@njit
def put_varint(out: np.ndarray, position: int, value: int) -> int:
    current = value
    while current >= 128:
        out[position] = np.uint8((current & 127) | 128)
        position += 1
        current >>= 7
    out[position] = np.uint8(current)
    return position + 1


@njit
def get_varint(data: np.ndarray, position: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = int(data[position])
        position += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, position
        shift += 7


@njit
def encode_baseline(zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    out = np.empty(len(zero) * 10, dtype=np.uint8)
    position = 0
    for index in range(len(zero)):
        position = put_varint(out, position, int(zero[index]))
        position = put_varint(out, position, int(one[index]))
    return out[:position]


@njit
def decode_baseline(data: np.ndarray, rows: int) -> tuple[np.ndarray, np.ndarray, int]:
    zero = np.empty(rows, dtype=np.uint32)
    one = np.empty(rows, dtype=np.uint32)
    position = 0
    for index in range(rows):
        value, position = get_varint(data, position)
        zero[index] = np.uint32(value)
        value, position = get_varint(data, position)
        one[index] = np.uint32(value)
    return zero, one, position


@njit
def encode_tcl(
    zero: np.ndarray,
    one: np.ndarray,
    unique: np.ndarray,
    preferred: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    unique_count = 0
    for value in unique:
        unique_count += int(value)
    flag_bytes = (unique_count + 7) // 8
    out = np.zeros(flag_bytes + len(zero) * 10, dtype=np.uint8)
    position = flag_bytes
    flag_index = 0
    exceptions = 0
    for index in range(len(zero)):
        z = int(zero[index])
        o = int(one[index])
        if unique[index] != 0:
            absent = o if preferred[index] == 0 else z
            exception = absent > 0
            if exception:
                out[flag_index >> 3] |= np.uint8(1 << (flag_index & 7))
                position = put_varint(out, position, z)
                position = put_varint(out, position, o)
                exceptions += 1
            else:
                position = put_varint(out, position, z + o)
            flag_index += 1
        else:
            position = put_varint(out, position, z)
            position = put_varint(out, position, o)
    return out[:position], unique_count, exceptions


@njit
def decode_tcl(
    data: np.ndarray,
    unique: np.ndarray,
    preferred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    unique_count = 0
    for value in unique:
        unique_count += int(value)
    flag_bytes = (unique_count + 7) // 8
    position = flag_bytes
    flag_index = 0
    zero = np.empty(len(unique), dtype=np.uint32)
    one = np.empty(len(unique), dtype=np.uint32)
    for index in range(len(unique)):
        if unique[index] != 0:
            exception = (int(data[flag_index >> 3]) >> (flag_index & 7)) & 1
            flag_index += 1
            if exception == 0:
                total, position = get_varint(data, position)
                if preferred[index] == 0:
                    zero[index] = np.uint32(total)
                    one[index] = np.uint32(0)
                else:
                    zero[index] = np.uint32(0)
                    one[index] = np.uint32(total)
            else:
                value, position = get_varint(data, position)
                zero[index] = np.uint32(value)
                value, position = get_varint(data, position)
                one[index] = np.uint32(value)
        else:
            value, position = get_varint(data, position)
            zero[index] = np.uint32(value)
            value, position = get_varint(data, position)
            one[index] = np.uint32(value)
    return zero, one, position


def exact_counts(payload: Any) -> tuple[np.ndarray, np.ndarray]:
    zero = payload["zero16"].astype(np.uint32)
    one = payload["one16"].astype(np.uint32)
    positions = payload["overflow_positions"].astype(np.int64, copy=False)
    zero[positions] = payload["overflow_zero"]
    one[positions] = payload["overflow_one"]
    return zero, one


def membership(keys: np.ndarray, queries: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(keys, queries)
    clipped = np.minimum(positions, len(keys) - 1)
    return (positions < len(keys)) & (keys[clipped] == queries)


def audit_arm(path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    with np.load(path, allow_pickle=False) as payload:
        keys = payload["keys"]
        if keys.dtype != np.uint64 or len(keys) == 0:
            raise RuntimeError("invalid keys")
        if np.any(keys[1:] <= keys[:-1]):
            raise RuntimeError("keys not strictly sorted and unique")
        zero, one = exact_counts(payload)
        auxiliary_bytes = int(sum(
            payload[name].nbytes for name in payload.files
            if name not in {"zero16", "one16", "overflow_positions", "overflow_zero", "overflow_one"}
        ))
        current_value_bytes = int(sum(
            payload[name].nbytes for name in (
                "zero16", "one16", "overflow_positions", "overflow_zero", "overflow_one"
            )
        ))
        current_resident_bytes = auxiliary_bytes + current_value_bytes

    baseline_bytes = 0
    tcl_bytes = 0
    block_count = 0
    unique_rows = 0
    exception_rows = 0
    pure_rows = int(np.count_nonzero((zero == 0) | (one == 0)))
    exact = True
    baseline_digest = hashlib.sha256()
    tcl_digest = hashlib.sha256()

    for start in range(0, len(keys), BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, len(keys))
        local_keys = keys[start:stop]
        successor_zero = local_keys << np.uint64(1)
        successor_one = successor_zero | np.uint64(1)
        has_zero = membership(keys, successor_zero)
        has_one = membership(keys, successor_one)
        unique = np.logical_xor(has_zero, has_one).astype(np.uint8)
        preferred = has_one.astype(np.uint8)
        z = zero[start:stop]
        o = one[start:stop]

        baseline_raw = encode_baseline(z, o)
        tcl_raw, local_unique, local_exceptions = encode_tcl(z, o, unique, preferred)
        baseline_blob = zlib.compress(memoryview(baseline_raw), level=ZLIB_LEVEL)
        tcl_blob = zlib.compress(memoryview(tcl_raw), level=ZLIB_LEVEL)
        baseline_bytes += len(baseline_blob)
        tcl_bytes += len(tcl_blob)
        baseline_digest.update(baseline_blob)
        tcl_digest.update(tcl_blob)

        baseline_decoded = np.frombuffer(zlib.decompress(baseline_blob), dtype=np.uint8)
        bz, bo, consumed = decode_baseline(baseline_decoded, len(z))
        exact &= consumed == len(baseline_decoded) and np.array_equal(bz, z) and np.array_equal(bo, o)
        tcl_decoded = np.frombuffer(zlib.decompress(tcl_blob), dtype=np.uint8)
        tz, to, consumed = decode_tcl(tcl_decoded, unique, preferred)
        exact &= consumed == len(tcl_decoded) and np.array_equal(tz, z) and np.array_equal(to, o)

        unique_rows += int(local_unique)
        exception_rows += int(local_exceptions)
        block_count += 1

    offset_bytes = 8 * (block_count + 1)
    baseline_value_bytes = baseline_bytes + offset_bytes
    tcl_value_bytes = tcl_bytes + offset_bytes
    tcl_total_bytes = auxiliary_bytes + tcl_value_bytes
    baseline_total_bytes = auxiliary_bytes + baseline_value_bytes
    topology_gain_bits_per_row = 8.0 * (baseline_value_bytes - tcl_value_bytes) / len(keys)
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256(path),
        "checkpoint_file_bytes": os.path.getsize(path),
        "rows": int(len(keys)),
        "pure_rows": pure_rows,
        "pure_row_rate": pure_rows / len(keys),
        "unique_successor_rows": unique_rows,
        "unique_successor_rate": unique_rows / len(keys),
        "unique_successor_exception_rows": exception_rows,
        "unique_successor_exception_rate": exception_rows / max(unique_rows, 1),
        "block_rows": BLOCK_ROWS,
        "blocks": block_count,
        "current_value_bytes": current_value_bytes,
        "auxiliary_bytes_including_raw_keys": auxiliary_bytes,
        "current_resident_bytes": current_resident_bytes,
        "varint_base_value_bytes": baseline_value_bytes,
        "varint_base_total_bytes": baseline_total_bytes,
        "tcl_value_bytes": tcl_value_bytes,
        "tcl_total_bytes": tcl_total_bytes,
        "tcl_value_ratio": tcl_value_bytes / current_value_bytes,
        "tcl_total_ratio": tcl_total_bytes / current_resident_bytes,
        "topology_gain_bits_per_row": topology_gain_bits_per_row,
        "varint_base_sha256": baseline_digest.hexdigest(),
        "tcl_sha256": tcl_digest.hexdigest(),
        "full_decode_exact": bool(exact),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    arms = {}
    for name in ARMS:
        arms[name] = audit_arm(DEFAULT_INPUTS[name])
        print(
            f"[{name}] rows={arms[name]['rows']:,} "
            f"total={arms[name]['tcl_total_ratio']:.4f}x "
            f"topology={arms[name]['topology_gain_bits_per_row']:+.4f} bit/row",
            flush=True,
        )

    engineering = {
        "all_full_decode_exact": all(row["full_decode_exact"] for row in arms.values()),
        "all_value_ratio_le_0_60": all(row["tcl_value_ratio"] <= 0.60 for row in arms.values()),
        "all_total_ratio_le_0_87": all(row["tcl_total_ratio"] <= 0.87 for row in arms.values()),
        "all_topology_gain_ge_0_10_bit_per_row": all(
            row["topology_gain_bits_per_row"] >= 0.10 for row in arms.values()
        ),
    }
    control_best = max(
        arms["SHUFFLE"]["topology_gain_bits_per_row"],
        arms["TOKEN"]["topology_gain_bits_per_row"],
    )
    ownership_margin = arms["TRUE"]["topology_gain_bits_per_row"] - control_best
    ownership = ownership_margin >= 0.03
    if all(engineering.values()) and ownership:
        verdict = "PROMOTE_GLIM4_A_TCL_EXACT_AND_CANONICAL_STORAGE"
    elif all(engineering.values()):
        verdict = "PROMOTE_GENERIC_TCL_STORAGE_ONLY__NO_GLIM_OWNERSHIP"
    else:
        verdict = "KILL_GLIM4_A_TCL"
    result = {
        "schema": "GLIM4_A_TCL_100M_TRAIN_ONLY_V1",
        "verdict": verdict,
        "algorithm": {
            "name": "Transition-Conserved Ledger",
            "state": "sorted live order64 keys plus block-coded exact count values",
            "decoder_side_information": "membership of ((key<<1)|0) and ((key<<1)|1) in the same live key set",
            "codec": "unique-successor exception bitset plus exact unsigned LEB128 counts; zlib-9 per 65536 rows",
            "prediction_function_changed": False,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "arms": arms,
        "engineering_gates": engineering,
        "canonical_ownership": {
            "true_minus_best_control_topology_gain_bits_per_row": ownership_margin,
            "required_margin": 0.03,
            "pass": ownership,
        },
        "claim_boundary": "Exact value-storage compiler only; key-set lower bound, semantic state, Transformer victory, and production latency are not claimed.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"verdict={verdict}", flush=True)
    print(f"output={args.output}", flush=True)


if __name__ == "__main__":
    main()

