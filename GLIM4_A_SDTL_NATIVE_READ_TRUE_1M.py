from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numba as nb
import numpy as np


RANK_WORDS_PER_SUPER = 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


@nb.njit(inline="always")
def popcount64(value: np.uint64) -> int:
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + (
        (value >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    value = value + (value >> np.uint64(8))
    value = value + (value >> np.uint64(16))
    value = value + (value >> np.uint64(32))
    return int(value & np.uint64(0x7F))


@nb.njit(inline="always")
def packed_rank(
    words: np.ndarray,
    super_rank: np.ndarray,
    within: np.ndarray,
    total: int,
    nbits: int,
    end: int,
) -> int:
    if end <= 0:
        return np.int64(0)
    if end >= nbits:
        return np.int64(total)
    word = end >> 6
    offset = end & 63
    value = np.int64(super_rank[word // RANK_WORDS_PER_SUPER]) + np.int64(within[word])
    if offset:
        mask = (np.uint64(1) << np.uint64(offset)) - np.uint64(1)
        value += np.int64(popcount64(words[word] & mask))
    return np.int64(value)


@nb.njit
def sbwt_lookup_batch(
    queries: np.ndarray,
    x0_words: np.ndarray,
    x0_super: np.ndarray,
    x0_within: np.ndarray,
    x0_total: int,
    x1_words: np.ndarray,
    x1_super: np.ndarray,
    x1_within: np.ndarray,
    x1_total: int,
    live_words: np.ndarray,
    live_super: np.ndarray,
    live_within: np.ndarray,
    live_total: int,
    nbits: int,
    c1: int,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.full(queries.size, -1, dtype=np.int64)
    values = np.full(queries.size, -1, dtype=np.int64)
    for index in range(queries.size):
        query = queries[index]
        start = 1
        end = nbits
        alive = True
        for shift in range(63, -1, -1):
            bit = int((query >> np.uint64(shift)) & np.uint64(1))
            if bit == 0:
                start = 2 + packed_rank(
                    x0_words, x0_super, x0_within, x0_total, nbits, start - 1
                )
                end = 1 + packed_rank(
                    x0_words, x0_super, x0_within, x0_total, nbits, end
                )
            else:
                start = 2 + c1 + packed_rank(
                    x1_words, x1_super, x1_within, x1_total, nbits, start - 1
                )
                end = 1 + c1 + packed_rank(
                    x1_words, x1_super, x1_within, x1_total, nbits, end
                )
            if start > end:
                alive = False
                break
        if alive and start == end:
            position = start - 1
            live_bit = int(
                (live_words[position >> 6] >> np.uint64(position & 63)) & np.uint64(1)
            )
            if live_bit:
                positions[index] = position
                values[index] = packed_rank(
                    live_words,
                    live_super,
                    live_within,
                    live_total,
                    nbits,
                    position + 1,
                ) - 1
    return positions, values


@nb.njit
def binary_lookup_batch(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    result = np.full(queries.size, -1, dtype=np.int64)
    for index in range(queries.size):
        query = queries[index]
        low = 0
        high = keys.size
        while low < high:
            middle = (low + high) >> 1
            if keys[middle] < query:
                low = middle + 1
            else:
                high = middle
        if low < keys.size and keys[low] == query:
            result[index] = low
    return result


def absent_sample(keys: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output: list[np.ndarray] = []
    remaining = count
    while remaining:
        candidates = rng.integers(0, np.iinfo(np.uint64).max, remaining * 2, dtype=np.uint64)
        locations = np.searchsorted(keys, candidates)
        safe = np.minimum(locations, keys.size - 1)
        candidates = candidates[~((locations < keys.size) & (keys[safe] == candidates))]
        take = min(remaining, candidates.size)
        output.append(candidates[:take])
        remaining -= take
    return np.concatenate(output)


def batch_timings(function, args: tuple, repeats: int = 9) -> list[float]:
    values: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        function(*args)
        values.append((time.perf_counter_ns() - started) / len(args[0]) / 1000.0)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830"))
    parser.add_argument("--source", type=Path, default=Path("GLIM4_A_ELCC_1M_20260830/TRUE"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_SDTL_NATIVE_READ_TRUE_1M_RESULT_20260830.json"))
    args = parser.parse_args()

    ledger = args.ledger.resolve()
    source = args.source.resolve()
    manifest_path = ledger / "manifest.json"
    manifest_hash_before = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = (
        "x0_words", "x0_super", "x0_within",
        "x1_words", "x1_super", "x1_within",
        "live_words", "live_super", "live_within",
    )
    arrays = {name: np.load(ledger / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names}
    zero = np.load(ledger / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one = np.load(ledger / "one16.npy", mmap_mode="r", allow_pickle=False)
    keys = np.load(source / "keys.npy", mmap_mode="r", allow_pickle=False)
    source_zero = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    source_one = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)

    rng = np.random.default_rng(418805)
    live_indices = rng.choice(keys.size, size=32_768, replace=False)
    live_queries = np.asarray(keys[live_indices])
    absent_queries = absent_sample(keys, 32_768, 418805)
    queries = np.concatenate((live_queries, absent_queries))
    permutation = rng.permutation(queries.size)
    queries = queries[permutation]
    expected_source_index = np.concatenate((live_indices, np.full(absent_queries.size, -1, dtype=np.int64)))[permutation]

    sbwt_args = (
        queries,
        arrays["x0_words"], arrays["x0_super"], arrays["x0_within"], int(manifest["x0_ones"]),
        arrays["x1_words"], arrays["x1_super"], arrays["x1_within"], int(manifest["x1_ones"]),
        arrays["live_words"], arrays["live_super"], arrays["live_within"], int(manifest["live_ones"]),
        int(manifest["padded_nodes"]), int(manifest["c1"]),
    )
    binary_args = (queries, keys)
    positions, value_indices = sbwt_lookup_batch(*sbwt_args)
    binary_indices = binary_lookup_batch(*binary_args)
    expected_live = expected_source_index >= 0
    membership_exact = bool(np.array_equal(positions >= 0, expected_live))
    binary_exact = bool(np.array_equal(binary_indices, expected_source_index))
    count_exact = bool(
        np.array_equal(np.asarray(zero[value_indices[expected_live]]), source_zero[expected_source_index[expected_live]])
        and np.array_equal(np.asarray(one[value_indices[expected_live]]), source_one[expected_source_index[expected_live]])
    )
    if not membership_exact or not binary_exact or not count_exact:
        raise RuntimeError("native exactness verification failed")

    sbwt_us = batch_timings(sbwt_lookup_batch, sbwt_args)
    binary_us = batch_timings(binary_lookup_batch, binary_args)
    sbwt_p50 = float(np.quantile(sbwt_us, 0.50))
    sbwt_p95 = float(np.quantile(sbwt_us, 0.95))
    binary_p50 = float(np.quantile(binary_us, 0.50))
    binary_p95 = float(np.quantile(binary_us, 0.95))
    manifest_hash_after = sha256_file(manifest_path)
    gates = {
        "membership_all_65536_exact": membership_exact,
        "live_count_all_32768_exact": count_exact,
        "native_binary_reference_exact": binary_exact,
        "sbwt_p95_le_10_us_per_query": sbwt_p95 <= 10.0,
        "sbwt_p95_le_10x_binary": sbwt_p95 <= 10.0 * binary_p95,
        "manifest_unchanged": manifest_hash_before == manifest_hash_after,
    }
    verdict = "PASS_SDTL_NATIVE_READ_TRUE_1M" if all(gates.values()) else "KILL_CURRENT_NATIVE_READ_PATH"
    result = {
        "schema": "GLIM4_A_SDTL_NATIVE_READ_TRUE_1M_RESULT_V1",
        "verdict": verdict,
        "cpu_path": "Numba LLVM CPU JIT; no GPU",
        "queries": int(queries.size),
        "live_queries": int(expected_live.sum()),
        "absent_queries": int((~expected_live).sum()),
        "repeats": 9,
        "latency_us_per_query": {
            "sbwt_batch_p50": sbwt_p50,
            "sbwt_batch_p95": sbwt_p95,
            "binary_batch_p50": binary_p50,
            "binary_batch_p95": binary_p95,
            "p95_ratio": sbwt_p95 / binary_p95,
            "sbwt_runs": sbwt_us,
            "binary_runs": binary_us,
        },
        "gates": gates,
        "manifest_sha256": manifest_hash_after,
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": "CPU batch read-path smoke only; no BPC, GLIM ownership, 10M scale, or end-to-end claim.",
    }
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
