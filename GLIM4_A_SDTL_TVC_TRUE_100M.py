from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import numba as nb
import numpy as np
import psutil

from GLIM4_A_SDTL_NATIVE_READ_TRUE_1M import (
    absent_sample,
    binary_lookup_batch,
    popcount64,
    sha256_file,
)
from GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M import prefix_lookup_batch, resolve_counts


BLOCK_ROWS = 512


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def pack_u64(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little")
    padding = (-packed.size) % 8
    if padding:
        packed = np.pad(packed, (0, padding), constant_values=0)
    return np.ascontiguousarray(packed).view("<u8")


@nb.njit
def build_cumulative(tags: np.ndarray) -> np.ndarray:
    blocks = (tags.size + BLOCK_ROWS - 1) // BLOCK_ROWS
    cumulative = np.zeros((blocks + 1, 4), dtype=np.uint32)
    running = np.zeros(4, dtype=np.uint32)
    for block in range(blocks):
        for cls in range(4):
            cumulative[block, cls] = running[cls]
        start = block * BLOCK_ROWS
        stop = min(start + BLOCK_ROWS, tags.size)
        for index in range(start, stop):
            running[int(tags[index])] += 1
    for cls in range(4):
        cumulative[blocks, cls] = running[cls]
    return cumulative


@nb.njit(inline="always")
def class_match_word(tag0: np.ndarray, tag1: np.ndarray, word: int, cls: int) -> np.uint64:
    low = tag0[word]
    high = tag1[word]
    if (cls & 1) == 0:
        low = ~low
    if (cls & 2) == 0:
        high = ~high
    return low & high


@nb.njit(inline="always")
def class_rank(
    position: int,
    cls: int,
    tag0: np.ndarray,
    tag1: np.ndarray,
    cumulative: np.ndarray,
) -> int:
    block = position // BLOCK_ROWS
    result = np.int64(cumulative[block, cls])
    start_word = block * (BLOCK_ROWS // 64)
    stop_word = position >> 6
    for word in range(start_word, stop_word):
        result += np.int64(popcount64(class_match_word(tag0, tag1, word, cls)))
    offset = position & 63
    if offset:
        mask = (np.uint64(1) << np.uint64(offset)) - np.uint64(1)
        result += np.int64(
            popcount64(class_match_word(tag0, tag1, stop_word, cls) & mask)
        )
    return int(result)


@nb.njit
def decode_counts_batch(
    indices: np.ndarray,
    tag0: np.ndarray,
    tag1: np.ndarray,
    cumulative: np.ndarray,
    c0_pair: np.ndarray,
    c1_zero: np.ndarray,
    c1_one: np.ndarray,
    c2_zero: np.ndarray,
    c2_one: np.ndarray,
    c3_zero: np.ndarray,
    c3_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zeros = np.zeros(indices.size, dtype=np.uint32)
    ones = np.zeros(indices.size, dtype=np.uint32)
    for out in range(indices.size):
        position = int(indices[out])
        if position < 0:
            continue
        word = position >> 6
        offset = position & 63
        cls = int((tag0[word] >> np.uint64(offset)) & np.uint64(1))
        cls += 2 * int((tag1[word] >> np.uint64(offset)) & np.uint64(1))
        payload = class_rank(position, cls, tag0, tag1, cumulative)
        if cls == 0:
            pair = int(c0_pair[payload])
            zeros[out] = pair >> 4
            ones[out] = pair & 15
        elif cls == 1:
            zeros[out] = c1_zero[payload]
            ones[out] = c1_one[payload]
        elif cls == 2:
            zeros[out] = c2_zero[payload]
            ones[out] = c2_one[payload]
        else:
            zeros[out] = c3_zero[payload]
            ones[out] = c3_one[payload]
    return zeros, ones


def classify(zero: np.ndarray, one: np.ndarray) -> np.ndarray:
    tags = np.full(zero.size, 3, dtype=np.uint8)
    tags[(zero <= 65535) & (one <= 65535)] = 2
    tags[(zero <= 255) & (one <= 255)] = 1
    tags[(zero <= 15) & (one <= 15)] = 0
    return tags


def save_array(root: Path, name: str, array: np.ndarray) -> dict:
    path = root / f"{name}.npy"
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    return {
        "file": path.name,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "array_bytes": int(array.nbytes),
        "file_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
    }


def full_timings(lookup_args: tuple, decode_args: tuple, repeats: int = 9) -> list[float]:
    values: list[float] = []
    query_count = len(lookup_args[0])
    for _ in range(repeats):
        started = time.perf_counter_ns()
        _, indices = prefix_lookup_batch(*lookup_args)
        decode_counts_batch(indices, *decode_args)
        values.append((time.perf_counter_ns() - started) / query_count / 1000.0)
    return values


def binary_timings(queries: np.ndarray, keys: np.ndarray, repeats: int = 9) -> list[float]:
    values: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        binary_lookup_batch(queries, keys)
        values.append((time.perf_counter_ns() - started) / queries.size / 1000.0)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_100M_20260830"))
    parser.add_argument("--prefix", type=Path, default=Path("GLIM4_A_SDTL_PREFIX18_TRUE_100M_20260830"))
    parser.add_argument("--source", type=Path, default=Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE"))
    parser.add_argument("--output", type=Path, default=Path("GLIM4_A_SDTL_TVC_TRUE_100M_20260830"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_SDTL_TVC_TRUE_100M_RESULT_20260830.json"))
    args = parser.parse_args()
    ledger = args.ledger.resolve()
    prefix_root = args.prefix.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    result_path = args.result.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    base_manifest_path = ledger / "manifest.json"
    prefix_manifest_path = prefix_root / "manifest.json"
    base_hash_before = sha256_file(base_manifest_path)
    prefix_hash_before = sha256_file(prefix_manifest_path)
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    n = int(base_manifest["live_rows"])
    zero16 = np.load(ledger / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one16 = np.load(ledger / "one16.npy", mmap_mode="r", allow_pickle=False)
    overflow_positions = np.load(ledger / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    overflow_zero = np.load(ledger / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    overflow_one = np.load(ledger / "overflow_one.npy", mmap_mode="r", allow_pickle=False)

    tags = np.empty(n, dtype=np.uint8)
    batch = 2_000_000
    class_counts = np.zeros(4, dtype=np.int64)
    for start_at in range(0, n, batch):
        stop = min(start_at + batch, n)
        indices = np.arange(start_at, stop, dtype=np.int64)
        zero, one = resolve_counts(
            indices, zero16, one16, overflow_positions, overflow_zero, overflow_one
        )
        current = classify(zero, one)
        tags[start_at:stop] = current
        class_counts += np.bincount(current, minlength=4)
    peak_rss = max(peak_rss, rss_bytes())

    c0_pair = np.empty(class_counts[0], dtype=np.uint8)
    c1_zero = np.empty(class_counts[1], dtype=np.uint8)
    c1_one = np.empty(class_counts[1], dtype=np.uint8)
    c2_zero = np.empty(class_counts[2], dtype=np.uint16)
    c2_one = np.empty(class_counts[2], dtype=np.uint16)
    c3_zero = np.empty(class_counts[3], dtype=np.uint32)
    c3_one = np.empty(class_counts[3], dtype=np.uint32)
    offsets = np.zeros(4, dtype=np.int64)
    for start_at in range(0, n, batch):
        stop = min(start_at + batch, n)
        indices = np.arange(start_at, stop, dtype=np.int64)
        zero, one = resolve_counts(
            indices, zero16, one16, overflow_positions, overflow_zero, overflow_one
        )
        current = tags[start_at:stop]
        for cls in range(4):
            pick = current == cls
            count = int(np.count_nonzero(pick))
            target = slice(offsets[cls], offsets[cls] + count)
            if cls == 0:
                c0_pair[target] = ((zero[pick] << 4) | one[pick]).astype(np.uint8)
            elif cls == 1:
                c1_zero[target] = zero[pick].astype(np.uint8)
                c1_one[target] = one[pick].astype(np.uint8)
            elif cls == 2:
                c2_zero[target] = zero[pick].astype(np.uint16)
                c2_one[target] = one[pick].astype(np.uint16)
            else:
                c3_zero[target] = zero[pick]
                c3_one[target] = one[pick]
            offsets[cls] += count
    if not np.array_equal(offsets, class_counts):
        raise RuntimeError("payload fill count mismatch")
    tag0_words = pack_u64(tags & 1)
    tag1_words = pack_u64((tags >> 1) & 1)
    cumulative = build_cumulative(tags)
    arrays = {
        "tag0_words": tag0_words,
        "tag1_words": tag1_words,
        "class_cumulative": cumulative,
        "c0_pair": c0_pair,
        "c1_zero": c1_zero,
        "c1_one": c1_one,
        "c2_zero": c2_zero,
        "c2_one": c2_one,
        "c3_zero": c3_zero,
        "c3_one": c3_one,
    }
    del tags
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    temp = Path(tempfile.mkdtemp(prefix="_sdtl_tvc100_", dir=output.parent))
    entries = {name: save_array(temp, name, array) for name, array in arrays.items()}
    value_bytes = sum(entry["file_bytes"] for entry in entries.values())
    tvc_manifest = {
        "schema": "GLIM4_A_SDTL_TVC_TRUE_100M_V1",
        "live_rows": n,
        "block_rows": BLOCK_ROWS,
        "class_counts": class_counts.tolist(),
        "base_manifest_sha256": base_hash_before,
        "prefix_manifest_sha256": prefix_hash_before,
        "arrays": entries,
        "value_bytes": value_bytes,
    }
    (temp / "manifest.json").write_text(
        json.dumps(tvc_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp.rename(output)

    loaded = {
        name: np.load(output / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in arrays
    }
    decode_args = (
        loaded["tag0_words"], loaded["tag1_words"], loaded["class_cumulative"],
        loaded["c0_pair"], loaded["c1_zero"], loaded["c1_one"],
        loaded["c2_zero"], loaded["c2_one"], loaded["c3_zero"], loaded["c3_one"],
    )
    strict_all_exact = True
    for start_at in range(0, n, 1_000_000):
        stop = min(start_at + 1_000_000, n)
        indices = np.arange(start_at, stop, dtype=np.int64)
        got_zero, got_one = decode_counts_batch(indices, *decode_args)
        expected_zero, expected_one = resolve_counts(
            indices, zero16, one16, overflow_positions, overflow_zero, overflow_one
        )
        if not (
            np.array_equal(got_zero, expected_zero)
            and np.array_equal(got_one, expected_one)
        ):
            strict_all_exact = False
            break
    if not strict_all_exact:
        raise RuntimeError("TVC exhaustive reload mismatch")

    prefix_start = np.load(prefix_root / "prefix_start.npy", mmap_mode="r", allow_pickle=False)
    prefix_end = np.load(prefix_root / "prefix_end.npy", mmap_mode="r", allow_pickle=False)
    topology_names = (
        "x0_words", "x0_super", "x0_within",
        "x1_words", "x1_super", "x1_within",
        "live_words", "live_super", "live_within",
    )
    topology = {
        name: np.load(ledger / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in topology_names
    }
    keys = np.load(source / "keys.npy", mmap_mode="r", allow_pickle=False)
    source_zero16 = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    source_one16 = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)
    source_overflow_positions = np.load(source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    source_overflow_zero = np.load(source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    source_overflow_one = np.load(source / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    rng = np.random.default_rng(418811)
    live_indices = np.concatenate(
        (
            np.asarray(source_overflow_positions, dtype=np.int64),
            rng.choice(keys.size, 32_768 - source_overflow_positions.size, replace=False),
        )
    )
    absent = absent_sample(keys, 32_768, 418811)
    queries = np.concatenate((np.asarray(keys[live_indices]), absent))
    permutation = rng.permutation(queries.size)
    queries = queries[permutation]
    expected_indices = np.concatenate((live_indices, np.full(absent.size, -1, dtype=np.int64)))[permutation]
    expected_live = expected_indices >= 0
    lookup_args = (
        queries, prefix_start, prefix_end,
        topology["x0_words"], topology["x0_super"], topology["x0_within"], int(base_manifest["x0_ones"]),
        topology["x1_words"], topology["x1_super"], topology["x1_within"], int(base_manifest["x1_ones"]),
        topology["live_words"], topology["live_super"], topology["live_within"], int(base_manifest["live_ones"]),
        int(base_manifest["padded_nodes"]), int(base_manifest["c1"]),
    )
    positions, value_indices = prefix_lookup_batch(*lookup_args)
    got_zero, got_one = decode_counts_batch(value_indices, *decode_args)
    expected_zero, expected_one = resolve_counts(
        expected_indices[expected_live],
        source_zero16, source_one16,
        source_overflow_positions, source_overflow_zero, source_overflow_one,
    )
    query_exact = bool(
        np.array_equal(positions >= 0, expected_live)
        and np.array_equal(got_zero[expected_live], expected_zero)
        and np.array_equal(got_one[expected_live], expected_one)
    )
    if not query_exact:
        raise RuntimeError("TVC query exactness mismatch")

    decode_counts_batch(value_indices[:128], *decode_args)
    binary_lookup_batch(queries[:128], keys)
    full_us = full_timings(lookup_args, decode_args)
    binary_us = binary_timings(queries, keys)
    full_p95 = float(np.quantile(full_us, 0.95))
    binary_p95 = float(np.quantile(binary_us, 0.95))

    old_value_names = {
        "zero16.npy", "one16.npy", "overflow_positions.npy",
        "overflow_zero.npy", "overflow_one.npy",
    }
    old_value_bytes = sum((ledger / name).stat().st_size for name in old_value_names)
    base_total = sum(path.stat().st_size for path in ledger.iterdir() if path.is_file())
    prefix_total = sum(path.stat().st_size for path in prefix_root.iterdir() if path.is_file())
    tvc_total = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    combined_total = base_total - old_value_bytes + prefix_total + tvc_total
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    source_total = int(source_manifest["deployed_bytes"])
    elapsed = time.perf_counter() - started
    peak_rss = max(peak_rss, rss_bytes())
    gates = {
        "reload_all_41313682_counts_exact": strict_all_exact,
        "query_membership_and_count_exact": query_exact,
        "forced_overflow_queries_382": int(source_overflow_positions.size) == 382,
        "value_ratio_le_0_45": tvc_total <= 0.45 * old_value_bytes,
        "combined_ratio_le_0_25_source": combined_total <= 0.25 * source_total,
        "full_read_p95_le_3us": full_p95 <= 3.0,
        "full_read_p95_le_7x_binary": full_p95 <= 7.0 * binary_p95,
        "base_manifest_unchanged": sha256_file(base_manifest_path) == base_hash_before,
        "prefix_manifest_unchanged": sha256_file(prefix_manifest_path) == prefix_hash_before,
        "peak_rss_le_2gib": peak_rss <= 2 * (1 << 30),
        "elapsed_le_600s": elapsed <= 600.0,
    }
    verdict = "PASS_SDTL_TVC_TRUE_100M" if all(gates.values()) else "KILL_SDTL_TVC_TRUE_100M"
    result = {
        "schema": "GLIM4_A_SDTL_TVC_TRUE_100M_RESULT_V1",
        "verdict": verdict,
        "live_rows": n,
        "class_counts": class_counts.tolist(),
        "class_ratios": (class_counts / n).tolist(),
        "bytes": {
            "old_value": old_value_bytes,
            "tvc_value_with_manifest": tvc_total,
            "value_ratio": tvc_total / old_value_bytes,
            "base_sdtl": base_total,
            "prefix18": prefix_total,
            "combined_total": combined_total,
            "source_elcc": source_total,
            "combined_ratio": combined_total / source_total,
        },
        "latency_us_per_query": {
            "full_read_p50": float(np.quantile(full_us, 0.50)),
            "full_read_p95": full_p95,
            "binary_p50": float(np.quantile(binary_us, 0.50)),
            "binary_p95": binary_p95,
            "p95_ratio": full_p95 / binary_p95,
            "full_runs": full_us,
            "binary_runs": binary_us,
        },
        "peak_rss_bytes_observed": peak_rss,
        "elapsed_seconds": elapsed,
        "gates": gates,
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": "Exact generic count-value codec; no BPC, semantic, or canonical ownership claim.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
