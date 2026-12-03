from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path

import numba as nb
import numpy as np
import psutil

from GLIM4_A_DSRW_TRUE import run_counts
from GLIM4_A_DSW_TRUE_1M import sha256_file


ROWS_EXPECTED = 41_313_682
OLD_TVC_VALUE_BYTES = 65_357_247
OLD_COMBINED_BYTES = 105_325_805
FIXED_SDTL_ADDRESS_PREFIX_BYTES = OLD_COMBINED_BYTES - OLD_TVC_VALUE_BYTES
CHUNK = 1_000_000
BLOCK = 512
COMMON = 65_535
ESCAPE = COMMON
ALPHABET = COMMON + 1
SCALE_BITS = 20
SCALE = 1 << SCALE_BITS
RANS_L = 1 << 23
MAX_BLOCK_BYTES = 4 + 3 * BLOCK
QUERY_COUNT = 8192
QUERY_RUNS = 9


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def load_full_pair_chunk(
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    zero = np.asarray(zero16[start:end], dtype=np.uint64)
    one = np.asarray(one16[start:end], dtype=np.uint64)
    left = int(np.searchsorted(overflow_positions, start))
    right = int(np.searchsorted(overflow_positions, end))
    if right > left:
        local = overflow_positions[left:right].astype(np.int64) - start
        zero[local] = overflow_zero[left:right]
        one[local] = overflow_one[left:right]
    numerator = 2 * one + 1
    denominator = 2 * (zero + one + 1)
    divisor = np.gcd(numerator, denominator)
    numerator //= divisor
    denominator //= divisor
    return (numerator << np.uint64(32)) | denominator


def normalize_frequencies(symbol_counts: np.ndarray) -> np.ndarray:
    if symbol_counts.size != ALPHABET or int(symbol_counts.sum(dtype=np.uint64)) != ROWS_EXPECTED:
        raise RuntimeError("symbol frequency contract mismatch")
    remaining = SCALE - ALPHABET
    exact_extra = symbol_counts.astype(np.float64) * (remaining / ROWS_EXPECTED)
    extra = np.floor(exact_extra).astype(np.uint32)
    normalized = extra + np.uint32(1)
    missing = SCALE - int(normalized.sum(dtype=np.uint64))
    if missing < 0 or missing >= ALPHABET:
        raise RuntimeError("largest-remainder normalization mismatch")
    if missing:
        remainders = exact_extra - extra
        order = np.argsort(remainders, kind="stable")
        normalized[order[-missing:]] += np.uint32(1)
    if int(normalized.sum(dtype=np.uint64)) != SCALE or bool(np.any(normalized == 0)):
        raise RuntimeError("normalized frequency invalid")
    return normalized


@nb.njit(parallel=True)
def encode_blocks(
    ranks: np.ndarray,
    frequencies: np.ndarray,
    cumulative: np.ndarray,
    slots: np.ndarray,
    lengths: np.ndarray,
) -> None:
    blocks = lengths.size
    for block in nb.prange(blocks):
        start = block * BLOCK
        end = min(start + BLOCK, ranks.size)
        state = np.uint64(RANS_L)
        pos = 4
        for index in range(end - 1, start - 1, -1):
            rank = int(ranks[index])
            symbol = rank if rank < COMMON else ESCAPE
            frequency = np.uint64(frequencies[symbol])
            x_max = np.uint64(((RANS_L >> SCALE_BITS) << 8)) * frequency
            while state >= x_max:
                slots[block, pos] = np.uint8(state & np.uint64(255))
                pos += 1
                state >>= np.uint64(8)
            state = (
                (state // frequency) << np.uint64(SCALE_BITS)
            ) + (state % frequency) + np.uint64(cumulative[symbol])
        left = 4
        right = pos - 1
        while left < right:
            value = slots[block, left]
            slots[block, left] = slots[block, right]
            slots[block, right] = value
            left += 1
            right -= 1
        slots[block, 0] = np.uint8(state & np.uint64(255))
        slots[block, 1] = np.uint8((state >> np.uint64(8)) & np.uint64(255))
        slots[block, 2] = np.uint8((state >> np.uint64(16)) & np.uint64(255))
        slots[block, 3] = np.uint8((state >> np.uint64(24)) & np.uint64(255))
        lengths[block] = np.uint16(pos)


@nb.njit
def find_symbol(cumulative: np.ndarray, slot: int) -> int:
    low = 0
    high = cumulative.size - 1
    while low + 1 < high:
        middle = (low + high) // 2
        if int(cumulative[middle]) <= slot:
            low = middle
        else:
            high = middle
    return low


@nb.njit(parallel=True)
def decode_all(
    stream: np.ndarray,
    offsets: np.ndarray,
    rare3: np.ndarray,
    rare_offsets: np.ndarray,
    frequencies: np.ndarray,
    cumulative: np.ndarray,
    rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = offsets.size - 1
    decoded = np.empty(rows, dtype=np.uint32)
    stream_ok = np.ones(blocks, dtype=np.uint8)
    rare_ok = np.ones(blocks, dtype=np.uint8)
    mask = SCALE - 1
    for block in nb.prange(blocks):
        start_row = block * BLOCK
        end_row = min(start_row + BLOCK, rows)
        start = int(offsets[block])
        end = int(offsets[block + 1])
        pos = start + 4
        state = (
            np.uint64(stream[start])
            | (np.uint64(stream[start + 1]) << np.uint64(8))
            | (np.uint64(stream[start + 2]) << np.uint64(16))
            | (np.uint64(stream[start + 3]) << np.uint64(24))
        )
        rare_at = int(rare_offsets[block])
        rare_end = int(rare_offsets[block + 1])
        for row in range(start_row, end_row):
            slot = int(state & np.uint64(mask))
            symbol = find_symbol(cumulative, slot)
            if symbol == ESCAPE:
                if rare_at >= rare_end:
                    rare_ok[block] = np.uint8(0)
                    rank = COMMON
                else:
                    local = (
                        int(rare3[rare_at, 0])
                        | (int(rare3[rare_at, 1]) << 8)
                        | (int(rare3[rare_at, 2]) << 16)
                    )
                    rank = COMMON + local
                    rare_at += 1
            else:
                rank = symbol
            decoded[row] = np.uint32(rank)
            state = (
                np.uint64(frequencies[symbol]) * (state >> np.uint64(SCALE_BITS))
                + np.uint64(slot - int(cumulative[symbol]))
            )
            while state < np.uint64(RANS_L) and pos < end:
                state = (state << np.uint64(8)) | np.uint64(stream[pos])
                pos += 1
        if pos != end:
            stream_ok[block] = np.uint8(0)
        if rare_at != rare_end:
            rare_ok[block] = np.uint8(0)
    return decoded, stream_ok, rare_ok


@nb.njit
def decode_queries(
    rows_query: np.ndarray,
    stream: np.ndarray,
    offsets: np.ndarray,
    rare3: np.ndarray,
    rare_offsets: np.ndarray,
    frequencies: np.ndarray,
    cumulative: np.ndarray,
) -> np.ndarray:
    answers = np.empty(rows_query.size, dtype=np.uint32)
    mask = SCALE - 1
    for query_index in range(rows_query.size):
        wanted = int(rows_query[query_index])
        block = wanted // BLOCK
        within = wanted - block * BLOCK
        start = int(offsets[block])
        end = int(offsets[block + 1])
        pos = start + 4
        state = (
            np.uint64(stream[start])
            | (np.uint64(stream[start + 1]) << np.uint64(8))
            | (np.uint64(stream[start + 2]) << np.uint64(16))
            | (np.uint64(stream[start + 3]) << np.uint64(24))
        )
        rare_at = int(rare_offsets[block])
        answer = 0
        for step in range(within + 1):
            slot = int(state & np.uint64(mask))
            symbol = find_symbol(cumulative, slot)
            if symbol == ESCAPE:
                local = (
                    int(rare3[rare_at, 0])
                    | (int(rare3[rare_at, 1]) << 8)
                    | (int(rare3[rare_at, 2]) << 16)
                )
                answer = COMMON + local
                rare_at += 1
            else:
                answer = symbol
            state = (
                np.uint64(frequencies[symbol]) * (state >> np.uint64(SCALE_BITS))
                + np.uint64(slot - int(cumulative[symbol]))
            )
            while state < np.uint64(RANS_L) and pos < end:
                state = (state << np.uint64(8)) | np.uint64(stream[pos])
                pos += 1
        answers[query_index] = np.uint32(answer)
    return answers


def pack_u24(values: np.ndarray) -> np.ndarray:
    packed = np.empty((values.size, 3), dtype=np.uint8)
    packed[:, 0] = values & 255
    packed[:, 1] = (values >> 8) & 255
    packed[:, 2] = (values >> 16) & 255
    return packed


def unpack_u24(packed: np.ndarray) -> np.ndarray:
    return (
        packed[:, 0].astype(np.uint32)
        | (packed[:, 1].astype(np.uint32) << np.uint32(8))
        | (packed[:, 2].astype(np.uint32) << np.uint32(16))
    )


def pack_palette40(pairs: np.ndarray) -> np.ndarray:
    numerator = pairs >> np.uint64(32)
    denominator = pairs & np.uint64(0xFFFFFFFF)
    if int(numerator.max(initial=0)) >= (1 << 20) or int(denominator.max(initial=0)) >= (1 << 20):
        raise OverflowError("palette fraction does not fit 20+20 bits")
    values = (numerator << np.uint64(20)) | denominator
    packed = np.empty((pairs.size, 5), dtype=np.uint8)
    for byte in range(5):
        packed[:, byte] = (values >> np.uint64(8 * byte)) & np.uint64(255)
    return packed


def unpack_palette40(packed: np.ndarray) -> np.ndarray:
    values = np.zeros(packed.shape[0], dtype=np.uint64)
    for byte in range(5):
        values |= packed[:, byte].astype(np.uint64) << np.uint64(8 * byte)
    numerator = values >> np.uint64(20)
    denominator = values & np.uint64((1 << 20) - 1)
    return (numerator << np.uint64(32)) | denominator


def save_array(root: Path, name: str, array: np.ndarray) -> dict:
    path = root / f"{name}.npy"
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    return {
        "file": path.name,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "array_bytes": int(array.nbytes),
        "file_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE"))
    parser.add_argument("--output", type=Path, default=Path("GLIM4_A_RPPER_TRUE_100M_20260830"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_RPPER_TRUE_100M_RESULT_20260830.json"))
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    result_path = args.result.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    zero16 = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one16 = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)
    overflow_positions = np.load(source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    overflow_zero = np.load(source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    overflow_one = np.load(source / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    rows = int(zero16.size)
    blocks = math.ceil(rows / BLOCK)

    work = Path(tempfile.mkdtemp(prefix="_rpper_", dir=output.parent))
    pair_path = work / "pairs.u64"
    rank_path = work / "ranks.u32"
    slot_path = work / "slots.u8"
    pairs = np.memmap(pair_path, mode="w+", dtype=np.uint64, shape=(rows,))
    for start in range(0, rows, CHUNK):
        end = min(start + CHUNK, rows)
        pairs[start:end] = load_full_pair_chunk(
            zero16, one16, overflow_positions, overflow_zero, overflow_one, start, end
        )
    pairs.flush()
    pairs.sort(kind="quicksort")
    palette_sorted, frequencies_sorted = run_counts(pairs)
    pairs._mmap.close()
    del pairs
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    rank_order = np.argsort(frequencies_sorted, kind="stable")[::-1]
    palette_ranked = np.asarray(palette_sorted[rank_order], dtype=np.uint64)
    frequency_ranked = np.asarray(frequencies_sorted[rank_order], dtype=np.uint64)
    rank_by_sorted = np.empty(palette_sorted.size, dtype=np.uint32)
    rank_by_sorted[rank_order] = np.arange(palette_sorted.size, dtype=np.uint32)
    ranks = np.memmap(rank_path, mode="w+", dtype=np.uint32, shape=(rows,))
    for start in range(0, rows, CHUNK):
        end = min(start + CHUNK, rows)
        row_pairs = load_full_pair_chunk(
            zero16, one16, overflow_positions, overflow_zero, overflow_one, start, end
        )
        locations = np.searchsorted(palette_sorted, row_pairs)
        if not bool(np.array_equal(palette_sorted[locations], row_pairs)):
            raise RuntimeError("palette lookup mismatch")
        ranks[start:end] = rank_by_sorted[locations]
    ranks.flush()
    peak_rss = max(peak_rss, rss_bytes())

    symbol_counts = np.empty(ALPHABET, dtype=np.uint64)
    symbol_counts[:COMMON] = frequency_ranked[:COMMON]
    symbol_counts[ESCAPE] = frequency_ranked[COMMON:].sum(dtype=np.uint64)
    normalized = normalize_frequencies(symbol_counts)
    cumulative = np.empty(ALPHABET + 1, dtype=np.uint32)
    cumulative[0] = 0
    cumulative[1:] = np.cumsum(normalized, dtype=np.uint32)

    slots = np.memmap(slot_path, mode="w+", dtype=np.uint8, shape=(blocks, MAX_BLOCK_BYTES))
    lengths = np.empty(blocks, dtype=np.uint16)
    encode_blocks(ranks, normalized, cumulative, slots, lengths)
    slots.flush()

    main_offsets = np.empty(blocks + 1, dtype=np.uint32)
    main_offsets[0] = 0
    main_offsets[1:] = np.cumsum(lengths, dtype=np.uint32)
    main_bytes = int(main_offsets[-1])
    main_stream = np.empty(main_bytes, dtype=np.uint8)
    for block in range(blocks):
        left = int(main_offsets[block])
        right = int(main_offsets[block + 1])
        main_stream[left:right] = slots[block, :right - left]
    slots._mmap.close()
    del slots
    gc.collect()

    rare_counts = np.zeros(blocks, dtype=np.uint32)
    for block in range(blocks):
        start = block * BLOCK
        end = min(start + BLOCK, rows)
        rare_counts[block] = np.count_nonzero(ranks[start:end] >= COMMON)
    rare_offsets = np.empty(blocks + 1, dtype=np.uint32)
    rare_offsets[0] = 0
    rare_offsets[1:] = np.cumsum(rare_counts, dtype=np.uint32)
    rare_rows = int(rare_offsets[-1])
    rare_local = np.empty(rare_rows, dtype=np.uint32)
    rare_at = 0
    for start in range(0, rows, CHUNK):
        end = min(start + CHUNK, rows)
        chunk = np.asarray(ranks[start:end])
        selected = chunk[chunk >= COMMON] - np.uint32(COMMON)
        rare_local[rare_at:rare_at + selected.size] = selected
        rare_at += selected.size
    if rare_at != rare_rows or int(rare_local.max(initial=0)) >= (1 << 24):
        raise RuntimeError("rare rank packing mismatch")
    rare3 = pack_u24(rare_local)
    model24 = pack_u24(normalized)
    palette40 = pack_palette40(palette_ranked)
    pack_exact = bool(
        np.array_equal(unpack_u24(model24), normalized)
        and np.array_equal(unpack_u24(rare3), rare_local)
        and np.array_equal(unpack_palette40(palette40), palette_ranked)
    )
    peak_rss = max(peak_rss, rss_bytes())

    toy_rows = min(1024, rows)
    toy_blocks = math.ceil(toy_rows / BLOCK)
    toy_lengths = np.empty(toy_blocks, dtype=np.uint16)
    toy_slots = np.zeros((toy_blocks, MAX_BLOCK_BYTES), dtype=np.uint8)
    encode_blocks(ranks[:toy_rows], normalized, cumulative, toy_slots, toy_lengths)
    toy_offsets = np.empty(toy_blocks + 1, dtype=np.uint32)
    toy_offsets[0] = 0
    toy_offsets[1:] = np.cumsum(toy_lengths, dtype=np.uint32)
    toy_stream = np.concatenate([toy_slots[b, :toy_lengths[b]] for b in range(toy_blocks)])
    toy_rare_counts = np.asarray([
        np.count_nonzero(ranks[b * BLOCK:min((b + 1) * BLOCK, toy_rows)] >= COMMON)
        for b in range(toy_blocks)
    ], dtype=np.uint32)
    toy_rare_offsets = np.empty(toy_blocks + 1, dtype=np.uint32)
    toy_rare_offsets[0] = 0
    toy_rare_offsets[1:] = np.cumsum(toy_rare_counts, dtype=np.uint32)
    toy_rare_local = np.asarray(ranks[:toy_rows])
    toy_rare_local = toy_rare_local[toy_rare_local >= COMMON] - np.uint32(COMMON)
    toy_rare3 = pack_u24(toy_rare_local)
    toy_decoded, toy_stream_ok, toy_rare_ok = decode_all(
        toy_stream, toy_offsets, toy_rare3, toy_rare_offsets,
        normalized, cumulative, toy_rows,
    )
    toy_exact = bool(
        np.array_equal(toy_decoded, ranks[:toy_rows])
        and np.all(toy_stream_ok == 1)
        and np.all(toy_rare_ok == 1)
    )

    decoded, stream_ok, rare_ok = decode_all(
        main_stream, main_offsets, rare3, rare_offsets,
        normalized, cumulative, rows,
    )
    full_exact = bool(
        np.array_equal(decoded, ranks)
        and np.all(stream_ok == 1)
        and np.all(rare_ok == 1)
    )
    peak_rss = max(peak_rss, rss_bytes())

    rng = np.random.default_rng(714101)
    queries = rng.integers(0, rows, size=QUERY_COUNT, dtype=np.int64)
    warm = decode_queries(queries[:64], main_stream, main_offsets, rare3, rare_offsets, normalized, cumulative)
    if not bool(np.array_equal(warm, ranks[queries[:64]])):
        raise RuntimeError("warm query mismatch")
    latency_runs = []
    query_exact = True
    for _ in range(QUERY_RUNS):
        tick = time.perf_counter_ns()
        answers = decode_queries(queries, main_stream, main_offsets, rare3, rare_offsets, normalized, cumulative)
        latency_runs.append((time.perf_counter_ns() - tick) / 1000.0 / QUERY_COUNT)
        query_exact = query_exact and bool(np.array_equal(answers, ranks[queries]))
    query_p50 = float(np.median(latency_runs))
    query_p95 = float(np.percentile(latency_runs, 95))

    final = work / "final"
    final.mkdir()
    entries = {
        "main_stream": save_array(final, "main_stream", main_stream),
        "main_offsets": save_array(final, "main_offsets", main_offsets),
        "rare3": save_array(final, "rare3", rare3),
        "rare_offsets": save_array(final, "rare_offsets", rare_offsets),
        "model_freq24": save_array(final, "model_freq24", model24),
        "palette40": save_array(final, "palette40", palette40),
    }
    manifest = {
        "schema": "GLIM4_A_RPPER_TRUE_100M_V1",
        "configuration": {
            "rows": rows,
            "block": BLOCK,
            "common_ranks": COMMON,
            "escape_symbol": ESCAPE,
            "scale_bits": SCALE_BITS,
            "rans_lower_bound": RANS_L,
            "palette_fraction_bits": "20+20",
            "rare_rank_bytes": 3,
        },
        "arrays": entries,
        "source_manifest_sha256": sha256_file(source / "manifest.json"),
    }
    manifest_path = final / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    value_bytes = sum(path.stat().st_size for path in final.iterdir() if path.is_file())
    combined_bytes = FIXED_SDTL_ADDRESS_PREFIX_BYTES + value_bytes
    reduction = 1.0 - combined_bytes / OLD_COMBINED_BYTES

    entropy = float(-np.sum((frequency_ranked / rows) * np.log2(frequency_ranked / rows)))
    normalized_probability = normalized.astype(np.float64) / SCALE
    symbol_probability = symbol_counts.astype(np.float64) / rows
    main_cross_entropy = float(-np.sum(symbol_probability * np.log2(normalized_probability)))
    elapsed = time.perf_counter() - started
    peak_rss = max(peak_rss, rss_bytes())
    gates = {
        "row_count_exact": rows == ROWS_EXPECTED,
        "toy_roundtrip_exact": toy_exact,
        "full_rank_roundtrip_exact": full_exact,
        "all_block_stream_consumed": bool(np.all(stream_ok == 1)),
        "all_block_rare_consumed": bool(np.all(rare_ok == 1)),
        "pack_unpack_exact": pack_exact,
        "query_exact": query_exact,
        "value_bytes_le_40m": value_bytes <= 40_000_000,
        "combined_bytes_le_80m": combined_bytes <= 80_000_000,
        "reduction_ge_20pct": reduction >= 0.20,
        "query_p95_le_75us": query_p95 <= 75.0,
        "peak_rss_le_2gib": peak_rss <= 2 * (1 << 30),
        "elapsed_le_600s": elapsed <= 600.0,
    }
    verdict = "PASS_RPPER_TRUE_100M" if all(gates.values()) else "KILL_RPPER_TRUE_100M"
    result = {
        "schema": "GLIM4_A_RPPER_TRUE_100M_RESULT_V1",
        "verdict": verdict,
        "rows": rows,
        "palette_size": int(palette_ranked.size),
        "rare_rows": rare_rows,
        "palette_entropy_bits_per_row": entropy,
        "main_cross_entropy_bits_per_row": main_cross_entropy,
        "bytes": {
            "main_stream": int(main_stream.nbytes),
            "main_offsets": int(main_offsets.nbytes),
            "rare3": int(rare3.nbytes),
            "rare_offsets": int(rare_offsets.nbytes),
            "model_freq24": int(model24.nbytes),
            "palette40": int(palette40.nbytes),
            "actual_value_with_manifest": value_bytes,
            "fixed_sdtl_address_prefix": FIXED_SDTL_ADDRESS_PREFIX_BYTES,
            "combined_total": combined_bytes,
            "old_actual_combined": OLD_COMBINED_BYTES,
            "reduction_vs_old": reduction,
        },
        "latency_us_per_query": {
            "runs": latency_runs,
            "p50": query_p50,
            "p95": query_p95,
        },
        "peak_rss_bytes_observed": peak_rss,
        "elapsed_seconds": elapsed,
        "gates": gates,
        "claim_boundary": "Exact generic frozen KT-posterior codec; no BPC, semantic, or canonical ownership claim.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    ranks._mmap.close()
    del ranks
    gc.collect()
    final.rename(output)
    for temp_path in (pair_path, rank_path, slot_path):
        temp_path.unlink(missing_ok=True)
    work.rmdir()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
