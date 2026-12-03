from __future__ import annotations

import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

import numba as nb
import numpy as np
import psutil

import GLIM4_A_ELCC_LOCAL as elcc
import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc
from GLIM4_A_DSRW_TRUE import merge_rails, run_counts
from GLIM4_A_DSW_TRUE_1M import sha256_file


SHARD_BITS = 8
SHARDS = 1 << SHARD_BITS
BUCKETS = SHARDS * 2
COPY_CHUNK = 1_000_000


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


@nb.njit
def count_buckets(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
) -> tuple[int, np.ndarray]:
    bucket_counts = np.zeros(BUCKETS, dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 64:
                shard = int(rolling >> np.uint64(64 - SHARD_BITS))
                bucket_counts[bit * SHARDS + shard] += np.uint64(1)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    return bits_seen, bucket_counts


@nb.njit
def emit_buckets(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    starts: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cursors = starts.copy()
    short_zero = np.zeros(1 << 20, dtype=np.uint32)
    short_one = np.zeros(1 << 20, dtype=np.uint32)
    rolling = np.uint64(0)
    short_mask = np.uint64((1 << 20) - 1)
    bits_seen = 0
    global_zero = 0
    global_one = 0
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 64:
                shard = int(rolling >> np.uint64(64 - SHARD_BITS))
                bucket = bit * SHARDS + shard
                at = int(cursors[bucket])
                events[at] = rolling
                cursors[bucket] += np.uint64(1)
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
    stats = np.asarray([global_zero, global_one, bits_seen], dtype=np.int64)
    return cursors, short_zero, short_one, stats


def array_entry(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> dict:
    return {
        "file": path.name,
        "dtype": str(np.dtype(dtype)),
        "shape": list(shape),
        "array_bytes": int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize,
        "file_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
    }


def save_plain(root: Path, name: str, array: np.ndarray) -> dict:
    path = root / f"{name}.npy"
    np.save(path, np.ascontiguousarray(array), allow_pickle=False)
    return array_entry(path, array.dtype, tuple(array.shape))


def restore_selected(
    zero16: np.ndarray,
    one16: np.ndarray,
    locations: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zero = np.asarray(zero16[locations], dtype=np.uint32)
    one = np.asarray(one16[locations], dtype=np.uint32)
    if overflow_positions.size:
        where = np.searchsorted(overflow_positions, locations)
        valid = where < overflow_positions.size
        matched = np.zeros(locations.size, dtype=bool)
        matched[valid] = overflow_positions[where[valid]] == locations[valid]
        zero[matched] = overflow_zero[where[matched]]
        one[matched] = overflow_one[where[matched]]
    return zero, one


def restore_source_chunk(
    zero16: np.ndarray,
    one16: np.ndarray,
    start: int,
    end: int,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zero = np.asarray(zero16[start:end], dtype=np.uint32)
    one = np.asarray(one16[start:end], dtype=np.uint32)
    left = int(np.searchsorted(overflow_positions, start))
    right = int(np.searchsorted(overflow_positions, end))
    if right > left:
        local = overflow_positions[left:right].astype(np.int64) - start
        zero[local] = overflow_zero[left:right]
        one[local] = overflow_one[left:right]
    return zero, one


def compare_hash_source(output_root: Path, hash_root: Path, long_events: int, dead_rows: int) -> dict:
    out_keys = np.load(output_root / "keys.npy", mmap_mode="r", allow_pickle=False)
    out_zero16 = np.load(output_root / "zero16.npy", mmap_mode="r", allow_pickle=False)
    out_one16 = np.load(output_root / "one16.npy", mmap_mode="r", allow_pickle=False)
    out_op = np.load(output_root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    out_oz = np.load(output_root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    out_oo = np.load(output_root / "overflow_one.npy", mmap_mode="r", allow_pickle=False)

    hash_keys = np.load(hash_root / "keys.npy", mmap_mode="r", allow_pickle=False)
    hash_zero16 = np.load(hash_root / "zero16.npy", mmap_mode="r", allow_pickle=False)
    hash_one16 = np.load(hash_root / "one16.npy", mmap_mode="r", allow_pickle=False)
    hash_op = np.load(hash_root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    hash_oz = np.load(hash_root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    hash_oo = np.load(hash_root / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    build = json.loads((hash_root / "build.json").read_text(encoding="utf-8"))

    all_present = True
    nondecrease = True
    hash_live_sum = 0
    for start in range(0, hash_keys.size, COPY_CHUNK):
        end = min(start + COPY_CHUNK, hash_keys.size)
        keys = np.asarray(hash_keys[start:end])
        locations = np.searchsorted(out_keys, keys)
        valid = locations < out_keys.size
        if not bool(np.all(valid)):
            all_present = False
            nondecrease = False
            break
        if not bool(np.array_equal(out_keys[locations], keys)):
            all_present = False
            nondecrease = False
            break
        out_zero, out_one = restore_selected(
            out_zero16, out_one16, locations, out_op, out_oz, out_oo
        )
        hash_zero, hash_one = restore_source_chunk(
            hash_zero16, hash_one16, start, end, hash_op, hash_oz, hash_oo
        )
        hash_live_sum += int(hash_zero.sum(dtype=np.uint64) + hash_one.sum(dtype=np.uint64))
        if not bool(np.all(out_zero >= hash_zero) and np.all(out_one >= hash_one)):
            nondecrease = False

    hash_dead = int(build["packing"]["dead_rows"])
    hash_dropped = int(build["hash_table"]["dropped_updates"])
    collision_exact = long_events == hash_live_sum + hash_dead + hash_dropped
    return {
        "all_hash_live_keys_present": all_present,
        "hash_live_components_nondecrease": nondecrease,
        "hash_collision_accounting_exact": collision_exact,
        "hash_live_count_sum": hash_live_sum,
        "hash_dead_rows": hash_dead,
        "hash_dropped_updates": hash_dropped,
        "exact_dead_rows": dead_rows,
    }


def arrays_equal(left_root: Path, right_root: Path, names: list[str]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for name in names:
        left = np.load(left_root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        right = np.load(right_root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        checks[name] = bool(np.array_equal(left, right))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--scale-label", required=True)
    parser.add_argument("--cache", type=Path, default=Path("GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"))
    parser.add_argument("--hash-source", type=Path, required=True)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--peak-bytes-gate", type=int, required=True)
    parser.add_argument("--elapsed-gate", type=float, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    result_path = args.result.resolve()
    hash_root = args.hash_source.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    train, _, chars, _ = elcc.fixed_inputs(args.cache, args.train_chars)
    tables, _ = lcc.code_tables(chars, train, 714101)
    codes, lengths = tables["TRUE"]

    total_bits, bucket_counts = count_buckets(train, codes, lengths)
    long_events = total_bits - 64
    starts = np.zeros(BUCKETS, dtype=np.uint64)
    starts[1:] = np.cumsum(bucket_counts[:-1], dtype=np.uint64)
    bucket_count_exact = int(bucket_counts.sum(dtype=np.uint64)) == long_events

    work = Path(tempfile.mkdtemp(prefix=f"_bsew_{args.scale_label.lower()}_", dir=output.parent))
    event_path = work / "events.u64"
    events = np.memmap(event_path, mode="w+", dtype=np.uint64, shape=(long_events,))
    cursors, short_zero, short_one, emitted_stats = emit_buckets(
        train, codes, lengths, starts, events
    )
    ends = starts + bucket_counts
    bucket_fill_exact = bool(np.array_equal(cursors, ends))
    events.flush()
    peak_rss = max(peak_rss, rss_bytes())
    print(
        f"[BSEW-{args.scale_label}] bits={total_bits:,} events={long_events:,} "
        f"event_file={event_path.stat().st_size:,}",
        flush=True,
    )

    raw_keys_path = work / "live_keys.u64"
    raw_zero_path = work / "live_zero.u32"
    raw_one_path = work / "live_one.u32"
    live_rows = 0
    dead_rows = 0
    unique_rows = 0
    reduced_events = 0
    overflow_rows = 0
    with raw_keys_path.open("wb") as key_handle, raw_zero_path.open("wb") as zero_handle, raw_one_path.open("wb") as one_handle:
        for shard in range(SHARDS):
            z0 = int(starts[shard])
            z1 = int(ends[shard])
            o0 = int(starts[SHARDS + shard])
            o1 = int(ends[SHARDS + shard])
            zero_view = events[z0:z1]
            one_view = events[o0:o1]
            if zero_view.size:
                zero_view.sort(kind="quicksort")
            if one_view.size:
                one_view.sort(kind="quicksort")
            zero_keys, zero_counts = run_counts(zero_view)
            one_keys, one_counts = run_counts(one_view)
            keys, zeros, ones = merge_rails(zero_keys, zero_counts, one_keys, one_counts)
            totals = zeros.astype(np.uint64) + ones.astype(np.uint64)
            reduced_events += int(totals.sum(dtype=np.uint64))
            unique_rows += int(keys.size)
            live = totals >= 2
            dead_rows += int((~live).sum())
            live_keys = np.asarray(keys[live], dtype=np.uint64)
            live_zero = np.asarray(zeros[live], dtype=np.uint32)
            live_one = np.asarray(ones[live], dtype=np.uint32)
            live_rows += int(live_keys.size)
            overflow_rows += int(np.count_nonzero((live_zero > 65535) | (live_one > 65535)))
            live_keys.tofile(key_handle)
            live_zero.tofile(zero_handle)
            live_one.tofile(one_handle)
            del zero_view, one_view, zero_keys, zero_counts, one_keys, one_counts
            del keys, zeros, ones, totals, live, live_keys, live_zero, live_one
            if shard % 32 == 31:
                events.flush()
                gc.collect()
                peak_rss = max(peak_rss, rss_bytes())
                print(f"[BSEW-{args.scale_label}] shard={shard + 1}/{SHARDS}", flush=True)

    events.flush()
    del events
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    final = work / "final"
    final.mkdir()
    keys_out = np.lib.format.open_memmap(final / "keys.npy", mode="w+", dtype=np.uint64, shape=(live_rows,))
    zero_out = np.lib.format.open_memmap(final / "zero16.npy", mode="w+", dtype=np.uint16, shape=(live_rows,))
    one_out = np.lib.format.open_memmap(final / "one16.npy", mode="w+", dtype=np.uint16, shape=(live_rows,))
    op_out = np.lib.format.open_memmap(final / "overflow_positions.npy", mode="w+", dtype=np.uint32, shape=(overflow_rows,))
    oz_out = np.lib.format.open_memmap(final / "overflow_zero.npy", mode="w+", dtype=np.uint32, shape=(overflow_rows,))
    oo_out = np.lib.format.open_memmap(final / "overflow_one.npy", mode="w+", dtype=np.uint32, shape=(overflow_rows,))
    raw_keys = np.memmap(raw_keys_path, mode="r", dtype=np.uint64, shape=(live_rows,))
    raw_zero = np.memmap(raw_zero_path, mode="r", dtype=np.uint32, shape=(live_rows,))
    raw_one = np.memmap(raw_one_path, mode="r", dtype=np.uint32, shape=(live_rows,))
    overflow_at = 0
    for start in range(0, live_rows, COPY_CHUNK):
        end = min(start + COPY_CHUNK, live_rows)
        zeros = np.asarray(raw_zero[start:end])
        ones = np.asarray(raw_one[start:end])
        keys_out[start:end] = raw_keys[start:end]
        zero_out[start:end] = np.minimum(zeros, 65535).astype(np.uint16)
        one_out[start:end] = np.minimum(ones, 65535).astype(np.uint16)
        mask = (zeros > 65535) | (ones > 65535)
        count = int(mask.sum())
        if count:
            op_out[overflow_at:overflow_at + count] = np.flatnonzero(mask).astype(np.uint32) + start
            oz_out[overflow_at:overflow_at + count] = zeros[mask]
            oo_out[overflow_at:overflow_at + count] = ones[mask]
            overflow_at += count
    if overflow_at != overflow_rows:
        raise RuntimeError("overflow row accounting mismatch")
    for array in (keys_out, zero_out, one_out, op_out, oz_out, oo_out):
        array.flush()
    del raw_keys, raw_zero, raw_one, keys_out, zero_out, one_out, op_out, oz_out, oo_out
    gc.collect()

    stats = np.asarray(
        [unique_rows, long_events - unique_rows, 0,
         int(emitted_stats[0]), int(emitted_stats[1]), total_bits],
        dtype=np.int64,
    )
    entries = {
        "keys": array_entry(final / "keys.npy", np.uint64, (live_rows,)),
        "zero16": array_entry(final / "zero16.npy", np.uint16, (live_rows,)),
        "one16": array_entry(final / "one16.npy", np.uint16, (live_rows,)),
        "overflow_positions": array_entry(final / "overflow_positions.npy", np.uint32, (overflow_rows,)),
        "overflow_zero": array_entry(final / "overflow_zero.npy", np.uint32, (overflow_rows,)),
        "overflow_one": array_entry(final / "overflow_one.npy", np.uint32, (overflow_rows,)),
        "short_zero": save_plain(final, "short_zero", short_zero),
        "short_one": save_plain(final, "short_one", short_one),
        "stats": save_plain(final, "stats", stats),
        "codes": save_plain(final, "codes", np.asarray(codes)),
        "lengths": save_plain(final, "lengths", np.asarray(lengths)),
    }
    deployed_bytes = sum(entry["file_bytes"] for entry in entries.values())
    manifest = {
        "schema": f"GLIM4_A_BSEW_TRUE_{args.scale_label}_V1",
        "arm": "TRUE",
        "configuration": {
            "train_chars": args.train_chars,
            "writer": "two-pass target-bit plus high8-key sharded mmap sort/run aggregate",
            "context_bits": 64,
            "shard_bits": SHARD_BITS,
            "bucket_count": BUCKETS,
            "sort_kind": "quicksort",
            "seed": 714101,
            "cache_sha256": sha256_file(args.cache),
        },
        "arrays": entries,
        "deployed_bytes": deployed_bytes,
        "raw_array_bytes": sum(entry["array_bytes"] for entry in entries.values()),
    }
    (final / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    hash_checks = compare_hash_source(final, hash_root, long_events, dead_rows)
    short_exact = bool(
        np.array_equal(short_zero, np.load(hash_root / "short_zero.npy", mmap_mode="r", allow_pickle=False))
        and np.array_equal(short_one, np.load(hash_root / "short_one.npy", mmap_mode="r", allow_pickle=False))
    )
    hash_stats = np.load(hash_root / "stats.npy", mmap_mode="r", allow_pickle=False)
    global_exact = (
        int(emitted_stats[0]) == int(hash_stats[3])
        and int(emitted_stats[1]) == int(hash_stats[4])
        and int(emitted_stats[2]) == int(hash_stats[5])
    )

    reference_checks: dict[str, bool] = {}
    reference_exact = True
    if args.reference_source is not None:
        reference_checks = arrays_equal(
            final,
            args.reference_source.resolve(),
            ["keys", "zero16", "one16", "overflow_positions", "overflow_zero", "overflow_one",
             "short_zero", "short_one", "stats", "codes", "lengths"],
        )
        reference_exact = all(reference_checks.values())

    check_keys = np.load(final / "keys.npy", mmap_mode="r", allow_pickle=False)
    check_zero = np.load(final / "zero16.npy", mmap_mode="r", allow_pickle=False)
    check_one = np.load(final / "one16.npy", mmap_mode="r", allow_pickle=False)
    sorted_unique = bool(np.all(check_keys[1:] > check_keys[:-1]))
    live_counts = check_zero.astype(np.uint32) + check_one.astype(np.uint32)
    live_at_least_two = bool(np.all(live_counts >= 2))
    del check_keys, check_zero, check_one, live_counts
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())
    elapsed = time.perf_counter() - started
    event_file_exact = event_path.stat().st_size == 8 * long_events

    gates = {
        "bucket_count_exact": bucket_count_exact,
        "bucket_fill_exact": bucket_fill_exact,
        "event_conservation_exact": reduced_events == long_events,
        "dropped_events_zero": int(stats[2]) == 0,
        "event_file_exact_bytes": event_file_exact,
        "globally_sorted_unique": sorted_unique,
        "live_counts_at_least_two": live_at_least_two,
        "order20_counts_exact": short_exact,
        "global_counts_exact": global_exact,
        "all_hash_live_keys_present": hash_checks["all_hash_live_keys_present"],
        "hash_live_components_nondecrease": hash_checks["hash_live_components_nondecrease"],
        "hash_collision_accounting_exact": hash_checks["hash_collision_accounting_exact"],
        "reference_exact_if_supplied": reference_exact,
        "peak_rss_gate": peak_rss < args.peak_bytes_gate,
        "elapsed_gate": elapsed <= args.elapsed_gate,
    }
    verdict = f"PASS_BSEW_TRUE_{args.scale_label}" if all(gates.values()) else f"KILL_BSEW_TRUE_{args.scale_label}"
    result = {
        "schema": f"GLIM4_A_BSEW_TRUE_{args.scale_label}_RESULT_V1",
        "verdict": verdict,
        "train_chars": args.train_chars,
        "train_bits": total_bits,
        "long_events": long_events,
        "unique_rows_before_prune": unique_rows,
        "dead_singleton_rows": dead_rows,
        "live_rows": live_rows,
        "overflow_rows": overflow_rows,
        "event_file_bytes": event_path.stat().st_size,
        "deployed_bytes": deployed_bytes,
        "peak_rss_bytes_observed": peak_rss,
        "elapsed_seconds": elapsed,
        "hash_checks": hash_checks,
        "reference_checks": reference_checks,
        "gates": gates,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    del hash_stats
    gc.collect()
    final.rename(output)
    shutil.rmtree(work)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
