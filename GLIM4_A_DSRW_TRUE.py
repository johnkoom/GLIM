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

import GLIM4_A_ELCC_LOCAL as elcc
import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc
from GLIM4_A_DSW_TRUE_1M import full_counts, save_array, sha256_file


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


@nb.njit
def count_rails(ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray) -> tuple[int, int, int]:
    bits_seen = 0
    long_zero = 0
    long_one = 0
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 64:
                if bit == 0:
                    long_zero += 1
                else:
                    long_one += 1
            bits_seen += 1
    return bits_seen, long_zero, long_one


@nb.njit
def emit_rails(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    zero_events: int,
    one_events: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zero_keys = np.empty(zero_events, dtype=np.uint64)
    one_keys = np.empty(one_events, dtype=np.uint64)
    short_zero = np.zeros(1 << 20, dtype=np.uint32)
    short_one = np.zeros(1 << 20, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    zero_at = 0
    one_at = 0
    global_zero = 0
    global_one = 0
    short_mask = np.uint64((1 << 20) - 1)
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bits_seen >= 64:
                if bit == 0:
                    zero_keys[zero_at] = rolling
                    zero_at += 1
                else:
                    one_keys[one_at] = rolling
                    one_at += 1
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
    if zero_at != zero_events or one_at != one_events:
        raise RuntimeError("rail emission mismatch")
    stats = np.asarray([global_zero, global_one, bits_seen], dtype=np.int64)
    return zero_keys, one_keys, short_zero, short_one, stats


@nb.njit
def run_counts(sorted_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sorted_keys.size == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    unique_size = 1
    for index in range(1, sorted_keys.size):
        if sorted_keys[index] != sorted_keys[index - 1]:
            unique_size += 1
    keys = np.empty(unique_size, dtype=np.uint64)
    counts = np.empty(unique_size, dtype=np.uint32)
    out = 0
    current = sorted_keys[0]
    count = 1
    for index in range(1, sorted_keys.size):
        value = sorted_keys[index]
        if value == current:
            count += 1
        else:
            keys[out] = current
            counts[out] = count
            out += 1
            current = value
            count = 1
    keys[out] = current
    counts[out] = count
    return keys, counts


@nb.njit
def merge_rails(
    zero_keys: np.ndarray,
    zero_counts: np.ndarray,
    one_keys: np.ndarray,
    one_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = 0
    j = 0
    size = 0
    while i < zero_keys.size or j < one_keys.size:
        if j >= one_keys.size or (i < zero_keys.size and zero_keys[i] < one_keys[j]):
            i += 1
        elif i >= zero_keys.size or one_keys[j] < zero_keys[i]:
            j += 1
        else:
            i += 1
            j += 1
        size += 1
    keys = np.empty(size, dtype=np.uint64)
    zeros = np.zeros(size, dtype=np.uint32)
    ones = np.zeros(size, dtype=np.uint32)
    i = 0
    j = 0
    out = 0
    while i < zero_keys.size or j < one_keys.size:
        if j >= one_keys.size or (i < zero_keys.size and zero_keys[i] < one_keys[j]):
            keys[out] = zero_keys[i]
            zeros[out] = zero_counts[i]
            i += 1
        elif i >= zero_keys.size or one_keys[j] < zero_keys[i]:
            keys[out] = one_keys[j]
            ones[out] = one_counts[j]
            j += 1
        else:
            keys[out] = zero_keys[i]
            zeros[out] = zero_counts[i]
            ones[out] = one_counts[j]
            i += 1
            j += 1
        out += 1
    return keys, zeros, ones


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--scale-label", required=True)
    parser.add_argument("--cache", type=Path, default=Path("GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"))
    parser.add_argument("--hash-source", type=Path, required=True)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--peak-gib-gate", type=float, required=True)
    parser.add_argument("--elapsed-gate", type=float, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    result_path = args.result.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    train, _, chars, _ = elcc.fixed_inputs(args.cache, args.train_chars)
    tables, _ = lcc.code_tables(chars, train, 714101)
    codes, lengths = tables["TRUE"]
    total_bits, zero_events, one_events = count_rails(train, codes, lengths)
    zero_rail, one_rail, short_zero, short_one, emitted_stats = emit_rails(
        train, codes, lengths, zero_events, one_events
    )
    long_events = zero_events + one_events
    peak_rss = max(peak_rss, rss_bytes())
    print(
        f"[DSRW-{args.scale_label}] bits={total_bits:,} rails={zero_events:,}/{one_events:,}",
        flush=True,
    )

    zero_rail.sort(kind="quicksort")
    zero_unique, zero_run_counts = run_counts(zero_rail)
    del zero_rail
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())
    one_rail.sort(kind="quicksort")
    one_unique, one_run_counts = run_counts(one_rail)
    del one_rail
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())
    unique_keys, zeros, ones = merge_rails(
        zero_unique, zero_run_counts, one_unique, one_run_counts
    )
    del zero_unique, zero_run_counts, one_unique, one_run_counts
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    totals = zeros.astype(np.uint64) + ones.astype(np.uint64)
    event_conservation = int(totals.sum(dtype=np.uint64)) == long_events == total_bits - 64
    live_mask = totals >= 2
    dead_rows = int((~live_mask).sum())
    live_keys = np.asarray(unique_keys[live_mask], dtype=np.uint64)
    live_zero = np.asarray(zeros[live_mask], dtype=np.uint32)
    live_one = np.asarray(ones[live_mask], dtype=np.uint32)
    del unique_keys, zeros, ones, totals, live_mask
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    overflow_mask = (live_zero > 65535) | (live_one > 65535)
    overflow_positions = np.flatnonzero(overflow_mask).astype(np.uint32)
    overflow_zero = live_zero[overflow_mask].astype(np.uint32)
    overflow_one = live_one[overflow_mask].astype(np.uint32)
    zero16 = np.minimum(live_zero, 65535).astype(np.uint16)
    one16 = np.minimum(live_one, 65535).astype(np.uint16)

    hash_root = args.hash_source.resolve()
    hash_manifest = json.loads((hash_root / "manifest.json").read_text(encoding="utf-8"))
    hash_build = json.loads((hash_root / "build.json").read_text(encoding="utf-8"))
    hash_keys = np.load(hash_root / "keys.npy", mmap_mode="r", allow_pickle=False)
    hash_zero, hash_one = full_counts(
        np.load(hash_root / "zero16.npy", mmap_mode="r", allow_pickle=False),
        np.load(hash_root / "one16.npy", mmap_mode="r", allow_pickle=False),
        np.load(hash_root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False),
        np.load(hash_root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False),
        np.load(hash_root / "overflow_one.npy", mmap_mode="r", allow_pickle=False),
    )
    hash_live_sum = int(hash_zero.sum(dtype=np.uint64) + hash_one.sum(dtype=np.uint64))
    hash_dead_rows = int(hash_build["packing"]["dead_rows"])
    hash_dropped = int(hash_build["hash_table"]["dropped_updates"])
    collision_accounting_exact = long_events == hash_live_sum + hash_dead_rows + hash_dropped
    locations = np.searchsorted(live_keys, hash_keys)
    all_hash_live_present = bool(
        np.all(locations < live_keys.size) and np.array_equal(live_keys[locations], hash_keys)
    )
    component_non_decrease = bool(
        all_hash_live_present
        and np.all(live_zero[locations] >= hash_zero)
        and np.all(live_one[locations] >= hash_one)
    )
    short_exact = bool(
        np.array_equal(short_zero, np.load(hash_root / "short_zero.npy", mmap_mode="r"))
        and np.array_equal(short_one, np.load(hash_root / "short_one.npy", mmap_mode="r"))
    )
    hash_stats = np.load(hash_root / "stats.npy", mmap_mode="r", allow_pickle=False)
    global_exact = (
        int(emitted_stats[0]) == int(hash_stats[3])
        and int(emitted_stats[1]) == int(hash_stats[4])
        and int(emitted_stats[2]) == int(hash_stats[5])
    )
    stats = np.asarray(
        [live_keys.size + dead_rows, long_events - (live_keys.size + dead_rows), 0,
         int(emitted_stats[0]), int(emitted_stats[1]), total_bits],
        dtype=np.int64,
    )

    arrays = {
        "keys": live_keys,
        "zero16": zero16,
        "one16": one16,
        "overflow_positions": overflow_positions,
        "overflow_zero": overflow_zero,
        "overflow_one": overflow_one,
        "short_zero": short_zero,
        "short_one": short_one,
        "stats": stats,
        "codes": np.asarray(codes),
        "lengths": np.asarray(lengths),
    }
    reference_exact = True
    reference_checks: dict[str, bool] = {}
    if args.reference_source is not None:
        reference_root = args.reference_source.resolve()
        for name, array in arrays.items():
            expected = np.load(reference_root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            reference_checks[name] = bool(np.array_equal(array, expected))
        reference_exact = all(reference_checks.values())

    temp = Path(tempfile.mkdtemp(prefix=f"_dsrw_{args.scale_label.lower()}_", dir=output.parent))
    entries = {name: save_array(temp, name, array) for name, array in arrays.items()}
    deployed_bytes = sum(entry["file_bytes"] for entry in entries.values())
    raw_array_bytes = sum(entry["array_bytes"] for entry in entries.values())
    manifest = {
        "schema": f"GLIM4_A_DSRW_TRUE_{args.scale_label}_V1",
        "arm": "TRUE",
        "configuration": {
            "train_chars": args.train_chars,
            "writer": "direct zero/one split-rail in-place sort and run merge",
            "sort_kind": "quicksort",
            "seed": 714101,
            "cache_sha256": sha256_file(args.cache),
        },
        "arrays": entries,
        "deployed_bytes": deployed_bytes,
        "raw_array_bytes": raw_array_bytes,
    }
    (temp / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp.rename(output)

    elapsed = time.perf_counter() - started
    overflow_exact = bool(
        np.array_equal(zero16[overflow_positions], np.minimum(overflow_zero, 65535).astype(np.uint16))
        and np.array_equal(one16[overflow_positions], np.minimum(overflow_one, 65535).astype(np.uint16))
    )
    gates = {
        "event_conservation_exact": event_conservation,
        "dropped_events_zero": int(stats[2]) == 0,
        "hash_collision_accounting_exact": collision_accounting_exact,
        "live_keys_sorted_unique": bool(np.all(live_keys[1:] > live_keys[:-1])),
        "live_counts_at_least_two": bool(np.all(live_zero.astype(np.uint64) + live_one.astype(np.uint64) >= 2)),
        "overflow_sidecar_exact": overflow_exact,
        "order20_counts_exact": short_exact,
        "global_counts_exact": global_exact,
        "all_hash_live_keys_present": all_hash_live_present,
        "hash_live_components_non_decrease": component_non_decrease,
        "reference_arrays_exact_if_requested": reference_exact,
        "peak_rss_gate": peak_rss <= args.peak_gib_gate * (1 << 30),
        "elapsed_gate": elapsed <= args.elapsed_gate,
    }
    verdict = f"PASS_DSRW_TRUE_{args.scale_label}" if all(gates.values()) else f"KILL_DSRW_TRUE_{args.scale_label}"
    result = {
        "schema": f"GLIM4_A_DSRW_TRUE_{args.scale_label}_RESULT_V1",
        "verdict": verdict,
        "train_bits": total_bits,
        "zero_events": zero_events,
        "one_events": one_events,
        "long_events": long_events,
        "unique_rows_before_prune": int(live_keys.size + dead_rows),
        "dead_singleton_rows": dead_rows,
        "live_rows": int(live_keys.size),
        "overflow_rows": int(overflow_positions.size),
        "hash_reported_drops_recovered": hash_dropped,
        "hash_live_rows": int(hash_keys.size),
        "live_row_delta_vs_hash": int(live_keys.size - hash_keys.size),
        "deployed_bytes": deployed_bytes,
        "hash_source_deployed_bytes": int(hash_manifest["deployed_bytes"]),
        "peak_rss_bytes_observed": peak_rss,
        "elapsed_seconds": elapsed,
        "reference_checks": reference_checks,
        "gates": gates,
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": "Exact split-rail sorted writer; no BPC, semantic, or Transformer claim.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
