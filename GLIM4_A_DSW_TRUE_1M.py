from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numba as nb
import numpy as np
import psutil

import GLIM4_A_ELCC_LOCAL as elcc
import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


@nb.njit
def emit_events(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    total_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    events = total_bits - 64
    keys = np.empty(events, dtype=np.uint64)
    targets = np.empty(events, dtype=np.uint8)
    short_zero = np.zeros(1 << 20, dtype=np.uint32)
    short_one = np.zeros(1 << 20, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    event_index = 0
    global_zero = 0
    global_one = 0
    short_mask = np.uint64((1 << 20) - 1)
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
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
    if event_index != events or bits_seen != total_bits:
        raise RuntimeError("event emission length mismatch")
    stats = np.asarray([global_zero, global_one, bits_seen], dtype=np.int64)
    return keys, targets, short_zero, short_one, stats


def full_counts(
    zero16: np.ndarray,
    one16: np.ndarray,
    positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zero = np.asarray(zero16, dtype=np.uint32).copy()
    one = np.asarray(one16, dtype=np.uint32).copy()
    zero[positions] = overflow_zero
    one[positions] = overflow_one
    return zero, one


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"))
    parser.add_argument("--hash-source", type=Path, default=Path("GLIM4_A_ELCC_1M_20260830/TRUE"))
    parser.add_argument("--output", type=Path, default=Path("GLIM4_A_DSW_TRUE_1M_20260830"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json"))
    args = parser.parse_args()
    output = args.output.resolve()
    result_path = args.result.resolve()
    if output.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite output")

    started = time.perf_counter()
    peak_rss = rss_bytes()
    train, _, chars, _ = elcc.fixed_inputs(args.cache, 1_000_000)
    tables, _ = lcc.code_tables(chars, train, 714101)
    codes, lengths = tables["TRUE"]
    total_bits = int(np.asarray(lengths[train], dtype=np.int64).sum(dtype=np.int64))
    keys, targets, short_zero, short_one, emitted_stats = emit_events(
        train, codes, lengths, total_bits
    )
    peak_rss = max(peak_rss, rss_bytes())
    long_events = int(keys.size)
    print(f"[DSW-1M] bits={total_bits:,} long_events={long_events:,}", flush=True)

    order = np.argsort(keys, kind="quicksort")
    sorted_keys = keys[order]
    sorted_targets = targets[order]
    del keys, targets, order
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    starts = np.empty(long_events, dtype=bool)
    starts[0] = True
    starts[1:] = sorted_keys[1:] != sorted_keys[:-1]
    run_starts = np.flatnonzero(starts)
    unique_keys = sorted_keys[run_starts]
    ones = np.add.reduceat(sorted_targets, run_starts, dtype=np.uint64)
    run_ends = np.empty(run_starts.size, dtype=np.int64)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = long_events
    totals = (run_ends - run_starts).astype(np.uint64)
    zeros = totals - ones
    del sorted_keys, sorted_targets, starts, run_ends, run_starts
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    event_conservation = int(totals.sum(dtype=np.uint64)) == long_events == total_bits - 64
    live_mask = totals >= 2
    dead_rows = int((~live_mask).sum())
    live_keys = np.asarray(unique_keys[live_mask], dtype=np.uint64)
    live_zero = np.asarray(zeros[live_mask], dtype=np.uint64)
    live_one = np.asarray(ones[live_mask], dtype=np.uint64)
    overflow_mask = (live_zero > 65535) | (live_one > 65535)
    overflow_positions = np.flatnonzero(overflow_mask).astype(np.uint32)
    overflow_zero = live_zero[overflow_mask].astype(np.uint32)
    overflow_one = live_one[overflow_mask].astype(np.uint32)
    zero16 = np.minimum(live_zero, 65535).astype(np.uint16)
    one16 = np.minimum(live_one, 65535).astype(np.uint16)
    del unique_keys, zeros, ones, totals, live_mask, live_zero, live_one, overflow_mask
    gc.collect()
    peak_rss = max(peak_rss, rss_bytes())

    hash_root = args.hash_source.resolve()
    hash_manifest = json.loads((hash_root / "manifest.json").read_text(encoding="utf-8"))
    hash_build = json.loads((hash_root / "build.json").read_text(encoding="utf-8"))
    hash_keys = np.load(hash_root / "keys.npy", mmap_mode="r", allow_pickle=False)
    hash_zero16 = np.load(hash_root / "zero16.npy", mmap_mode="r", allow_pickle=False)
    hash_one16 = np.load(hash_root / "one16.npy", mmap_mode="r", allow_pickle=False)
    hash_overflow_positions = np.load(hash_root / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    hash_overflow_zero = np.load(hash_root / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    hash_overflow_one = np.load(hash_root / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    hash_zero, hash_one = full_counts(
        hash_zero16, hash_one16, hash_overflow_positions, hash_overflow_zero, hash_overflow_one
    )
    hash_live_count_sum = int(hash_zero.sum(dtype=np.uint64) + hash_one.sum(dtype=np.uint64))
    hash_dead_rows = int(hash_build["packing"]["dead_rows"])
    hash_dropped = int(hash_build["hash_table"]["dropped_updates"])
    collision_accounting_exact = long_events == hash_live_count_sum + hash_dead_rows + hash_dropped
    locations = np.searchsorted(live_keys, hash_keys)
    all_hash_live_present = bool(
        np.all(locations < live_keys.size) and np.array_equal(live_keys[locations], hash_keys)
    )
    component_non_decrease = False
    if all_hash_live_present:
        component_non_decrease = bool(
            np.all(zero16[locations].astype(np.uint32) >= hash_zero)
            and np.all(one16[locations].astype(np.uint32) >= hash_one)
        )
    short_zero_hash = np.load(hash_root / "short_zero.npy", mmap_mode="r", allow_pickle=False)
    short_one_hash = np.load(hash_root / "short_one.npy", mmap_mode="r", allow_pickle=False)
    short_exact = bool(
        np.array_equal(short_zero, short_zero_hash)
        and np.array_equal(short_one, short_one_hash)
    )
    global_exact = (
        int(emitted_stats[0]) == int(np.load(hash_root / "stats.npy")[3])
        and int(emitted_stats[1]) == int(np.load(hash_root / "stats.npy")[4])
        and int(emitted_stats[2]) == int(np.load(hash_root / "stats.npy")[5])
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
    temp = Path(tempfile.mkdtemp(prefix="_dsw1m_", dir=output.parent))
    entries = {name: save_array(temp, name, array) for name, array in arrays.items()}
    deployed_bytes = sum(entry["file_bytes"] for entry in entries.values())
    raw_array_bytes = sum(entry["array_bytes"] for entry in entries.values())
    manifest = {
        "schema": "GLIM4_A_DSW_TRUE_1M_V1",
        "arm": "TRUE",
        "configuration": {
            "train_chars": 1_000_000,
            "writer": "direct context64/next-bit sort and run aggregate",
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
    gates = {
        "event_conservation_exact": event_conservation,
        "dropped_events_zero": int(stats[2]) == 0,
        "hash_collision_accounting_exact": collision_accounting_exact,
        "live_keys_sorted_unique": bool(np.all(live_keys[1:] > live_keys[:-1])),
        "live_counts_at_least_two": bool(np.all(zero16.astype(np.uint32) + one16.astype(np.uint32) >= 2)),
        "overflow_sidecar_exact": bool(
            np.array_equal(zero16[overflow_positions], np.minimum(overflow_zero, 65535).astype(np.uint16))
            and np.array_equal(one16[overflow_positions], np.minimum(overflow_one, 65535).astype(np.uint16))
        ),
        "order20_counts_exact": short_exact,
        "global_counts_exact": global_exact,
        "all_hash_live_keys_present": all_hash_live_present,
        "hash_live_components_non_decrease": component_non_decrease,
        "peak_rss_le_2gib": peak_rss <= 2 * (1 << 30),
        "elapsed_le_300s": elapsed <= 300.0,
    }
    verdict = "PASS_DSW_TRUE_1M" if all(gates.values()) else "KILL_DSW_IN_MEMORY_TRUE_1M"
    result = {
        "schema": "GLIM4_A_DSW_TRUE_1M_RESULT_V1",
        "verdict": verdict,
        "train_bits": total_bits,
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
        "gates": gates,
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": "Exact in-memory sorted writer smoke; no external-memory, BPC, or semantic claim.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
