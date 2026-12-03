from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import numba as nb
import numpy as np

from GLIM4_A_SDTL_NATIVE_READ_TRUE_1M import (
    absent_sample,
    batch_timings,
    binary_lookup_batch,
    packed_rank,
    sha256_file,
)


PREFIX_BITS = 18
REMAINING_BITS = 64 - PREFIX_BITS


@nb.njit
def prefix_lookup_batch(
    queries: np.ndarray,
    prefix_start: np.ndarray,
    prefix_end: np.ndarray,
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
        prefix = int(query >> np.uint64(REMAINING_BITS))
        start = np.int64(prefix_start[prefix])
        end = np.int64(prefix_end[prefix])
        alive = start <= end
        if alive:
            for shift in range(REMAINING_BITS - 1, -1, -1):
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


def make_prefix_table(x0: np.ndarray, x1: np.ndarray, c1: int) -> tuple[np.ndarray, np.ndarray]:
    rank0 = np.concatenate(([0], np.cumsum(x0, dtype=np.uint64)))
    rank1 = np.concatenate(([0], np.cumsum(x1, dtype=np.uint64)))
    prefixes = np.arange(1 << PREFIX_BITS, dtype=np.uint64)
    start = np.ones(prefixes.size, dtype=np.int64)
    end = np.full(prefixes.size, x0.size, dtype=np.int64)
    active = np.ones(prefixes.size, dtype=bool)
    for shift in range(PREFIX_BITS - 1, -1, -1):
        positions = np.flatnonzero(active)
        bits = ((prefixes[positions] >> np.uint64(shift)) & np.uint64(1)).astype(np.uint8)
        old_start = start[positions]
        old_end = end[positions]
        next_start = np.empty(positions.size, dtype=np.int64)
        next_end = np.empty(positions.size, dtype=np.int64)
        for bit, rank, offset in ((0, rank0, 0), (1, rank1, c1)):
            pick = bits == bit
            if bool(np.any(pick)):
                next_start[pick] = 2 + offset + rank[old_start[pick] - 1]
                next_end[pick] = 1 + offset + rank[old_end[pick]]
        start[positions] = next_start
        end[positions] = next_end
        active[positions] = next_start <= next_end
    if start.max() > np.iinfo(np.int32).max or end.max() > np.iinfo(np.int32).max:
        raise RuntimeError("prefix interval exceeds int32")
    return start.astype(np.int32), end.astype(np.int32)


def resolve_counts(
    value_indices: np.ndarray,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zero = np.asarray(zero16[value_indices], dtype=np.uint32)
    one = np.asarray(one16[value_indices], dtype=np.uint32)
    if overflow_positions.size:
        locations = np.searchsorted(overflow_positions, value_indices)
        safe = np.minimum(locations, overflow_positions.size - 1)
        hit = (locations < overflow_positions.size) & (
            overflow_positions[safe] == value_indices
        )
        zero[hit] = overflow_zero[safe[hit]]
        one[hit] = overflow_one[safe[hit]]
    return zero, one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830"))
    parser.add_argument("--source", type=Path, default=Path("GLIM4_A_ELCC_1M_20260830/TRUE"))
    parser.add_argument("--output", type=Path, default=Path("GLIM4_A_SDTL_PREFIX18_TRUE_1M_20260830"))
    parser.add_argument("--result", type=Path, default=Path("GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M_RESULT_20260830.json"))
    parser.add_argument("--scale-label", default="1M")
    parser.add_argument("--query-seed", type=int, default=418806)
    parser.add_argument("--deployed-ratio-gate", type=float, default=0.70)
    args = parser.parse_args()
    ledger = args.ledger.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    base_manifest_path = ledger / "manifest.json"
    base_hash_before = sha256_file(base_manifest_path)
    manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    names = (
        "x0_words", "x0_super", "x0_within",
        "x1_words", "x1_super", "x1_within",
        "live_words", "live_super", "live_within",
    )
    arrays = {name: np.load(ledger / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names}
    nbits = int(manifest["padded_nodes"])
    x0 = np.unpackbits(np.asarray(arrays["x0_words"]).view(np.uint8), bitorder="little")[:nbits]
    x1 = np.unpackbits(np.asarray(arrays["x1_words"]).view(np.uint8), bitorder="little")[:nbits]
    prefix_start, prefix_end = make_prefix_table(x0, x1, int(manifest["c1"]))
    del x0, x1
    gc.collect()

    temp = Path(tempfile.mkdtemp(prefix="_sdtl_prefix18_", dir=output.parent))
    np.save(temp / "prefix_start.npy", prefix_start, allow_pickle=False)
    np.save(temp / "prefix_end.npy", prefix_end, allow_pickle=False)
    side_manifest = {
        "schema": f"GLIM4_A_SDTL_PREFIX18_TRUE_{args.scale_label}_V1",
        "prefix_bits": PREFIX_BITS,
        "entries": 1 << PREFIX_BITS,
        "base_manifest_sha256": base_hash_before,
        "arrays": {
            "prefix_start": {"file_bytes": (temp / "prefix_start.npy").stat().st_size, "sha256": sha256_file(temp / "prefix_start.npy")},
            "prefix_end": {"file_bytes": (temp / "prefix_end.npy").stat().st_size, "sha256": sha256_file(temp / "prefix_end.npy")},
        },
    }
    (temp / "manifest.json").write_text(json.dumps(side_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.rename(output)

    prefix_start = np.load(output / "prefix_start.npy", mmap_mode="r", allow_pickle=False)
    prefix_end = np.load(output / "prefix_end.npy", mmap_mode="r", allow_pickle=False)
    zero = np.load(ledger / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one = np.load(ledger / "one16.npy", mmap_mode="r", allow_pickle=False)
    overflow_positions = np.load(
        ledger / "overflow_positions.npy", mmap_mode="r", allow_pickle=False
    )
    overflow_zero = np.load(ledger / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    overflow_one = np.load(ledger / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    keys = np.load(source / "keys.npy", mmap_mode="r", allow_pickle=False)
    source_zero = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    source_one = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)
    source_overflow_positions = np.load(
        source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False
    )
    source_overflow_zero = np.load(
        source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False
    )
    source_overflow_one = np.load(
        source / "overflow_one.npy", mmap_mode="r", allow_pickle=False
    )

    rng = np.random.default_rng(args.query_seed)
    if source_overflow_positions.size > 32_768:
        raise RuntimeError("too many overflow rows for fixed query set")
    live_indices = np.concatenate(
        (
            np.asarray(source_overflow_positions, dtype=np.int64),
            rng.choice(
                keys.size,
                size=32_768 - source_overflow_positions.size,
                replace=False,
            ),
        )
    )
    absent_queries = absent_sample(keys, 32_768, args.query_seed)
    queries = np.concatenate((np.asarray(keys[live_indices]), absent_queries))
    permutation = rng.permutation(queries.size)
    queries = queries[permutation]
    expected_index = np.concatenate((live_indices, np.full(absent_queries.size, -1, dtype=np.int64)))[permutation]
    expected_live = expected_index >= 0

    lookup_args = (
        queries, prefix_start, prefix_end,
        arrays["x0_words"], arrays["x0_super"], arrays["x0_within"], int(manifest["x0_ones"]),
        arrays["x1_words"], arrays["x1_super"], arrays["x1_within"], int(manifest["x1_ones"]),
        arrays["live_words"], arrays["live_super"], arrays["live_within"], int(manifest["live_ones"]),
        nbits, int(manifest["c1"]),
    )
    binary_args = (queries, keys)
    positions, value_indices = prefix_lookup_batch(*lookup_args)
    binary_indices = binary_lookup_batch(*binary_args)
    membership_exact = bool(np.array_equal(positions >= 0, expected_live))
    binary_exact = bool(np.array_equal(binary_indices, expected_index))
    got_zero, got_one = resolve_counts(
        value_indices[expected_live],
        zero,
        one,
        overflow_positions,
        overflow_zero,
        overflow_one,
    )
    expected_zero, expected_one = resolve_counts(
        expected_index[expected_live],
        source_zero,
        source_one,
        source_overflow_positions,
        source_overflow_zero,
        source_overflow_one,
    )
    count_exact = bool(
        np.array_equal(got_zero, expected_zero)
        and np.array_equal(got_one, expected_one)
    )
    if not membership_exact or not binary_exact or not count_exact:
        raise RuntimeError("prefix18 exactness verification failed")

    lookup_us = batch_timings(prefix_lookup_batch, lookup_args)
    binary_us = batch_timings(binary_lookup_batch, binary_args)
    lookup_p95 = float(np.quantile(lookup_us, 0.95))
    binary_p95 = float(np.quantile(binary_us, 0.95))
    base_deployed = sum(path.stat().st_size for path in ledger.iterdir() if path.is_file())
    sidecar_bytes = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    base_address_names = {
        "x0_words.npy", "x0_super.npy", "x0_within.npy",
        "x1_words.npy", "x1_super.npy", "x1_within.npy",
        "live_words.npy", "live_super.npy", "live_within.npy",
    }
    base_address = sum((ledger / name).stat().st_size for name in base_address_names)
    side_address = (output / "prefix_start.npy").stat().st_size + (output / "prefix_end.npy").stat().st_size
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    old_deployed = int(source_manifest["deployed_bytes"])
    old_raw_keys = int(source_manifest["arrays"]["keys"]["array_bytes"])
    total_deployed = base_deployed + sidecar_bytes
    total_address = base_address + side_address
    base_hash_after = sha256_file(base_manifest_path)
    gates = {
        "membership_all_65536_exact": membership_exact,
        "live_count_all_32768_exact": count_exact,
        "native_binary_reference_exact": binary_exact,
        "prefix18_p95_le_10_us_per_query": lookup_p95 <= 10.0,
        "prefix18_p95_le_10x_binary": lookup_p95 <= 10.0 * binary_p95,
        "deployed_ratio_pass": total_deployed <= args.deployed_ratio_gate * old_deployed,
        "address_ratio_le_0_50": total_address <= 0.50 * old_raw_keys,
        "base_manifest_unchanged": base_hash_before == base_hash_after,
    }
    verdict = (
        f"PASS_SDTL_PREFIX18_READ_TRUE_{args.scale_label}"
        if all(gates.values())
        else "KILL_PREFIX_INTERVAL_TABLE_FAMILY"
    )
    result = {
        "schema": f"GLIM4_A_SDTL_PREFIX18_READ_TRUE_{args.scale_label}_RESULT_V1",
        "verdict": verdict,
        "prefix_bits": PREFIX_BITS,
        "online_rank_steps": REMAINING_BITS,
        "queries": int(queries.size),
        "forced_overflow_queries": int(source_overflow_positions.size),
        "query_seed": args.query_seed,
        "deployed_ratio_gate": args.deployed_ratio_gate,
        "latency_us_per_query": {
            "prefix18_batch_p50": float(np.quantile(lookup_us, 0.50)),
            "prefix18_batch_p95": lookup_p95,
            "binary_batch_p50": float(np.quantile(binary_us, 0.50)),
            "binary_batch_p95": binary_p95,
            "p95_ratio": lookup_p95 / binary_p95,
            "prefix18_runs": lookup_us,
            "binary_runs": binary_us,
        },
        "bytes": {
            "old_deployed": old_deployed,
            "base_sdtl": base_deployed,
            "prefix18_sidecar": sidecar_bytes,
            "total_deployed": total_deployed,
            "deployed_ratio": total_deployed / old_deployed,
            "old_raw_keys": old_raw_keys,
            "base_address": base_address,
            "prefix18_address": side_address,
            "total_address": total_address,
            "address_ratio": total_address / old_raw_keys,
        },
        "gates": gates,
        "base_manifest_sha256": base_hash_after,
        "sidecar_manifest_sha256": sha256_file(output / "manifest.json"),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": "Exact generic CPU read optimization only; no prediction/BPC or GLIM ownership claim.",
    }
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
