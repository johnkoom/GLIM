from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from GLIM4_A_RPPER_TRUE_100M import decode_queries, unpack_palette40, unpack_u24
from GLIM4_A_SDTL_NATIVE_READ_TRUE_1M import absent_sample, sha256_file
from GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M import prefix_lookup_batch


def reduced_selected(
    zero16: np.ndarray,
    one16: np.ndarray,
    indices: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> np.ndarray:
    zero = np.asarray(zero16[indices], dtype=np.uint64)
    one = np.asarray(one16[indices], dtype=np.uint64)
    where = np.searchsorted(overflow_positions, indices)
    valid = where < overflow_positions.size
    matched = np.zeros(indices.size, dtype=bool)
    matched[valid] = overflow_positions[where[valid]] == indices[valid]
    if bool(np.any(matched)):
        zero[matched] = overflow_zero[where[matched]]
        one[matched] = overflow_one[where[matched]]
    numerator = 2 * one + 1
    denominator = 2 * (zero + one + 1)
    divisor = np.gcd(numerator, denominator)
    return ((numerator // divisor) << np.uint64(32)) | (denominator // divisor)


def main() -> None:
    ledger = Path("GLIM4_A_SDTL_MATRIX_SBWT_TRUE_100M_20260830")
    prefix_root = Path("GLIM4_A_SDTL_PREFIX18_TRUE_100M_20260830")
    value_root = Path("GLIM4_A_RPPER_SDTL_ORDER_TRUE_100M_20260830")
    source = Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE")
    result_path = Path("GLIM4_A_SDTL_RPPER_TRUE_100M_INTEGRATION_RESULT_20260830.json")
    if result_path.exists():
        raise FileExistsError("refusing to overwrite result")

    base_manifest_path = ledger / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    value_manifest = json.loads((value_root / "manifest.json").read_text(encoding="utf-8"))
    source_link_exact = value_manifest["source_manifest_sha256"] == sha256_file(base_manifest_path)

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

    stream = np.load(value_root / "main_stream.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(value_root / "main_offsets.npy", mmap_mode="r", allow_pickle=False)
    rare3 = np.load(value_root / "rare3.npy", mmap_mode="r", allow_pickle=False)
    rare_offsets = np.load(value_root / "rare_offsets.npy", mmap_mode="r", allow_pickle=False)
    frequencies = unpack_u24(np.load(value_root / "model_freq24.npy", mmap_mode="r", allow_pickle=False))
    cumulative = np.empty(frequencies.size + 1, dtype=np.uint32)
    cumulative[0] = 0
    cumulative[1:] = np.cumsum(frequencies, dtype=np.uint32)
    palette = unpack_palette40(np.load(value_root / "palette40.npy", mmap_mode="r", allow_pickle=False))

    keys = np.load(source / "keys.npy", mmap_mode="r", allow_pickle=False)
    op = np.load(source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    oz = np.load(source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    oo = np.load(source / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    zero16 = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one16 = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)

    rng = np.random.default_rng(418811)
    live_indices = np.concatenate((
        np.asarray(op, dtype=np.int64),
        rng.choice(keys.size, 32_768 - op.size, replace=False),
    ))
    absent = absent_sample(keys, 32_768, 418811)
    queries = np.concatenate((np.asarray(keys[live_indices]), absent))
    expected_source_indices = np.concatenate((
        live_indices,
        np.full(absent.size, -1, dtype=np.int64),
    ))
    permutation = rng.permutation(queries.size)
    queries = queries[permutation]
    expected_source_indices = expected_source_indices[permutation]
    expected_live = expected_source_indices >= 0

    lookup_args = (
        queries, prefix_start, prefix_end,
        topology["x0_words"], topology["x0_super"], topology["x0_within"], int(base_manifest["x0_ones"]),
        topology["x1_words"], topology["x1_super"], topology["x1_within"], int(base_manifest["x1_ones"]),
        topology["live_words"], topology["live_super"], topology["live_within"], int(base_manifest["live_ones"]),
        int(base_manifest["padded_nodes"]), int(base_manifest["c1"]),
    )

    _, value_indices = prefix_lookup_batch(*lookup_args)
    got_live = value_indices >= 0
    got_ranks = decode_queries(
        value_indices[got_live], stream, offsets, rare3, rare_offsets, frequencies, cumulative
    )
    got_pairs = palette[got_ranks]
    expected_pairs = reduced_selected(
        zero16, one16, expected_source_indices[expected_live], op, oz, oo
    )
    membership_exact = bool(np.array_equal(got_live, expected_live))
    posterior_exact = bool(membership_exact and np.array_equal(got_pairs, expected_pairs))

    # Warm both compiled paths before timing.
    _, warm_indices = prefix_lookup_batch(*lookup_args)
    warm_live = warm_indices >= 0
    warm_ranks = decode_queries(
        warm_indices[warm_live], stream, offsets, rare3, rare_offsets, frequencies, cumulative
    )
    _ = palette[warm_ranks]
    runs = []
    timing_exact = True
    for _ in range(9):
        tick = time.perf_counter_ns()
        _, current_indices = prefix_lookup_batch(*lookup_args)
        current_live = current_indices >= 0
        current_ranks = decode_queries(
            current_indices[current_live], stream, offsets, rare3, rare_offsets, frequencies, cumulative
        )
        current_pairs = palette[current_ranks]
        runs.append((time.perf_counter_ns() - tick) / 1000.0 / queries.size)
        timing_exact = timing_exact and bool(
            np.array_equal(current_live, expected_live)
            and np.array_equal(current_pairs, expected_pairs)
        )
    p50 = float(np.median(runs))
    p95 = float(np.percentile(runs, 95))
    gates = {
        "source_manifest_link_exact": source_link_exact,
        "live_absent_membership_exact": membership_exact,
        "all_32768_live_posteriors_exact": posterior_exact,
        "all_timing_runs_exact": timing_exact,
        "end_to_end_p95_le_15us": p95 <= 15.0,
    }
    result = {
        "schema": "GLIM4_A_SDTL_RPPER_TRUE_100M_INTEGRATION_RESULT_V1",
        "verdict": "PASS_SDTL_RPPER_TRUE_100M_INTEGRATION" if all(gates.values()) else "KILL_SDTL_RPPER_TRUE_100M_INTEGRATION",
        "queries": {"live": 32768, "absent": 32768, "total": int(queries.size)},
        "latency_us_per_query": {"runs": runs, "p50": p50, "p95": p95},
        "gates": gates,
        "claim_boundary": "Exact SDTL address to reduced KT posterior; BPC and semantic relation law unchanged.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
