from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from GLIM4_A_RPPER_TRUE_100M import (
    QUERY_COUNT,
    QUERY_RUNS,
    SCALE_BITS,
    decode_queries,
    load_full_pair_chunk,
    unpack_palette40,
    unpack_u24,
)


def main() -> None:
    root = Path("GLIM4_A_RPPER_TRUE_100M_20260830")
    source = Path("GLIM4_A_ELCC_TRUE_100M_EXTERNAL_20260830/TRUE")
    result_path = Path("GLIM4_A_RPPER_TRUE_100M_POSTERIOR_READ_VERIFY_RESULT_20260830.json")
    if result_path.exists():
        raise FileExistsError("refusing to overwrite result")

    stream = np.load(root / "main_stream.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(root / "main_offsets.npy", mmap_mode="r", allow_pickle=False)
    rare3 = np.load(root / "rare3.npy", mmap_mode="r", allow_pickle=False)
    rare_offsets = np.load(root / "rare_offsets.npy", mmap_mode="r", allow_pickle=False)
    model24 = np.load(root / "model_freq24.npy", mmap_mode="r", allow_pickle=False)
    palette40 = np.load(root / "palette40.npy", mmap_mode="r", allow_pickle=False)
    frequencies = unpack_u24(model24)
    cumulative = np.empty(frequencies.size + 1, dtype=np.uint32)
    cumulative[0] = 0
    cumulative[1:] = np.cumsum(frequencies, dtype=np.uint32)
    palette = unpack_palette40(palette40)

    rows = 41_313_682
    rng = np.random.default_rng(714101)
    queries = rng.integers(0, rows, size=QUERY_COUNT, dtype=np.int64)
    runs = []
    answer_pairs = None
    for _ in range(QUERY_RUNS):
        tick = time.perf_counter_ns()
        ranks = decode_queries(
            queries, stream, offsets, rare3, rare_offsets, frequencies, cumulative
        )
        answer_pairs = palette[ranks]
        runs.append((time.perf_counter_ns() - tick) / 1000.0 / QUERY_COUNT)

    zero16 = np.load(source / "zero16.npy", mmap_mode="r", allow_pickle=False)
    one16 = np.load(source / "one16.npy", mmap_mode="r", allow_pickle=False)
    op = np.load(source / "overflow_positions.npy", mmap_mode="r", allow_pickle=False)
    oz = np.load(source / "overflow_zero.npy", mmap_mode="r", allow_pickle=False)
    oo = np.load(source / "overflow_one.npy", mmap_mode="r", allow_pickle=False)
    expected = np.empty(QUERY_COUNT, dtype=np.uint64)
    for index, row in enumerate(queries):
        expected[index] = load_full_pair_chunk(zero16, one16, op, oz, oo, int(row), int(row) + 1)[0]

    exact = bool(np.array_equal(answer_pairs, expected))
    p50 = float(np.median(runs))
    p95 = float(np.percentile(runs, 95))
    gates = {
        "all_8192_reduced_posteriors_exact": exact,
        "p95_le_75us": p95 <= 75.0,
        "model_scale_exact": int(frequencies.sum(dtype=np.uint64)) == (1 << SCALE_BITS),
    }
    result = {
        "schema": "GLIM4_A_RPPER_TRUE_100M_POSTERIOR_READ_VERIFY_RESULT_V1",
        "verdict": "PASS_RPPER_POSTERIOR_ROW_READ" if all(gates.values()) else "KILL_RPPER_POSTERIOR_ROW_READ",
        "queries": QUERY_COUNT,
        "runs": QUERY_RUNS,
        "latency_us_per_query": {"runs": runs, "p50": p50, "p95": p95},
        "gates": gates,
        "claim_boundary": "Row-index to exact reduced KT posterior; SDTL address lookup not included.",
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
